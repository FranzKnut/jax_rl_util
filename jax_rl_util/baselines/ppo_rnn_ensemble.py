"""PPO implementation that uses jax_rtrl RNNEnsemble as recurrent module."""

from dataclasses import dataclass, field, replace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import simple_parsing
from jax_rl_util.baselines import ppo_rnn as base_ppo
from jax_rl_util.envs import EnvironmentConfig
from jax_rl_util.envs.wrappers import Env
from jax_rl_util.optimizers import OptimizerConfig
from jax_rl_util.td_lambda.rnn_ac import RNNActorCritic
from jax_rl_util.util.logging_util import DummyLogger, with_logger
from jax_rtrl.models.cells import CELL_TYPES
from jax_rtrl.models.seq_models import RNNEnsembleConfig
from jax_rtrl.networks.policies import PolicyConfig

MODEL_DOWNCAST = {
    "rflo": "bptt",
    "rtrl": "bptt",
    "eprop": "bptt",
    "snap0": "bptt",
    "ltc_rtrl": "ltc",
    "ltc_rflo": "ltc",
    "ltc_snap0": "ltc",
    "lrc_rtrl": "lrc",
    "lrc_snap0": "lrc",
    "lru_rtrl": "lru",
    "s5_rtrl": "s5",
}


@dataclass
class PPOEnsembleParams(base_ppo.PPOParams):
    """PPO params with RNNEnsemble backbone configuration.

    The training defaults follow Brax PPO, see `PPOParams`. So does the critic, a separate
    5x256 MLP with swish units like Brax' value network. The actor stays an RNN ensemble
    (Brax: a 4x32 swish MLP), with the same tanh-squashed Normal and sigma floor of 1e-3.
    """

    # Fields that older checkpoints lack, with the value they trained with
    EXTRA_RESUME_DEFAULTS = {"separate_critic": False}

    project_name: str = "ppo_rnn_ensemble"
    logging: str | None = "wandb"
    model_config: PolicyConfig = field(
        default_factory=lambda: PolicyConfig(
            model_name="bptt",
            hidden_size=32,
            out_dist="NormalTanh",
            dist_scale_bounds=(1e-3, 1.0),  # sigma floor as in Brax
        )
    )
    # Critic model, used if separate_critic. Otherwise the critic copies model_config.
    separate_critic: bool = True
    critic_config: PolicyConfig = field(
        default_factory=lambda: PolicyConfig(
            model_name="mlp", hidden_size=256, num_layers=5, num_modules=1
        )
    )
    rnn_config: RNNEnsembleConfig | None = (
        None  # Shared RNN before actor and critic, e.g. from an RTRRL checkpoint
    )
    train_encoder: bool = (
        False  # Let gradients flow into the encoder and the shared RNN
    )
    # Factor on the actor's learning rate, so the actor can be tuned without changing the
    # separate critic. Adam's updates scale with it, so the actor learns at
    # actor_lr_factor * optimizer_params.learning_rate. 1.0 keeps one optimizer for all.
    actor_lr_factor: float = 1.0


# PPOEnsembleParams defaults before they followed Brax (2026-12-18), see
# `base_ppo.PRE_BRAX_DEFAULTS`. The ensemble already used Brax' env, obs normalization,
# gamma, entropy cost and no value clipping.
PRE_BRAX_DEFAULTS = {
    **{
        k: v
        for k, v in base_ppo.PRE_BRAX_DEFAULTS.items()
        if k not in ("env_params.env_name", "env_params.init_kwargs", "env_params.batch_size")
    },
    "normalize_obs": True,
    "gamma": 0.95,
    "ent_coef": 0.001,
    "clip_value": False,
    "separate_critic": False,
    "critic_config.num_layers": 3,
}


def _resolve_rnn_config(config: "PPOEnsembleParams") -> PolicyConfig:
    """Resolve final RNNEnsemble config from PPO and optional RTRRL-style fields."""
    base_cfg = config.model_config
    model_name = base_cfg.model_name
    if model_name is not None and model_name.lower() in CELL_TYPES:
        mapped = MODEL_DOWNCAST.get(model_name.lower(), model_name)
        if mapped != model_name:
            print(
                f"WARNING: PPOEnsemble uses '{mapped}' instead of online model '{model_name}'."
            )
        model_name = mapped
    updates = {"model_name": model_name}
    if (
        model_name is not None
        and base_cfg.hidden_size is None
        and base_cfg.layers is None
    ):
        updates["hidden_size"] = config.num_units

    return replace(base_cfg, **updates)


def _downcast(config):
    """Replace an online model name by the one PPO trains with BPTT, e.g. ``rflo`` by ``bptt``."""
    if config is None or config.model_name is None:
        return config
    mapped = MODEL_DOWNCAST.get(config.model_name, config.model_name)
    return (
        config
        if mapped == config.model_name
        else replace(config, _layers=config.layers, model_name=mapped)
    )


def _extract_value(value_dist):
    if isinstance(value_dist, tuple):
        value_dist = value_dist[0]
    if hasattr(value_dist, "mode"):
        return value_dist.mode()
    if hasattr(value_dist, "mean"):
        return value_dist.mean()
    return value_dist


class EnsembleActorCritic(nn.Module):
    """Actor-critic wrapper that uses RNNActorCritic with RNNEnsemble configs."""

    action_dim: int
    discrete: bool
    config: "PPOEnsembleParams"
    action_limits: jnp.ndarray | None = None

    def setup(self):
        """Initialize the RNNActorCritic cell with ensemble configs."""
        policy_cfg = _resolve_rnn_config(self.config)
        use_cnn = bool(policy_cfg.use_cnn)
        if use_cnn:
            policy_cfg = replace(policy_cfg, use_cnn=False)
        if self.discrete:
            policy_cfg = replace(policy_cfg, out_dist="Categorical")
        elif policy_cfg.out_dist in {None, "Deterministic"}:
            policy_cfg = replace(policy_cfg, out_dist="LogStddevNormal")
        elif policy_cfg.out_dist == "NormalTanh" and self.action_limits is not None:
            low, high = (
                tuple(float(b) for b in np.ravel(lim)) for lim in self.action_limits
            )
            if any(lo != -1.0 for lo in low) or any(hi != 1.0 for hi in high):
                # Tanh only covers [-1, 1], so stretch it onto the env's bounds
                policy_cfg = replace(
                    policy_cfg, out_dist="ScaledNormalTanh", dist_loc_bounds=(low, high)
                )

        if self.config.separate_critic:
            critic_cfg = replace(
                _downcast(self.config.critic_config), use_cnn=False, out_dist="Deterministic"
            )
        else:
            critic_cfg = replace(policy_cfg, out_dist="Deterministic")

        self.cell = RNNActorCritic(
            a_dim=self.action_dim,
            discrete=self.discrete,
            rnn_config=_downcast(self.config.rnn_config),
            policy_config=policy_cfg,
            critic_config=critic_cfg,
            use_cnn=use_cnn,
            cnn_config=policy_cfg.cnn_config,
            act_bounds=self.action_limits,
        )

    @nn.compact
    def __call__(self, carry, x):
        """Run the recurrent actor-critic over a time-major sequence."""
        obs, dones = x
        h0 = self.initialize_carry(self.make_rng("default"), obs.shape[1:])
        if carry is None:
            carry = h0

        # Pre-initialize variables outside scan to prevent data dependency tracer leaks
        _c_dummy = jax.tree.map(lambda x: jnp.zeros(x.shape[1:], x.dtype), h0)
        _obs_dummy = jnp.zeros(obs.shape[2:], obs.dtype)
        _done_dummy = jnp.zeros((), dones.dtype)
        self.cell(_c_dummy, _obs_dummy, reset=_done_dummy, training=True)
        _train_encoder = self.config.train_encoder

        class _StepModule(nn.Module):
            cell: RNNActorCritic

            @nn.compact
            def __call__(self, carry_i, xs):
                obs_i, done_i, h0_i = xs
                carry_i = jax.tree.map(
                    lambda a, b: jnp.where(done_i, a, b), h0_i, carry_i
                )
                encoded, rnn_state = self.cell.encode(
                    carry_i[0], obs_i, reset=done_i, training=True
                )
                if not _train_encoder:
                    encoded = jax.lax.stop_gradient(encoded)
                    rnn_state = jax.lax.stop_gradient(rnn_state)
                v_state, v_dist = self.cell.value(
                    encoded, obs_i, carry_i[1], training=True
                )
                pi_state, _pi_dist = self.cell.policy(
                    encoded, pi_state=carry_i[2], training=True
                )

                _value = _extract_value(v_dist)
                if isinstance(_pi_dist, tuple):
                    _pi_dist = _pi_dist[0]
                return (rnn_state, v_state, pi_state), (_pi_dist, _value)

        batch_step = nn.vmap(
            _StepModule,
            variable_axes={
                k: None for k in ["params", "falign", "batch_stats", "wiring"]
            },
            split_rngs={
                k: False for k in ["params", "falign", "batch_stats", "wiring"]
            },
            in_axes=(0, 0),
            out_axes=(0, 0),
        )

        scan_step = nn.scan(
            batch_step,
            variable_broadcast=["params", "falign", "batch_stats", "wiring"],
            split_rngs={
                k: False for k in ["params", "falign", "batch_stats", "wiring"]
            },
            in_axes=0,
            out_axes=0,
        )

        h0_t = jax.tree.map(lambda x: jnp.broadcast_to(x, (obs.shape[0], *x.shape)), h0)

        carry, (pi_dist, value) = scan_step(cell=self.cell, name="scan_step")(
            carry, (obs, dones, h0_t)
        )
        return carry, pi_dist, value

    @nn.nowrap
    def initialize_carry(self, rng, input_shape):
        """Initialize the recurrent carry state."""
        return self.cell.initialize_carry(rng, input_shape)

    @nn.nowrap
    def param_labels(self, params):
        """Label encoder and shared RNN params ``"frozen"`` unless ``train_encoder``, the rest ``"train"``.

        With ``actor_lr_factor`` other than 1, the actor's params are labelled ``"actor"``.
        """
        frozen = () if self.config.train_encoder else ("enc", "rnn")

        separate_actor_lr = self.config.actor_lr_factor != 1.0

        def _label(path, _):
            keys = tuple(getattr(k, "key", None) for k in path)
            if len(keys) > 2 and keys[1] == "cell" and keys[2] in frozen:
                return "frozen"
            if separate_actor_lr and len(keys) > 2 and keys[1] == "cell" and keys[2] == "actor":
                return "actor"
            return "train"

        return jax.tree_util.tree_map_with_path(_label, params)


def _prepare_config(config: PPOEnsembleParams) -> PPOEnsembleParams:
    rnn_config = _resolve_rnn_config(config)
    updates = {
        "model_config": rnn_config,
        # Selects the optimizer's no-decay params and the default checkpoint path
        "model": rnn_config.model_name or "mlp",
    }
    if (
        rnn_config.hidden_size is not None
        and rnn_config.hidden_size != config.num_units
    ):
        updates["num_units"] = rnn_config.hidden_size
    return replace(config, **updates)


def train_and_eval(
    config: PPOEnsembleParams,
    logger=DummyLogger(),
    param_overrides=None,
    env: Env = None,
    cons_state=None,
    eval_env: Env = None,
):
    """Train PPO with RNNEnsemble dynamics."""
    config = _prepare_config(config)
    has_encoder = config.model_config.use_cnn or (
        config.rnn_config is not None and config.rnn_config.model_name
    )
    if (
        has_encoder
        and not config.train_encoder
        and param_overrides is None
        and config.fresh
    ):
        print(
            "WARNING: train_encoder is False but no pretrained params are given, so the encoder stays random."
        )
    return base_ppo.train_and_eval(
        config,
        logger=logger,
        param_overrides=param_overrides,
        network_cls=EnsembleActorCritic,
        env=env,
        cons_state=cons_state,
        eval_env=eval_env,
    )


if __name__ == "__main__":
    args: PPOEnsembleParams = simple_parsing.parse(
        PPOEnsembleParams, add_config_path_arg=True
    )
    if args.ckpt_path and args.fresh:
        restore_path = base_ppo.resolve_restore_path(args.ckpt_path)
        print(f"Restoring config from: {restore_path}")
        restored = base_ppo.restore_config(restore_path)
        if restored:
            restored = base_ppo.normalize_legacy_optimizer_config(restored)
            restored = base_ppo.apply_resume_defaults(restored, PPOEnsembleParams)
            restored["ckpt_path"] = args.ckpt_path
            args = PPOEnsembleParams(**restored)
    best_reward = with_logger(train_and_eval, args)
    print(f"Best eval reward: {best_reward:.2f}")
