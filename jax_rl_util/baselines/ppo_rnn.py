"""PPO implementation in JAX."""

import copy
import functools
import os
from dataclasses import dataclass, field
import pickle
import time
from typing import Any, Literal, NamedTuple, Sequence

from pprint import pprint

import brax
import distrax
import flax.linen as nn
import flashbax as fbx
import jax
import jax.experimental
import jax.numpy as jnp
import jax.random as jrandom

from jax_rtrl.models.consolidation import (
    WeightConsolidation,
    WeightConsolidationConfig,
    WeightConsolidationState,
    init_weight_consolidation_state,
)
from jax_rtrl.util.checkpointing import (
    checkpoint_tree_metadata,
    checkpointing,
    model_artifact_name,
    remove_temporary_ckpt,
    run_ckpt_path,
    restore_config,
    restore_normalization,
    restore_remote,
    save_normalization,
)
from matplotlib import pyplot as plt
import numpy as np
import optax
import simple_parsing
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from tqdm import trange

from jax_rl_util.envs import EnvironmentConfig, print_env_info
from jax_rl_util.util.logging_util import (
    DummyLogger,
    WandbLogger,
    log_norms,
    update_nested_dict,
    with_logger,
)

from jax_rl_util.envs.env_util import compute_agg_reward, render_frames
from jax_rl_util.envs.environments import (
    make_wrapped_env,
)
from jax_rl_util.envs.wrappers import Env, VmapWrapper
from jax_rl_util.optimizers import OptimizerConfig, make_optimizer_for_model
from jax_rl_util.util import running_statistics
from jax_rl_util.util.rl_params import RLParams, process_reward

# jax.config.update("jax_disable_jit", True)
# jax.config.update("jax_debug_nans", True)
# jax.config.update("jax_platform_name", "cpu")
# jax.config.update("jax_enable_x64", True)
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=true"

# Enable Caching
jax.config.update("jax_compilation_cache_dir", "tmp/jax_cache")
# jax.config.update("jax_persistent_cache_min_entry_size_bytes", 10)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)


@dataclass
class PPOParams(RLParams):
    """Parameters for PPO. Shared RL settings are documented in `RLParams`.

    Notes
    -----
    The defaults follow Brax PPO (``brax.training.agents.ppo``) with the halfcheetah settings of
    `jax_rl_util.baselines.brax_baselines`: 2048 envs, 8 unrolls of 20 steps per env and update,
    8 passes in 32 minibatches, clip 0.3, entropy cost 1e-3, gamma 0.95, no gradient clipping,
    about 50M env steps, stochastic evals on 128 envs. Values and advantages are recomputed
    in every minibatch with the current critic (``gae_mode="minibatch"``). What remains
    different from Brax: the entropy of the tanh-squashed Normal uses quadrature (Brax a
    single sample), and the networks (see the trainers). Sweeps before 2026-12-18 ran with other defaults, see `PRE_BRAX_DEFAULTS`.
    """

    project_name: str | None = "PPO-RNN"
    logging: str | None = None
    debug: int = 0
    seed: int = -1
    save_model: bool = False
    deterministic_eval: bool = False  # Brax' default
    measure_time: bool = False

    # Env settings
    env_params: EnvironmentConfig = field(
        default_factory=lambda: EnvironmentConfig(
            env_name="halfcheetah",
            init_kwargs={"backend": "spring"},
            batch_size=2048,
        )
    )
    normalize_obs: bool = True
    normalize_gae: bool = True
    gamma: float = 0.95

    # Model Settings
    model: str = "CTRNN"
    dt: float = 1.0
    num_units: int = 32
    act_dist_name: str = "normal"

    # Training Settings
    episodes: int = 153  # 153 updates x 2048 envs x 160 steps = 50M env steps
    patience: int = 0
    eval_every: int = 8  # Brax' halfcheetah run evaluates 20 times in about 150 updates
    eval_steps: int = 1000  # The eval reward is the first episode's, as in Brax
    eval_batch_size: int = 128
    # Env steps per env and update. Brax collects batch_size * num_minibatches / num_envs
    # unrolls of unroll_length steps, for halfcheetah 512 * 32 / 2048 = 8 unrolls of 20.
    collect_steps: int = 160
    rollout_horizon: int = 20  # Brax' unroll_length
    train_batch_size: int = 512
    update_steps: int = 1
    # Passes over the rollout per update, as Brax' num_updates_per_batch. Each pass shuffles
    # the rollout's windows of rollout_horizon steps into num_minibatches minibatches.
    # With num_minibatches=None, the legacy mode: update_epochs gradient steps, each on
    # train_batch_size windows sampled with replacement.
    update_epochs: int = 8
    num_minibatches: int | None = 32
    fixed_env_rng: bool = False

    # Optimization settings
    optimizer_params: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(
            opt_name="adam",
            learning_rate=3e-4,
        )
    )
    gae_lambda: float = 0.95
    # "minibatch": as Brax, recompute values, value targets and advantages in every minibatch
    # with the current critic, within each window and bootstrapped from the value of the step
    # after it. The advantages are A_t = r_t + gamma * vs_{t+1} - V(s_t), vs the lambda-returns.
    # "rollout": GAE once per rollout over collect_steps, with the critic that collected it.
    # The legacy buffer mode (num_minibatches=None) always uses "rollout".
    gae_mode: Literal["minibatch", "rollout"] = "minibatch"
    reward_scaling: float = 1.0  # Factor on the learned reward, as Brax' reward_scaling
    clip_eps: float = 0.3
    clip_value: bool = False  # Clip value updates to clip_eps around the rollout value
    ent_coef: float = 1e-3
    vf_coef: float = 0.5
    anneal_ent: bool = False
    # Target KL for Brax' adaptive learning rate: after each minibatch the learning rate
    # is divided by 1.5 if KL > 2 desired_kl and multiplied by 1.5 if KL < desired_kl / 2.
    # None keeps the learning rate fixed.
    desired_kl: float | None = None
    kl_lr_factor_bounds: tuple[float, float] = (1e-2, 10.0)  # Bounds on that factor

    sparsity_penalty: float | None = None

    # Weight consolidation, see jax_rtrl.models.consolidation. With cons_config.cons_type set
    # ("si" or "ewc"), the importance of each parameter is tracked during training and saved
    # with the checkpoint as (params, cons_state), which RTRRL finetuning can regularize with.
    cons_config: WeightConsolidationConfig = field(default_factory=WeightConsolidationConfig)
    cons_factor: float = 0.0  # Weight of the consolidation loss, 0 only tracks the state
    cons_update: bool = True  # Update the state during training, False keeps it fixed
    # Windows of rollout_horizon steps per update for EWC's Fisher estimate
    cons_fisher_windows: int = 512


# PPOParams defaults before they followed Brax (2026-12-18). Sweep scripts pin them, so their
# spaces keep training as the sweeps that already ran.
PRE_BRAX_DEFAULTS = {
    "deterministic_eval": True,
    "env_params.env_name": "ant",
    "env_params.init_kwargs": {"backend": "mjx"},
    "env_params.batch_size": 128,
    "normalize_obs": False,
    "gamma": 0.99,
    "episodes": 1000,
    "patience": 400,
    "eval_every": 1,
    "eval_steps": 5000,
    "eval_batch_size": 10,
    "collect_steps": 100,
    "rollout_horizon": 20,
    "update_epochs": 4,
    "num_minibatches": 4,
    "gae_mode": "rollout",
    "reward_scaling": 1.0,
    "clip_eps": 0.2,
    "clip_value": True,
    "ent_coef": 0.0,
}

# Fields added since, with the value that reproduces older checkpoints' training when they
# are resumed (their hparams.json lacks them)
RESUME_DEFAULTS = {"gae_mode": "rollout", "reward_scaling": 1.0}

# Fields that checkpoints may have saved but that no longer exist
REMOVED_FIELDS = ("obs_stats_update",)


def apply_resume_defaults(config_dict: dict, config_cls: type) -> dict:
    """Fill fields missing from a restored config with the values older runs trained with.

    Also drops `REMOVED_FIELDS`.

    Parameters
    ----------
    config_dict : dict
        Restored hyperparameters, e.g. from a checkpoint's hparams.json.
    config_cls : type
        Config class to restore. Its ``EXTRA_RESUME_DEFAULTS`` (if any) add to
        `RESUME_DEFAULTS`.

    Returns
    -------
    dict
        The config with the missing fields filled in and removed fields dropped.
    """
    defaults = {**RESUME_DEFAULTS, **getattr(config_cls, "EXTRA_RESUME_DEFAULTS", {})}
    return {k: v for k, v in {**defaults, **config_dict}.items() if k not in REMOVED_FIELDS}


def normalize_legacy_optimizer_config(config_dict: dict) -> dict:
    """Map legacy optimizer keys to optimizer_params."""
    config_dict = dict(config_dict)
    optimizer_params = config_dict.get("optimizer_params", {})
    if not isinstance(optimizer_params, dict):
        optimizer_params = dict(vars(optimizer_params))
    else:
        optimizer_params = dict(optimizer_params)

    legacy_lr = config_dict.pop("LR", None)
    legacy_gradient_clip = config_dict.pop("gradient_clip", None)
    legacy_anneal_lr = config_dict.pop("anneal_lr", None)

    if legacy_lr is not None and "learning_rate" not in optimizer_params:
        optimizer_params["learning_rate"] = legacy_lr
    if legacy_gradient_clip is not None and "gradient_clip" not in optimizer_params:
        optimizer_params["gradient_clip"] = legacy_gradient_clip
    if legacy_anneal_lr:
        print(
            "WARNING: anneal_lr is deprecated. Configure optimizer_params.lr_decay_type and optimizer_params.lr_kwargs instead."
        )

    config_dict["optimizer_params"] = optimizer_params
    return config_dict


class LSTM(nn.Module):
    """Simple LSTM module."""

    config: dict

    @functools.partial(
        nn.transforms.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):  # noqa
        features = carry[0].shape[-1]
        rnn_state = carry
        ins, resets = x
        rnn_state = jax.tree.map(
            lambda new, old: jnp.where(resets[:, None], new, old),
            self.initialize_carry(jrandom.PRNGKey(0), ins.shape),
            rnn_state,
        )
        return nn.OptimizedLSTMCell(features)(rnn_state, ins)

    def initialize_carry(self, rng, input_shape):
        """See flax dokumantation for more info."""
        return nn.OptimizedLSTMCell(
            self.config.NUM_UNITS, parent=None
        ).initialize_carry(rng, input_shape)


class CTRNN(nn.Module):
    """Simple LSTM module."""

    config: PPOParams

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):  # noqa
        h = carry
        ins, resets = x
        h = jnp.where(
            resets[:, None],
            self.initialize_carry(None, ins.shape),
            h,
        )
        dense = nn.Dense(self.config.num_units)
        tau = self.param(
            "tau",
            functools.partial(jrandom.uniform, minval=2, maxval=8),
            (self.config.num_units,),
        )

        y = jnp.concatenate([ins, h], axis=-1)
        u = dense(y)
        act = jnp.tanh(u)
        dh = (act - h) / (1 + jax.nn.softplus(tau))
        out = jax.tree.map(lambda a, b: a + b * self.config.dt, h, dh)
        return out, out

    def initialize_carry(self, rng, input_shape):
        """See flax dokumantation for more info."""
        return jnp.zeros((*input_shape[:-1], self.config.num_units))


class GRU(nn.Module):
    """GRU module."""

    config: PPOParams

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Apply the module."""
        rnn_state = carry
        ins, resets = x
        rnn_state = jnp.where(
            resets[:, None],
            self.initialize_carry(None, ins.shape),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(carry[0].shape[-1])(rnn_state, ins)
        return new_rnn_state, y

    def initialize_carry(self, rng, input_shape):
        """Use a dummy key since the default state init fn is just zeros."""
        return nn.GRUCell(
            self.config.num_units,
            parent=None,
            param_dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32,
        ).initialize_carry(rng, input_shape)


class LRU(nn.Module):
    """LRU module."""

    config: PPOParams
    d_hidden: int = 64
    num_layers: int = 1

    @nn.compact
    def __call__(self, carry, x):
        """Apply the module."""
        from jax_rtrl.models.cells.lru import OnlineLRULayer

        x = jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), x)
        ins, resets = x
        model = OnlineLRULayer(self.config.num_units, self.d_hidden)
        carry, out = jax.vmap(model)(carry, ins, resets=resets)
        return carry, jnp.swapaxes(out, 0, 1)

    def initialize_carry(self, rng, input_shape):
        """Initialize the lru hidden state as zeros."""
        batch_size = input_shape[0:1] if len(input_shape) > 1 else ()
        hidden_init = jnp.zeros((*batch_size, self.d_hidden), dtype=jnp.complex64)
        return hidden_init


class MLP(nn.Module):
    """GRU module."""

    config: PPOParams

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Apply the module."""
        ins, resets = x
        y = nn.Dense(self.config.num_units)(ins)
        y = nn.relu(y)
        y = nn.Dense(self.config.num_units)(y)
        # y = nn.relu(y)
        # y = nn.Dense(self.config.NUM_UNITS)(y)
        return carry, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        """Use a dummy key since the default state init fn is just zeros."""
        return None


class ActorCriticRNN(nn.Module):
    """Actor Critic RNN."""

    action_dim: Sequence[int]
    discrete: bool
    config: PPOParams
    action_limits: jnp.ndarray = None
    log_std_min: jnp.ndarray = 0.001
    log_std_max: jnp.ndarray = 2

    def dist(self, model_out):
        """Split the output of the actor into mean and std.

        Applies squashing to the normal distribution

        Args:
        ----
            model_out : (jnp.ndarray):
                    Output of the actor

        Returns:
        -------
            jnp.ndarray: Mean of the distribution
            jnp.ndarray: Std of the distribution
        """
        if self.action_limits:
            # If action limits are defined we sample from [0, 1] and transform the event.
            act_range = jnp.array(self.action_limits[1]) - jnp.array(
                self.action_limits[0]
            )
            act_min = jnp.array(self.action_limits[0])
            scaling_transform = distrax.ScalarAffine(act_min, act_range)

        if self.discrete:
            return distrax.Categorical(logits=model_out)
        else:
            if self.config.act_dist_name == "beta":
                alpha = jax.nn.softplus(model_out[..., : model_out.shape[-1] // 2])
                beta = jax.nn.softplus(model_out[..., model_out.shape[-1] // 2 :])
                return distrax.Transformed(distrax.Beta(alpha, beta), scaling_transform)
            else:
                if self.config.act_dist_name == "normal_scale":
                    mean = model_out[..., : model_out.shape[-1] // 2]
                    log_std = model_out[..., model_out.shape[-1] // 2 :]
                else:
                    mean = model_out
                    log_std = self.param(
                        "log_std", nn.initializers.constant(-1), (self.action_dim)
                    )
                #
                #     # Squashed Gaussian taken from SAC
                #     # https://spinningup.openai.com/en/latest/algorithms/sac.html#id1
                #     std = jnp.tanh(std)
                #     std = log_std_min + 0.5 * (log_std_max - log_std_min) * (std + 1)
                if self.log_std_min is not None:
                    log_std = jnp.clip(log_std, min=self.log_std_min)
                # log_std = jnp.array([-2] * self.action_dim)
                dist = distrax.LogStddevNormal(mean, log_std, self.log_std_max)
                return dist

    @nn.compact
    def __call__(self, hidden, x):
        """Compute embedding from RNN and then actor and critic MLPs."""
        obs, dones = x

        if hidden is None:
            hidden = self.initialize_carry(None, obs.shape[1:])

        action_dim = (
            self.action_dim * 2
            if not self.discrete and self.config.act_dist_name not in ["beta", "normal"]
            else self.action_dim
        )

        if self.config.model == "MLP_min":
            # embedding = jnp.tanh(obs)
            embedding = obs
            # no RNN
        else:
            embedding = nn.Dense(
                self.config.num_units,
                kernel_init=orthogonal(np.sqrt(np.sqrt(2))),
                bias_init=constant(0.0),
                name="emb",
            )(obs)
            embedding = nn.relu(embedding)

            rnn_in = (embedding, dones)
            model = globals()[self.config.model](self.config, name="model")
            if "model" in self.variables:
                hidden, embedding = model.apply(
                    {"params": self.variables["params"]["model"]}, hidden, rnn_in
                )
            else:
                hidden, embedding = model(hidden, rnn_in)

            embedding = nn.Dense(
                self.config.num_units,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="actor0",
            )(embedding)
            embedding = nn.relu(embedding)
        action_dim = (
            self.action_dim
            if self.discrete or self.config.act_dist_name == "normal"
            else self.action_dim * 2
        )
        actor_mean = nn.Dense(
            action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            name="actor1",
        )(embedding)

        # Compute the action distribution
        actor_mean = jnp.tanh(actor_mean)
        pi = self.dist(actor_mean)

        critic = nn.Dense(
            self.config.num_units,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="critic0",
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(
            self.config.num_units,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="critic1",
        )(critic)
        critic = nn.relu(critic)
        critic = nn.Dense(
            1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="critic2"
        )(critic)

        return hidden, pi, jnp.squeeze(critic, axis=-1)

    @nn.nowrap
    def initialize_carry(self, rng, input_shape):
        """Initialize the rnn hidden state."""
        return globals()[self.config.model](self.config).initialize_carry(
            rng, input_shape
        )


def raw_sample(pi: distrax.Distribution, seed, deterministic: bool = False):
    """
    Sample from the innermost base of a (possibly nested) transformed distribution.

    For e.g. NormalTanh this is the pre-tanh Gaussian sample, as stored by Brax.
    Other distributions are sampled as is.
    """
    if isinstance(pi, distrax.Transformed):
        return raw_sample(pi.distribution, seed, deterministic)
    return pi.mode() if deterministic else pi.sample(seed=seed)


def squash(pi: distrax.Distribution, raw: jax.Array) -> jax.Array:
    """Map a raw sample through all bijectors of `pi`."""
    if isinstance(pi, distrax.Transformed):
        return pi.bijector.forward(squash(pi.distribution, raw))
    return raw


def raw_log_prob(pi: distrax.Distribution, raw: jax.Array) -> jax.Array:
    """
    Log-probability of ``squash(pi, raw)`` computed from the raw sample.

    Notes
    -----
    Uses ``log p(raw) - sum log|det J(raw)|`` like Brax, so saturated tanh
    actions keep finite log-probs. Inverting the squashed action with atanh
    instead returns about -1e9 once tanh rounds to 1 in float32.
    """
    if isinstance(pi, distrax.Transformed):
        inner = squash(pi.distribution, raw)
        return raw_log_prob(pi.distribution, raw) - pi.bijector.forward_log_det_jacobian(inner)
    return pi.log_prob(raw)


def policy_fisher(apply_policy, params, windows, rng, chunk_size: int = 64):
    """
    Estimate the diagonal Fisher information of a recurrent policy per step.

    Parameters
    ----------
    apply_policy : Callable
        Maps params and one window (leaves of shape (H, ...)) to the action distribution.
    params : PyTree
        Params to evaluate the policy at.
    windows : PyTree
        Rollout windows, leaves of shape (N, H, ...).
    rng : jax.Array
        Key for sampling actions.
    chunk_size : int
        Windows to differentiate in parallel; a remainder of N is dropped.

    Returns
    -------
    PyTree
        Mean squared gradient of the policy's log-probability, structured like ``params``.

    Notes
    -----
    Actions are sampled from the policy itself. Steps are then independent given the
    observations and their gradients have zero mean, so the squared gradient of a window's
    summed log-probability is, in expectation, the sum of the per-step squares.
    """
    n, horizon = jax.tree.leaves(windows)[0].shape[:2]
    chunk_size = min(chunk_size, n)
    n_chunks = n // chunk_size

    def _squared_grad(window, key):
        def _log_prob(p):
            pi = apply_policy(p, window)
            raw = jax.lax.stop_gradient(raw_sample(pi, key))
            return raw_log_prob(pi, raw).sum()

        return jax.tree.map(jnp.square, jax.grad(_log_prob)(params))

    def _add_chunk(total, xs):
        squares = jax.vmap(_squared_grad)(*xs)
        return jax.tree.map(lambda t, s: t + s.sum(axis=0), total, squares), None

    keys = jax.random.split(rng, n_chunks * chunk_size)
    chunks = jax.tree.map(
        lambda x: x[: n_chunks * chunk_size].reshape(n_chunks, chunk_size, *x.shape[1:]),
        (windows, keys),
    )
    total, _ = jax.lax.scan(_add_chunk, jax.tree.map(jnp.zeros_like, params), chunks)
    return jax.tree.map(lambda t: t / (n_chunks * chunk_size * horizon), total)


class Transition(NamedTuple):
    """A transition used in batch updates."""

    prev_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    prev_action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    prev_reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    hidden: jnp.ndarray
    info: jnp.ndarray
    truncated: jnp.ndarray
    # state: jnp.ndarray
    env_state: brax.envs.State = None
    next_env_state: brax.envs.State = None


def _truncation(env_state, done):
    """Get the time-limit truncation flag, zeros if the env doesn't report it."""
    return env_state.info.get("truncation", jnp.zeros_like(done))


def calculate_gae(transitions, values, last_val, gamma=0.99, gae_lambda=0.95):
    """
    Compute the generalized advantage estimates.

    Notes
    -----
    Truncated steps get zero advantage, so their value target is the prediction itself,
    as in Brax PPO. The next observation after an auto-reset is the reset one, so the
    bootstrap value of a truncated episode isn't available.
    """

    def _get_advantages(carry, _batch: tuple[Transition, jax.Array]):
        gae, next_value = carry
        _transition, _value = _batch
        next_done, reward = _transition.done, _transition.reward.squeeze()
        next_done = next_done.astype(_value.dtype)
        truncated = _transition.truncated.astype(_value.dtype)
        terminal = next_done * (1 - truncated)
        delta = (reward + gamma * next_value * (1 - terminal) - _value) * (1 - truncated)
        gae = delta + gamma * gae_lambda * (1 - next_done) * gae
        return (gae, _value), gae

    _, advantages = jax.lax.scan(
        jax.vmap(_get_advantages),
        (jnp.zeros_like(last_val), last_val),
        (transitions, values),
        reverse=True,
        # unroll=rollout_horizon,
    )
    return advantages, advantages + transitions.value


def calculate_gae_brax(rewards, values, bootstrap_value, dones, truncated, gamma, gae_lambda):
    """
    Compute value targets and advantages as Brax' ``compute_gae``.

    Parameters
    ----------
    rewards, values, dones, truncated : jax.Array
        Time major arrays of shape (T, B). ``dones`` marks steps that end an episode,
        ``truncated`` those of them that hit the time limit.
    bootstrap_value : jax.Array
        Value of the state after the last step, shape (B,).
    gamma, gae_lambda : float
        Discount and GAE lambda.

    Returns
    -------
    vs : jax.Array
        Lambda-returns, the value targets.
    advantages : jax.Array
        ``r_t + gamma * vs_{t+1} - V(s_t)``, zero on truncated steps.

    Notes
    -----
    With ``delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)``, the lambda-return is
    ``vs_t = V(s_t) + sum_k (gamma * lambda)^k delta_{t+k}``. Unlike GAE (``vs_t - V(s_t)``),
    the advantage uses the next lambda-return, as IMPALA. A terminal step doesn't bootstrap,
    a truncated one is masked, since the state it ended in isn't available after the reset.
    """
    dones = dones.astype(values.dtype)
    truncation_mask = 1 - truncated.astype(values.dtype)
    termination = dones * truncation_mask
    values_t_plus_1 = jnp.concatenate([values[1:], bootstrap_value[None]], axis=0)
    deltas = (rewards + gamma * (1 - termination) * values_t_plus_1 - values) * truncation_mask

    def _step(acc, xs):
        mask, delta, term = xs
        acc = delta + gamma * (1 - term) * mask * gae_lambda * acc
        return acc, acc

    _, vs_minus_v = jax.lax.scan(
        _step, jnp.zeros_like(bootstrap_value), (truncation_mask, deltas, termination), reverse=True
    )
    vs = vs_minus_v + values
    vs_t_plus_1 = jnp.concatenate([vs[1:], bootstrap_value[None]], axis=0)
    advantages = (rewards + gamma * (1 - termination) * vs_t_plus_1 - values) * truncation_mask
    return jax.lax.stop_gradient(vs), jax.lax.stop_gradient(advantages)


def adaptive_kl_lr_factor(opt_state, kl, desired_kl, min_factor=1e-2, max_factor=10.0):
    """
    Adapt the learning rate to a target KL, as Brax' ``adaptive_kl_learning_rate``.

    Parameters
    ----------
    opt_state : tuple
        State of ``optax.chain(tx, optax.inject_hyperparams(optax.scale)(step_size=1.0))``.
    kl : jax.Array
        KL estimate between the rollout policy and the current policy.
    desired_kl : float
        Target KL.
    min_factor, max_factor : float
        Bounds on the factor that scales the learning rate.

    Returns
    -------
    opt_state : tuple
        Optimizer state with the new factor.
    factor : jax.Array
        The new factor.
    """
    kl = jax.lax.stop_gradient(kl)
    scale_state = opt_state[-1]
    factor = scale_state.hyperparams["step_size"]
    factor = jnp.where(kl > 2.0 * desired_kl, jnp.maximum(min_factor, factor / 1.5), factor)
    factor = jnp.where(
        (kl < desired_kl / 2.0) & (kl > 0.0), jnp.minimum(max_factor, factor * 1.5), factor
    )
    scale_state = scale_state._replace(hyperparams={**scale_state.hyperparams, "step_size": factor})
    return (*opt_state[:-1], scale_state), factor


CONS_STATE_KEYS = ("omega", "reg_strength", "theta_ref")


class PPOTrainState(TrainState):
    """`TrainState` that also carries the weight consolidation state, None if unused."""

    cons_state: Any = None


def cons_state_to_dict(state: WeightConsolidationState | None) -> dict | None:
    """Convert a consolidation state to the plain dict saved in checkpoints.

    Parameters
    ----------
    state : WeightConsolidationState or None
        Consolidation state.

    Returns
    -------
    dict or None
        The state's trees by field name, None if ``state`` is None.
    """
    if state is None:
        return None
    return {k: getattr(state, k) for k in CONS_STATE_KEYS}


def has_saved_cons_state(path: str) -> bool:
    """Check whether the checkpoint at ``path`` was saved as ``(params, cons_state)``.

    Parameters
    ----------
    path : str
        Checkpoint directory (containing ``ckpt/``).

    Returns
    -------
    bool
        True if the checkpoint holds a consolidation state.
    """
    meta = checkpoint_tree_metadata(path)
    return (
        isinstance(meta, (list, tuple))
        and len(meta) == 2
        and isinstance(meta[1], dict)
        and set(meta[1]) == set(CONS_STATE_KEYS)
    )


def make_train(
    config: PPOParams,
    logger: DummyLogger,
    param_overrides=None,
    network_cls=None,
    obs_transform_fn=None,
    act_transform_fn=None,
    env: Env = None,
    cons_state: WeightConsolidationState | None = None,
):
    """Create the training function.

    ``cons_state`` initializes the weight consolidation state, e.g. from a pretrained
    checkpoint, unless one is restored from ``config.ckpt_path``.
    """
    if network_cls is None:
        network_cls = ActorCriticRNN

    if env is None:
        env, env_info, eval_env = make_wrapped_env(config.env_params, make_eval=True)
    else:
        env_info = env.env_info
        eval_env = env
        env = VmapWrapper(env, config.env_params.batch_size)
    eval_env = VmapWrapper(eval_env, config.eval_batch_size)
    _discrete = env_info["discrete"]
    if env_info["act_clip"]:
        action_clip = jnp.array(env_info["act_clip"])
        # action_clip = jnp.nextafter(action_clip, action_clip.mean(axis=0))
        if config.act_dist_name == "beta":
            action_clip = (1 - 1e-4) * action_clip

    print_env_info(env_info)

    if config.num_minibatches:
        n_windows = config.env_params.batch_size * config.collect_steps // config.rollout_horizon
        if config.collect_steps % config.rollout_horizon or n_windows % config.num_minibatches:
            raise ValueError(
                f"collect_steps={config.collect_steps} must be a multiple of rollout_horizon="
                f"{config.rollout_horizon}, and the {n_windows} windows per rollout must split "
                f"into num_minibatches={config.num_minibatches}."
            )
        if config.update_epochs > 32:
            print(
                f"WARNING: update_epochs={config.update_epochs} passes over each rollout. "
                "It counts passes, not gradient steps, when num_minibatches is set."
            )

    def train(key_main):
        """Train Actor and Critic.

        Parameters
        ----------
        rng : PRNGKey
            jax random key

        Returns
        -------
            Average eval reward of last validation epoch
        """
        nonlocal config
        # INIT NETWORK
        network = network_cls(
            env.action_size,
            discrete=_discrete,
            config=config,
            action_limits=env_info["act_clip"],
        )

        _rng, init_rng, reset_rng = jax.random.split(key_main, 3)
        if config.fixed_env_rng:
            print(
                "WARNING: Using fixed environment RNG. This is not recommended for fresh training runs."
            )
            reset_rng = key_main
        tmp_env_state = env.reset(reset_rng)
        init_obs = jnp.zeros(
            (1,) + tmp_env_state.obs.shape,
            dtype=tmp_env_state.obs.dtype,
        )
        if config.meta_rl:
            # Previous action and reward are also inputs in MetaRL
            zeros_act = jnp.zeros(
                init_obs.shape[:-1] + (env.action_size,),
                dtype=init_obs.dtype,
            )
            zeros_rew = jnp.zeros(
                init_obs.shape[:-1] + (1,),
                dtype=init_obs.dtype,
            )
            init_obs = jnp.concatenate([init_obs, zeros_act, zeros_rew], axis=-1)
        init_x = (
            init_obs,
            jnp.zeros(
                (1,) + tmp_env_state.done.shape,
                dtype=tmp_env_state.done.dtype,
            ),
        )
        # Initialize once to have a tree template for robust restores.
        init_params = network.init(init_rng, None, init_x)

        # Set up checkpointing (match RTRRLAgent restore behavior).
        # Each run gets its own directory, since parallel sweep runs would otherwise
        # overwrite each other's checkpoints. With wandb it's temporary and deleted after
        # the upload, other loggers don't upload models, so they keep it.
        temporary_ckpt = not config.ckpt_path and isinstance(logger, WandbLogger)
        ckpt_path = run_ckpt_path(
            "models", config.env_params.env_name, logger, config.ckpt_path, temporary=temporary_ckpt
        )

        # Checkpoints of runs with weight consolidation hold (params, cons_state)
        with_cons = not config.fresh and has_saved_cons_state(ckpt_path)
        restore_tree = init_params
        if with_cons:
            restore_tree = (
                init_params,
                cons_state_to_dict(init_weight_consolidation_state(init_params)),
            )
        (network_params, restored_cfg), save_model = checkpointing(
            ckpt_path, config.fresh, config, tree=restore_tree
        )
        restored_cons = None
        if with_cons and network_params is not None:
            network_params, restored_cons = network_params
        if restored_cfg:
            restored_cfg = normalize_legacy_optimizer_config(restored_cfg)
            restored_cfg = apply_resume_defaults(restored_cfg, type(config))
            if "ckpt_path" not in restored_cfg:
                restored_cfg["ckpt_path"] = config.ckpt_path
            config = type(config).from_dict(restored_cfg, drop_extra_fields=True)

        resumed = network_params is not None
        if network_params is None:
            network_params = init_params

        if param_overrides is not None:
            network_params = update_nested_dict(
                network_params, copy.deepcopy(param_overrides)
            )

        cons_config = config.cons_config
        if isinstance(cons_config, dict):
            cons_config = WeightConsolidationConfig(**cons_config)
        consolidation = WeightConsolidation(cons_config)
        track_cons = cons_config.cons_type is not None and config.cons_update
        _cons_state = None
        if cons_config.cons_type is not None:
            if restored_cons is not None:
                _cons_state = WeightConsolidationState(**restored_cons)
            elif cons_state is not None:
                _cons_state = cons_state
            else:
                _cons_state = consolidation.init(network_params)
        elif config.cons_factor:
            raise ValueError("cons_factor is non-zero, but cons_config.cons_type is None.")

        optimizer_config = config.optimizer_params
        if isinstance(optimizer_config, dict):
            optimizer_config = OptimizerConfig(**optimizer_config)
        if config.gae_mode not in ("minibatch", "rollout"):
            raise ValueError(f"Unknown gae_mode {config.gae_mode!r}.")
        # The legacy buffer mode samples windows without the bootstrap step
        minibatch_gae = config.gae_mode == "minibatch" and bool(config.num_minibatches)
        tx = make_optimizer_for_model(config.model.lower(), optimizer_config)
        if hasattr(network, "param_labels"):
            # set_to_zero also keeps weight decay off frozen params
            tx = optax.multi_transform(
                {"train": tx, "frozen": optax.set_to_zero()},
                network.param_labels(network_params),
            )
        if config.desired_kl:
            # Scales the updates by a factor that adaptive_kl_lr_factor adjusts
            tx = optax.chain(tx, optax.inject_hyperparams(optax.scale)(step_size=1.0))
        train_state = PPOTrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
            cons_state=_cons_state,
        )

        # INIT ENV
        if config.fixed_env_rng:
            reset_rng = key_main
        else:
            _rng, reset_rng = jax.random.split(_rng)
        env_state = env.reset(reset_rng)
        obsv = env_state.obs
        init_hstate = network.apply(
            init_params, _rng, obsv.shape, method=network.initialize_carry
        )

        # Set up running statistics, see RLParams. Fixed within a rollout.
        saved_stats = (restore_normalization(ckpt_path) if resumed else None) or {}
        normalizer_state = {"obs": None, "reward": None}
        if config.normalize_obs:
            normalizer_state["obs"] = running_statistics.init_state(obsv[0])
        if config.normalize_reward or config.scale_reward:
            # Statistics of the reward, or of the discounted return for scale_reward
            normalizer_state["reward"] = running_statistics.init_state(env_state.reward[0])
        for part, state in normalizer_state.items():
            if state is not None and part in saved_stats:
                # Resuming, so continue with the saved statistics
                normalizer_state[part] = running_statistics.state_from_dict(state, saved_stats[part])
        # Discounted return per env, as in RTRRL
        normalizer_state["return_trace"] = jnp.ones_like(env_state.reward, dtype=jnp.float32)

        def _process_reward(reward, _normalizer_state):
            return process_reward(
                reward, _normalizer_state["reward"], config.normalize_reward, config.scale_reward
            )

        def _policy_input(obs, prev_act, prev_rew, done, _normalizer_state):
            """Normalize raw observations and append previous action and reward for meta-RL."""
            x = obs
            if config.normalize_obs:
                x = running_statistics.normalize(x, _normalizer_state["obs"])
            if obs_transform_fn is not None:
                x = obs_transform_fn(x)
            if config.meta_rl:
                prev_act = jnp.where(done[..., None].astype(bool), 0.0, prev_act)
                prev_rew = _process_reward(prev_rew, _normalizer_state)
                x = jnp.concatenate(
                    [x, prev_act, prev_rew.reshape((*x.shape[:-1], 1))], axis=-1
                )
            return x

        def _sample_windows(traj, key):
            """Draw cons_fisher_windows random windows (N, H, ...) from a rollout (T, B, ...)."""
            T, B = traj.done.shape[:2]
            H = min(config.rollout_horizon, T)
            idx = jax.random.permutation(key, (T // H) * B)[: config.cons_fisher_windows]
            t = (idx // B)[:, None] * H + jnp.arange(H)
            return jax.tree.map(lambda x: x[t, (idx % B)[:, None]], traj)

        def _update_reward_statistics(_normalizer_state, rewards, dones):
            """Update the reward statistics with a rollout of shape (T, B)."""
            reward_rms = _normalizer_state["reward"]
            return_trace = _normalizer_state["return_trace"]
            if config.normalize_reward:
                reward_rms = running_statistics.update(reward_rms, rewards)
            if config.scale_reward:

                def _trace_step(trace, step):
                    _reward, _done = step
                    not_done = 1 - _done.reshape(trace.shape).astype(trace.dtype)
                    trace = config.gamma * not_done * trace + _reward.reshape(trace.shape)
                    return trace, trace

                return_trace, traces = jax.lax.scan(_trace_step, return_trace, (rewards, dones))
                reward_rms = running_statistics.update(reward_rms, traces)
            return {**_normalizer_state, "reward": reward_rms, "return_trace": return_trace}

        def _env_action(action):
            """Map a policy sample to the action sent to the env."""
            if act_transform_fn is not None:
                action = act_transform_fn(action)
            if env_info["act_clip"]:
                action = jnp.clip(action, *action_clip)
            return action

        # Make Buffer
        buffer = fbx.make_trajectory_buffer(
            add_batch_size=config.env_params.batch_size,
            sample_batch_size=config.train_batch_size,
            sample_sequence_length=config.rollout_horizon,
            period=1,
            min_length_time_axis=config.rollout_horizon,
            max_length_time_axis=config.collect_steps,
        )

        @jax.jit
        def eval_model(
            params, _normalizer_state, seed=None
        ) -> tuple[jnp.ndarray, Transition]:
            """Evaluate model."""
            print("Tracing eval_model.")
            if seed is None:
                _rng = key_main
            else:
                _rng = jax.random.PRNGKey(seed)
            if config.fixed_env_rng:
                rng_init = _rng
            else:
                _rng, rng_init = jax.random.split(_rng)

            print("Evaluating with key:", rng_init)
            env_state = eval_env.reset(rng_init)
            runner_state = (
                env_state,
                jnp.zeros((eval_env.batch_size, env.action_size)),
                network.apply(
                    init_params,
                    rng_init,
                    env_state.obs.shape,
                    method=network.initialize_carry,
                ),
                _rng,
            )
            # COLLECT TRAJECTORIES

            def _env_step(runner_state, unused):
                _env_state, last_act, prev_hstate, rng = runner_state
                rng, _rng = jax.random.split(rng)

                # SELECT ACTION
                x = _policy_input(
                    _env_state.obs[None],
                    last_act[None],
                    _env_state.reward[None],
                    _env_state.done[None],
                    _normalizer_state,
                )
                ac_in = (x, _env_state.done[None, :])
                next_hstate, pi, value = network.apply(
                    params, prev_hstate, ac_in, rngs={"default": _rng}
                )
                raw_action = raw_sample(pi, _rng, config.deterministic_eval)
                log_prob = raw_log_prob(pi, raw_action)
                action = _env_action(squash(pi, raw_action))
                value, action, log_prob = (
                    value.squeeze(0),
                    action.squeeze(0),
                    log_prob.squeeze(0),
                )

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                next_env_state = eval_env.step(_env_state, action)

                transition = Transition(
                    env_state=_env_state,
                    next_env_state=next_env_state,
                    prev_done=_env_state.done,
                    done=next_env_state.done,
                    action=action,
                    prev_action=last_act,
                    value=value,
                    reward=next_env_state.reward,
                    prev_reward=_env_state.reward,
                    log_prob=log_prob,
                    obs=_env_state.obs,
                    # next_obs= # next_env_state.obs,
                    hidden=prev_hstate,
                    info=_env_state.info,
                    truncated=_truncation(next_env_state, next_env_state.done),
                    # state=_env_state.pipeline_state,
                )

                # Action fed to the Meta-Learner is one-hot encoded for discrete envs.
                re_action = (
                    jax.nn.one_hot(action, env.action_size) if _discrete else action
                )

                runner_state = (
                    next_env_state,
                    re_action,
                    next_hstate,
                    rng,
                )
                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config.eval_steps
            )
            mean_reward = compute_agg_reward(traj_batch.reward, traj_batch.done)
            return mean_reward, traj_batch

        # TRAIN LOOP
        @jax.jit
        def update_step(runner_state, epoch):
            print("Tracing update_step.")

            if config.anneal_ent:
                entropy_schedule = optax.linear_schedule(
                    config.ent_coef, 0.0, config.episodes * config.update_steps
                )
            else:
                entropy_schedule = lambda _: config.ent_coef  # noqa

            # COLLECT TRAJECTORIES
            def _env_step(runner_state, unused):
                (
                    train_state,
                    env_state,
                    _normalizer_state,
                    last_act,
                    prev_hstate,
                    rng,
                ) = runner_state
                rng, _rng = jax.random.split(rng)

                # SELECT ACTION
                x = _policy_input(
                    env_state.obs, last_act, env_state.reward, env_state.done, _normalizer_state
                )
                ac_in = (x[None], env_state.done[None, :])
                next_hstate, pi, value = network.apply(
                    train_state.params, prev_hstate, ac_in, rngs={"default": _rng}
                )
                # Store the pre-squash sample so the loss sees the same log-prob
                raw_action = raw_sample(pi, _rng)
                log_prob = raw_log_prob(pi, raw_action)
                action = _env_action(squash(pi, raw_action))
                value, raw_action, action, log_prob = (
                    value.squeeze(0),
                    raw_action.squeeze(0),
                    action.squeeze(0),
                    log_prob.squeeze(0),
                )

                # STEP ENV
                next_env_state = env.step(env_state, action)

                transition = Transition(
                    prev_done=env_state.done,
                    done=next_env_state.done,
                    action=raw_action,
                    prev_action=last_act,
                    value=value,
                    reward=next_env_state.reward,
                    prev_reward=env_state.reward,
                    log_prob=log_prob,
                    obs=env_state.obs,
                    # next_obs= # next_env_state.obs,
                    hidden=prev_hstate,
                    info=env_state.info,
                    truncated=_truncation(next_env_state, next_env_state.done),
                    # state=env_state.pipeline_state,
                )

                # Action fed to the Meta-Learner is one-hot encoded for discrete envs.
                re_action = (
                    jax.nn.one_hot(action, env.action_size) if _discrete else action
                )

                runner_state = (
                    train_state,
                    next_env_state,
                    _normalizer_state,
                    re_action,
                    next_hstate,
                    rng,
                )
                return runner_state, transition

            start_time = jax.experimental.io_callback(
                lambda: jnp.array(time.process_time()),
                result_shape_dtypes=jnp.zeros(()),
                ordered=True,
            )

            # initial_hstate = runner_state[-2]
            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config.collect_steps
            )
            train_state, env_state, _normalizer_state, re_action, hstate, rng = (
                runner_state
            )

            # CALCULATE ADVANTAGES
            # Compute the last value
            x = _policy_input(
                env_state.obs, re_action, env_state.reward, env_state.done, _normalizer_state
            )
            ac_in = (x[None], env_state.done[None, :])
            _, _, _last_val = network.apply(
                train_state.params, hstate, ac_in, rngs={"default": rng}
            )

            # Learn from the processed reward, log the raw one
            learn_reward = (
                _process_reward(traj_batch.reward, _normalizer_state) * config.reward_scaling
            )
            if minibatch_gae:
                # The loss computes targets and advantages. Append the inputs of the step after
                # the rollout, so that the last window can bootstrap from its value.
                next_step = jax.tree.map(lambda a: jnp.zeros_like(a[0]), traj_batch)._replace(
                    obs=env_state.obs,
                    prev_action=re_action,
                    prev_reward=env_state.reward,
                    prev_done=env_state.done,
                    hidden=hstate,
                )
                rollout = jax.tree.map(
                    lambda a, b: jnp.concatenate([a, b[None]]),
                    traj_batch._replace(reward=learn_reward),
                    next_step,
                )
                gae = val = jnp.zeros(rollout.done.shape)  # Unused placeholders
            else:
                gae, val = calculate_gae(
                    traj_batch._replace(reward=learn_reward),
                    traj_batch.value,
                    _last_val[0],
                    config.gamma,
                    config.gae_lambda,
                )
                rollout = traj_batch

            # Before the gradient steps, as in Brax
            if config.normalize_obs:
                _normalizer_state = {
                    **_normalizer_state,
                    "obs": running_statistics.update(_normalizer_state["obs"], traj_batch.obs),
                }

            # Swap axes to make batch major
            batch_major = jax.tree_util.tree_map(
                lambda x: jnp.swapaxes(x, 0, 1), (rollout, gae, val)
            )
            if not config.num_minibatches:
                # Add to buffer
                buffer_state = buffer.init(jax.tree.map(lambda x: x[0][0], batch_major))
                buffer_state = buffer.add(buffer_state, batch_major)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                (train_state, rng) = update_state

                def _update_minbatch(
                    train_state: PPOTrainState,
                    batch: tuple[Transition, jax.Array, jax.Array],
                ):
                    def _loss_fn(params):
                        transition, _gae, _val = batch
                        _init_hstate = jax.tree.map(
                            lambda a: a[0], transition.hidden
                        )  # T=0, B, H
                        # RERUN NETWORK
                        x = _policy_input(
                            transition.obs,
                            transition.prev_action,
                            transition.prev_reward,
                            transition.prev_done,
                            _normalizer_state,
                        )
                        _, pi, v_hat = network.apply(
                            params,
                            _init_hstate,
                            (x, transition.prev_done),
                            rngs={"default": rng},
                        )
                        log_prob = raw_log_prob(pi, transition.action)
                        try:
                            entropy = pi.entropy()
                        except NotImplementedError:
                            # Transformed dists with non-constant Jacobian
                            entropy = pi.distribution.entropy()

                        if minibatch_gae:
                            # Targets and advantages from the current critic, as in Brax. The
                            # window's last step only provides the bootstrap value.
                            H = config.rollout_horizon
                            # Some critics output a trailing axis of size 1
                            v_hat = v_hat.reshape(transition.done.shape)
                            transition = transition._replace(
                                value=transition.value.reshape(transition.done.shape)
                            )
                            values = jax.lax.stop_gradient(v_hat)
                            _val, _gae = calculate_gae_brax(
                                transition.reward[:H].reshape(values[:H].shape),
                                values[:H],
                                values[H],
                                transition.done[:H],
                                transition.truncated[:H],
                                config.gamma,
                                config.gae_lambda,
                            )
                            transition = jax.tree.map(lambda a: a[:H], transition)
                            v_hat, log_prob, entropy = v_hat[:H], log_prob[:H], entropy[:H]

                        # CALCULATE VALUE LOSS
                        value_losses = jnp.square(_val - v_hat)
                        if config.clip_value:
                            value_pred_clipped = transition.value + (
                                v_hat - transition.value
                            ).clip(-config.clip_eps, config.clip_eps)
                            value_losses_clipped = jnp.square(_val - value_pred_clipped)
                            value_losses = jnp.maximum(value_losses, value_losses_clipped)
                        value_loss = 0.5 * value_losses.mean()

                        # CALCULATE ACTOR LOSS
                        diff = log_prob - transition.log_prob
                        if diff.ndim > transition.done.ndim:
                            # Joint log-prob of independent action dims
                            diff = diff.sum(axis=-1)
                        # diff = jnp.clip(diff, max=10)  # HACK avoids some NaNs!
                        ratio = jnp.exp(diff)
                        if config.normalize_gae:
                            _gae = (_gae - _gae.mean()) / (_gae.std() + 1e-8)
                        _gae = _gae.reshape(*ratio.shape)
                        loss_actor1 = ratio * _gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config.clip_eps,
                                1.0 + config.clip_eps,
                            )
                            * _gae
                        )
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2).mean()
                        total_loss = loss_actor + config.vf_coef * value_loss

                        if entropy.ndim > transition.done.ndim:
                            # Joint entropy of independent action dims
                            entropy = entropy.sum(axis=-1)
                        entropy = entropy.mean()
                        if config.ent_coef:
                            total_loss -= entropy_schedule(epoch) * entropy

                        # KL(pi_old || pi_new) estimate, always >= 0 (Schulman's k3)
                        approx_kl = ((ratio - 1.0) - diff).mean()
                        loss_info = {
                            "approx_kl": approx_kl,
                            "value_loss": value_loss,
                            "loss_actor": loss_actor,
                            "entropy": entropy,
                            "gae": _gae,
                            "log_prob_diff": diff,
                            "value_clip_frac": (
                                jnp.abs(v_hat - transition.value) > config.clip_eps
                            ).mean(),
                        }
                        if config.sparsity_penalty:
                            from jax_rtrl.models.regularization import (
                                sparsity_log_penalty,
                            )

                            sparsity_loss = sparsity_log_penalty(
                                {
                                    k: v["kernel"]
                                    for k, v in params["params"].items()
                                    if "actor" in k
                                }
                            )
                            loss_info["sparsity_loss"] = sparsity_loss
                            total_loss += config.sparsity_penalty * sparsity_loss

                        return total_loss, loss_info

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    (total_loss, loss_info), grads = grad_fn(train_state.params)
                    if config.desired_kl:
                        opt_state, lr_factor = adaptive_kl_lr_factor(
                            train_state.opt_state,
                            loss_info["approx_kl"],
                            config.desired_kl,
                            *config.kl_lr_factor_bounds,
                        )
                        train_state = train_state.replace(opt_state=opt_state)
                        loss_info["lr_factor"] = lr_factor
                    total_grads = grads
                    if config.cons_factor:
                        # Pull the weights toward theta_ref, weighted by their importance
                        cons_loss, cons_grads = jax.value_and_grad(consolidation.loss)(
                            train_state.params, train_state.cons_state
                        )
                        loss_info["consolidation_loss"] = cons_loss
                        total_grads = jax.tree.map(
                            lambda g, c: g + config.cons_factor * c, grads, cons_grads
                        )
                    old_params = train_state.params
                    train_state = train_state.apply_gradients(grads=total_grads)
                    if track_cons and cons_config.cons_type == "si":
                        # Importance from the PPO loss only. SI sums the gradient of the
                        # objective times the applied update, so pass the negative loss gradient.
                        updates = jax.tree.map(
                            jnp.subtract, train_state.params, old_params
                        )
                        train_state = train_state.replace(
                            cons_state=consolidation.step(
                                train_state.cons_state,
                                jax.tree.map(jnp.negative, grads),
                                updates,
                            )
                        )
                    return train_state, loss_info

                rng, _rng = jax.random.split(rng)
                if config.num_minibatches:
                    # One pass over all windows in shuffled minibatches, as in Brax PPO
                    perm = jax.random.permutation(_rng, n_windows)
                    minibatches = jax.tree.map(
                        lambda x: x[perm].reshape(
                            config.num_minibatches, -1, *x.shape[1:]
                        ),
                        windows,
                    )
                    # Time major within each minibatch: (M, T, B, ...)
                    minibatches = jax.tree.map(
                        lambda x: jnp.swapaxes(x, 1, 2), minibatches
                    )
                    train_state, loss_info = jax.lax.scan(
                        _update_minbatch, train_state, minibatches
                    )
                else:
                    minibatch = buffer.sample(buffer_state, _rng)
                    experience = jax.tree_util.tree_map(
                        lambda x: jnp.swapaxes(x, 0, 1), minibatch.experience
                    )
                    train_state, loss_info = _update_minbatch(train_state, experience)
                update_state = (train_state, rng)
                return update_state, loss_info

            if config.num_minibatches:
                H = config.rollout_horizon
                if minibatch_gae:
                    # Windows of H + 1 steps (B * T / H, H + 1, ...). The last step is the next
                    # window's first, or the step after the rollout, for the bootstrap value.
                    idx = np.arange(config.collect_steps // H)[:, None] * H + np.arange(H + 1)
                    windows = jax.tree.map(
                        lambda x: x[:, idx].reshape(-1, H + 1, *x.shape[2:]), batch_major
                    )
                else:
                    # Cut the batch major rollout (B, T, ...) into windows (B * T / H, H, ...)
                    windows = jax.tree.map(
                        lambda x: x.reshape(-1, H, *x.shape[2:]), batch_major
                    )
                n_windows = jax.tree.leaves(windows)[0].shape[0]

            update_state = (train_state, rng)
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, np.arange(config.update_epochs)
            )

            if track_cons:
                # Consolidate once per update: turn the importance into regularization
                # strengths and move theta_ref to the new params
                train_state, rng = update_state
                if cons_config.cons_type == "ewc":
                    rng, _rng_windows, _rng_fisher = jax.random.split(rng, 3)
                    windows = _sample_windows(traj_batch, _rng_windows)

                    def _apply_policy(params, window):
                        # Add a batch axis of size 1
                        window = jax.tree.map(lambda a: a[:, None], window)
                        x = _policy_input(
                            window.obs,
                            window.prev_action,
                            window.prev_reward,
                            window.prev_done,
                            _normalizer_state,
                        )
                        _, pi, _ = network.apply(
                            params,
                            jax.tree.map(lambda a: a[0], window.hidden),
                            (x, window.prev_done),
                            rngs={"default": _rng_fisher},
                        )
                        return pi

                    fisher = policy_fisher(
                        _apply_policy, train_state.params, windows, _rng_fisher
                    )
                    train_state = train_state.replace(
                        cons_state=consolidation.step(train_state.cons_state, fisher=fisher)
                    )
                train_state = train_state.replace(
                    cons_state=consolidation.episode(
                        train_state.cons_state, train_state.params
                    )
                )
                update_state = (train_state, rng)
                loss_info["consolidation_strength"] = optax.global_norm(
                    train_state.cons_state.reg_strength
                )

            _normalizer_state = _update_reward_statistics(
                _normalizer_state, traj_batch.reward, traj_batch.done
            )
            runner_state = (
                update_state[0],
                env_state,
                _normalizer_state,
                re_action,
                hstate,
                update_state[-1],
            )
            for n in range(env.action_size):
                loss_info["action_%d_mean" % n] = re_action[:, n].mean()
                loss_info["action_%d_std" % n] = re_action[:, n].std()
            loss_info["train_reward"] = compute_agg_reward(
                traj_batch.reward, traj_batch.done
            )

            if config.debug == 2:
                jax.experimental.io_callback(
                    lambda t: print(
                        f"{(time.process_time() - t):.3e}" + "s for network update"
                    ),
                    result_shape_dtypes=(),
                    ordered=True,
                    t=start_time,
                )

            return runner_state, loss_info

        runner_state = (
            train_state,
            env_state,
            normalizer_state,
            jnp.zeros((config.env_params.batch_size, env.action_size)),
            init_hstate,
            _rng,
        )

        # Get initial reward
        initial_eval_reward, _traj = eval_model(runner_state[0].params, runner_state[2])
        best_eval_reward = -np.inf
        eval_reward = initial_eval_reward
        best_params, best_normalizer = runner_state[0].params, runner_state[2]
        best_cons_state = runner_state[0].cons_state
        steps_since_best = 0
        logger["initial_eval"] = initial_eval_reward
        print(f"Initial eval reward: {initial_eval_reward:.2f}")
        logger.log({"eval/rewards": initial_eval_reward}, step=0)
        trajectories: Transition = None
        pbar = trange(config.episodes, desc="Training")
        try:
            for i in pbar:
                if config.debug == 2 and i == 0:
                    lowered = jax.jit(update_step).lower(runner_state, 0)
                    # print(lowered.as_text())
                    compiled = lowered.compile()
                    pprint(compiled.cost_analysis())
                    jax.profiler.start_trace("tmp/jax-trace", create_perfetto_link=True)
                runner_state, loggables = jax.lax.scan(
                    update_step,
                    runner_state,
                    xs=i * config.update_steps + np.arange(config.update_steps),
                )
                if config.eval_every and (i % config.eval_every == 0):
                    eval_reward, _traj = eval_model(
                        runner_state[0].params, runner_state[2]
                    )

                    timestep = runner_state[0].step
                    loggables = {
                        **jax.tree.map(jnp.mean, loggables),
                        "eval/rewards": eval_reward,
                        "runner_step": timestep,
                        "dones": _traj.done.sum(),
                    }
                    # HACK: logging episode_reward to be consistent with RTRRL
                    loggables["episode_reward"] = loggables["train_reward"]

                    if config.log_norms:
                        loggables.update(**log_norms(runner_state[0].params)[0])
                    logger.flush()
                    new_best = False
                    if eval_reward > best_eval_reward:
                        steps_since_best = 0
                        new_best = True
                        best_eval_reward = logger["best_eval_reward"] = loggables[
                            "best_eval_reward"
                        ] = float(eval_reward)
                        trajectories = _traj
                        best_params, best_normalizer = runner_state[0].params, runner_state[2]
                        best_cons_state = runner_state[0].cons_state
                    else:
                        steps_since_best += 1
                    log_steps = (
                        (i + 1)
                        * config.update_steps
                        * config.collect_steps
                        * config.env_params.batch_size
                    )

                    logger.log(loggables, step=log_steps)
                    pbar.write(
                        f"Global step: {timestep:2.0e}, eval reward: {eval_reward:.2f}, best: {best_eval_reward:.2f}, ent: {loggables['entropy']:.2f}, train_reward: {loggables['train_reward']:.2f}"
                    )

                    # Render if we did better
                    should_render = (
                        config.render_every_evals is not None
                        and (
                            i % (config.eval_every * config.render_every_evals) == 0
                            and i > 0
                        )
                        or i == config.episodes - 1
                    )
                    if (
                        logger is not None
                        and config.render
                        and (new_best or should_render)
                    ):
                        pbar.write("Rendering env...")
                        frames = render_frames(
                            env,
                            _traj.env_state,
                            config.render_start,
                            config.render_start + config.render_steps,
                        )
                        if frames:
                            if env.name == "dronegym":
                                logger.log_img(
                                    "env",
                                    frames,
                                    step=log_steps,
                                    caption=f"Reward: {eval_reward:.2f}",
                                )
                                plt.close(frames)
                            else:
                                logger.log_video(
                                    "env/video",
                                    np.array(frames),
                                    step=log_steps,
                                    fps=30,
                                    caption=f"Reward: {eval_reward:.2f}",
                                )

                    if config.debug == 2 and i == 0:
                        jax.profiler.stop_trace()
                        print("Saved jax trace to tmp/jax-trace")

                    # Early stopping
                    if config.patience and steps_since_best >= config.patience:
                        print(f"Early stopping patience {config.patience}")
                        break
        except KeyboardInterrupt:
            print("Interrupted by user, Finalizing...")
        finally:
            # Save the best model
            if config.save_model:
                if best_cons_state is not None:
                    save_model((best_params, cons_state_to_dict(best_cons_state)))
                else:
                    save_model(best_params)
                save_normalization(
                    ckpt_path,
                    {
                        part: running_statistics.state_to_dict(best_normalizer[part])
                        for part in ("obs", "reward")
                        if best_normalizer[part] is not None
                    },
                )
                logger.log_model(
                    model_artifact_name("models", config.env_params.env_name, logger), ckpt_path
                )
                print("Uploaded best model to wandb.")
            if temporary_ckpt:
                # wandb copied the files into its staging area when logging the artifact
                remove_temporary_ckpt(ckpt_path)
            if config.record_best_eval_episode and trajectories is not None:

                def _prep_ep(t):
                    # Swap axes to batch major
                    t = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), t)

                    return {
                        "obs": t.obs,
                        "action": t.action,
                        "reward": t.reward,
                        "done": t.done,
                        **t.info,
                    }

                out_dir = f"data/{config.env_params.env_name}"
                os.makedirs(out_dir, exist_ok=True)
                # Save last episode data for plotting.
                np.savez(
                    f"{out_dir}/ppo_last_trajectory_{str(config.seed)}.npz",
                    **_prep_ep(_traj),
                )

                # Save best episode data for plotting.
                np.savez(
                    f"{out_dir}/ppo_best_trajectory_{str(config.seed)}.npz",
                    **_prep_ep(trajectories),
                )

                env_params = getattr(env, "params", None)
                if env_params:
                    with open(
                        f"{out_dir}/ppo_env_params_{str(config.seed)}.pkl", "wb"
                    ) as f:
                        pickle.dump(env_params, f)
        return eval_reward if config.eval_every else None

    return train


def train_and_eval(
    config: PPOParams,
    logger=DummyLogger(),
    param_overrides=None,
    network_cls=None,
    obs_transform_fn=None,
    act_transform_fn=None,
    env: Env = None,
    cons_state: WeightConsolidationState | None = None,
):
    """Run training."""
    rng = jax.random.PRNGKey(config.seed)
    logger["best_eval_reward"] = -np.inf
    try:
        result = make_train(
            config,
            logger,
            param_overrides=param_overrides,
            network_cls=network_cls,
            obs_transform_fn=obs_transform_fn,
            act_transform_fn=act_transform_fn,
            env=env,
            cons_state=cons_state,
        )(rng)

        if config.env_params.env_name == "dronegym":
            from jax_rl_util.envs.plot_drones import plot_from_file

            # CUSTOM Plotting
            out_dir = f"data/{config.env_params.env_name}"
            # Plot best trajectory
            plot_from_file(
                f"{out_dir}/ppo_best_trajectory_{str(config.seed)}.npz",
                f"{out_dir}/ppo_env_params_{str(config.seed)}.pkl",
                config.env_params.init_kwargs,
            )
            logger.log_img(
                "best_trajectories",
                plt.gcf(),
                caption="Total reward: {:.2f}".format(logger["best_eval_reward"]),
            )
            # Plot last trajectory
            plot_from_file(
                f"{out_dir}/ppo_last_trajectory_{str(config.seed)}.npz",
                f"{out_dir}/ppo_env_params_{str(config.seed)}.pkl",
                config.env_params.init_kwargs,
            )
            logger.log_img(
                "last_trajectories", plt.gcf(), caption=f"Total reward: {result:.2f}"
            )

        return logger["best_eval_reward"]
    except Exception as e:
        raise e


if __name__ == "__main__":
    hparams: PPOParams = simple_parsing.parse(PPOParams, add_config_path_arg=True)
    if hparams.ckpt_path and hparams.fresh:
        print(f"Restoring config from: {hparams.ckpt_path}")
        restored = restore_config(hparams.ckpt_path)
        if restored:
            restored = normalize_legacy_optimizer_config(restored)
            restored = apply_resume_defaults(restored, PPOParams)
            restored["restore_from"] = hparams.ckpt_path
            hparams = PPOParams(**restored)
    best_reward = with_logger(train_and_eval, hparams)
    print(f"Best eval reward: {best_reward:.2f}")
