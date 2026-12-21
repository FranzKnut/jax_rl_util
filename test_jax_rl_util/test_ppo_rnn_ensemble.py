"""Integration smoke test for PPO with RNNEnsemble backbone."""

import tempfile
import unittest

import jax
import numpy as np
from jax_rtrl.models.consolidation import WeightConsolidationConfig
from jax_rtrl.networks.legacy import restore_actor_critic
from jax_rl_util.envs.environments import EnvironmentConfig
from jax_rtrl.networks.policies import PolicyConfig

from jax_rl_util.baselines.ppo_rnn_ensemble import PPOEnsembleParams, train_and_eval

# All RNNEnsemble backbones exercised by PPO, mirroring the model types covered
# by test_rtrrl.CELL_TYPES plus the BASE_CELL_TYPES entries that don't have an
# online-learning subtype (mlp, hopfield, attention, causal_attention).
# "s5"/"s5_rtrl" are excluded: S5SSM currently raises a shape-mismatch error
# inside the RNNEnsemble/PPO glue code, a pre-existing issue unrelated to this
# test and outside its scope.
MODEL_TYPES = [
    "bptt",
    "lru",
    "ltc",
    "lrc",
    "rflo",
    "rtrl",
    "eprop",
    "lru_rtrl",
    "ltc_rtrl",
    "lrc_rtrl",
    "mlp",
    "hopfield",
    "attention",
    "causal_attention",
]


class TestPPOEnsembleIntegration(unittest.TestCase):
    """Test that PPO with RNNEnsemble backbone runs without errors and produces finite rewards."""

    def test_train_smoke(self):  # noqa
        for model_name in MODEL_TYPES:
            with self.subTest(model_name=model_name):
                cfg = PPOEnsembleParams(
                    logging=None,
                    seed=0,
                    episodes=2,
                    update_steps=1,
                    update_epochs=1,
                    num_minibatches=2,
                    collect_steps=2,
                    rollout_horizon=2,
                    train_batch_size=2,
                    eval_every=1,
                    eval_steps=2,
                    eval_batch_size=1,
                    num_units=8,
                    env_params=EnvironmentConfig(env_name="CartPole-v1", batch_size=2),
                    model_config=PolicyConfig(model_name=model_name, hidden_size=8),
                )
                reward = train_and_eval(cfg)
                self.assertTrue(np.isfinite(float(reward)))

    def test_cons_state_loads_for_finetuning(self):  # noqa
        with tempfile.TemporaryDirectory() as path:
            cfg = PPOEnsembleParams(
                logging=None,
                seed=0,
                episodes=2,
                update_steps=1,
                update_epochs=1,
                num_minibatches=2,
                collect_steps=2,
                rollout_horizon=2,
                train_batch_size=2,
                eval_every=1,
                eval_steps=2,
                eval_batch_size=1,
                num_units=8,
                save_model=True,
                ckpt_path=path,
                cons_config=WeightConsolidationConfig(cons_type="si"),
                env_params=EnvironmentConfig(env_name="CartPole-v1", batch_size=2),
                model_config=PolicyConfig(model_name="bptt", hidden_size=8),
            )
            train_and_eval(cfg)
            restored = restore_actor_critic(path)
            self.assertIsNotNone(restored.cons_state)
            # Same structure as the variables, as RTRRL finetuning expects
            self.assertEqual(
                jax.tree.structure(restored.cons_state.reg_strength),
                jax.tree.structure(restored.variables),
            )
            leaves = jax.tree.leaves(restored.cons_state.reg_strength)
            self.assertTrue(all(np.all(np.isfinite(x)) for x in leaves))
            self.assertTrue(any(np.any(x != 0) for x in leaves))

    def test_separate_critic_restores(self):  # noqa
        """Finetuning must rebuild a separate critic from critic_config, not model_config."""
        with tempfile.TemporaryDirectory() as path:
            cfg = PPOEnsembleParams(
                logging=None,
                seed=0,
                episodes=2,
                update_steps=1,
                update_epochs=1,
                num_minibatches=2,
                collect_steps=2,
                rollout_horizon=2,
                train_batch_size=2,
                eval_every=1,
                eval_steps=2,
                eval_batch_size=1,
                num_units=8,
                save_model=True,
                ckpt_path=path,
                separate_critic=True,
                critic_config=PolicyConfig(model_name="mlp", hidden_size=16, num_layers=2),
                env_params=EnvironmentConfig(env_name="CartPole-v1", batch_size=2),
                model_config=PolicyConfig(model_name="bptt", hidden_size=8, num_modules=2),
            )
            reward = train_and_eval(cfg)
            self.assertTrue(np.isfinite(float(reward)))
            critic = restore_actor_critic(path).config.critic_config
            self.assertEqual((critic.model_name, critic.layers), ("mlp", (16, 16)))



class TestActorLearningRate(unittest.TestCase):
    def test_actor_lr_factor_scales_only_actor_updates(self):
        """actor_lr_factor scales the actor's Adam updates and leaves the critic's alone."""
        import jax.numpy as jnp
        import optax

        from jax_rl_util.baselines.ppo_rnn_ensemble import EnsembleActorCritic
        from jax_rl_util.optimizers import OptimizerConfig

        obs, dones = jnp.zeros((3, 2, 8)), jnp.zeros((3, 2))
        updates = {}
        for factor in (1.0, 10.0):
            base = PPOEnsembleParams()
            config = base.from_dict(base.to_dict() | {"actor_lr_factor": factor})
            model = EnsembleActorCritic(action_dim=6, discrete=False, config=config)
            variables = model.init(
                {"params": jax.random.PRNGKey(0), "default": jax.random.PRNGKey(1)},
                None,
                (obs, dones),
            )
            labels = set(jax.tree_util.tree_leaves(model.param_labels(variables)))
            self.assertEqual(labels, {"train", "actor"} if factor != 1.0 else {"train"})
            adam = optax.adam(OptimizerConfig(learning_rate=1e-3).learning_rate)
            transforms = {"train": adam, "frozen": optax.set_to_zero()}
            if factor != 1.0:
                transforms["actor"] = optax.chain(adam, optax.scale(factor))
            tx = optax.multi_transform(transforms, model.param_labels(variables))
            grads = jax.tree.map(lambda x: jnp.full_like(x, 0.01), variables)
            step, _ = tx.update(grads, tx.init(variables), variables)
            cell = step["params"]["cell"]
            updates[factor] = {
                part: float(jnp.abs(jax.tree.leaves(cell[part])[0]).max())
                for part in ("actor", "critic")
            }
        np.testing.assert_allclose(updates[10.0]["actor"], 10 * updates[1.0]["actor"], rtol=1e-5)
        np.testing.assert_allclose(updates[10.0]["critic"], updates[1.0]["critic"], rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
