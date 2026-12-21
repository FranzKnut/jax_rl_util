"""Integration smoke test for PPO RNN baseline."""

import tempfile
import unittest

import distrax
import jax
import jax.numpy as jnp
import numpy as np
from jax_rtrl.models.consolidation import WeightConsolidationConfig

from jax_rl_util.baselines.ppo_rnn import (
    PPOParams,
    apply_resume_defaults,
    calculate_gae_brax,
    has_saved_cons_state,
    policy_fisher,
    train_and_eval,
)
from jax_rl_util.envs import EnvironmentConfig


class TestPPORNNIntegration(unittest.TestCase):
    def _config(self, **kwargs):
        return PPOParams(
            logging=None,
            seed=0,
            episodes=1,
            update_steps=1,
            collect_steps=2,
            rollout_horizon=2,
            train_batch_size=2,
            eval_every=1,
            eval_steps=2,
            eval_batch_size=1,
            model="GRU",
            num_units=8,
            env_params=EnvironmentConfig(env_name="CartPole-v1", batch_size=2),
            **kwargs,
        )

    def test_train_smoke(self):
        for gae_mode in ("minibatch", "rollout"):
            with self.subTest(gae_mode=gae_mode):
                reward = train_and_eval(
                    self._config(num_minibatches=2, update_epochs=2, gae_mode=gae_mode)
                )
                self.assertTrue(np.isfinite(float(reward)))

    def test_train_smoke_brax_defaults(self):
        """The Brax defaults on a small brax env, with windows spanning episode ends."""
        cfg = PPOParams(
            logging=None,
            seed=0,
            episodes=2,
            eval_every=1,
            eval_steps=30,
            eval_batch_size=2,
            collect_steps=40,
            num_minibatches=4,
            model="GRU",
            num_units=8,
            env_params=EnvironmentConfig(
                env_name="hopper", init_kwargs={"backend": "spring"}, batch_size=4, max_ep_length=30
            ),
        )
        self.assertEqual(cfg.gae_mode, "minibatch")
        reward = train_and_eval(cfg)
        self.assertTrue(np.isfinite(float(reward)))

    def test_gae_matches_brax(self):
        """calculate_gae_brax must equal Brax' compute_gae on the same data."""
        from brax.training.agents.ppo.losses import compute_gae

        rng = np.random.default_rng(0)
        T, B = 12, 5
        rewards = rng.normal(size=(T, B)).astype(np.float32)
        values = rng.normal(size=(T, B)).astype(np.float32)
        bootstrap = rng.normal(size=(B,)).astype(np.float32)
        dones = (rng.random((T, B)) < 0.2).astype(np.float32)
        truncated = dones * (rng.random((T, B)) < 0.5)
        vs, adv = calculate_gae_brax(rewards, values, bootstrap, dones, truncated, 0.97, 0.9)
        vs_b, adv_b = compute_gae(
            truncation=truncated,
            termination=dones * (1 - truncated),
            rewards=rewards,
            values=values,
            bootstrap_value=bootstrap,
            lambda_=0.9,
            discount=0.97,
        )
        np.testing.assert_allclose(vs, vs_b, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(adv, adv_b, rtol=1e-5, atol=1e-5)

    def test_resume_defaults(self):
        """Configs restored without the new fields train as before."""
        restored = apply_resume_defaults({"clip_eps": 0.2}, PPOParams)
        self.assertEqual(restored["gae_mode"], "rollout")
        self.assertEqual(restored["clip_eps"], 0.2)
        self.assertEqual(apply_resume_defaults({"gae_mode": "minibatch"}, PPOParams)["gae_mode"], "minibatch")

    def test_train_smoke_adaptive_kl(self):
        reward = train_and_eval(self._config(num_minibatches=2, desired_kl=0.01))
        self.assertTrue(np.isfinite(float(reward)))

    def test_train_smoke_buffer(self):
        reward = train_and_eval(self._config(num_minibatches=None))
        self.assertTrue(np.isfinite(float(reward)))

    def test_weight_consolidation_save_and_resume(self):
        for cons_type in ("si", "ewc"):
            with self.subTest(cons_type=cons_type), tempfile.TemporaryDirectory() as path:
                cfg = self._config(
                    num_minibatches=2,
                    save_model=True,
                    ckpt_path=path,
                    cons_config=WeightConsolidationConfig(cons_type=cons_type),
                    cons_factor=1e-2,
                )
                reward = train_and_eval(cfg)
                self.assertTrue(np.isfinite(float(reward)))
                self.assertTrue(has_saved_cons_state(path))
                # Resume restores (params, cons_state) and keeps it fixed
                reward = train_and_eval(
                    self._config(num_minibatches=2, ckpt_path=path, fresh=False, cons_update=False)
                )
                self.assertTrue(np.isfinite(float(reward)))

    def test_policy_fisher_matches_gaussian(self):
        """Regression: EWC squared the batch-mean gradient, which is near zero here."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(4096, 5)).astype(np.float32)
        sigma = 0.5

        def policy(params, window):
            return distrax.Normal(params * window, sigma)

        fisher = policy_fisher(policy, jnp.array(1.5), x, jax.random.key(0))
        # d/dw log N(a; w x, sigma) has the variance x^2 / sigma^2
        np.testing.assert_allclose(fisher, (x**2).mean() / sigma**2, rtol=0.1)

    def test_cons_factor_without_cons_type_raises(self):
        with self.assertRaises(ValueError):
            train_and_eval(self._config(num_minibatches=2, cons_factor=1e-2))


if __name__ == "__main__":
    unittest.main()
