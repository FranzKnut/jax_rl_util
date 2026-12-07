"""Integration smoke test for PPO RNN baseline."""

import tempfile
import unittest

import numpy as np
from jax_rtrl.models.consolidation import WeightConsolidationConfig

from jax_rl_util.baselines.ppo_rnn import PPOParams, has_saved_cons_state, train_and_eval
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
        reward = train_and_eval(self._config(num_minibatches=2, update_epochs=2))
        self.assertTrue(np.isfinite(float(reward)))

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

    def test_cons_factor_without_cons_type_raises(self):
        with self.assertRaises(ValueError):
            train_and_eval(self._config(num_minibatches=2, cons_factor=1e-2))


if __name__ == "__main__":
    unittest.main()
