"""The auto-reset wrapper must keep the time-limit truncation flag of the terminal step."""

import unittest

import jax
import jax.numpy as jnp
from brax.envs.base import Env as BraxEnv
from brax.envs.base import State

from jax_rl_util.envs.wrappers import EpisodeWrapper, RandomizedAutoResetWrapper


class _NeverTerminates(BraxEnv):
    """Env that only ends by the time limit, like halfcheetah."""

    observation_size = 1
    action_size = 1
    backend = "dummy"

    def reset(self, rng):  # noqa: D102
        return State(
            pipeline_state=jnp.zeros(1),
            obs=jnp.zeros(1),
            reward=jnp.zeros(()),
            done=jnp.zeros(()),
            metrics={},
            info={},
        )

    def step(self, state, action):  # noqa: D102
        return state.replace(obs=state.obs + 1, reward=jnp.ones(()), done=jnp.zeros(()))


class _FallsAtStep2(_NeverTerminates):
    """Env that terminates after two steps."""

    def step(self, state, action):  # noqa: D102
        obs = state.obs + 1
        return state.replace(obs=obs, reward=jnp.ones(()), done=(obs[0] >= 2).astype(jnp.float32))


def _rollout(env, steps):
    env = RandomizedAutoResetWrapper(EpisodeWrapper(env, 3, action_repeat=1))
    state = env.reset(jax.random.PRNGKey(0))
    dones, truncations = [], []
    for _ in range(steps):
        state = env.step(state, jnp.zeros(1))
        dones.append(int(state.done))
        truncations.append(int(state.info["truncation"]))
    return dones, truncations


class TestAutoResetTruncation(unittest.TestCase):
    def test_time_limit_is_truncation(self):  # noqa: D102
        dones, truncations = _rollout(_NeverTerminates(), 7)
        self.assertEqual(dones, [0, 0, 1, 0, 0, 1, 0])
        self.assertEqual(truncations, dones)

    def test_termination_is_not_truncation(self):  # noqa: D102
        dones, truncations = _rollout(_FallsAtStep2(), 4)
        self.assertEqual(dones, [0, 1, 0, 1])
        self.assertEqual(truncations, [0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
