"""Wrappers for gym environments."""

import importlib
import os
from dataclasses import dataclass
from functools import partial
from typing import Iterable

import gymnasium as gym
import gymnax
import jax
from jax_rtrl.util.jax_util import preprocess_img
import numpy as np
from brax.envs import Env as BraxEnv
from brax.envs.base import State
from jax import numpy as jnp
from jax import random as jrandom

from jax_rl_util.envs.env_util import make_obs_mask


def is_discrete(env: gym.Env):
    """Check if env has discrete Action Space."""
    if not hasattr(env, "action_space"):
        # Should be a brax env, they are all continuous.
        return False
    return isinstance(
        env.action_space, (gym.spaces.Discrete, gymnax.environments.spaces.Discrete)
    )


class Env(BraxEnv):
    """Abstract base class for environments, based on brax.envs.base.Env."""

    # These values are overridden by the wrappers, but are here for type checking.
    package_name: str | None = None
    env_name: str | None = None
    env_info: dict | None = None


class Wrapper:
    """Wraps an environment to allow modular transformations."""

    def __init__(self, env: gym.Env):  # noqa
        self.env: gym.Env = env

    def __getattr__(self, name):  # noqa
        if name == "__setstate__":
            raise AttributeError(name)
        return getattr(self.env, name)

    @property
    def discrete(self) -> bool:
        """Get action size."""
        return is_discrete(self)

    @property
    def action_size(self) -> int:
        """Get action size."""
        act_space = self.action_space
        return act_space.n if self.discrete else act_space.shape[-1]

    @property
    def observation_size(self) -> int:
        """Only works for default_params envs."""
        return np.prod(self.observation_space.shape)

    def has_wrapper(self, wrapper_class) -> bool:
        """Check if the environment has a specific wrapper."""
        current_env = self
        while isinstance(current_env, Wrapper):
            if isinstance(current_env, wrapper_class):
                return True
            current_env = current_env.env
        return False

    def __str__(self):
        """String representation."""
        params = [
            f"{k}={getattr(self, k)}"
            for k in dir(self)
            if not k.startswith("__")
            and not k == "env"
            and not callable(getattr(self, k))
        ]
        return f"{self.__class__.__name__}[{', '.join(params)}]({self.env})"


class GymBraxWrapper(Wrapper):
    """Wrap Gym envs for use with Brax Wrappers."""

    def __init__(self, env: gym.Env, params=None):
        """Set Env params at initialization."""
        self.env = env
        self.params = params  # Unused?

    # @property
    # def unwrapped(self):
    #     """Unwrapped is self to stop recursion."""
    #     return self

    def reset(self, rng: jnp.ndarray) -> State:
        """Make brax state from gym reset output."""
        reset_key, step_key = jrandom.split(rng)
        obs, info = self.env.reset(reset_key)
        state = State(obs, obs, jnp.zeros(1), jnp.zeros((), dtype=jnp.bool), info=info)
        state.info["rng"] = step_key
        return state

    def step(self, state: State, action: jnp.ndarray, **kwargs) -> State:
        """Make gymnax step and wrap in brax state."""
        obs, reward, done, truncated, info = self.env.step(action, **kwargs)
        done = done | truncated
        for k, v in info.items():
            state.info[k] = v
        reward = jnp.array(reward, dtype=jnp.float32)
        if len(reward.shape) == 0:
            reward = jnp.expand_dims(reward, axis=0)
        return state.replace(pipeline_state=obs, obs=obs, reward=reward, done=done)


class GymnaxGymSpaceAdapter(gym.Space):
    """Adapter to convert Gymnax spaces to Gym spaces."""

    def __init__(self, gymnax_space):
        self.gymnax_space = gymnax_space
        super().__init__(gymnax_space.shape, gymnax_space.dtype)

    def contains(self, x):
        return self.gymnax_space.contains(x)


class GymWrapper(Wrapper, gym.Env):
    """A wrapper that converts Env to one that follows Gym API."""

    def __init__(self, env: Env, render_mode: str = None):
        Wrapper.__init__(self, env)
        self.render_mode = render_mode

    @property
    def action_space(self, params=None):
        """Get action size."""
        return GymnaxGymSpaceAdapter(self.env.action_space)

    def reset(self, seed: int = None, options=None):
        self._seed = jrandom.PRNGKey(seed or 0)
        self._state = self.env.reset(self._seed)
        return self._state.obs, self._state.info

    def step(self, action, **kwargs):
        self._state = self.env.step(self._state, action, **kwargs)
        # We return device arrays for pytorch users.
        return (
            self._state.obs,
            self._state.reward,
            bool(self._state.done),
            bool(self._state.info.get("truncation", False)),
            self._state.info,
        )

    def render(self):
        return self.env.render()


class GymJaxWrapper(Wrapper):
    """Wrap Gym envs for use with Jax."""

    def __init__(self, env):
        """Infer shapes and dtypes for info dict at initialization."""
        self.env = env

        # HACK: return info dict with jax arrays
        # This will fail if info contains non-array entries!
        info = self.env.reset()[-1]
        info = {k: jnp.array(v) for k, v in info.items()}
        self._info_defaults = {
            k: np.zeros(v.shape, dtype=v.dtype) for k, v in info.items()
        }
        self.info_shape_dtypes = {
            k: jax.ShapeDtypeStruct(v.shape, dtype=v.dtype) for k, v in info.items()
        }

    def _normalize_info(self, info: dict) -> dict:
        """Coerce info to a fixed dict schema expected by io_callback."""
        normalized = {}
        for k, default in self._info_defaults.items():
            value = info.get(k, default)
            value = np.asarray(value, dtype=default.dtype)
            if value.shape != default.shape:
                if value.size == 1:
                    value = np.full(
                        default.shape, value.reshape(()), dtype=default.dtype
                    )
                else:
                    value = default
            normalized[k] = value
        return normalized

    def reset(self, rng: jnp.ndarray):
        """Call gym reset as external callback."""

        result_shape_dtypes = (
            jax.ShapeDtypeStruct(
                self.env.observation_space.shape, dtype=self.env.observation_space.dtype
            ),
            self.info_shape_dtypes,
        )

        def _reset(seed):
            return self.env.reset(seed=int(np.sum(seed)))

        try:
            return jax.experimental.io_callback(
                _reset, result_shape_dtypes, rng, ordered=True
            )
        except Exception as e:
            raise ValueError(
                "IO-related error inside GymJaxWrapper. Try using a batch_size of 1."
            ) from e

    def step(self, action: jnp.ndarray, key: jrandom.PRNGKey = None, **kwargs):
        """Make gymnax step and wrap in brax state."""
        result_shape_dtypes = (
            jax.ShapeDtypeStruct(
                self.env.observation_space.shape, dtype=self.env.observation_space.dtype
            ),
            jax.ShapeDtypeStruct((), dtype=jnp.float32),
            jax.ShapeDtypeStruct((), dtype=jnp.bool),
            jax.ShapeDtypeStruct((), dtype=jnp.bool),
            self.info_shape_dtypes,
        )

        def _step(action):
            _output = self.env.step(action._value, **kwargs)
            obs, reward, done, truncated, info = _output
            return (
                obs,
                jnp.array(reward, dtype=jnp.float32),
                jnp.array(done, dtype=jnp.bool_),
                jnp.array(truncated, dtype=jnp.bool_),
                self._normalize_info(info),
            )

        obs, reward, done, truncated, info = jax.experimental.io_callback(
            _step, result_shape_dtypes, action, ordered=True
        )
        return obs, reward, done, truncated, info

    @property
    def action_size(self) -> int:
        """Get action size."""
        act_space = self.action_space
        return act_space.n if self.discrete else act_space.shape[-1]

    @property
    def observation_size(self) -> int:
        """Get observation size."""
        return self.observation_space.shape


class GymnaxBraxWrapper(Wrapper):
    """Wrap Gymnax envs for use with Brax Wrappers."""

    def __init__(
        self,
        env: gymnax.environments.environment.Environment,
        params: dict | None = None,
    ):
        """Set Env params at initialization."""
        self.env = env
        env_module = importlib.import_module(env.__class__.__module__)
        if params is None:
            self.params = env.default_params
        else:
            self.params = env_module.EnvParams(**params)

    def reset(self, rng: jnp.ndarray) -> State:
        """Make brax state from gym reset output and insert env params."""
        reset_key, step_key = jrandom.split(rng)
        obs, env_state = self.env.reset(reset_key, self.params)
        state = State(env_state, obs, jnp.zeros(1), jnp.zeros((), dtype=jnp.bool))
        state.info["rng"] = step_key
        return state

    def step(self, state: State, action: jnp.ndarray, **kwargs) -> State:
        """Make gymnax step and wrap in brax state."""
        step_key, state.info["rng"] = jrandom.split(state.info["rng"])
        obs, gymnax_state, reward, done, _ = self.env.step_env(
            step_key, state.pipeline_state, action, self.params, **kwargs
        )
        # FIXME: Info dict cannot be passed outside since this function is jitted.
        # The state given by reset has to contain info with the same structure!
        reward = jnp.array(reward, dtype=state.reward.dtype)
        if len(reward.shape) == 0:
            reward = jnp.expand_dims(reward, axis=0)
        return state.replace(
            pipeline_state=gymnax_state, obs=obs, reward=reward, done=done
        )

    @property
    def action_space(self, params=None) -> int:
        """Get action size."""
        params = self.env.default_params if params is None else params
        return self.env.action_space(params)

    @property
    def discrete(self) -> int:
        """Get action size."""
        return isinstance(self.action_space, gymnax.environments.spaces.Discrete)

    @property
    def observation_space(self, params=None) -> int:
        """Only works for default_params envs."""
        params = self.env.default_params if params is None else params
        return self.env.observation_space(params)

    @property
    def unwrapped(self):
        """Unwrapped is self to stop recursion."""
        return self


# class RenderWrapper(GymnaxToGymWrapper):
#     def __init__(self, env, params=None, seed: int | None = None):
#         super().__init__(env, params, seed)
#         self.vis = Visualizer(env, params, state_seq=None, reward_seq=None)

#     def render(self, mode="human"):
#         return super().render(mode)


class GrayscaleWrapper(Wrapper):
    """Convert RGB images to Grayscale."""

    def reset(self, rng: jnp.ndarray) -> jnp.ndarray:
        """Make grayscale from RGB Image."""
        env_state = self.env.reset(rng)
        gray_obs = preprocess_img(env_state.obs)
        return env_state.replace(obs=gray_obs)

    def step(self, state: jnp.ndarray, action: jnp.ndarray, **kwargs) -> jnp.ndarray:
        """Make grayscale from RGB Image."""
        env_state = self.env.step(state, action, **kwargs)
        gray_obs = preprocess_img(env_state.obs)
        return env_state.replace(obs=gray_obs)


class CropStatusBarWrapper(Wrapper):
    """Remove the 12-row CarRacing status bar from the bottom of observations."""

    status_bar_height = 12

    def _crop_status_bar(self, state):
        if state.obs.ndim < 3:
            raise ValueError(
                f"Expected image observations with (..., H, W, C) shape, got {state.obs.shape}."
            )
        if state.obs.shape[-3] <= self.status_bar_height:
            raise ValueError(
                f"Image height must exceed {self.status_bar_height} rows to crop the status bar; "
                f"got {state.obs.shape[-3]}."
            )
        return state.replace(obs=state.obs[..., :-self.status_bar_height, :, :])

    def reset(self, rng: jnp.ndarray) -> jnp.ndarray:
        """Crop the reset observation."""
        return self._crop_status_bar(self.env.reset(rng))

    def step(self, state: jnp.ndarray, action: jnp.ndarray, **kwargs) -> jnp.ndarray:
        """Crop the next observation."""
        return self._crop_status_bar(self.env.step(state, action, **kwargs))


class PopJymBraxWrapper(GymnaxBraxWrapper):
    """Wrap Gymnax envs for use with Brax Wrappers."""

    def __init__(self, env, params: dict | None = None):
        """Set Env params at initialization."""
        self.env = env
        env_module = importlib.import_module(env.__class__.__module__)
        if params is None:
            self.params = env.default_params
        else:
            self.params = env_module.EnvParams(**params)
            if hasattr(env_module, "MetaEnvParams"):
                self.params = env_module.MetaEnvParams(env_params=self.params)


class EpisodeWrapper(Wrapper):
    """Maintains episode step count and sets done at episode end. Additionally allows action repetition."""

    def __init__(self, env, episode_length: int, action_repeat: int):
        """Initialize episode length and action repeat."""
        super().__init__(env)
        self.episode_length = episode_length
        self.action_repeat = action_repeat

    def reset(self, rng: jnp.ndarray) -> State:
        """Set step count and truncation to zero."""
        state = self.env.reset(rng)
        state.info["steps"] = jnp.zeros(rng.shape[:-1])
        state.info["truncation"] = jnp.zeros(rng.shape[:-1], dtype=jnp.int32)
        state.info["global_step"] = state.info.get("global_step", 0)
        return state

    def step(self, state: State, action: jnp.ndarray, **kwargs) -> State:
        """Check if max episode length was reached and optionally do action repetition."""

        def f(state, _):
            nstate = self.env.step(state, action, **kwargs)
            return nstate, nstate.reward

        state, rewards = jax.lax.scan(f, state, (), self.action_repeat)
        state = state.replace(reward=jnp.sum(rewards, axis=0))
        steps = state.info["steps"] + self.action_repeat
        episode_length = jnp.array(self.episode_length, dtype=jnp.int32)
        done = jnp.where(steps >= episode_length, jnp.ones_like(state.done), state.done)
        state.info["truncation"] = jnp.int32(
            jnp.where(
                steps >= episode_length, 1 - state.done, jnp.zeros_like(state.done)
            )
        )
        state.info["steps"] = steps
        state.info["global_step"] = state.info["global_step"] + self.action_repeat
        return state.replace(done=done)


class VmapWrapper(Wrapper):
    """Vectorizes Brax env."""

    def __init__(self, env, batch_size: int = None):
        """Set batch size."""
        super().__init__(env)
        self.batch_size = batch_size or 1

    def reset(self, seed: jnp.ndarray) -> State:
        """Split rng and vmap over reset."""
        if self.batch_size == 1:
            # Fake vmap with batch size 1 to allow io_callback.
            return jax.tree.map(
                lambda x: jnp.expand_dims(x, axis=0), self.env.reset(seed)
            )
        seed = jax.random.split(seed, self.batch_size)
        return jax.vmap(self.env.reset)(seed)

    def step(self, state: State, action: jnp.ndarray, **kwargs) -> State:
        """Vmap over step."""
        if self.batch_size == 1:
            # Fake vmap with batch size 1 to allow io_callback.
            state, action = jax.tree.map(lambda x: x[0], (state, action))
            out = self.env.step(state, action, **kwargs)
            return jax.tree.map(lambda x: jnp.expand_dims(x, axis=0), out)
        return jax.vmap(partial(self.env.step, **kwargs))(state, action)


class EfficientAutoResetWrapper(Wrapper):
    """Efficiently resets Brax envs that are done.

    Attention! The first state is remembered and used to reset the env.
    """

    def reset(self, seed: jnp.ndarray) -> State:
        """Remember first state."""
        state = self.env.reset(seed)
        state.info["first_pipeline_state"] = state.pipeline_state
        state.info["first_obs"] = state.obs
        return state

    def step(self, state: State, action: jnp.ndarray, **kwargs) -> State:
        """Reset to remembered first state if done."""
        if "steps" in state.info:
            steps = state.info["steps"]
            steps = jnp.where(state.done, jnp.zeros_like(steps), steps)
            state.info.update(steps=steps)
        state = state.replace(done=jnp.zeros_like(state.done))
        state = self.env.step(state, action, **kwargs)
        reward = state.reward

        def where_done(x, y):
            done = state.done
            if done.shape:
                done = jnp.reshape(done, [x.shape[0]] + [1] * (len(x.shape) - 1))  # type: ignore
            return jnp.where(done, x, y)

        pipeline_state = jax.jax.tree.map(
            where_done, state.info["first_pipeline_state"], state.pipeline_state
        )
        obs = where_done(state.info["first_obs"], state.obs)
        return state.replace(pipeline_state=pipeline_state, obs=obs, reward=reward)


class RandomizedAutoResetWrapper(Wrapper):
    """Automatically resets Brax envs that are done.

    Force resample every step. Inefficient
    """

    def reset(self, rng: jnp.ndarray) -> State:
        """Make brax state from gym reset output."""
        reset_key, step_key = jrandom.split(rng)
        state = self.env.reset(reset_key)
        state.info["rng"] = step_key
        return state.replace(done=jnp.ones_like(state.done, dtype=state.done.dtype))

    def step(self, state: State, action: jnp.ndarray, **kwargs) -> State:
        """Resample new initial state for all parallel envs."""
        # HACK: some envs like pusher do not change the done flag, so we have to reset it here
        state = state.replace(done=jnp.zeros_like(state.done, dtype=state.done.dtype))
        state = self.env.step(state, action, **kwargs)
        done = state.done
        reward = state.reward
        # The reset state's info has truncation 0, but the flag belongs to the step that just
        # ended. Without it, learners treat every time limit as a terminal state.
        truncation = state.info.get("truncation")
        rng, _rng = jrandom.split(state.info["rng"])

        def _reset():
            reset_state = self.env.reset(_rng)
            reset_state.info["rng"] = rng

            # if "full_obs" in state.info:
            #     # For compatibility with POBraxWrapper
            #     reset_state.info["full_obs"] = reset_state.obs
            return reset_state

        try:
            state = jax.lax.cond(state.done, _reset, lambda: state)
        except Exception as e:
            raise ValueError(
                "If this error is due to a GymJaxWrapper, try using a batch_size of 1."
            ) from e

        if truncation is not None:
            state.info["truncation"] = truncation
        return state.replace(done=done, reward=reward)


# class RandomizedAutoResetWrapperNaive(Wrapper):
#     """Automatically resets Brax envs that are done.

#     Force resample every step. Inefficient
#     """

#     def reset(self, rng: jnp.ndarray) -> State:
#         """Make brax state from gym reset output."""
#         reset_key, step_key = jrandom.split(rng)
#         state = self.env.reset(reset_key)
#         if hasattr(self, "batch_size"):
#             step_key = jax.random.split(step_key, self.batch_size)
#         state.info["rng"] = step_key
#         return state

#     def step(self, state: State, action: jnp.ndarray) -> State:
#         """Resample new initial state for all parallel envs."""
#         if "steps" in state.info:
#             steps = state.info["steps"]
#             steps = jnp.where(state.done, jnp.zeros_like(steps), steps)
#             state.info.update(steps=steps)
#         state = state.replace(done=jnp.zeros_like(state.done))
#         state = self.env.step(state, action)
#         _rng, state.info["rng"] = jrandom.split(state.info["rng"])
#         reset_state = self.env.reset(_rng)

#         def where_done(new, old):
#             done = state.done
#             if done.shape:
#                 done = jnp.reshape(done, [new.shape[0]] + [1] * (len(new.shape) - 1))
#             return jnp.where(done, new, old)

#         pipeline_state = jax.jax.tree.map(where_done, reset_state.pipeline_state, state.pipeline_state)
#         obs = where_done(reset_state.obs, state.obs)
#         return state.replace(pipeline_state=pipeline_state, obs=obs)


class FlatPOWrapper(Wrapper):
    """Flattens and Masks Observations in order to create an POMDP."""

    def __init__(self, env: gym.Env, obs_mask: Iterable[int] | str):
        """Set obs_mask."""
        super().__init__(env)
        self.obs_mask = make_obs_mask(np.prod(env.observation_space.shape), obs_mask)

    def reset(self, rng: jnp.ndarray):
        """Mask Observation."""
        obs, env_state = self.env.reset(rng)
        return obs.reshape(-1)[..., self.obs_mask], env_state

    def step(self, rng, state, action: jnp.ndarray, **kwargs):
        """Mask Observation."""
        obs, env_state, reward, done = self.env.step(rng, state, action, **kwargs)
        return obs.reshape(-1)[..., self.obs_mask], env_state, reward, done

    @property
    def observation_size(self):
        """Get the size of the masked Observation."""
        return (len(self.obs_mask),)


class FlatObsBraxWrapper(Wrapper):
    """Flattens Observations."""

    def reset(self, rng: jnp.ndarray) -> State:
        """Flatten Observations."""
        state = self.env.reset(rng)
        state.info["fo_obs"] = state.obs
        return state.replace(obs=state.obs.reshape((-1)))

    def step(self, state: State, action: jnp.ndarray, **kwargs) -> State:
        """Flatten Observations."""
        state = state.replace(obs=state.info.get("fo_obs", state.obs))
        state = self.env.step(state, action, **kwargs)
        state.info["fo_obs"] = state.obs
        return state.replace(obs=state.obs.reshape((-1)))


class POBraxWrapper(Wrapper):
    """Masks Observations in order to create a POMDP."""

    def __init__(self, env, obs_mask: Iterable[int] | str):
        """Set obs_mask."""
        super().__init__(env)
        self.full_obs_size = env.observation_size
        # assert len(env.observation_space.shape) == 1, "Only flat obs spaces supported."
        if isinstance(obs_mask, str) and "q" in obs_mask:
            self.obs_mask = obs_mask.split("+")
            assert any([x in ["q", "qd"] for x in self.obs_mask]), (
                "obs_mask must be of the form 'f(\\+f)*' where f is a field in brax.base.State ('q' or 'qd'). obs_mask given: {}".format(
                    obs_mask
                )
            )
            self.env: Env = env
        else:
            self.obs_mask = make_obs_mask(np.prod(env.observation_size), obs_mask)

    def _get_obs(self, state: State):
        """Get the observation from the brax state."""
        obs = []
        if isinstance(self.obs_mask, jax.Array):
            return state.obs[..., self.obs_mask]
        else:
            # obs_mask Must be a list of strings
            for f in self.obs_mask:
                obs += [getattr(state.pipeline_state, f)]
            return jnp.concatenate(obs, axis=-1)

    def reset(self, rng: jnp.ndarray) -> State:
        """Mask Observation."""
        state = self.env.reset(rng)
        state.info["full_obs"] = state.obs
        return state.replace(obs=self._get_obs(state))

    def step(self, state: State, action: jnp.ndarray, **kwargs) -> State:
        """Mask Observation."""
        state = state.replace(obs=state.info.get("full_obs", state.obs))
        state = self.env.step(state, action, **kwargs)
        state.info["full_obs"] = state.obs
        return state.replace(obs=self._get_obs(state))

    @property
    def observation_size(self):
        """Get the size of the masked Observation."""
        if isinstance(self.obs_mask, jax.Array):
            return len(self.obs_mask)
        else:
            obs_size = 0
            if "q" in self.obs_mask:
                obs_size += self.env.sys.q_size()
            if "qd" in self.obs_mask:
                obs_size += self.env.sys.qd_size()
            return obs_size

    @property
    def action_size(self):
        """Get the size of the masked Observation."""
        return self.env.action_size

    @property
    def backend(self):
        """Get the size of the masked Observation."""
        return self.env.backend


@dataclass
class LogEnvState:
    """Log state with episode returns and lengths."""

    env_state: State
    episode_returns: float
    episode_lengths: int
    returned_episode_returns: float
    returned_episode_lengths: int
    timestep: int


class LogWrapper:
    """Log the episode returns and lengths."""

    def __init__(self, env):  # noqa
        self._env = env

    def __getattr__(self, name):
        """Provide proxy access to regular attributes of wrapped object."""
        return getattr(self._env, name)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        """Also reset returns and lengths."""
        obs, env_state = self._env.reset(key)
        state = LogEnvState(env_state, 0, 0, 0, 0, 0)
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state: State, action, **kwargs):
        """Take a step and log the returns and lengths."""
        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action, **kwargs
        )
        new_episode_return = state.episode_returns + reward
        new_episode_length = state.episode_lengths + 1
        state = LogEnvState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - done),
            episode_lengths=new_episode_length * (1 - done),
            returned_episode_returns=state.returned_episode_returns * (1 - done)
            + new_episode_return * done,
            returned_episode_lengths=state.returned_episode_lengths * (1 - done)
            + new_episode_length * done,
            timestep=state.timestep + 1,
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["timestep"] = state.timestep
        info["returned_episode"] = done
        return obs, state, reward, done, info


class RGBtoGrayWrapper(Wrapper):
    """Converts RGB to Grayscale."""

    def _convert(self, obs: jnp.ndarray) -> jnp.ndarray:
        # Scale to [0, 1]
        obs = obs / 255.0
        # Convert to grayscale
        import dm_pix as pix

        return jax.vmap(pix.rgb_to_grayscale)(obs) - 0.5

    def reset(self, rng):
        """Convert RGB to Grayscale."""
        out = self.env.reset(rng)
        return (self._convert(out[0]), *out[1:])

    def step(self, state, action: jnp.ndarray, key: jrandom.PRNGKey = None, **kwargs):
        """Convert RGB to Grayscale."""
        out = self.env.step(state, action, key, **kwargs)
        return (self._convert(out[0]), *out[1:])

    @property
    def observation_space(self) -> int:
        return gym.Space(self.env.observation_space.shape[:-1] + (1,), dtype=float)


class ParamWrapper(GymJaxWrapper):
    """Wrap Gymnax envs for use with Brax Wrappers."""

    def __init__(self, env, params=None):
        """Set Env params at initialization."""
        self.env = env
        env_module = importlib.import_module(env.__class__.__module__)
        if params is None:
            self.params = env.default_params
        else:
            self.params = env_module.EnvParams(**params)

    def reset(self, rng: jnp.ndarray):
        """Make brax state from gym reset output and insert env params."""
        return self.env.reset(rng, self.params)

    def step(self, key, state, action: jnp.ndarray, **kwargs):
        """Make gymnax step and wrap in brax state."""
        return self.env.step(key, state, action, self.params, **kwargs)


class JitWrapper(Wrapper):
    """Jit wrapped jax env."""

    def reset(self, *inputs):
        return jax.jit(self.env.reset)(*inputs)

    def step(self, *inputs, **kwargs):
        return jax.jit(partial(self.env.step, **kwargs))(*inputs)


class SaveToFileWrapper(Wrapper):
    """This wrapper saves observations, actions and rewards to file(s)."""

    def __init__(
        self,
        env: gym.Env,
        output_folder: str,
        min_steps: int = 2,
        start_filenum: int = 0,
    ):
        """Create wrapper that records arrays of rollouts.

        For now will save one episode per file.

        Args:
            env: The environment that will be wrapped
            output_folder (str): The folder where the rollouts will be stored

        """
        gym.Wrapper.__init__(self, env)

        self.min_steps = min_steps

        self.output_folder = os.path.abspath(output_folder)
        # Create output folder if needed
        if os.path.isdir(self.output_folder):
            print(f"Overwriting existing files in {self.output_folder}")
        os.makedirs(self.output_folder, exist_ok=True)

        try:
            self.is_vector_env = self.get_wrapper_attr("is_vector_env")
        except AttributeError:
            self.is_vector_env = False

        self.obs_buffer = []
        self.act_buffer = []
        self.rew_buffer = [0]
        self.filenum = start_filenum

    def _save_rollout(self):
        """Save the current episode to file."""
        if len(self.obs_buffer) >= self.min_steps:
            obs = np.array(self.obs_buffer)
            act = np.array(self.act_buffer)
            rew = np.array(self.rew_buffer)
            filename = os.path.join(self.output_folder, f"episode-{self.filenum}.npz")
            np.savez(filename, obs=obs, act=act, rew=rew)
            print(f"Saved episode to {filename}")
            self.filenum += 1

        # In any case, wipe the buffers
        self.obs_buffer = []
        self.act_buffer = []
        self.rew_buffer = [0]

    def reset(self, *args, **kwargs):
        """Reset the environment using kwargs and then starts recording."""
        self._save_rollout()
        state = self.env.reset(*args, **kwargs)
        # For brax envs, state is a brax State object
        obs = state.obs if hasattr(state, "obs") else state[0]
        self.obs_buffer.append(obs)
        return state

    def step(self, state, action: jnp.ndarray = None, **kwargs):
        """Steps through the environment using action, recording actions, observations and rewards"""
        # For brax envs, state is given as first argument
        if isinstance(self.env, (Env, Wrapper)):
            step_out = self.env.step(state, action, **kwargs)
            obs, reward, done = step_out.obs, step_out.reward, step_out.done
        else:
            action = state
            state = None
            step_out = self.env.step(action, **kwargs)
            obs, reward, done, truncated, info = step_out

        self.act_buffer.append(action)

        if done:
            self._save_rollout()

        # Usually with Autoreset, the returned obs is the start of the next episode
        self.obs_buffer.append(obs)
        self.rew_buffer.append(reward)
        return step_out

    def close(self):
        """Closes the wrapper then the video recorder."""
        self._save_rollout()
        super().close()
