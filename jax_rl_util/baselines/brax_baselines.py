"""Train controller using brax' built-in algorithms."""

import functools
import os
from dataclasses import dataclass, field
from datetime import datetime
from pprint import pprint

import jax
import numpy as np
import simple_parsing
from brax.io import model
from brax.training import acme
from brax.training.agents.ppo import train as ppo
from brax.training.agents.sac import train as sac
from jax import debug
from jax import numpy as jnp
from jax_rl_util.envs import EnvironmentConfig
from jax_rl_util.envs.environments import get_env, make_wrapped_env
from jax_rl_util.util.logging_util import DummyLogger, LoggableConfig, with_logger

from jax_rl_util.envs.env_util import render_frames

DEBUG = False
TRAIN = True


os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=true"

# try_init_metal()


@dataclass
class BraxBaselineConfig(LoggableConfig):
    """Class representing the training parameters for reinforcement learning."""

    project_name: str = "brax_baselines"
    logging: str | None = "wandb"
    force: bool = True  # Force re-training even if model already exists
    env_config: EnvironmentConfig = field(
        default_factory=lambda: EnvironmentConfig(
            env_name="halfcheetah",
            init_kwargs={
                "backend": "spring",
                #     "reward_config": {
                #         "scales": {
                #             "gripper_box": 1.0,  # Gripper goes to the box.
                #             "box_target": 8.0,  # Box goes to the target mocap.
                #             "no_floor_collision": 0.25,  # Do not collide the gripper with the floor.
                #             "robot_target_qpos": 0.3,  # Arm stays close to target pose.
                #         }
                #     }
            },
        )
    )

    eval_steps: int = 10000  # Number of steps to evaluate the trained model
    render: bool = True
    num_timesteps: int | None = (
        None  # If None, use default timesteps for the environment
    )
    num_evals: int | None = (
        None  # If None, use default number of evaluations for the environment
    )
    # "ppo" or "sac". None uses the env's algorithm in TRAIN_FNS. "ppo" also works for the envs
    # trained with SAC by default (hopper, walker2d), with the settings in PPO_TRAIN_FNS.
    algorithm: str | None = None
    seed: int | None = None  # None: the env's seed in TRAIN_FNS


# We determined some reasonable hyperparameters offline and share them here.
TRAIN_FNS = {
    "inverted_pendulum": functools.partial(
        ppo.train,
        num_timesteps=2_000_000,
        num_evals=20,
        reward_scaling=10,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=5,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=1e-2,
        num_envs=2048,
        batch_size=1024,
        seed=1,
    ),
    "inverted_double_pendulum": functools.partial(
        ppo.train,
        num_timesteps=20_000_000,
        num_evals=20,
        reward_scaling=10,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=5,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=1e-2,
        num_envs=2048,
        batch_size=1024,
        seed=1,
    ),
    "ant": functools.partial(
        ppo.train,
        num_timesteps=50_000_000,
        num_evals=10,
        reward_scaling=10,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=5,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=1e-3,
        num_envs=4096,
        batch_size=2048,
        seed=1,
    ),
    "humanoid": functools.partial(
        ppo.train,
        num_timesteps=50_000_000,
        num_evals=10,
        reward_scaling=0.1,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=10,
        num_minibatches=32,
        num_updates_per_batch=8,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=1e-3,
        num_envs=2048,
        batch_size=1024,
        seed=1,
    ),
    "reacher": functools.partial(
        ppo.train,
        num_timesteps=100_000_000,
        num_evals=20,
        reward_scaling=5,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=4,
        unroll_length=50,
        num_minibatches=32,
        num_updates_per_batch=8,
        discounting=0.95,
        learning_rate=3e-4,
        entropy_cost=1e-3,
        num_envs=2048,
        batch_size=256,
        max_devices_per_host=8,
        seed=1,
    ),
    "humanoidstandup": functools.partial(
        ppo.train,
        num_timesteps=100_000_000,
        num_evals=20,
        reward_scaling=0.1,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=15,
        num_minibatches=32,
        num_updates_per_batch=8,
        discounting=0.97,
        learning_rate=6e-4,
        entropy_cost=1e-2,
        num_envs=2048,
        batch_size=1024,
        seed=1,
    ),
    "hopper": functools.partial(
        sac.train,
        num_timesteps=6_553_600,
        num_evals=20,
        reward_scaling=30,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        discounting=0.997,
        learning_rate=6e-4,
        num_envs=128,
        batch_size=512,
        grad_updates_per_step=64,
        max_devices_per_host=1,
        max_replay_size=1048576,
        min_replay_size=8192,
        seed=1,
    ),
    "walker2d": functools.partial(
        sac.train,
        num_timesteps=7_864_320,
        num_evals=20,
        reward_scaling=5,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        discounting=0.997,
        learning_rate=6e-4,
        num_envs=128,
        batch_size=128,
        grad_updates_per_step=32,
        max_devices_per_host=1,
        max_replay_size=1048576,
        min_replay_size=8192,
        seed=1,
    ),
    "halfcheetah": functools.partial(
        ppo.train,
        num_timesteps=50_000_000,
        num_evals=20,
        reward_scaling=1,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=8,
        discounting=0.95,
        learning_rate=3e-4,
        entropy_cost=0.001,
        num_envs=2048,
        batch_size=512,
        seed=3,
    ),
    "pusher": functools.partial(
        ppo.train,
        num_timesteps=50_000_000,
        num_evals=20,
        reward_scaling=5,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=30,
        num_minibatches=16,
        num_updates_per_batch=8,
        discounting=0.95,
        learning_rate=3e-4,
        entropy_cost=1e-2,
        num_envs=2048,
        batch_size=512,
        seed=3,
    ),
    "hebi": functools.partial(
        ppo.train,
        num_timesteps=50_000_000,
        num_evals=10,
        reward_scaling=10,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        discounting=0.97,
        learning_rate=3e-4,
        num_envs=1024,
        batch_size=512,
        seed=1,
        unroll_length=5,
    ),
}

# PPO settings for the envs that TRAIN_FNS trains with SAC. Brax has no tuned PPO settings for
# them, so these are untuned: the halfcheetah settings above (which the PPOParams defaults
# follow too, for a like-for-like comparison), with the discount of the SAC runs and of our
# PPO sweeps (make_ppo_rnn_ensemble_sweep.GAMMA_PER_ENV).
PPO_TRAIN_FNS = {
    env_name: functools.partial(
        ppo.train,
        num_timesteps=50_000_000,
        num_evals=20,
        reward_scaling=1,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=8,
        discounting=0.997,
        learning_rate=3e-4,
        entropy_cost=0.001,
        num_envs=2048,
        batch_size=512,
        seed=1,
    )
    for env_name in ("hopper", "walker2d")
}


def _algorithm_of(train_fn: functools.partial) -> str:
    """Name of the brax agent module a training function comes from, e.g. "ppo"."""
    return train_fn.func.__module__.split(".")[-2]


def get_train_fn(
    env_name: str, algorithm: str | None = None, default: functools.partial | None = None
) -> functools.partial:
    """Get the training function for an env.

    Parameters
    ----------
    env_name : str
        Name of the env.
    algorithm : str, optional
        "ppo" or "sac". None uses the env's entry in TRAIN_FNS.
    default : functools.partial, optional
        Training function for envs without an entry in TRAIN_FNS, default ``ppo.train``.

    Returns
    -------
    functools.partial
        The training function with the env's settings.
    """
    train_fn = TRAIN_FNS.get(env_name, default or functools.partial(ppo.train))
    if algorithm is None or _algorithm_of(train_fn) == algorithm:
        return train_fn
    if algorithm == "ppo" and env_name in PPO_TRAIN_FNS:
        return PPO_TRAIN_FNS[env_name]
    raise ValueError(f"No {algorithm} settings for {env_name}.")


MAX_YS = {
    "ant": 8000,
    "halfcheetah": 8000,
    "hopper": 2500,
    "humanoid": 13000,
    "humanoidstandup": 75_000,
    "reacher": 5,
    "walker2d": 5000,
    "pusher": 0,
}
MIN_YS = {"reacher": -100, "pusher": -150}


def load_brax_model(path, env_name: str, obs_size: int, act_size: int, algorithm: str | None = None):
    """Load a trained model from given path, see `get_train_fn` for ``algorithm``."""
    params = model.load_params(path)

    def normalize(x, y):
        return x  # noqa

    _train_fn = get_train_fn(env_name, algorithm)

    if _train_fn.keywords.get("normalize_observations", False):
        normalize = acme.running_statistics.normalize  # noqa

    if _train_fn.func.__module__.split(".")[-2] == "ppo":

        def make_inference_fn(*args, **kwargs):  # noqa
            return ppo.ppo_networks.make_inference_fn(
                ppo.ppo_networks.make_ppo_networks(*args, **kwargs)
            )
    elif _train_fn.func.__module__.split(".")[-2] == "sac":

        def make_inference_fn(*args, **kwargs):  # noqa
            return sac.sac_networks.make_inference_fn(
                sac.sac_networks.make_sac_networks(*args, **kwargs)
            )

    _fn = make_inference_fn(obs_size, act_size, preprocess_observations_fn=normalize)(
        params, deterministic=True
    )
    return jax.jit(lambda obs, key: _fn(obs, key)[0])


# @jax.jit # TODO: refactor to make_eval_fn() -> jitted function
def eval_baseline(
    env_config,
    path: str,
    steps=10000,
    algorithm: str | None = None,
):
    """Evaluate a baseline model on the given environment, see `get_train_fn` for ``algorithm``."""
    # create an env with auto-reset
    env = make_wrapped_env(env_config)[0]
    jit_env_reset = jax.jit(env.reset)
    jit_env_step = jax.jit(env.step)
    rng = jax.random.PRNGKey(seed=1)
    state = jit_env_reset(seed=rng)
    jit_inference_fn = load_brax_model(
        path, env_config.env_name, env.observation_size, env.action_size, algorithm
    )

    print(f"Running {steps} steps of {env_config.env_name} environment")

    def eval_step(carry, n):
        state, rng = carry
        act_rng, rng = jax.random.split(rng)
        act = jit_inference_fn(state.obs, act_rng)
        state = jit_env_step(state, act)
        return (state, rng), state

    _, states = jax.lax.scan(eval_step, (state, rng), jnp.arange(steps))
    avg_reward = jnp.sum(states.reward) / jnp.maximum(jnp.sum(states.done), 1)
    return avg_reward, states


def train_brax_baseline(config: BraxBaselineConfig, logger=DummyLogger()):
    """Train a baseline model for control of a brax physics simulation."""
    env_name = config.env_config.env_name
    env = get_env(config.env_config)

    xdata, ydata = [], []
    times = [datetime.now()]

    def progress(num_steps: int, metrics: dict):
        """Log progress.

        Args:
            num_steps (int): number of steps so far
            metrics (dict): metrics to log

        """
        times.append(datetime.now())
        xdata.append(num_steps)
        ydata.append(metrics["eval/episode_reward"])
        debug.callback(logger.log, metrics, step=num_steps)

        def print_progress(step, rew):
            print(f"num_steps: {step:.2f}, reward: {rew}")

        debug.callback(print_progress, num_steps, metrics["eval/episode_reward"])

    file_dir = os.path.dirname(os.path.abspath(__file__))
    model_filename = file_dir + f"/trained/{env.package_name}"
    if env.package_name == "brax":
        model_filename += f"/{config.env_config.init_kwargs.get('backend')}"
    if config.algorithm is not None and config.algorithm != _algorithm_of(get_train_fn(env_name)):
        # Keep the policy of the env's default algorithm
        model_filename += f"/{env_name}_{config.algorithm}"
    else:
        model_filename += f"/{env_name}"
    if config.seed is not None:
        # Keep parallel seeds and the default policy apart
        model_filename += f"_seed{config.seed}"
    model_filename += ".ckpt"

    wrap_env_fn = None
    ppo_config = {
        "num_timesteps": config.num_timesteps,
        "episode_length": config.env_config.max_ep_length,
    }
    if env.package_name == "mujoco_playground":
        import mujoco_playground
        from mujoco_playground import wrapper

        wrap_env_fn = wrapper.wrap_for_brax_training
        _env_name = env_name.replace("mujoco_playground", "")
        if _env_name in mujoco_playground.manipulation._envs:
            from mujoco_playground.config.manipulation_params import brax_ppo_config
        elif _env_name in mujoco_playground.locomotion._envs:
            from mujoco_playground.config.locomotion_params import brax_ppo_config
        elif _env_name in mujoco_playground.dm_control_suite._envs:
            from mujoco_playground.config.dm_control_suite_params import brax_ppo_config
        else:
            print(
                f"Env {_env_name} not found in mujoco_playground registry. Using default PPO params."
            )
        # TODO: allow sac training for mujoco_playground envs
        ppo_config = brax_ppo_config(env_name)
    algorithm = _algorithm_of(get_train_fn(env_name, config.algorithm))
    network_factory = (
        ppo.ppo_networks.make_ppo_networks
        if algorithm == "ppo"
        else sac.sac_networks.make_sac_networks
    )
    if "network_factory" in ppo_config:
        # HACK: construct network factory from mujoco_playground params
        network_factory = functools.partial(
            network_factory, **ppo_config.network_factory
        )
        del ppo_config["network_factory"]

    _train_fn = get_train_fn(
        env_name, config.algorithm, default=functools.partial(ppo.train, **dict(ppo_config))
    )

    algorithm = _algorithm_of(_train_fn)
    if config.seed is not None:
        _train_fn = functools.partial(_train_fn, seed=config.seed)

    # Set num_timesteps in _train_fn if specified in config
    if config.num_timesteps is not None:
        _train_fn.keywords["num_timesteps"] = config.num_timesteps

    if config.num_evals is not None:
        _train_fn.keywords["num_evals"] = config.num_evals

    assert isinstance(_train_fn.keywords["num_timesteps"], int), (
        f"num_timesteps must be an int, got {type(_train_fn.keywords['num_timesteps'])}"
    )

    train_kwargs = _train_fn.keywords.copy()
    train_kwargs["algorithm"] = algorithm
    logger.log_params(train_kwargs)
    pprint(train_kwargs)

    if os.path.exists(model_filename) and not config.force:
        print("Loading existing model")
        params = model.load_params(model_filename)
    else:
        print(f"Starting training for {env_name} environment")
        _, params, _ = _train_fn(
            environment=env,
            progress_fn=progress,
            wrap_env_fn=wrap_env_fn,
            network_factory=network_factory,
        )
        print(f"time to jit: {times[1] - times[0]}")
        print(f"time to train: {times[-1] - times[1]}")

        os.makedirs(os.path.dirname(model_filename), exist_ok=True)
        model.save_params(model_filename, params)
        logger.log_model(env_name + "_brax_" + algorithm + "_policy", model_filename)
        print(f"Saved model to {model_filename}")

    avg_reward, states = eval_baseline(
        config.env_config, model_filename, steps=config.eval_steps, algorithm=config.algorithm
    )
    print(f"average reward: {avg_reward}")
    # Log before rendering, so a render failure can't lose the result
    logger["eval_reward"] = avg_reward
    if config.render and not DEBUG:
        print("Rendering...")
        frames = np.array(render_frames(env, states, start_idx=0, end_idx=200))
        if frames.ndim == 4:
            logger.log_video(
                "env/video",
                frames,
                fps=30,
                caption=f"Reward: {avg_reward.mean():.2f}",
            )
        else:
            print(f"Skipping video, got frames of shape {frames.shape}")


if __name__ == "__main__" and TRAIN:
    parser = simple_parsing.ArgumentParser()
    parser.add_arguments(BraxBaselineConfig, "params")
    config: BraxBaselineConfig = parser.parse_args().params

    with_logger(train_brax_baseline, config)
