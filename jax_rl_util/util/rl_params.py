"""Hyperparameters shared by the RL trainers (RTRRL, PPO and the PPO ensemble)."""

from dataclasses import dataclass, field

import jax.numpy as jnp

from jax_rl_util.envs import EnvironmentConfig
from jax_rl_util.util.logging_util import LoggableConfig

# Fields of `RLParams` that change what the model sees. They are saved in every RL checkpoint's
# hparams.json, so code restoring a model can copy them regardless of the trainer.
RL_INPUT_FIELDS = ("meta_rl", "normalize_obs", "normalize_reward", "scale_reward")


@dataclass
class RLParams(LoggableConfig):
    """Hyperparameters every RL trainer implements with the same meaning.

    Trainers subclass this and override defaults where theirs differ. Keep trainer-specific
    settings, and settings whose type differs between trainers (e.g. ``save_model``), in the
    subclasses.

    Notes
    -----
    Every trainer builds the model input the same way: normalize the observation (if
    ``normalize_obs``), then with ``meta_rl`` append the previous action (zeroed after a reset,
    one-hot if discrete) and the reward after `process_reward`. Observation statistics thus
    always have the observation's shape, with or without ``meta_rl``.
    """

    seed: int | None = 0

    # Training
    episodes: int = 1000  # Iterations of the outer training loop
    patience: int = 100  # Evaluations without improvement before early stopping
    gamma: float = 0.99

    # Evaluation
    eval_every: int = 10  # 0 disables evaluation
    eval_batch_size: int = 10
    eval_steps: int = 1000
    render: bool = False
    render_every_evals: int | None = 1  # If None, render only when new best is found
    render_start: int = 0
    render_steps: int = 200
    record_best_eval_episode: bool = False

    # Checkpointing and logging
    ckpt_path: str | None = None  # Local path or wandb artifact
    fresh: bool = True  # Only load the hyperparameters, not the model
    log_norms: bool = False

    # Environment
    env_params: EnvironmentConfig = field(default_factory=EnvironmentConfig)

    # Input settings, see RL_INPUT_FIELDS
    meta_rl: bool = False  # Append the previous action and reward to the observation
    normalize_obs: bool = True  # Normalize observations with running statistics
    normalize_reward: bool = False  # Center and scale rewards with running statistics
    scale_reward: bool = False  # Divide rewards by the std of the discounted return

    def __post_init__(self):
        """Check that the reward settings are compatible."""
        super_post_init = getattr(super(), "__post_init__", None)
        if super_post_init is not None:
            super_post_init()
        assert not (self.normalize_reward and self.scale_reward), (
            "normalize_reward and scale_reward are mutually exclusive"
        )


def process_reward(reward, reward_rms, normalize_reward: bool, scale_reward: bool):
    """
    Apply the reward normalization configured in `RLParams`.

    Parameters
    ----------
    reward : jax.Array
        Raw reward.
    reward_rms : RunningStatisticsState or None
        Statistics of the reward (``normalize_reward``) or of the discounted return
        (``scale_reward``). Ignored if neither is set.
    normalize_reward, scale_reward : bool
        The `RLParams` settings.

    Returns
    -------
    jax.Array
        The reward the agent learns from and, with ``meta_rl``, sees.

    Notes
    -----
    ``scale_reward`` only divides, since centering would change the task. Until the variance is
    defined, brax reports ``std_min`` (1e-6), so the scale falls back to 1.
    """
    if scale_reward:
        return reward / jnp.where(reward_rms.summed_variance > 0, reward_rms.std, 1.0)
    if normalize_reward:
        return (reward - reward_rms.mean) / reward_rms.std
    return reward
