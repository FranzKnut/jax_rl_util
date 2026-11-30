"""Make wandb grid sweeps over PPO with an RNN ensemble backbone.

Each run trains `jax_rl_util.baselines.ppo_rnn_ensemble` with
`PPOEnsembleParams` defaults, overridden by the parameters of one search
space from `SPACES`. Pick it with ``--space`` (default ``main``). The sweep
runs this script as its program (``--trial``), so create the sweep and start
agents from the repo root:

    poetry run python jax_rl_util/make_ppo_rnn_ensemble_sweep.py --space lrc --dry-run
    poetry run python jax_rl_util/make_ppo_rnn_ensemble_sweep.py --space lrc
    poetry run wandb agent <entity>/<project>/<sweep_id>

Spaces:

- ``main``: all backbones and envs, 3000 updates (9.6M env steps).
- ``lrc``: LRC ablation. In sweep wob4qa76 LRC barely learned, while it was
  the best ant model in 4xiirap5. Between the two, the learning rate went
  from 1e-3 to 3e-4 and num_layers from 1 to 2, so this crosses both on ant
  and halfcheetah.
- ``long``: BPTT only, 15000 updates (48M env steps), close to the Brax PPO
  budget of about 50M.

Online models such as ``rflo`` or ``lru_rtrl`` are trained with their BPTT
counterparts, see `ppo_rnn_ensemble.MODEL_DOWNCAST`.
"""

import argparse
import dataclasses
from dataclasses import replace

from jax_rl_util.baselines.ppo_rnn_ensemble import PPOEnsembleParams, train_and_eval
from jax_rl_util.util.logging_util import with_logger
from jax_rl_util.util.sweeping import (
    Space,
    create_sweep,
    fixed,
    grid,
    is_trial_run,
    make_sweep_config,
)

ENTITY = "tuwien_roboracer"

# Discount per env, as in the Brax baselines (jax_rl_util.baselines.brax_baselines)
GAMMA_PER_ENV = {
    "ant": 0.97,
    "halfcheetah": 0.95,
    "hopper": 0.997,
    "humanoid": 0.97,  # Brax uses 0.97 for humanoid
    "walker2d": 0.997,
}

MAIN = Space(
    {
        # Training
        "debug": fixed(False),
        "seed": grid(1, 2),
        "episodes": fixed(3000),
        "patience": fixed(0),  # No early stopping, every run gets the full budget
        # Logging
        "log_code": fixed(False),
        "save_model": fixed(False),
        # Environment
        "env_params.env_name": grid(
            "hopper", "halfcheetah", "ant", "humanoid", "walker2d"
        ),
        "env_params.batch_size": fixed(32),
        "env_params.max_ep_length": fixed(1000),
        "env_params.obs_mask": fixed(None),
        # Optimizer
        "optimizer_params.opt_name": fixed("adam"),
        "optimizer_params.learning_rate": grid(3e-4),
        "optimizer_params.gradient_clip": fixed(0.5),
        # RNN ensemble
        "train_encoder": fixed(False),
        "model_config.model_name": grid("bptt", "lru", "lrc"),
        "model_config.hidden_size": fixed(32),
        "model_config.num_layers": fixed(2),
        "model_config.num_modules": grid(1, 5),
    },
    metric="best_eval_reward",
    goal="maximize",
)


def variant(base: Space, **overrides) -> Space:
    """
    Copy `base` with some params replaced.

    Parameters
    ----------
    base : Space
        Space to start from.
    **overrides
        Params by dotted field name, with ``__`` in place of the dots.

    Returns
    -------
    Space
        The new space.
    """
    params = {k.replace("__", "."): v for k, v in overrides.items()}
    unknown = params.keys() - base.params.keys()
    assert not unknown, f"Not in the base space: {sorted(unknown)}"
    return dataclasses.replace(base, params=base.params | params)


SPACES = {
    "main": MAIN,
    "lrc": variant(
        MAIN,
        env_params__env_name=grid("ant", "halfcheetah"),
        optimizer_params__learning_rate=grid(3e-4, 1e-3),
        model_config__model_name=fixed("lrc"),
        model_config__num_layers=grid(1, 2),
        model_config__num_modules=fixed(1),
    ),
    "long": variant(
        MAIN,
        episodes=fixed(15000),
        model_config__model_name=fixed("bptt"),
    ),
}

_modules = ", ".join(map(str, MAIN.params["model_config.num_modules"]["values"]))
SWEEP_NAMES = {
    "main": f"PPO ensemble {_modules} modules, env gamma, clip",
    "lrc": "PPO ensemble LRC ablation",
    "long": "PPO ensemble long (48M steps)",
}


def train_with_env_gamma(hparams, logger):
    """
    Train with the discount of `GAMMA_PER_ENV` for the run's env.

    Parameters
    ----------
    hparams : PPOEnsembleParams
        Hyperparameters of the run.
    logger : Logger
        Logger of the run.

    Returns
    -------
    float
        Best eval reward.
    """
    gamma = GAMMA_PER_ENV.get(hparams.env_params.env_name, hparams.gamma)
    hparams = replace(hparams, gamma=gamma)
    run = getattr(logger, "run", None)
    if run is not None:
        run.config.update({"gamma": gamma}, allow_val_change=True)
    return train_and_eval(hparams, logger=logger)


def run_trial():
    """Train PPO with an RNN ensemble as one run of the sweep."""
    with_logger(
        train_with_env_gamma,
        PPOEnsembleParams(logging="wandb", repo=ENTITY),
    )


def main(space: str = "main", program: str = __file__):
    """
    Run one sweep trial, or create the sweep for a space from `SPACES`.

    Parameters
    ----------
    space : str
        Default for ``--space``.
    program : str
        Script the sweep agents run.
    """
    if is_trial_run():
        run_trial()
        return
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--space", choices=list(SPACES), default=space)
    space = parser.parse_known_args()[0].space
    create_sweep(
        make_sweep_config(
            SPACES[space],
            PPOEnsembleParams,
            program=program,
            name=SWEEP_NAMES[space],
        ),
        PPOEnsembleParams(repo=ENTITY),
        gpu=True,
    )


if __name__ == "__main__":
    main()
