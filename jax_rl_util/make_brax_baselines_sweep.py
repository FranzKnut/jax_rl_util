"""Make a wandb grid sweep over the brax baselines.

Each run trains `jax_rl_util.baselines.brax_baselines` with
`BraxBaselineConfig` defaults, overridden by the sweep parameters below. The
algorithm (PPO or SAC) and its hyperparameters come from
`brax_baselines.TRAIN_FNS` for each environment. The sweep runs this script as
its program (``--trial``), so create the sweep and start agents from the repo
root:

    poetry run python jax_rl_util/make_brax_baselines_sweep.py --dry-run
    poetry run python jax_rl_util/make_brax_baselines_sweep.py
    poetry run wandb agent <entity>/<project>/<sweep_id>

``--envs``, ``--backends`` and ``--algorithm`` override `PARAMS`, e.g. PPO on the
envs that train with SAC by default:

    poetry run python jax_rl_util/make_brax_baselines_sweep.py --algorithm ppo \
        --envs hopper walker2d --backends spring

The seed is fixed in `TRAIN_FNS` unless ``--seeds`` is given. Trained models are
saved per environment, backend and given seed under ``baselines/trained``, so
runs force re-training instead of loading them.
"""

import argparse
import copy

from jax_rl_util.baselines.brax_baselines import BraxBaselineConfig, train_brax_baseline
from jax_rl_util.util.logging_util import with_logger
from jax_rl_util.util.sweeping import create_sweep, is_trial_run, make_sweep_config

PARAMS = {
    # Training
    "debug": {"value": False},
    "force": {"value": True},
    "num_timesteps": {"value": None},  # None: default of TRAIN_FNS
    "num_evals": {"value": None},  # None: default of TRAIN_FNS
    # Logging
    "log_code": {"value": False},
    "render": {"value": True},
    "eval_steps": {"value": 10_000},
    # Environment
    "env_config": {
        "parameters": {
            "env_name": {
                "values": [
                    "ant",
                    "halfcheetah",
                    "hopper",
                    "walker2d",
                    "humanoid",
                    # "humanoidstandup",
                    # "inverted_pendulum",
                    # "inverted_double_pendulum",
                    # "reacher",
                    # "pusher",
                ]
            },
            "max_ep_length": {"value": 1000},
            "init_kwargs": {
                "parameters": {
                    "backend": {
                        "values": ["mjx", "generalized", "positional"]
                    },  # "mjx", "generalized", "positional"
                }
            },
        }
    },
}


def run_trial():
    """Train a brax baseline as one run of the sweep."""
    with_logger(train_brax_baseline, BraxBaselineConfig(logging="wandb"))


if __name__ == "__main__":
    if is_trial_run():
        run_trial()
    else:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--envs", nargs="+", help="Envs to sweep over instead of PARAMS'")
        parser.add_argument("--backends", nargs="+", help="Backends instead of PARAMS'")
        parser.add_argument(
            "--algorithm", choices=["ppo", "sac"], help="Default: each env's algorithm in TRAIN_FNS"
        )
        parser.add_argument("--seeds", nargs="+", type=int, help="Default: the seed in TRAIN_FNS")
        args = parser.parse_known_args()[0]
        params = copy.deepcopy(PARAMS)
        env_params = params["env_config"]["parameters"]
        if args.envs:
            env_params["env_name"] = {"values": args.envs}
        if args.backends:
            env_params["init_kwargs"]["parameters"]["backend"] = {"values": args.backends}
        if args.algorithm:
            params["algorithm"] = {"value": args.algorithm}
        if args.seeds:
            params["seed"] = {"values": args.seeds}
        backends = env_params["init_kwargs"]["parameters"]["backend"]["values"]
        algorithm = f" {args.algorithm.upper()}" if args.algorithm else ""
        name = f"brax baselines{algorithm} ({', '.join(backends)})"
        if args.seeds:
            name += f" seeds {' '.join(map(str, args.seeds))}"
        create_sweep(
            make_sweep_config(
                params,
                BraxBaselineConfig,
                program=__file__,
                name=name,
                metric="best_eval_reward",
                goal="maximize",
            ),
            BraxBaselineConfig(repo="tuwien_roboracer"),
            needs_gpu=True,
            runs_per_agent=30,  # Runs take up to 0.5 h; GPU jobs get 24 h
        )
