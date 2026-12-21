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
- ``arch``: why the ensemble trails Brax on halfcheetah, hopper and walker2d.
  Crosses a recurrent (BPTT) vs feedforward (MLP) actor with the default
  critic (a copy of the actor) vs a separate 256x3 MLP critic, and rewards
  as is vs divided by the return std (``scale_reward``), since the value loss
  dominates the shared gradient clip. Evals every 20 updates to save time.
- ``pomdp``: velocities masked out (``obs_mask="positions"``, see
  `POSITION_OBS`), so solving the task needs memory. The MLP is the
  memoryless control for BPTT, LRU and LRC. Evals every 20 updates.
- ``envs``: 32 envs x 100 steps vs 256 envs x 20 steps per update, at the
  same total of about 9.6M env steps. Two sweeps, one per env count.
- ``brax``: all envs with the Brax-like `PPOEnsembleParams` defaults
  (2048 envs x 160 steps per update, 153 updates or about 50M env steps,
  8 epochs x 32 minibatches, values and GAE recomputed per minibatch,
  separate 5x256 MLP critic). Doesn't build on ``main``, which pins the
  defaults from before 2026-12-18. The MLP actor is closest to Brax PPO.
- ``pomdp_brax``: like ``brax``, but each env shows either positions only
  (``obs_mask="positions"``) or velocities only (``"velocities"``), the
  "-P" and "-V" POMDP variants of these tasks. Looks for tasks where the
  memoryless MLP fails and the RNNs are needed. Positions only needs a few
  steps of memory (velocities from differences); velocities only needs to
  integrate over the whole episode.
- ``pomdp_memory``: ``pomdp_brax`` on hopper, halfcheetah and ant. Separates
  what memory does in the actor and in the critic: MLP actor and critic,
  BPTT actor with the 5x256 MLP critic, and BPTT actor with a BPTT critic
  (256 units followed by a 2x256 MLP). One sweep each, since a grid can't
  pair actor and critic.
- ``match_brax``, ``match_brax_4x32``: why the MLP trails Brax PPO on hopper.
  The 5x(2x32) ensemble actor and Brax' single 4x32 MLP, as two spaces,
  since a grid can't pair num_modules with num_layers. Reference:
  ``make_brax_baselines_sweep.py --algorithm ppo --seeds 1 2 3``.
- ``match_brax_no_cap``: ``match_brax_4x32`` with Brax' sigma, softplus + 1e-3,
  in place of the default bounded by 1.
- ``memory_chain``: bsuite MemoryChain (gymnax), where a bit shown only at the
  first step has to be recalled at the end, for 1 + ``memory_length`` steps.
  A memoryless policy scores 0 on average, a perfect one 1. Lengths go past
  the BPTT window (``rollout_horizon`` = 20), to see where truncated BPTT
  stops learning. Brax-like defaults with gamma 0.99. RTRRL counterpart:
  ``RTRRL/rtrrl/make_memory_chain_sweep.py``.
- ``consolidation``: EWC vs SI tracking for finetuning, rerun of sweep
  80l0zj6o (killed by a wandb login timeout) on the Brax-like defaults.
  BPTT, LRU and LRC on all envs but humanoid. No baseline arm, since
  training ignores consolidation while cons_factor=0.
- ``walker_gamma``: walker2d with gamma 0.97 and 0.99. At the per-env 0.997 the
  critic diverges in the first update (value loss up to 1e12).
- ``popjym``: the whole popjym (POPGym) suite, 13 games x Easy/Medium/Hard
  (`POPJYM_ENVS`), all made to need memory. One sweep per difficulty, so
  Easy can run first. Brax-like defaults with gamma 0.99. RTRRL counterpart:
  ``RTRRL/rtrrl/make_popjym_sweep.py``.

Online models such as ``rflo`` or ``lru_rtrl`` are trained with their BPTT
counterparts, see `ppo_rnn_ensemble.MODEL_DOWNCAST`.
"""

import argparse
import dataclasses
from dataclasses import replace

import gymnax
from jax_rl_util.baselines.ppo_rnn_ensemble import (
    PRE_BRAX_DEFAULTS,
    PPOEnsembleParams,
    train_and_eval,
)
from jax_rl_util.envs import POPJYM_ENVS
from jax_rl_util.util.logging_util import with_logger
from jax_rl_util.util.sweeping import (
    Space,
    create_sweep,
    fixed,
    grid,
    is_trial_run,
    iter_splits,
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
        # The PPOEnsembleParams defaults these spaces ran with. Since 2026-12-18 the defaults
        # follow Brax PPO; drop this line in a new space to train with those.
        **{k: fixed(v) for k, v in PRE_BRAX_DEFAULTS.items()},
        # Training
        "debug": fixed(False),
        "seed": grid(1, 2),
        "episodes": fixed(3000),
        "patience": fixed(0),
        "collect_steps": fixed(100),
        "eval_every": fixed(1),
        "scale_reward": fixed(False),  # Divide rewards by the discounted return's std  # No early stopping, every run gets the full budget
        # Logging
        "log_code": fixed(False),
        "save_model": fixed(True),
        # Environment
        "env_params.env_name": grid(
            "hopper", "halfcheetah", "ant", "humanoid", "walker2d"
        ),
        "env_params.batch_size": fixed(32),
        "env_params.max_ep_length": fixed(1000),
        "env_params.obs_mask": fixed(None),  # "positions" applies POSITION_OBS
        # Optimizer
        "optimizer_params.opt_name": fixed("adam"),
        "optimizer_params.learning_rate": grid(3e-4),
        "optimizer_params.gradient_clip": fixed(0.5),
        # RNN ensemble
        "train_encoder": fixed(False),
        "model_config.model_name": grid("bptt", "lru", "lrc"),
        "model_config.hidden_size": fixed(32),
        "model_config.num_layers": fixed(2),
        "model_config.num_modules": grid(5),
        "separate_critic": fixed(False),  # True uses critic_config, a 256x3 MLP
        # Consolidation
        "cons_config.cons_type": grid("ewc", "si", None),
    },
    metric="best_eval_reward",
    goal="maximize",
    runs_per_agent=2,  # Runs take up to 7 h; GPU jobs get 24 h
)

# Brax-like PPOEnsembleParams defaults; only what differs per run or from the defaults is set
BRAX = Space(
    {
        # Training
        "debug": fixed(False),
        "seed": grid(1, 2),
        # Logging
        "log_code": fixed(False),
        "save_model": fixed(True),
        # Environment
        "env_params.env_name": grid(
            "hopper", "halfcheetah", "ant", "humanoid", "walker2d"
        ),
        "env_params.max_ep_length": fixed(1000),
        # Same as the defaults, set in case the sweep replaces env_params as a whole
        "env_params.batch_size": fixed(2048),
        "env_params.init_kwargs": fixed({"backend": "spring"}),
        # RNN ensemble, the same size as in main
        "train_encoder": fixed(False),
        "model_config.model_name": grid("mlp", "bptt", "lru", "lrc"),
        "model_config.hidden_size": fixed(32),
        "model_config.num_layers": fixed(2),
        "model_config.num_modules": fixed(5),
        # Consolidation, tracked for finetuning; training ignores it while cons_factor=0
        "cons_config.cons_type": fixed("ewc"),
    },
    metric="best_eval_reward",
    goal="maximize",
    runs_per_agent=1,  # Run time with 2048 envs not measured yet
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



def _ranges(*bounds: tuple[int, int]) -> tuple[int, ...]:
    return tuple(i for lo, hi in bounds for i in range(lo, hi))


# Observation indices without velocities. Brax obs start with qpos (root x, y
# excluded), then qvel. Humanoid follows with com inertia (11 bodies x 10),
# com velocity (11 x 6) and actuator forces; it keeps qpos and com inertia.
POSITION_OBS = {
    "hopper": _ranges((0, 5)),
    "walker2d": _ranges((0, 8)),
    "halfcheetah": _ranges((0, 8)),
    "ant": _ranges((0, 13)),
    "humanoid": _ranges((0, 22), (45, 155)),
}

# Observation indices without positions: qvel, and for humanoid also com velocity
# (actuator forces are left out, as in POSITION_OBS).
VELOCITY_OBS = {
    "hopper": _ranges((5, 11)),
    "walker2d": _ranges((8, 17)),
    "halfcheetah": _ranges((8, 17)),
    "ant": _ranges((13, 27)),
    "humanoid": _ranges((22, 45), (155, 221)),
}

# Named obs masks, resolved per env in `train_with_env_defaults`
OBS_MASKS = {"positions": POSITION_OBS, "velocities": VELOCITY_OBS}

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
    # 5x main's episodes; slow envs may not even fit one run into 24 h
    "long": dataclasses.replace(
        variant(MAIN, episodes=fixed(15000), model_config__model_name=fixed("bptt")),
        runs_per_agent=1,
    ),
    "arch": variant(
        MAIN,
        env_params__env_name=grid("halfcheetah", "hopper", "walker2d"),
        model_config__model_name=grid("bptt", "mlp"),
        separate_critic=grid(False, True),
        scale_reward=grid(False, True),
        eval_every=fixed(20),  # Eval was ~98% of env steps at eval_every=1
        cons_config__cons_type=fixed("ewc"),  # Training ignores it while cons_factor=0
    ),
    "pomdp": variant(
        MAIN,
        env_params__obs_mask=fixed("positions"),
        model_config__model_name=grid("mlp", "bptt", "lru", "lrc"),
        cons_config__cons_type=fixed("ewc"),
        eval_every=fixed(20),
    ),
    # One sweep per env count, each with about 9.6M env steps in total
    "envs": dataclasses.replace(
        variant(
            MAIN,
            env_params__env_name=grid("halfcheetah", "hopper", "walker2d"),
            model_config__model_name=fixed("bptt"),
            cons_config__cons_type=fixed("ewc"),
            scale_reward=fixed(True),
            eval_every=fixed(20),
        ),
        splits=(
            {
                "32envs": {
                    "env_params.batch_size": fixed(32),
                    "collect_steps": fixed(100),
                    "episodes": fixed(3000),
                },
                "256envs": {
                    "env_params.batch_size": fixed(256),
                    "collect_steps": fixed(20),
                    "episodes": fixed(1875),
                },
            },
        ),
    ),
}

SPACES["brax"] = BRAX
SPACES["pomdp_brax"] = dataclasses.replace(
    BRAX,
    params=BRAX.params
    | {
        # Humanoid is left out: slowest, and its obs mix in com inertia and forces
        "env_params.env_name": grid("hopper", "halfcheetah", "ant", "walker2d"),
        "env_params.obs_mask": grid("positions", "velocities"),
    },
    # A brax-space run took 4 min on a datalab GPU (hopper, MLP); 8 jobs stay under the queue limit
    runs_per_agent=8,
)

SPACES["pomdp_memory"] = dataclasses.replace(
    SPACES["pomdp_brax"],
    params=SPACES["pomdp_brax"].params
    | {
        "seed": grid(1, 2, 3, 4),
        "env_params.env_name": grid("hopper", "halfcheetah", "ant"),
    },
    splits=(
        {
            "MLP": {"model_config.model_name": fixed("mlp")},
            "BPTT, MLP critic": {"model_config.model_name": fixed("bptt")},
            "BPTT, BPTT critic": {
                "model_config.model_name": fixed("bptt"),
                "critic_config.model_name": fixed("bptt"),
                "critic_config.hidden_size": fixed(256),
                "critic_config.num_layers": fixed(1),
                "critic_config.num_modules": fixed(1),
                "critic_config.output_layers": fixed([256, 256]),
            },
        },
    ),
    runs_per_agent=1,
)
SPACES["match_brax"] = dataclasses.replace(
    BRAX,
    params=BRAX.params
    | {
        "seed": grid(1, 2, 3),
        "env_params.env_name": grid("hopper", "halfcheetah"),
        "model_config.model_name": fixed("mlp"),
    },
    runs_per_agent=6,
)
SPACES["match_brax_4x32"] = variant(
    SPACES["match_brax"],
    model_config__num_layers=fixed(4),
    model_config__num_modules=fixed(1),
)
SPACES["match_brax_no_cap"] = dataclasses.replace(
    SPACES["match_brax_4x32"],
    params=SPACES["match_brax_4x32"].params
    | {
        "model_config.dist_scale_bounds": fixed(1e-3),  # A number: softplus + floor
    },
    runs_per_agent=3,
)

# Recall horizons of the memory_chain space, shared with the RTRRL sweep
MEMORY_LENGTHS = (5, 10, 20, 50, 100)

SPACES["memory_chain"] = dataclasses.replace(
    BRAX,
    params=BRAX.params
    | {
        "seed": grid(1, 2, 3),
        "gamma": fixed(0.99),  # The reward comes memory_length steps after the cue
        "env_params.env_name": fixed("MemoryChain-bsuite"),
        "env_params.max_ep_length": fixed(1000),  # The env ends after memory_length + 1 steps
        "env_params.init_kwargs": fixed({}),  # No brax backend for gymnax; num_bits stays 1
        "env_params.step_kwargs.memory_length": grid(*MEMORY_LENGTHS),
    },
    runs_per_agent=10,  # GPU time not measured; 20 updates of 64 envs took 40 s on a CPU
)

SPACES["popjym"] = dataclasses.replace(
    BRAX,
    params=BRAX.params
    | {
        "seed": grid(1, 2, 3),
        "gamma": fixed(0.99),  # As in the POPGym baselines
        "env_params.max_ep_length": fixed(1000),  # Longest game: RepeatFirstHard, 832 steps
        "env_params.init_kwargs": fixed({}),  # No brax backend for popjym
    },
    splits=(
        {
            level: {"env_params.env_name": grid(*envs)}
            for level, envs in POPJYM_ENVS.items()
        },
    ),
    runs_per_agent=12,  # 156 runs and 13 jobs per difficulty; GPU time not measured
)

SPACES["consolidation"] = dataclasses.replace(
    BRAX,
    params=BRAX.params
    | {
        # Humanoid revisited later, it is the most expensive env
        "env_params.env_name": grid("hopper", "halfcheetah", "ant", "walker2d"),
        "model_config.model_name": grid("bptt", "lru", "lrc"),
        "cons_config.cons_type": grid("ewc", "si"),
    },
    runs_per_agent=1,  # Run time with tracking on 2048 envs not measured yet
)

SPACES["walker_gamma"] = dataclasses.replace(
    BRAX,
    params=BRAX.params
    | {
        "gamma": grid(0.97, 0.99),  # Overrides GAMMA_PER_ENV
        "env_params.env_name": fixed("walker2d"),
        "model_config.model_name": grid("bptt", "lru", "lrc"),
    },
    runs_per_agent=4,  # Runs take up to 10 min on a datalab L40S
)

SWEEP_NAMES = {
    "main": "PPO ensemble",
    "lrc": "PPO ensemble LRC ablation",
    "long": "PPO ensemble long (48M steps)",
    "arch": "PPO ensemble MLP vs RNN actor x wide critic",
    "pomdp": "PPO ensemble POMDP (positions only), MLP vs RNNs",
    "envs": "PPO ensemble parallel envs",
    "brax": "PPO ensemble, Brax-like defaults",
    "pomdp_brax": "PPO ensemble POMDP (positions or velocities only), Brax-like defaults",
    "pomdp_memory": "PPO ensemble POMDP, memory in actor or critic:",
    "match_brax": "PPO ensemble vs Brax, 5x(2x32) MLP actor",
    "match_brax_4x32": "PPO ensemble vs Brax, single 4x32 MLP actor",
    "match_brax_no_cap": "PPO ensemble vs Brax, single 4x32 MLP actor, no sigma cap",
    "memory_chain": "PPO ensemble MemoryChain, recall lengths 5 to 100",
    "popjym": "PPO ensemble popjym",
    "walker_gamma": "PPO ensemble walker2d, gamma 0.97 and 0.99",
    "consolidation": "PPO ensemble weight consolidation (EWC vs SI), Brax-like defaults",
}


def train_with_env_defaults(hparams, logger):
    """
    Train with the env's discount from `GAMMA_PER_ENV` and resolved obs mask.

    A gamma other than the `PPOEnsembleParams` default was set by the sweep and is kept.

    A named obs_mask from `OBS_MASKS` (``"positions"`` or ``"velocities"``) becomes
    the env's indices. The run's config keeps the name, which is easier to filter by.
    Gymnax envs don't get the brax backend of the default env params.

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
    env_name = hparams.env_params.env_name
    gamma = hparams.gamma
    if gamma == PPOEnsembleParams.gamma:
        gamma = GAMMA_PER_ENV.get(env_name, gamma)
    hparams = replace(hparams, gamma=gamma)
    obs_mask = hparams.env_params.obs_mask
    if isinstance(obs_mask, str):
        hparams = replace(
            hparams,
            env_params=replace(hparams.env_params, obs_mask=OBS_MASKS[obs_mask][env_name]),
        )
    if env_name in gymnax.registered_envs:
        # A sweep's {} can't remove the default brax backend, wandb merges the dicts
        init_kwargs = {k: v for k, v in hparams.env_params.init_kwargs.items() if k != "backend"}
        hparams = replace(hparams, env_params=replace(hparams.env_params, init_kwargs=init_kwargs))
    run = getattr(logger, "run", None)
    if run is not None:
        run.config.update({"gamma": gamma}, allow_val_change=True)
    return train_and_eval(hparams, logger=logger)


def run_trial():
    """Train PPO with an RNN ensemble as one run of the sweep."""
    with_logger(
        train_with_env_defaults,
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
    base = SPACES[space]
    for suffix, params in iter_splits(base):
        create_sweep(
            make_sweep_config(
                dataclasses.replace(base, params=base.params | params, splits=()),
                PPOEnsembleParams,
                program=program,
                name=" ".join(filter(None, [SWEEP_NAMES[space], suffix])),
            ),
            PPOEnsembleParams(repo=ENTITY),
            needs_gpu=True,
            runs_per_agent=base.runs_per_agent,
        )


if __name__ == "__main__":
    main()
