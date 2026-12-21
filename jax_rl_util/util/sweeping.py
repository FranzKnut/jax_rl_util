"""Utilities for creating wandb sweeps and reading their results.

A typical ``make_*_sweep.py`` script defines its sweep parameters, builds the
sweep config with `make_sweep_config` and hands it to `create_sweep`:

    sweep_config = make_sweep_config(PARAMS, MyConfig, program=__file__)
    create_sweep(sweep_config, MyConfig())

Every such script then accepts ``--dry-run``, ``--project`` and ``--entity``
on the command line, plus answers to the questions `create_sweep_interactively`
would otherwise ask (``--name``, ``--gpu``, ``--allow_dirty``, ``--server``,
``--workspace``; see `SweepConfig`). Scripts that run the trials
themselves check `is_trial_run` first.

wandb, pandas and tqdm are imported lazily, since they are not dependencies
of jax_rl_util itself.
"""

import dataclasses
import itertools
import os
import sys
import time
import typing
from collections.abc import Callable, Mapping
from pprint import pprint

import simple_parsing
from simple_parsing import DashVariant

from jax_rl_util.util.logging_util import WANDB_ENTITY, LoggableConfig

TRIAL_FLAG = "--trial"
MAX_QUEUED_JOBS = 40  # datalab's per-user queue limit


@dataclasses.dataclass
class SweepConfig:
    """Command line options shared by all sweep scripts."""

    project: str | None = None  # overrides the project given by the script
    entity: str | None = None  # overrides the entity given by the script
    dry_run: bool = False  # print the config without creating the sweep
    sweep_dir: str | None = None  # folder for the sweep's .md; overrides the script's
    runs_per_agent: int | None = None  # trials per agent job; overrides the script's
    # Answers to `create_sweep_interactively`'s questions; unset ones are asked.
    name: str | None = None  # sweep name; "" keeps the script's
    gpu: bool | None = None  # run on GPU nodes; overrides the script's
    allow_dirty: bool | None = None  # create the sweep despite uncommitted changes
    server: str | None = None  # start agents there right away; "" starts none
    workspace: bool | None = None  # save a wandb workspace for the sweep


# Building sweep configs

Method = typing.Literal["grid", "random", "bayes"]


def fixed(value) -> dict:
    """Sweep param pinned to `value`."""
    return {"value": value}


def grid(*values) -> dict:
    """Sweep param taking each of `values`."""
    return {"values": list(values)}


def log_uniform(low: float, high: float) -> dict:
    """Sweep param drawn log-uniformly from [`low`, `high`]."""
    return {"distribution": "log_uniform_values", "min": low, "max": high}


def nested(flat: dict) -> dict:
    """Expand dotted names (`rnn_config.model_name`) into wandb's nested `parameters` blocks."""
    out = {}
    for key, param in flat.items():
        *parents, leaf = key.split(".")
        node = out
        for parent in parents:
            node = node.setdefault(parent, {"parameters": {}})["parameters"]
        node[leaf] = param
    return out


@dataclasses.dataclass(frozen=True)
class Space:
    """
    One named search space.

    Parameters
    ----------
    params : dict
        Sweep params by dotted field name; see `nested`.
    metric : str, optional
        Metric to optimize; None leaves the choice to the caller.
    goal : {"minimize", "maximize"}
        Direction of `metric`.
    splits : tuple of dict
        Axes for fields a grid can't pair up: one sweep per combination of
        their entries (see `iter_splits`). An entry maps a name suffix to
        fixed params, or to a function returning them.
    method : {"grid", "random", "bayes"}
        Default search method. A space with continuous distributions can't
        be a grid.
    runs : int, optional
        Target runs. For grid, `create_sweep` fails unless it equals the grid size.
    runs_per_agent : int, optional
        Trials per agent job, for `create_sweep`'s `runs_per_agent`.
    """

    params: dict
    metric: str | None = None
    goal: str = "minimize"
    splits: tuple[dict, ...] = ()
    method: Method = "grid"
    runs: int | None = None
    runs_per_agent: int | None = None


def iter_splits(space: Space | None, *args):
    """
    Yield `(name, params)` per sweep `space` splits into; `(None, {})` if none.

    Callable split entries are called with `args`; names join with "_".
    """
    if space is None or not space.splits:
        yield None, {}
        return
    for combo in itertools.product(*(axis.items() for axis in space.splits)):
        params = {}
        for _, p in combo:
            params |= p(*args) if callable(p) else p
        yield "_".join(name for name, _ in combo), params


def make_sweep_config(
    params: dict | Space,
    config_cls: type | None = None,
    program: str | os.PathLike | None = None,
    name: str | None = None,
    method: str | None = None,
    metric: str | None = None,
    goal: str | None = None,
    command: list[str] | None = None,
) -> dict:
    """Build a wandb sweep config.

    Parameters
    ----------
    params : dict or Space
        Sweep parameters, nested as wandb wants them. A `Space` is nested
        with `nested` and fills in `method`, `metric` and `goal` where those
        are None.
    config_cls : type, optional
        Dataclass the runs decode their config into. If given, `params` are
        checked against its fields with `check_fields`.
    program : str or os.PathLike, optional
        Script the agent runs. Usually ``__file__``; it is stored relative to
        the current working directory, which should be the repo root that the
        agents are started from. The agent runs it as a module (``python -m``)
        so imports resolve to that checkout, not to an installed copy.
    name : str, optional
        Default sweep name.
    method : str, optional
        Search method: ``"grid"`` (default), ``"random"`` or ``"bayes"``.
    metric : str, optional
        Name of the metric to optimize.
    goal : str, optional
        ``"maximize"`` (default) or ``"minimize"`` `metric`.
    command : list[str], optional
        Command the agent runs. If `program` is given and `command` is not,
        the agent runs `program` with ``--trial``, see `is_trial_run`.

    Returns
    -------
    dict
        The wandb sweep config.

    Raises
    ------
    KeyError
        If `params` contain names that `config_cls` has no field for.
    """
    if isinstance(params, Space):
        space, params = params, nested(params.params)
        method, metric, goal = (
            method or space.method,
            metric or space.metric,
            goal or space.goal,
        )
    if config_cls is not None:
        check_fields(params, config_cls)
    sweep_config = {"method": method or "grid"}
    if name:
        sweep_config["name"] = name
    if metric:
        sweep_config["metric"] = {"name": metric, "goal": goal or "maximize"}
    if program is not None:
        sweep_config["program"] = os.path.relpath(program)
        # No ${args}: runs read the sweep parameters from wandb.config in `with_logger`.
        command = command or [
            "${env}",
            "${interpreter}",
            *_program_target(program),
            TRIAL_FLAG,
        ]
    if command is not None:
        sweep_config["command"] = command
    sweep_config["parameters"] = params
    return sweep_config


def _program_target(program: str | os.PathLike) -> list[str]:
    """Return ``["-m", module]`` for `program`, or the path form if outside the cwd."""
    rel = os.path.relpath(program)
    if rel.startswith(os.pardir):
        return ["${program}"]
    return ["-m", os.path.splitext(rel)[0].replace(os.sep, ".")]


def update_sweep_dict(d: dict, u: Mapping) -> dict:
    """Update nested sweep dict `d` with values from nested dict `u`.

    Also makes sure that only one of the keys ``value`` and ``values`` is
    present, not both.

    Parameters
    ----------
    d : dict
        Base dict, updated in place.
    u : Mapping
        Updates.

    Returns
    -------
    dict
        `d` with values overwritten by `u`.
    """
    for k, v in u.items():
        if isinstance(v, Mapping):
            d[k] = update_sweep_dict(d.get(k, {}), v)
        else:
            d[k] = v
        if k in ("value", "values"):
            other = "values" if k == "value" else "value"
            if other in d and len(d) == 2:
                print("Removing", other, "from", d)
                del d[other]
    return d


# Checking sweep configs


def _dataclass_in(tp) -> type | None:
    """Return the dataclass in type hint `tp`, e.g. for ``Config | None``."""
    if dataclasses.is_dataclass(tp):
        return tp
    for arg in typing.get_args(tp):
        if dataclasses.is_dataclass(arg):
            return arg
    return None


def _field_types(config_cls: type) -> dict:
    """Map the field names of `config_cls` to their resolved types."""
    try:
        hints = typing.get_type_hints(config_cls)
    except (NameError, TypeError):
        hints = {}
    return {f.name: hints.get(f.name, f.type) for f in dataclasses.fields(config_cls)}


def unknown_params(params: dict, config_cls: type, prefix: str = "") -> list[str]:
    """Find sweep parameters that are not fields of `config_cls`.

    Nested ``parameters`` blocks and dict-valued ``values`` are followed into
    nested config dataclasses, also through hints like ``Config | None``.
    Plain dict fields such as ``loss_weights`` take arbitrary keys and are
    not checked.

    Parameters
    ----------
    params : dict
        Sweep parameters, nested via ``{"parameters": {...}}``.
    config_cls : type
        Dataclass the runs decode their config into.
    prefix : str, optional
        Dotted path of `params` within the root config, for the messages.

    Returns
    -------
    list[str]
        Dotted names of the parameters that `config_cls` has no field for.
    """
    fields = _field_types(config_cls)
    unknown = []
    for key, spec in params.items():
        if key not in fields:
            unknown.append(prefix + key)
            continue
        sub_cls = _dataclass_in(fields[key])
        if sub_cls is None or not isinstance(spec, dict):
            continue
        nested = dict(spec.get("parameters", {}))
        for value in spec.get("values", []):
            if isinstance(value, dict):
                nested.update({k: {"value": v} for k, v in value.items()})
        if nested:
            unknown += unknown_params(nested, sub_cls, f"{prefix}{key}.")
    return unknown


def check_fields(params: dict, config_cls: type):
    """Check that every swept key names a field of `config_cls`.

    Parameters
    ----------
    params : dict
        Sweep parameters, see `unknown_params`.
    config_cls : type
        Dataclass the runs decode their config into.

    Raises
    ------
    KeyError
        If a key doesn't exist, which otherwise only shows up once the first
        agent has already loaded the data and started training.
    """
    unknown = unknown_params(params, config_cls)
    if unknown:
        raise KeyError(f"Not fields of {config_cls.__name__}: {', '.join(unknown)}")


# Describing sweep configs


def count_combinations(config) -> int:
    """Count the runs of a grid over a nested sweep config.

    Parameters
    ----------
    config : dict
        Sweep parameters, or a part of them.

    Returns
    -------
    int
        Product of the lengths of all ``values`` lists in `config`.
    """
    if not isinstance(config, dict):
        return 1
    if "values" in config:
        return len(config["values"])
    total = 1
    for value in config.values():
        total *= count_combinations(value)
    return total


def extract_keys_with_values(d: dict, parent_key: str = "") -> dict:
    """Collect the swept parameters of a nested sweep config.

    Parameters
    ----------
    d : dict
        Sweep parameters.
    parent_key : str, optional
        Dotted path of `d`, used as a prefix for the keys.

    Returns
    -------
    dict
        Maps dotted keys to their list of ``values``, or to a string such as
        ``"log_uniform_values [1e-05, 0.01]"`` for a distribution.
    """
    result = {}
    for k, v in d.items():
        key_path = f"{parent_key}.{k}" if parent_key else k
        if not isinstance(v, dict):
            continue
        if "values" in v:
            result[key_path] = v["values"]
        elif "distribution" in v:
            result[key_path] = (
                f"{v['distribution']} [{v.get('min', '')}, {v.get('max', '')}]"
            )
        else:
            result.update(extract_keys_with_values(v, key_path))
    return result


def _format_values(values) -> str:
    """Format an entry of `extract_keys_with_values` for printing."""
    if isinstance(values, str):
        return values
    return ", ".join(map(str, values))


def _is_swept(values) -> bool:
    """Whether an entry of `extract_keys_with_values` varies across runs."""
    return isinstance(values, str) or len(values) > 1


# Creating sweeps


def _git(repo_dir, *args) -> str:
    """Run a git command in `repo_dir` and return its stripped output."""
    import subprocess

    out = subprocess.run(
        ["git", "-C", str(repo_dir), *args], capture_output=True, text=True
    )
    return out.stdout.strip()


def _check_num_runs(sweep_config: dict, num_runs: int | None) -> int:
    """Return `num_runs`, or the grid size; raise if a grid disagrees."""
    grid_size = count_combinations(sweep_config["parameters"])
    if sweep_config.get("method") == "grid" and num_runs not in (None, grid_size):
        raise ValueError(f"num_runs={num_runs}, but the grid has {grid_size} runs.")
    return num_runs or grid_size


def launch_command(
    sweep_path: str,
    est_runs: int,
    needs_gpu: bool | None = None,
    runs_per_agent: int | None = None,
) -> str:
    """
    Build the ``launch_batch_slurm.sh`` command that starts agents for a sweep.

    Parameters
    ----------
    sweep_path : str
        Sweep path ``<entity>/<project>/<sweep_id>``.
    est_runs : int
        Runs in the sweep.
    needs_gpu : bool, optional
        Whether to submit to GPU nodes.
    runs_per_agent : int, optional
        Trials per agent job; see `create_sweep_interactively`.

    Returns
    -------
    str
        The shell command.
    """
    if runs_per_agent is not None and runs_per_agent < 1:
        raise ValueError(f"runs_per_agent must be positive, got {runs_per_agent}.")
    # wandb closes a grid only when an agent asks for one run too many
    num_jobs = est_runs // runs_per_agent + 1 if runs_per_agent else est_runs
    if num_jobs > MAX_QUEUED_JOBS:
        print(
            f"Warning: {num_jobs} jobs exceed the queue limit of {MAX_QUEUED_JOBS}."
            " Consider raising runs_per_agent."
        )
    launch = f'./launch_batch_slurm.sh "wandb agent {sweep_path}" {num_jobs}'
    if runs_per_agent:
        launch += f" --count {runs_per_agent}"
    if needs_gpu:
        launch += " --gpu"
    return launch


def create_sweep_interactively(
    sweep_config: dict,
    project: str | None = None,
    config_repo_dir=None,
    based_on_sweep: str | None = None,
    entity: str = WANDB_ENTITY,
    print_agent_command: bool = True,
    num_runs: int | None = None,
    needs_gpu: bool | None = None,
    runs_per_agent: int | None = None,
    sweep_dir: str = "sweeps",
    name: str | None = None,
    allow_dirty: bool | None = None,
    server: str | None = None,
    workspace: bool | None = None,
    **kwargs,
) -> str:
    """Create a wandb sweep, asking for confirmation and a sweep name.

    Every question whose answer is passed (not None) is skipped, so scripts
    and agents can create sweeps without a terminal.

    A description of the sweep is written to ``<sweep_dir>/<name>.md``.
    For more info on the config format, see the wandb documentation.

    Parameters
    ----------
    sweep_config : dict
        wandb sweep configuration.
    project : str, optional
        wandb project name.
    config_repo_dir : str or os.PathLike, optional
        Git repository that contains the code. If given, uncommitted changes
        are reported, the commit hash is logged and used as the default sweep
        name, and a ``sweep-<name>`` git tag is created.
    based_on_sweep : str, optional
        Sweep this one builds on, e.g. for pretrained models. Only logged.
    entity : str, optional
        wandb entity.
    print_agent_command : bool, optional
        Whether to print how to start agents for the new sweep, and add that
        command to the description.
    num_runs : int, optional
        Target number of runs, e.g. for random or bayes sweeps. By default
        the grid size from `count_combinations`; for grid sweeps it must
        equal that.
    needs_gpu : bool, optional
        Whether the sweep runs on GPU or CPU nodes. If not given, the user is
        asked to confirm.
    runs_per_agent : int, optional
        Trials each agent job runs before it exits (``wandb agent --count``).
        The launch command then starts ``est_runs // runs_per_agent + 1``
        jobs, so a spare slot lets wandb mark the sweep finished. By default
        each agent runs until the sweep is done, and one job is started per
        run.
    sweep_dir : str, optional
        Folder for the sweep's description, created if missing.
    name : str, optional
        Sweep name; ``""`` keeps the config's name. If not given, asked.
    allow_dirty : bool, optional
        Whether to create the sweep although `config_repo_dir` has
        uncommitted changes; False raises. If not given, asked.
    server : str, optional
        Server to start agents on right after creating the sweep; ``""``
        starts none. If not given, asked (default vsc5).
    workspace : bool, optional
        Whether to save a wandb workspace for the sweep with
        `workspaces.make_sweep_workspace`. If not given, asked.
    **kwargs
        Passed on to `wandb.sweep`.

    Returns
    -------
    str
        Sweep path ``<entity>/<project>/<sweep_id>``.
    int
        Estimated number of runs in the sweep.
    """
    import wandb

    pprint(sweep_config)
    est_runs = _check_num_runs(sweep_config, num_runs)
    swept = extract_keys_with_values(sweep_config["parameters"])

    print("Entity:", entity)
    print("Project:", project)
    print("Est. runs:", est_runs)
    for k, v in swept.items():
        if _is_swept(v):
            print(f"- {k}: {_format_values(v)}")
    if name is None:
        name = input(f'Enter custom sweep name ("{sweep_config.get("name", "")}"):  ')
    if needs_gpu is None:
        needs_gpu = input("Run on GPU? (y/n): ").lower() == "y"

    git_hash = None
    if config_repo_dir is not None:
        if _git(config_repo_dir, "status", "--porcelain"):
            print(
                f"Git repository at {os.path.abspath(config_repo_dir)} has uncommitted changes.\n"
                "Please commit or stash them before creating a sweep."
            )
            if allow_dirty is None:
                input("Press Enter to continue anyway, or Ctrl+C to abort.")
            elif not allow_dirty:
                raise RuntimeError("Uncommitted changes; pass allow_dirty=True to continue.")
        git_hash = _git(config_repo_dir, "rev-parse", "--short", "HEAD")
        print(f"Git hash for sweep: {git_hash}")

    name = name or sweep_config.get("name") or git_hash or "sweep"
    sweep_config["name"] = name

    sweep_id = wandb.sweep(sweep_config, project=project, entity=entity, **kwargs)
    sweep_path = f"{entity}/{project}/{sweep_id}"

    os.makedirs(sweep_dir, exist_ok=True)
    lines = [
        f"## Sweep {name} ({sweep_id})",
        "Created at: " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        f"Est. runs: {est_runs}",
        "",
        f"> ID:   {sweep_id}",
        "",
        "**Description**",
        *[f"- {k}: {_format_values(v)}" for k, v in swept.items()],
        "",
        "---",
        "",
    ]
    if git_hash is not None:
        _git(config_repo_dir, "tag", f"sweep-{name.replace(' ', '-')}")
        lines.append(f"Git hash: {git_hash}")
    if based_on_sweep is not None:
        lines.append(f"Based on sweep: {based_on_sweep}")
    lines.append(f"URL: https://wandb.ai/{entity}/{project}/sweeps/{sweep_id}")
    if workspace is None:
        workspace = input("Save a wandb workspace for the sweep? (Y/n): ").lower() != "n"
    if workspace:
        from jax_rl_util.util.workspaces import make_sweep_workspace

        try:
            lines.append(f"Workspace: {make_sweep_workspace(sweep_path).url}")
        except Exception as e:  # the sweep exists already, so still write its .md
            print(f"Workspace not saved: {e!r}")
    if print_agent_command:
        launch = launch_command(sweep_path, est_runs, needs_gpu, runs_per_agent)
        lines.append(f"Launch: {launch}")
        print(f"Created sweep {sweep_path}. Start an agent with:")
        print(launch)
    with open(os.path.join(sweep_dir, f"{name}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    if server is None:
        server = input(f"Start agents for sweep {sweep_path} on server now? (vsc5): ") or "vsc5"
    if server:
        print("Starting agents...")
        os.system(launch+f" --server {server}")
    return sweep_path, est_runs


def parse_sweep_args(args: list[str] | None = None) -> SweepConfig:
    """Parse `SweepConfig` from the command line.

    Unknown arguments are ignored, so scripts can add their own.

    Parameters
    ----------
    args : list[str], optional
        Arguments to parse, by default ``sys.argv[1:]``.

    Returns
    -------
    SweepConfig
        The parsed options.
    """
    parser = simple_parsing.ArgumentParser(
        add_option_string_dash_variants=DashVariant.UNDERSCORE_AND_DASH
    )
    parser.add_arguments(SweepConfig, "sweep")
    parsed, _ = parser.parse_known_args(args)
    return parsed.sweep


def create_sweep(
    sweep_config: dict,
    default: LoggableConfig | None = None,
    project: str | None = None,
    entity: str | None = None,
    config_repo_dir=".",
    based_on_sweep: str | None = None,
    print_agent_command: bool = True,
    num_runs: int | None = None,
    needs_gpu: bool | None = None,
    runs_per_agent: int | None = None,
    sweep_dir: str = "sweeps",
    name: str | None = None,
    allow_dirty: bool | None = None,
    server: str | None = None,
    workspace: bool | None = None,
) -> str:
    """Print or create a sweep, as chosen by the `SweepConfig` command line options.

    The project and entity are taken from the first that is set of: the
    ``--project``/``--entity`` options, the `project`/`entity` arguments,
    ``default.project_name``/``default.repo``. The entity falls back to
    `WANDB_ENTITY`.

    Parameters
    ----------
    sweep_config : dict
        The wandb sweep config, e.g. from `make_sweep_config`.
    default : LoggableConfig, optional
        Default run config, for the project and entity.
    project : str, optional
        wandb project.
    entity : str, optional
        wandb entity.
    config_repo_dir : str or os.PathLike, optional
        See `create_sweep_interactively`. By default the working directory.
    based_on_sweep : str, optional
        See `create_sweep_interactively`.
    print_agent_command : bool, optional
        See `create_sweep_interactively`.
    num_runs : int, optional
        See `create_sweep_interactively`.
    needs_gpu : bool, optional
        Whether to use a GPU for the sweep.
    runs_per_agent : int, optional
        See `create_sweep_interactively`; ``--runs_per_agent`` overrides it.
    sweep_dir : str, optional
        Folder for the sweep's description; ``--sweep_dir`` overrides it.
    name, allow_dirty, server, workspace : optional
        See `create_sweep_interactively`; the command line options of the
        same names override them.

    Returns
    -------
    str
        Sweep path ``<entity>/<project>/<sweep_id>``, or ``"dry-run"``.
    """
    options = parse_sweep_args()
    needs_gpu = needs_gpu if options.gpu is None else options.gpu
    if options.dry_run:
        pprint(sweep_config)
        est_runs = _check_num_runs(sweep_config, num_runs)
        print("Est. runs:", est_runs)
        runs_per_agent = options.runs_per_agent or runs_per_agent
        print(launch_command("<sweep_path>", est_runs, needs_gpu, runs_per_agent))
        return "dry-run"
    project = options.project or project or (default and default.project_name)
    entity = options.entity or entity or (default and default.repo) or WANDB_ENTITY
    sweep_path = create_sweep_interactively(
        sweep_config,
        project,
        config_repo_dir=config_repo_dir,
        based_on_sweep=based_on_sweep,
        entity=entity,
        print_agent_command=print_agent_command,
        num_runs=num_runs,
        needs_gpu=needs_gpu,
        runs_per_agent=options.runs_per_agent or runs_per_agent,
        sweep_dir=options.sweep_dir or sweep_dir,
        name=name if options.name is None else options.name,
        allow_dirty=allow_dirty if options.allow_dirty is None else options.allow_dirty,
        server=server if options.server is None else options.server,
        workspace=workspace if options.workspace is None else options.workspace,
    )
    return sweep_path


def is_trial_run() -> bool:
    """Check for and remove the ``--trial`` flag that `make_sweep_config` adds.

    Returns
    -------
    bool
        Whether the script was started by a sweep agent to run one trial.
    """
    if TRIAL_FLAG in sys.argv:
        sys.argv.remove(TRIAL_FLAG)
        return True
    return False


# Reading sweep results


def _model_artifacts(run, artifact_filter: Callable | None = None) -> list:
    """Return the model artifacts logged by `run` that pass `artifact_filter`."""
    return [
        a
        for a in run.logged_artifacts()
        if a.type == "model" and (artifact_filter is None or artifact_filter(a))
    ]


def get_all_models_for_sweep(
    sweep_path: str,
    filter_fn: Callable | None = None,
    artifact_filter: Callable | None = None,
) -> list[str]:
    """Get the last model of every run in a sweep.

    Parameters
    ----------
    sweep_path : str
        Path to the sweep in the format ``"entity/project/sweep_id"``.
    filter_fn : Callable, optional
        Takes a run and returns True if it should be included.
    artifact_filter : Callable, optional
        Takes a model artifact and returns True if it may be picked; the run's
        last such artifact is used. By default every model artifact.

    Returns
    -------
    list[str]
        Model artifact paths.
    """
    import tqdm
    import wandb

    models = []
    for run in tqdm.tqdm(wandb.Api().sweep(sweep_path).runs):
        artifacts = _model_artifacts(run, artifact_filter)
        if not artifacts:
            print(f"Run {run.name} has no model artifacts, skipping.")
            continue
        if filter_fn and not filter_fn(run):
            continue
        models.append(artifacts[-1].source_qualified_name)
    return models


def get_representative_models_for_sweep(
    sweep_path: str,
    select: str = "best",
    group_keys: str | list[str] = "model_name",
    metric_key: str = "eval_reward",
    filter_fn: Callable | None = None,
    artifact_filter: Callable | None = None,
    minimize: bool = False,
) -> list[str]:
    """Get one representative model per group of runs in a sweep.

    Parameters
    ----------
    sweep_path : str
        Path to the sweep in the format ``"entity/project/sweep_id"``.
    select : str, optional
        How to select the representative of each group: ``"best"``,
        ``"worst"`` or ``"median"``.
    group_keys : str or list[str], optional
        Key(s) to group by, looked up in the run's top-level config first,
        then in its ``policy_config``.
    metric_key : str, optional
        Summary metric used for selecting the representative.
    filter_fn : Callable, optional
        Takes a run and returns True if it should be included.
    artifact_filter : Callable, optional
        Takes a model artifact and returns True if it may be picked; the run's
        last such artifact is used. By default every model artifact.
    minimize : bool, optional
        Whether a lower `metric_key` is better, e.g. for a loss.

    Returns
    -------
    list[str]
        Model artifact paths, one per group.
    """
    import pandas as pd
    import tqdm
    import wandb

    if select not in ("best", "worst", "median"):
        raise ValueError(f"Unknown select: {select}")
    if isinstance(group_keys, str):
        group_keys = [group_keys]

    rows = []
    for run in tqdm.tqdm(wandb.Api().sweep(sweep_path).runs):
        artifacts = _model_artifacts(run, artifact_filter)
        if not artifacts:
            print(f"Run {run.name} has no model artifacts, skipping.")
            continue
        if filter_fn and not filter_fn(run):
            continue
        if metric_key not in run.summary:
            print(f"Run {run.name} has no {metric_key}, skipping.")
            continue
        cfg = run.load_full_data()["config"]
        group = tuple(
            cfg[key] if key in cfg else cfg.get("policy_config", {}).get(key)
            for key in group_keys
        )
        rows.append(
            {
                "group": group,
                metric_key: run.summary[metric_key],
                "model_path": artifacts[-1].source_qualified_name,
            }
        )
    if not rows:
        return []

    df = pd.DataFrame(rows)
    paths = []
    for _, runs in df.groupby("group", sort=False, dropna=False):
        metric = runs[metric_key]
        if select == "median":
            idx = metric.sub(metric.median()).abs().idxmin()
        elif (select == "best") != minimize:
            idx = metric.idxmax()
        else:
            idx = metric.idxmin()
        paths.append(runs.loc[idx, "model_path"])
    return paths
