"""Build wandb workspaces for sweeps with `wandb-workspaces`.

A sweep workspace is a saved view of the sweep's project that shows only the
sweep's runs, grouped by the parameters that tell its configurations apart
(e.g. the model), with the seeds averaged. It has:

- an *Overview* section with the sweep metric over time per group, a
  parallel coordinates plot of the swept parameters and a parameter
  importance panel,
- a *Hyperparameters* section with the final metric against each swept
  parameter,
- one section per metric prefix (``eval/``, ``loss/``, ...) with all metrics
  of that prefix, grouped like the overview.

Usage from the command line::

    python -m jax_rl_util.util.workspaces franzknut/RTRRL_2/qcay62zc
    python -m jax_rl_util.util.workspaces <sweep> --group-by rnn_config.model_name --dry-run

or from a ``make_*_sweep.py`` script, right after `create_sweep`::

    sweep_path = create_sweep(sweep_config, MyConfig())
    if sweep_path != "dry-run":
        make_sweep_workspace(sweep_path)

wandb and wandb-workspaces are imported lazily, since they are not
dependencies of jax_rl_util itself (``pip install wandb[workspaces]``).
"""

import dataclasses
from collections.abc import Sequence

import simple_parsing

SEED_NAMES = ("seed", "rng_seed", "random_seed")
DEFAULT_PREFIXES = ("eval", "loss", "env")
MAX_GROUP_VALUES = 8
DEFAULT_METRIC = "eval/rewards"  # Logged by RTRRL and ppo_rnn; grid sweeps have no metric


def swept_parameters(parameters: dict, parent_key: str = "") -> dict:
    """Collect the parameters of a sweep config that vary across runs.

    Nested ``{"parameters": {...}}`` blocks are flattened into dotted names,
    which match how wandb shows nested run configs (``Config("a.b")``).

    Parameters
    ----------
    parameters : dict
        The ``parameters`` entry of a wandb sweep config.
    parent_key : str, optional
        Dotted path of `parameters`, used as a prefix for the keys.

    Returns
    -------
    dict
        Maps dotted names to their list of ``values`` (for ``values`` with
        more than one entry) or to ``None`` (for distributions).
    """
    result = {}
    for k, v in parameters.items():
        key = f"{parent_key}.{k}" if parent_key else k
        if not isinstance(v, dict):
            continue
        if "values" in v:
            if len(v["values"]) > 1:
                result[key] = list(v["values"])
        elif "distribution" in v or ("min" in v and "max" in v):
            result[key] = None
        elif "parameters" in v:
            result.update(swept_parameters(v["parameters"], key))
        else:
            result.update(swept_parameters(v, key))
    return result


def _is_seed(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in SEED_NAMES


def _config_column(name: str) -> str:
    """Runs table column key of a dotted config name, e.g. ``config:a.value.b``."""
    top, *rest = name.split(".")
    return ".".join([f"config:{top}.value", *rest])


def _is_scalar_list(values) -> bool:
    return values is not None and all(isinstance(x, (str, int, float, bool)) for x in values)


def default_group_by(swept: dict) -> list[str]:
    """Choose the parameters to group runs by.

    Every swept parameter with at most `MAX_GROUP_VALUES` scalar values is a
    group key, except seeds, which are what the groups average over.

    Parameters
    ----------
    swept : dict
        Output of `swept_parameters`.

    Returns
    -------
    list[str]
        Dotted parameter names.
    """
    return [
        k
        for k, v in swept.items()
        if not _is_seed(k) and _is_scalar_list(v) and len(v) <= MAX_GROUP_VALUES
    ]


def build_sweep_workspace(
    entity: str,
    project: str,
    sweep_id: str,
    sweep_config: dict,
    name: str | None = None,
    metric: str | None = None,
    goal: str | None = None,
    group_by: Sequence[str] | None = None,
    prefixes: Sequence[str] = DEFAULT_PREFIXES,
    x_axis: str = "Step",
    smoothing: float = 0.0,
):
    """Build (without saving) a workspace for one sweep.

    Parameters
    ----------
    entity : str
        wandb entity of the sweep.
    project : str
        wandb project of the sweep.
    sweep_id : str
        Sweep id, e.g. ``"qcay62zc"``.
    sweep_config : dict
        The sweep's wandb config (``wandb.Api().sweep(path).config``).
    name : str, optional
        Name of the workspace. Defaults to the sweep's name, or its id.
    metric : str, optional
        Metric to rank runs by. Defaults to the sweep's metric, or
        `DEFAULT_METRIC` if the sweep has none (e.g. grid sweeps).
    goal : str, optional
        ``"maximize"`` or ``"minimize"``. Defaults to the sweep's goal.
    group_by : Sequence[str], optional
        Config keys to group runs by. Defaults to `default_group_by`. Pass
        an empty list to show every run on its own.
    prefixes : Sequence[str], optional
        Metric prefixes that get their own section, in order.
    x_axis : str, optional
        x-axis of all line plots, e.g. ``"Step"`` or a logged metric.
    smoothing : float, optional
        Exponential smoothing weight in [0, 1) for line plots.

    Returns
    -------
    wandb_workspaces.workspaces.Workspace
        The unsaved workspace.
    """
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws

    metric_cfg = sweep_config.get("metric", {})
    metric = metric or metric_cfg.get("name") or DEFAULT_METRIC
    goal = goal or metric_cfg.get("goal", "maximize")
    swept = swept_parameters(sweep_config.get("parameters", {}))
    group_by = default_group_by(swept) if group_by is None else list(group_by)
    tuned = [k for k in swept if not _is_seed(k) and (swept[k] is None or _is_scalar_list(swept[k]))]

    def lineplot(y, title=None, **kwargs):
        grouped = dict(groupby_aggfunc="mean", groupby_rangefunc="stderr") if group_by else {}
        smooth = dict(smoothing_type="exponential", smoothing_factor=smoothing) if smoothing else {}
        return wr.LinePlot(x=x_axis, y=y, title=title, **grouped, **smooth, **kwargs)

    overview = [lineplot([metric], title=metric)]
    if tuned:
        overview.append(
            wr.ParallelCoordinatesPlot(
                columns=[wr.ParallelCoordinatesPlotColumn(metric=wr.Config(k)) for k in tuned]
                + [wr.ParallelCoordinatesPlotColumn(metric=wr.SummaryMetric(metric))],
                title="Swept parameters",
            )
        )
        overview.append(wr.ParameterImportancePlot(with_respect_to=metric))

    sections = [
        ws.Section(
            name="Overview",
            panels=overview,
            is_open=True,
            pinned=True,
            layout_settings=ws.SectionLayoutSettings(columns=3, rows=1),
        )
    ]
    if tuned:
        sections.append(
            ws.Section(
                name="Hyperparameters",
                panels=[
                    wr.ScatterPlot(x=wr.Config(k), y=wr.SummaryMetric(metric), title=f"{metric} vs {k}")
                    for k in tuned
                ],
                is_open=True,
            )
        )
    for prefix in prefixes:
        sections.append(
            ws.Section(
                name=prefix,
                panels=[lineplot([], title=f"{prefix}/*", metric_regex=f"^{prefix}/.*")],
                is_open=prefix == prefixes[0],
            )
        )

    return ws.Workspace(
        entity=entity,
        project=project,
        name=name or sweep_config.get("name") or f"sweep {sweep_id}",
        sections=sections,
        settings=ws.WorkspaceSettings(
            x_axis=x_axis,
            smoothing_type="exponential" if smoothing else "none",
            smoothing_weight=int(round(100 * smoothing)),
            group_by_prefix="first",
            max_runs=50,
        ),
        runset_settings=ws.RunsetSettings(
            filters=[ws.Metric("Sweep") == sweep_id],
            groupby=[ws.Config(k) for k in group_by],
            order=[ws.Ordering(ws.Summary(metric), ascending=goal == "minimize")],
            pinned_columns=[_config_column(k) for k in tuned] + [f"summary:{metric}"],
        ),
    )


def make_sweep_workspace(sweep_path: str, save: bool = True, **kwargs):
    """Build a workspace for a sweep from its wandb config and save it.

    Parameters
    ----------
    sweep_path : str
        ``<entity>/<project>/<sweep_id>``.
    save : bool, optional
        Whether to save the workspace as a new view in the sweep's project.
    **kwargs
        Passed on to `build_sweep_workspace`.

    Returns
    -------
    wandb_workspaces.workspaces.Workspace
        The workspace; ``workspace.url`` links to it once saved.
    """
    import wandb

    entity, project, sweep_id = sweep_path.split("/")
    sweep = wandb.Api().sweep(sweep_path)
    workspace = build_sweep_workspace(entity, project, sweep_id, sweep.config, **kwargs)
    if save:
        workspace.save()
    return workspace


@dataclasses.dataclass
class WorkspaceArgs:
    """Command line options of ``python -m jax_rl_util.util.workspaces``."""

    sweep: str  # sweep path <entity>/<project>/<sweep_id>
    name: str | None = None  # workspace name, defaults to the sweep name
    metric: str | None = None  # defaults to the sweep metric, else eval/rewards
    group_by: list[str] | None = None  # config keys to group by; default: all small categorical params
    no_group: bool = False  # show every run on its own
    prefixes: list[str] = dataclasses.field(default_factory=lambda: list(DEFAULT_PREFIXES))
    x_axis: str = "Step"
    smoothing: float = 0.0
    dry_run: bool = False  # print the workspace instead of saving it


def main(argv: list[str] | None = None):
    """Create a sweep workspace from the command line."""
    args = simple_parsing.parse(WorkspaceArgs, args=argv)
    workspace = make_sweep_workspace(
        args.sweep,
        save=not args.dry_run,
        name=args.name,
        metric=args.metric,
        group_by=[] if args.no_group else args.group_by,
        prefixes=args.prefixes,
        x_axis=args.x_axis,
        smoothing=args.smoothing,
    )
    if args.dry_run:
        print(workspace)
    else:
        print(f"Saved workspace: {workspace.url}")


if __name__ == "__main__":
    main()
