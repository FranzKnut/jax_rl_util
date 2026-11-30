"""Util for creating optax optimizers."""

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from optax._src import base, wrappers

ALL_LR_DECAY_TYPES = [
    "cosine",
    "cosine_warmup",
    "cosine_restarts",
    "warmup",
    "exponential",
    "step",
    "delayed_warmup",
]


@dataclass(frozen=True)
class OptimizerConfig:
    """Class representing the parameters for an optimizer."""

    # fmt: off
    opt_name: str = "adam"                                      # opt_name (str): The name of the optimizer.
    learning_rate: float = 1e-3                                 # learning_rate (float): The learning rate for the optimizer.
    kwargs: dict = field(default_factory=dict, hash=False)      # kwargs (dict): Additional keyword arguments for the optimizer.
    lr_decay_type: str | None = None                            # decay_type (str): The type of decay for the learning rate.
    lr_kwargs: dict = field(default_factory=dict, hash=False)   # lr_kwargs (dict): Additional keyword arguments for the learning rate decay.
    reg_type: str | None = None                                 # reg_type (str): The type of weight regularization.
    weight_decay: float = 0.0                                   # weight_decay (float): The strenght of weight regularization.
    gradient_clip: float | None = None                          # gradient_clip (float): The value to clip the gradients.
    multi_step: int | None = None                               # multi_step (int): number of steps to accumulate.
    reduce_on_plateau: bool = False                             # reduce_on_plateau (bool): Reduce learning rate on plateau.
    # fmt: on


def make_optimizer(config: OptimizerConfig) -> optax.GradientTransformation:
    """Make optax optimizer.

    The decorator allows reading scheduled lr from the optimizer state.

    Parameters
    ----------
    config : OptimizerConfig, see OptimizerConfig dataclass.

    Returns
    -------
        optax optimizer
    """
    learning_rate = config.learning_rate
    weight_decay = config.weight_decay
    assert config.lr_decay_type in ALL_LR_DECAY_TYPES + [None], (
        f"lr_decay_type must be one of {ALL_LR_DECAY_TYPES} or None, but got {config.lr_decay_type}."
    )

    if config.lr_decay_type == "cosine":
        """Args:
            init_value: An initial value for the learning rate.
            decay_steps: Positive integer - the number of steps for which to apply
                the decay for.
            alpha: The minimum value of the multiplier used to adjust the
                learning rate. Defaults to 0.0.
            exponent:  The default decay is ``0.5 * (1 + cos(pi * t/T))``, where 
                ``t`` is the current timestep and ``T`` is the ``decay_steps``. The
                exponent modifies this to be ``(0.5 * (1 + cos(pi * t/T))) ** exponent``.
                Defaults to 1.0.

        """
        learning_rate = optax.cosine_decay_schedule(
            learning_rate,
            decay_steps=config.lr_kwargs["decay_steps"],
            alpha=config.lr_kwargs.get("end_multiplier", 0),
            exponent=config.lr_kwargs.get("exponent", 1.0),
        )
    elif config.lr_decay_type == "cosine_warmup":
        """Args:
            initial_multiplier: Scalar multiplier for the initial learning rate.
            end_multiplier: Scalar multiplier for the final learning rate.
            warmup_steps: Positive integer, the length of the linear warmup.
            decay_steps: Positive integer, the total length of the schedule. Note that
                this includes the warmup time, so the number of steps during which cosine
                annealing is applied is ``decay_steps - warmup_steps``.
        """
        learning_rate = optax.warmup_cosine_decay_schedule(
            init_value=learning_rate * config.lr_kwargs.get("initial_multiplier", 0),
            peak_value=learning_rate,
            end_value=learning_rate * config.lr_kwargs.get("end_multiplier", 0),
            decay_steps=config.lr_kwargs["decay_steps"],
            warmup_steps=config.lr_kwargs["warmup_steps"],
        )

    elif config.lr_decay_type == "cosine_restarts":
        """See above."""
        warmup_steps = config.lr_kwargs.get("warmup_steps", 0)
        decay_steps = config.lr_kwargs["decay_steps"]
        num_cycles = config.lr_kwargs["num_cycles"]
        learning_rate = optax.join_schedules(
            schedules=[
                optax.warmup_cosine_decay_schedule(
                    init_value=learning_rate
                    * config.lr_kwargs.get("initial_multiplier", 0),
                    peak_value=learning_rate
                    * config.lr_kwargs.get("max_lr_base", 1) ** i,
                    end_value=learning_rate * config.lr_kwargs.get("end_multiplier", 0),
                    warmup_steps=warmup_steps,
                    decay_steps=decay_steps,
                )
                for i in range(num_cycles)
            ],
            boundaries=np.cumsum([warmup_steps + decay_steps] * num_cycles),
        )

    elif config.lr_decay_type == "warmup":
        """Schedule with linear transition from ``init_value`` to ``end_value``.

        Args:
            init_value: initial value for the scalar to be annealed.
            end_value: end value of the scalar to be annealed.
            transition_steps: number of steps over which annealing takes place. The
                scalar starts changing at ``transition_begin`` steps and completes the
                transition by ``transition_begin + transition_steps`` steps. If
                ``transition_steps <= 0``, then the entire annealing process is disabled
                and the value is held fixed at ``init_value``.
            transition_begin: must be positive. After how many steps to start annealing
                (before this many steps the scalar value is held fixed at ``init_value``).

        Returns:
            schedule
            A function that maps step counts to values.
        """
        learning_rate = optax.linear_schedule(
            init_value=learning_rate * config.lr_kwargs.get("initial_multiplier", 0),
            end_value=learning_rate,
            transition_steps=config.lr_kwargs["warmup_steps"],
        )
    elif config.lr_decay_type == "delayed_warmup":
        """Schedule with a delayed warmup.

        Args:
            initial_multiplier: initial multiplier for the LR (default 0).
            warmup_steps: the number of steps to warm up the learning rate.
            delay_steps: the number of steps to delay the start of the learning rate.
        """
        learning_rate = optax.join_schedules(
            schedules=[
                optax.constant_schedule(
                    config.lr_kwargs.get("initial_multiplier", 0) * learning_rate,
                ),
                optax.linear_schedule(
                    init_value=learning_rate * config.lr_kwargs.get("initial_multiplier", 0),
                    end_value=learning_rate,
                    transition_steps=config.lr_kwargs["warmup_steps"],
                ),
            ],
            boundaries=[config.lr_kwargs["delay_steps"]],
        )
    elif config.lr_decay_type == "step":
        """Schedule with constant learning rate that starts after a certain number of steps.
    
            Args:
                initial_multiplier: initial multiplier for the LR (default 0).
                delay_steps: the number of steps to delay the start of the learning rate.
    
            Returns:
                schedule
                A function that maps step counts to values.
            """
        learning_rate = optax.join_schedules(
            schedules=[
                optax.constant_schedule(
                    config.lr_kwargs.get("initial_multiplier", 0) * learning_rate,
                ),
                optax.constant_schedule(learning_rate),
            ],
            boundaries=[config.lr_kwargs["delay_steps"]],
        )

    elif config.lr_decay_type == "exponential":
        """Args:
            init_value: the initial learning rate.
            transition_steps: must be positive. See optax docs for decay computation.
            decay_rate: must not be zero. The decay rate.
            transition_begin: must be positive. After how many steps to start annealing
                (before this many steps the scalar value is held fixed at `init_value`).
            staircase: if `True`, decay the values at discrete intervals.
            end_value: the value at which the exponential decay stops. When
                `decay_rate` < 1, `end_value` is treated as a lower bound, otherwise as
                an upper bound. Has no effect when `decay_rate` = 0.
        """
        learning_rate = optax.exponential_decay(
            learning_rate,
            config.lr_kwargs["transition_steps"],
            config.lr_kwargs["decay_rate"],
            config.lr_kwargs.get("warmup_steps", 0),
            config.lr_kwargs.get("staircase", False),
            config.lr_kwargs.get("end_value", None),
        )
    elif config.lr_decay_type is not None:
        print(f"WARNING: Decay type {config.lr_decay_type} unknown. Using no decay.")

    if weight_decay == "l2" and "adam" in config.opt_name:
        print(
            f"WARNING: Weight decay incorrect for {config.opt_name}, consider using adamw."
        )

    @optax.inject_hyperparams
    def _make_opt(learning_rate):
        if config.opt_name in CUSTOM_OPTIMIZERS:
            _opt = CUSTOM_OPTIMIZERS[config.opt_name]
        elif config.opt_name in dir(optax):
            _opt = getattr(optax, config.opt_name)
        elif config.opt_name in dir(optax.contrib):
            _opt = getattr(optax.contrib, config.opt_name)
        else:
            raise ValueError(f"Optimizer {config.opt_name} not found in optax.")

        reg_types = {
            "l2": optax.add_decayed_weights(weight_decay),
            "l1": add_decayed_weights_l1(weight_decay),
        }

        # Create optimizer from optax chain
        optimizer = optax.chain(
            # Weight decay
            reg_types.get(config.reg_type, optax.identity())
            if config.opt_name not in ["adamw"]
            else optax.identity(),  # , mask=decay_mask
            # Gradient clipping
            optax.clip_by_global_norm(config.gradient_clip)
            if config.gradient_clip
            else optax.identity(),
            # Optimizer
            _opt(learning_rate, **config.kwargs)
            if config.opt_name not in ["adamw"]
            else _opt(learning_rate, **config.kwargs, weight_decay=weight_decay),
            # Reduce on Plateau
            optax.contrib.reduce_on_plateau(
                patience=config.lr_kwargs.get("patience", 100),
                factor=config.lr_kwargs.get("factor", 0.9),
                min_scale=config.lr_kwargs.get("min_scale", 1e-3),
                accumulation_size=config.lr_kwargs.get("accumulation_size", 20),
                cooldown=config.lr_kwargs.get("cooldown", 100),
            )
            if config.reduce_on_plateau
            else optax.identity(),
        )
        if config.multi_step is not None and config.multi_step > 1:
            multi_steps = optax.MultiSteps(
                optimizer,
                every_k_schedule=config.multi_step,
                use_grad_mean=True,
            )
            optimizer = (
                base.GradientTransformationExtraArgs(
                    init=multi_steps.init,
                    update=multi_steps.update,
                )
                if config.reduce_on_plateau
                else multi_steps
            )
        return optimizer

    return _make_opt(learning_rate)


def scale_by_running_max(beta: float = 0.99995, eps: float = 1e-8) -> base.GradientTransformation:
    """Divide each coordinate of the update by its decaying running maximum.

    Parameters
    ----------
    beta : float
        Retained fraction of the running maximum per step, in [0, 1).
    eps : float
        Small constant for numerical stability.

    Returns
    -------
    transform : GradientTransformation
        Transformation with the running maximum ``v`` as state.

    Notes
    -----
    ``v ← max(beta * v, |u|)`` and ``u ← u / (v + eps)``, element-wise with ``v`` initialized
    to zero. Since ``v >= |u|``, every coordinate of the result has magnitude below 1.
    """

    def init_fn(params):
        return jax.tree.map(jnp.zeros_like, params)

    def update_fn(updates, state, params=None):
        del params
        v = jax.tree.map(lambda _v, u: jnp.maximum(beta * _v, jnp.abs(u)), state, updates)
        updates = jax.tree.map(lambda u, _v: u / (_v + eps), updates, v)
        return updates, v

    return base.GradientTransformation(init_fn, update_fn)


def streaming_optimizer(
    learning_rate, beta: float = 0.99995, eps: float = 1e-8, b1: float = 0.0
) -> base.GradientTransformation:
    """StreamingOptimizer of Elsayed et al. (2026, arXiv:2410.14606).

    Parameters
    ----------
    learning_rate : float or schedule
        Step size, which bounds the per-coordinate displacement.
    beta : float
        Retained fraction of the running maximum.
    eps : float
        Small constant for numerical stability.
    b1 : float
        Decay of the bias-corrected first moment. 0 gives the StreamingOptimizer,
        ``b1 > 0`` the BoundedOptimizer (Appendix A.4).

    Returns
    -------
    optimizer : GradientTransformation
        ``w ← w - lr * u / (v + eps)`` with ``v`` the decaying element-wise running max of ``|u|``.

    Notes
    -----
    For TD learning the increment ``u`` is the full update ``delta * z``, so pass the trace-weighted TD update, not the raw gradient.
    With ``b1 > 0``, ``u`` is replaced by its bias-corrected moving average, which the running max then normalizes,
    so the displacement stays below ``lr`` per coordinate.
    """
    return optax.chain(
        optax.ema(b1, debias=True) if b1 else optax.identity(),
        scale_by_running_max(beta, eps),
        optax.scale_by_learning_rate(learning_rate),
    )


CUSTOM_OPTIMIZERS = {"streaming": streaming_optimizer}


def add_decayed_weights_l1(
    weight_decay: float | jax.Array = 0.0,
    mask: Any | Callable[[base.Params], Any] | None = None,
) -> base.GradientTransformation:
    """Add the derivative of L1 loss of the params scaled by `weight_decay`.

    More precisely, this will add weight_decay *sign(p) for each entry p.

    Args:
      weight_decay: A scalar weight decay rate.
      mask: A tree with same structure as (or a prefix of) the params PyTree,
        or a Callable that returns such a pytree given the params/updates.
        The leaves should be booleans, `True` for leaves/subtrees you want to
        apply the transformation to, and `False` for those you want to skip.

    Returns:
      A `GradientTransformation` object.
    """

    def update_fn(updates, state, params):
        if params is None:
            raise ValueError(base.NO_PARAMS_MSG)
        updates = jax.tree.map(lambda g, p: g + weight_decay * jnp.sign(p), updates, params)
        return updates, state

    # If mask is not `None`, apply mask to the gradient transformation.
    # E.g. it is common to skip weight decay on bias units and batch stats.
    if mask is not None:
        return wrappers.masked(
            base.GradientTransformation(base.init_empty_state, update_fn), mask
        )
    return base.GradientTransformation(base.init_empty_state, update_fn)


def label_subtrees(params, subtrees):
    """Make Prefix subtree.

    Parameters
    ----------
    params : tree
        A nested dict of parameters.
    subtrees : list of subtree names
        List of subtree names to replace.

    Returns
    -------
    tree
        A subtree with the same structure as params,
        but with the name matching subtrees replaced by their name.
    """
    for k, v in params.items():
        if k in subtrees:
            return k
        else:
            return label_subtrees(v, subtrees)


def make_multi_transform(configs: dict, label_fn: callable = None):
    """Make optax multi_transform for given (nested) dict of configs.

    keys in configs should match subtrees in params.

    Parameters
    ----------
    configs : dict
        A nested dict of optimizer configs.
    label_fn : callable, optional
        A function that labels subtrees of the model parameter dict with keys of the configs dict.

    Returns
    -------
        optax optimizer
    """
    optimizers = {k: make_optimizer(v) for k, v in configs.items()}
    label_fn = label_fn or partial(label_subtrees, subtrees=list(configs.keys()))
    return optax.multi_transform(optimizers, label_fn)


def get_current_lrs(
    opt_state,
    opt_config: OptimizerConfig | None | dict[str, OptimizerConfig] = None,
    omit_static: bool = False,
):
    """Get current learning rate from optimizer state."""
    # Masking (e.g. for a frozen encoder) adds a state wrapper, but does
    # not change the learning rate of the wrapped optimizer.
    while isinstance(opt_state, optax.MaskedState):
        opt_state = opt_state.inner_state

    if omit_static and opt_config is None:
        print(
            "WARNING: omit_static is True, but no opt_config provided. Returning all learning rates."
        )

    lrs = {}
    if hasattr(opt_state, "inner_states"):
        _opt_config = opt_config
        for k, s in opt_state.inner_states.items():
            if isinstance(opt_config, dict):
                _opt_config = opt_config.get(k, None)
            # Determine if reduce_on_plateau is enabled for this subtree
            if _opt_config is None:
                _reduce_on_plateau = False
            else:
                _reduce_on_plateau = _opt_config.reduce_on_plateau

            # If omit_static is True and _opt_config is not None,
            # we skip the learning rate if it is zero or if no decay is applied
            if (
                not omit_static
                or _opt_config is None
                or (
                    _opt_config.learning_rate != 0
                    and (_opt_config.reduce_on_plateau or _opt_config.lr_decay_type)
                )
            ):
                # Get the learning rate for the subtree
                if hasattr(s.inner_state, "inner_states"):
                    reduce_on_plateau_lr = (
                        s.inner_state.inner_states["regular"].inner_state[3].scale
                        if _reduce_on_plateau
                        else 1
                    )
                    # HACK: we assume that the nested struture is always one created by make_optimizer_for_model
                    lrs["LR/" + k] = (
                        s.inner_state.inner_states["regular"].inner_state.hyperparams[
                            "learning_rate"
                        ]
                        * reduce_on_plateau_lr
                    )

                else:
                    reduce_on_plateau_lr = (
                        s.inner_state.inner_state[3].scale if _reduce_on_plateau else 1
                    )
                    lrs["LR/" + k] = (
                        s.inner_state.hyperparams["learning_rate"]
                        * reduce_on_plateau_lr
                    )
    else:
        _reduce_on_plateau = (
            False if opt_config is None else opt_config.reduce_on_plateau
        )
        inner_state = opt_state.inner_state
        if isinstance(inner_state, optax.MultiStepsState):
            inner_state = inner_state.inner_opt_state
        reduce_on_plateau_lr = inner_state[3].scale if _reduce_on_plateau else 1
        lrs["LR/learning_rate"] = (
            opt_state.hyperparams["learning_rate"] * reduce_on_plateau_lr
        )
    return lrs


def map_nested_fn(fn):
    """Recursively apply `fn` to the key-value pairs of a nested dict / pytree.

    We use this for some of the optax definitions below.
    """

    def map_fn(nested_dict):
        return {
            k: (map_fn(v) if hasattr(v, "keys") else fn(k, v))
            for k, v in nested_dict.items()
        }

    return map_fn


def make_optimizer_for_model(
    model_name: str, config=OptimizerConfig(), no_decay_lr_factor=1.0
):
    """Make optax optimizer for given model name and config."""
    if model_name is None:
        return make_optimizer(config)
    if "s5" in model_name:
        no_decay_params = ["B", "Lambda_re", "Lambda_im", "log_step", "norm"]
    elif "lru" in model_name:
        no_decay_params = ["B_re", "B_im", "nu_log", "theta_log", "gamma_log"]
    elif model_name in ["ctrnn", "rflo", "bptt"]:
        no_decay_params = ["tau"]
    else:
        return make_optimizer(config)

    print(
        "Making optimizer for", model_name, "model, no_decay_params:", no_decay_params
    )
    ssm_fn = map_nested_fn(
        lambda k, _: "no_decay"
        if k in no_decay_params
        else ("none" if k in [] else "regular")
    )
    return make_multi_transform(
        {
            "none": replace(config, learning_rate=0.0),
            "no_decay": replace(
                config,
                learning_rate=no_decay_lr_factor * config.learning_rate,
                weight_decay=0.0,
            ),
            "regular": config,
        },
        ssm_fn,
    )
