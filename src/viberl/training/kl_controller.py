"""
viberl.training.kl_controller — KL coefficient controllers.

Two controllers, both with ``current_value`` and ``update(observed_kl, n_steps)``:

  - ``FixedKLController(coef)`` — never changes; ``update`` is a no-op.
    Use when ``LossConfig.kl_ctl_type == "fixed"`` (default).
  - ``AdaptiveKLController(initial_coef, target, horizon)`` — DeepSeek's
    PI controller (also used by verl, ROLL). On each call:

        e = observed_kl / target − 1                # signed error
        clipped_e = clip(e, −0.2, 0.2)              # 20% step ceiling
        coef *= 1 + clipped_e * n_steps / horizon

    Use when ``LossConfig.kl_ctl_type == "adaptive"``. Without a controller
    you have to hand-tune ``kl_coef`` to balance "doesn't drift" against
    "doesn't collapse"; the adaptive version sets the budget on its own.

The controller is stateful and lives on the ``Trainer`` (one per run); the
loss config exposes the initial knobs only. ``current_value`` is read on
each step and passed to ``unified_pg_loss`` as ``config.kl_coef``.

Used by: viberl.trainer (instantiates one of these per ``fit()``).
Uses: stdlib only.
"""
from __future__ import annotations

from typing import Protocol


class KLController(Protocol):
    """Stateful KL-coefficient controller. Read via ``current_value``,
    update once per training step via ``update``."""

    @property
    def current_value(self) -> float: ...

    def update(self, observed_kl: float, n_steps: int = 1) -> None: ...


class FixedKLController:
    """Never adapts. ``update`` is a no-op for symmetry with the adaptive case."""

    def __init__(self, coef: float) -> None:
        if coef < 0:
            raise ValueError(f"FixedKLController: coef={coef} must be ≥ 0.")
        self._coef = float(coef)

    @property
    def current_value(self) -> float:
        return self._coef

    def update(self, observed_kl: float, n_steps: int = 1) -> None:
        return


class AdaptiveKLController:
    """DeepSeek/PPO-paper PI controller for KL coefficient.

    Per training step:

        e = observed_kl / target − 1             # signed relative error
        clipped_e = clip(e, −0.2, 0.2)           # ≤ 20% change per step
        coef *= 1 + clipped_e * n_steps / horizon

    The clip prevents wild swings from a single noisy KL measurement.
    ``horizon`` controls how aggressive the response is — small horizon
    means coef snaps to target quickly but oscillates.

    Reference: Schulman et al., "Proximal Policy Optimization Algorithms"
    (2017) §5; Bai et al., "Constitutional AI" (2022) for the variant
    most papers actually use.
    """

    def __init__(self, initial_coef: float, target: float, horizon: int) -> None:
        if initial_coef < 0:
            raise ValueError(f"AdaptiveKLController: initial_coef={initial_coef} must be ≥ 0.")
        if target <= 0:
            raise ValueError(f"AdaptiveKLController: target={target} must be > 0.")
        if horizon <= 0:
            raise ValueError(f"AdaptiveKLController: horizon={horizon} must be > 0.")
        self._coef = float(initial_coef)
        self._target = float(target)
        self._horizon = int(horizon)

    @property
    def current_value(self) -> float:
        return self._coef

    # When initial_coef=0 the multiplicative update is stuck
    # at 0 forever. The natural starting point "let the controller
    # ramp up if needed" is therefore broken in the canonical PI
    # formulation. We floor the *update step* at a small positive
    # constant whenever current coef is 0 AND observed KL exceeds
    # target — escape velocity for the zero trap.
    _MIN_NONZERO_COEF: float = 1e-6

    def update(self, observed_kl: float, n_steps: int = 1) -> None:
        # NaN / inf guard. ``mean_kl`` can come back as NaN when every
        # sample in the batch was OPSM-dropped (mask sum 0 → metric is
        # explicitly NaN by losses.py contract). Without this guard,
        # ``coef *= 1 + NaN`` propagates into ``_coef`` permanently and
        # every subsequent loss is NaN. Skip the update on non-finite
        # observations — the previous coef stays in effect.
        import math
        if not math.isfinite(observed_kl):
            return
        # Clip relative error to avoid one bad step blowing up the coef.
        # ``target`` should be positive but we guard anyway: a target of
        # 0 would make ``rel_error`` infinite.
        if self._target <= 0:
            return
        rel_error = observed_kl / self._target - 1.0
        clipped = max(-0.2, min(0.2, rel_error))
        if self._coef == 0.0 and observed_kl > self._target:
            # Escape velocity: bootstrap to MIN so the multiplicative
            # update has something to work with.
            self._coef = self._MIN_NONZERO_COEF
        self._coef *= 1.0 + clipped * n_steps / self._horizon
        # Defensive: never go negative (would flip the gradient sign).
        if self._coef < 0:
            self._coef = 0.0


def make_kl_controller(
    kl_ctl_type: str,
    kl_coef: float,
    kl_target: float,
    kl_horizon: int,
) -> KLController:
    """Factory matching ``LossConfig.kl_ctl_type``."""
    if kl_ctl_type == "fixed":
        return FixedKLController(kl_coef)
    if kl_ctl_type == "adaptive":
        return AdaptiveKLController(kl_coef, kl_target, kl_horizon)
    raise ValueError(
        f"make_kl_controller: unknown kl_ctl_type={kl_ctl_type!r}. "
        f"Supported: 'fixed', 'adaptive'."
    )
