"""
viberl.observability.logger — structured logging for training runs.

A `JsonlLogger` writes one JSON object per line to
``<output_dir>/<run_name>/metrics.jsonl``, optionally echoes summarised
progress to stdout, and forwards to Weights & Biases (default on).

Why JSONL as primary output:
- It's a grep-able, ``jq``-friendly, language-agnostic format.
- Each line is a complete event, so a crashed run leaves behind every
  event up to the crash (no streaming headers to corrupt).
- A future agent can ``grep buffer/staleness`` and see the trajectory
  of staleness across training without any special tooling.

W&B is **default on**. The integration is the only place in viberl
that imports ``wandb``; every metric flows through this single class
(verl's "single owner" pattern, AReaL's "rank-0 gate" concurrency
story, slime's "define_metric for multiple step axes" pattern).

Key features:
- **Single owner**: only one process per training run touches W&B.
  Multi-rank torchrun is gated by ``torch.distributed`` rank == 0.
- **Lazy + safe**: ``wandb`` is imported lazily; failure (not
  installed, not logged in, no network) drops back to JSONL with a
  single warning instead of crashing training.
- **Resume-safe**: deterministic run id ``f"{run_name}_{suffix}"`` plus
  ``resume="allow"``; ``_last_logged_step`` is monotonic to defend
  against duplicate steps after a checkpoint reload (AReaL pattern).
- **Config logging**: full ``ViberlConfig.model_dump()`` is sent to
  ``wandb.init(config=...)`` so every hyperparameter shows in the UI;
  secret-looking fields (``wandb_api_key``, anything ending ``_token``
  / ``_key``) are redacted before send.
- **Git provenance**: commit/branch/dirty spliced into the W&B config
  block (AReaL pattern; the single most useful field on the dashboard
  for "which code produced this run").
- **Defined metric axes**: ``train/*``, ``rollout/*``, ``eval/*`` each
  bind to their own step metric so the W&B UI can chart them on
  independent x-axes (slime pattern).
- **Generations table**: ``log_generations(step, samples)`` builds an
  accumulating ``wandb.Table`` under the ``val/generations`` key (verl
  pattern, with the wandb#2981 workaround — fresh table each call,
  rows copied from the prior table's ``.data``).
- **Internal-key filtering**: keys ending in ``__count`` are stripped
  before send to avoid cluttering the dashboard with weighted-average
  denominators (AReaL pattern).

Used by: trainer.
Uses: stdlib json/pathlib, wandb (lazy), torch.distributed (lazy).
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from viberl.core.config import ObservabilityConfig

logger = logging.getLogger(__name__)


# Field names whose VALUES should not be sent to W&B's config block.
# We do prefix/suffix matching so e.g. ``hf_token`` and ``wandb_api_key``
# both get caught.
_SECRET_KEY_SUFFIXES = ("_key", "_token", "_secret", "_password")
_SECRET_KEY_NAMES = (
    "wandb_api_key", "hf_token", "huggingface_token", "openai_api_key",
    "anthropic_api_key", "wandb_key",
)


class JsonlLogger:
    """Writes per-step metrics to ``<output_dir>/<run_name>/metrics.jsonl``.

    Lifecycle:

        log = JsonlLogger(config)
        log.start(run_config=cfg.model_dump())   # cfg is the full ViberlConfig
        for step in range(N):
            log.log(step, {"policy_loss": 0.12, "buffer/size": 42.0})
            log.log_generations(step, samples)   # optional
        log.close()

    Concurrency: single-writer. In a multi-rank torchrun, only rank 0
    actually performs I/O — every other rank's ``start``/``log``/
    ``close`` is a no-op (matches AReaL's ``StatsLogger`` rank gate).
    The rank check is lazy (looks up ``torch.distributed`` only if
    initialized), so single-process runs are unaffected.

    Failure policy: if writing fails (disk full, permission denied), the
    logger swallows the exception and logs a warning — observability
    must never crash a real training run. Running out of disk surfaces
    via "no new lines in metrics.jsonl" which is easy to diagnose.
    """

    def __init__(self, config: ObservabilityConfig, console: bool = True) -> None:
        self._config = config
        self._run_dir = Path(config.output_dir) / config.run_name
        self._metrics_path = self._run_dir / "metrics.jsonl"
        self._gen_path = self._run_dir / "generations.jsonl"
        self._console = console
        self._started = False
        self._fh: Any = None
        self._gen_fh: Any = None
        self._wandb: Any = None  # the wandb module after a successful init
        self._wandb_run: Any = None  # the wandb run object
        # Monotonic step guard for W&B (AReaL pattern). wandb requires
        # ``step=`` to be non-decreasing; a recovered run that replays a
        # logged step would otherwise silently drop everything past it.
        self._last_logged_step: int = -1
        # Accumulating Table for ``val/generations`` (verl pattern).
        # Stored as plain rows; we rebuild a wandb.Table each commit
        # because of upstream wandb#2981 (Tables become read-only after
        # the first ``wandb.log``).
        self._gen_rows: list[list[Any]] = []
        self._gen_columns: list[str] = ["step", "prompt", "response", "reward", "version"]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, run_config: dict[str, Any] | None = None) -> None:
        """Create the run directory, open files, init W&B.

        Args:
            run_config: optional config dict to send to W&B as
                ``wandb.init(config=...)``. The trainer typically passes
                ``ViberlConfig.model_dump()`` here so every parameter
                shows up in the W&B UI. Secret-looking keys (``*_key``,
                ``*_token``, …) are redacted before send.
        """
        if not self._is_logging_rank():
            # Other ranks: no-op. Set ``_started`` so subsequent ``log``
            # / ``close`` calls cleanly short-circuit.
            self._started = True
            return

        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._fh = self._metrics_path.open("a", encoding="utf-8")
        if self._config.dump_generations:
            self._gen_fh = self._gen_path.open("a", encoding="utf-8")
        self._started = True

        if self._config.wandb_enabled:
            self._init_wandb(run_config or {})

        if self._console:
            print(f"[viberl] metrics → {self._metrics_path}")
            if self._wandb_run is not None:
                # wandb.run.url exists for online mode; for offline mode
                # the SDK still gives us the local sync directory.
                ref = getattr(self._wandb_run, "url", None) or "local mode"
                print(f"[viberl] wandb → {ref}")

    def log(self, step: int, metrics: dict[str, float]) -> None:
        """Record one step of metrics.

        ``step`` is the integer step count; recorded in every JSONL line
        and used as the W&B step axis. Keys ending ``__count`` are
        filtered before being sent to W&B (internal weighted-average
        denominators, AReaL pattern).
        """
        if not self._started or not self._is_logging_rank():
            return

        record = {
            "step": step,
            "timestamp": time.time(),
            **{k: float(v) for k, v in metrics.items()},
        }
        try:
            self._fh.write(json.dumps(record) + "\n")
            self._fh.flush()
        except OSError as exc:
            logger.warning("JsonlLogger: failed to write metrics line: %s", exc)

        if self._console and step % max(1, self._config.log_every_n_steps) == 0:
            self._print_console_line(step, metrics)

        if self._wandb_run is not None:
            self._wandb_log(step, metrics)

    def log_generations(
        self,
        step: int,
        samples: list[dict[str, Any]],
    ) -> None:
        """Append rows to the ``val/generations`` ``wandb.Table``.

        Each ``sample`` is expected to have ``prompt``, ``response``,
        ``reward``, ``version`` keys. Missing keys are filled with
        empty strings / 0. No-op when ``wandb_log_generations`` is
        false or W&B isn't active.

        Verl pattern (``utils/tracking.py:414-441``): we rebuild the
        ``wandb.Table`` each call from accumulated rows because of
        upstream wandb#2981 (Tables become read-only after the first
        ``wandb.log``).
        """
        if not self._started or not self._is_logging_rank():
            return
        if not self._config.wandb_log_generations or self._wandb_run is None:
            return
        n = max(1, int(self._config.wandb_log_generations_n))
        for s in samples[:n]:
            self._gen_rows.append([
                step,
                str(s.get("prompt", ""))[:2000],
                str(s.get("response", ""))[:2000],
                float(s.get("reward", 0.0)),
                str(s.get("version", "")),
            ])
        try:
            new_table = self._wandb.Table(
                columns=self._gen_columns,
                data=list(self._gen_rows),
            )
            self._wandb_run.log({"val/generations": new_table}, step=step)
        except Exception as exc:  # noqa: BLE001 — wandb log is best-effort
            logger.warning("JsonlLogger: wandb log_generations failed: %s", exc)

    def log_generation(self, record: dict[str, Any]) -> None:
        """Append one rollout (prompt/response/reward) line to the
        on-disk ``generations.jsonl`` sidecar.

        Independent of the W&B Table pathway. No-op when
        ``ObservabilityConfig.dump_generations`` is False.
        """
        if not self._is_logging_rank() or self._gen_fh is None:
            return
        try:
            self._gen_fh.write(
                json.dumps(record, ensure_ascii=False, default=str) + "\n"
            )
            self._gen_fh.flush()
        except OSError as exc:
            logger.warning("JsonlLogger: failed to write generation line: %s", exc)

    def close(self) -> None:
        if not self._is_logging_rank():
            self._started = False
            return
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
        if self._gen_fh is not None:
            try:
                self._gen_fh.close()
            except OSError:
                pass
            self._gen_fh = None
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish()
            except Exception as exc:  # noqa: BLE001
                logger.warning("JsonlLogger: wandb.finish() failed: %s", exc)
            self._wandb_run = None
            self._wandb = None
        self._started = False

    # Resume support: persist + restore the monotonic-step counter.
    def state_dict(self) -> dict[str, Any]:
        return {"last_logged_step": self._last_logged_step}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._last_logged_step = int(state.get("last_logged_step", -1))

    # Context-manager sugar
    def __enter__(self) -> JsonlLogger:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _is_logging_rank(self) -> bool:
        """True iff this process should perform observability I/O.

        Rank 0 of ``torch.distributed`` if initialized, else always
        True (single-process runs). Matches AReaL's
        ``StatsLogger.init/commit/close`` rank gate.
        """
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                return dist.get_rank() == 0
        except ImportError:
            pass
        return True

    def _init_wandb(self, run_config: dict[str, Any]) -> None:
        """Initialize W&B with deterministic id, full config, git info.

        Failure modes (wandb missing, login missing, network down,
        ``mode="disabled"``) all degrade to JSONL-only with a single
        warning. We never raise out of this method.
        """
        if self._config.wandb_mode == "disabled":
            # Treat ``disabled`` as fully off — skip the init call so we
            # don't pay the side effects of a wandb.run object that
            # turns every log into a no-op. Slime's pattern at
            # ``wandb_utils.py:92-93``.
            logger.info("JsonlLogger: wandb_mode='disabled' — wandb path skipped.")
            return
        try:
            import wandb  # type: ignore[import-untyped]
        except ImportError:
            logger.warning(
                "JsonlLogger: wandb not installed; falling back to JSONL-only. "
                "`pip install wandb` (or set ObservabilityConfig.wandb_enabled=False) "
                "to silence this warning."
            )
            return

        # Build the config payload the W&B UI will display.
        clean_cfg = _redact_secrets(run_config)
        clean_cfg["_viberl_version"] = _get_version_info()

        # Deterministic run id — the same (run_name, suffix) pair always
        # resolves to the same wandb run, so ``resume="allow"`` makes a
        # restart reattach to the existing dashboard. AReaL pattern at
        # ``stats_logger.py:76``.
        run_id = f"{self._config.run_name}_{self._config.wandb_id_suffix}"
        # wandb's id field has a max length and disallows certain chars;
        # sanitize to a safe ascii subset.
        run_id = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in run_id)[:64]

        try:
            self._wandb_run = wandb.init(
                project=self._config.wandb_project,
                name=self._config.wandb_name or self._config.run_name,
                entity=self._config.wandb_entity,
                group=self._config.wandb_group,
                tags=list(self._config.wandb_tags) or None,
                notes=self._config.wandb_notes or None,
                mode=self._config.wandb_mode,
                id=run_id,
                resume="allow",
                dir=str(self._run_dir),
                config=clean_cfg,
            )
            self._wandb = wandb
            self._define_metric_axes()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "JsonlLogger: wandb.init failed (%s); falling back to JSONL-only. "
                "Common causes: ``wandb login`` missing, ``WANDB_API_KEY`` unset, "
                "no network access, or wandb-server unreachable. Set "
                "``wandb_mode='offline'`` to write a syncable local copy, or "
                "``wandb_enabled=False`` to silence the warning.", exc,
            )
            self._wandb_run = None
            self._wandb = None

    def _define_metric_axes(self) -> None:
        """Bind each metric namespace to its own step axis (slime pattern).

        viberl emits four families of metrics, each with its own
        natural cadence:
            - ``train/...``     — once per optimizer step
            - ``rollout/...``   — once per rollout collection
            - ``eval/...``      — once per ``eval_freq`` block
            - ``buffer/...``    — alongside training step
            - ``timeperf/...`` — alongside training step
        We use the global ``step`` argument to ``wandb.log`` as the
        primary axis; ``define_metric`` is a hint for the W&B UI to
        group dashboards correctly. Failure here is harmless — older
        wandb without ``define_metric`` falls back to the default axis.
        """
        if self._wandb is None:
            return
        try:
            self._wandb.define_metric("train/step")
            self._wandb.define_metric("rollout/step")
            self._wandb.define_metric("eval/step")
            self._wandb.define_metric("train/*", step_metric="train/step")
            self._wandb.define_metric("rollout/*", step_metric="rollout/step")
            self._wandb.define_metric("eval/*", step_metric="eval/step")
        except Exception:  # noqa: BLE001
            pass

    def _wandb_log(self, step: int, metrics: dict[str, float]) -> None:
        """Send filtered metrics to W&B with a monotonic-step guard.

        Filters out keys ending ``__count`` (internal weighted-average
        denominators per AReaL convention). Wraps the W&B call in
        try/except so a transient log failure doesn't crash training.
        """
        # Strip internal accounting keys before send (AReaL pattern at
        # ``stats_logger.py:148``).
        clean = {
            k: float(v)
            for k, v in metrics.items()
            if not k.endswith("__count")
        }
        # Monotonic step (AReaL pattern at ``stats_logger.py:145``).
        # wandb errors when ``step`` is not strictly increasing; defends
        # against the case where a recovered run replays a previously
        # logged step.
        log_step = max(int(step), self._last_logged_step + 1)
        self._last_logged_step = log_step
        try:
            self._wandb_run.log(clean, step=log_step)
        except Exception as exc:  # noqa: BLE001
            logger.warning("JsonlLogger: wandb.log failed: %s", exc)

    def _print_console_line(self, step: int, metrics: dict[str, float]) -> None:
        """Terse single-line progress print for human-watched runs."""
        pieces = [f"step={step}"]
        for key in (
            "policy_loss", "mean_advantage", "mean_ratio",
            "buffer/size", "buffer/mean_reward",
        ):
            if key in metrics:
                pieces.append(f"{key}={metrics[key]:.3f}")
        print("[viberl] " + " | ".join(pieces))


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _redact_secrets(cfg: dict[str, Any]) -> dict[str, Any]:
    """Recursively replace secret-looking values with a placeholder.

    Slime explicitly noted (``wandb_utils.py:139``) that logging the
    full args namespace can leak ``wandb_key``-style fields into the
    W&B config UI. We avoid that by walking the dict tree and
    redacting anything whose key matches our suffix / name list.
    """
    if isinstance(cfg, dict):
        out: dict[str, Any] = {}
        for k, v in cfg.items():
            if _is_secret_key(k):
                out[k] = "<redacted>"
            else:
                out[k] = _redact_secrets(v)
        return out
    if isinstance(cfg, list):
        return [_redact_secrets(x) for x in cfg]  # type: ignore[return-value]
    return cfg


def _is_secret_key(name: str) -> bool:
    lname = name.lower()
    if lname in _SECRET_KEY_NAMES:
        return True
    return any(lname.endswith(suf) for suf in _SECRET_KEY_SUFFIXES)


def _get_version_info() -> dict[str, str]:
    """Capture git commit + dirty + viberl version for the W&B config block.

    AReaL pattern at ``stats_logger.py:55-61``. Run from the package
    root via subprocess.run; failures are absorbed (returns just
    ``{"viberl": __version__}``). The single most useful field on
    the dashboard for "which code produced this run".
    """
    info: dict[str, str] = {}
    try:
        from viberl import __version__
        info["viberl"] = __version__
    except Exception:  # noqa: BLE001
        info["viberl"] = "unknown"
    try:
        import subprocess
        cwd = Path(__file__).resolve().parents[3]  # repo root
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=2,
        )
        if commit.returncode == 0:
            info["git_commit"] = commit.stdout.strip()
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=2,
        )
        if branch.returncode == 0:
            info["git_branch"] = branch.stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd, capture_output=True, text=True, timeout=2,
        )
        if dirty.returncode == 0:
            info["git_dirty"] = "true" if dirty.stdout.strip() else "false"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        # Not a git repo, no git binary, or it hung — none of these
        # should block training. Just skip.
        pass
    # Pick up SLURM/JOB env vars when present (operator convention).
    for env_key in ("SLURM_JOB_ID", "JOB_ID", "RUN_ID"):
        v = os.environ.get(env_key)
        if v:
            info[env_key] = v
    return info
