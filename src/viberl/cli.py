"""
viberl.cli — the `viberl` command-line entry point.

Subcommands:
    viberl train <config.yaml>      — run a training loop (single process)
    viberl train-ray <config.yaml>  — run training across a Ray cluster
                                     (requires `pip install viberl[ray]` and
                                     ``ray.enabled=True`` in the config)
    viberl version                  — print version

The CLI loads the yaml, validates it (Pydantic's extra="forbid" means any
typo in a key name fails loudly here), and dispatches to the Trainer.

The CLI does NOT define its own training logic. The code path from CLI ->
Trainer.fit is identical to what you'd write in a Python script; the CLI
is just a wrapper.

This is Phase 0's entry point. Phase 1 can add `viberl eval` for rollout-
only runs, `viberl doctor` for environment checks, etc. None of that is
scaffolded yet — add it when it's needed, not speculatively.

Used by: humans; the `viberl` entry-point in pyproject.toml routes to `main`.
Uses: typer, viberl.core.config, viberl.trainer.
"""
from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path
from typing import Any

import typer

from viberl import __version__
from viberl.core.config import ViberlConfig

app = typer.Typer(add_completion=False, help="viberl — Agentic RL training framework")


@app.command()
def train(
    config_path: Path = typer.Argument(..., help="Path to an viberl yaml config."),  # noqa: B008 — typer idiom
    num_steps: int | None = typer.Option(
        None, "--num-steps", help="Override TrainingConfig.num_steps."
    ),
    agent_module: str | None = typer.Option(
        None, "--agent-module",
        help="Python module path containing the @agent function and the env factory. "
             "If omitted, the CLI uses the built-in default agent for the configured env. "
             "Format: 'module.path:function_name,module.path:env_factory'.",
    ),
) -> None:
    """Run a training loop from a yaml config.

    The config's `env.name` field selects the environment; the built-in
    agents are simple wrappers ("just ask the model"). For a real run you
    usually want to write your own @agent-decorated function in a script
    and point at it with --agent-module.

    Minimum smoke test (mock path, no GPU, no model download):
        viberl train examples/minimal_mock/config.yaml
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = ViberlConfig.from_yaml(config_path)
    if num_steps is not None:
        cfg = cfg.validated_update({"training": {"num_steps": num_steps}})

    agent_fn, env = _resolve_agent_and_env(cfg, agent_module)

    from viberl.trainer import Trainer
    Trainer(cfg).fit(agent_fn, env=env)


@app.command(name="train-ray")
def train_ray(
    config_path: Path = typer.Argument(..., help="Path to an viberl yaml config."),  # noqa: B008 — typer idiom
    num_steps: int | None = typer.Option(
        None, "--num-steps", help="Override TrainingConfig.num_steps."
    ),
    address: str | None = typer.Option(
        None, "--address",
        help="Ray cluster address. Default = start a local cluster on this "
             "machine. 'auto' = connect to an already-running cluster started "
             "with `ray start --head` (the standard multi-node pattern).",
    ),
    agent_module: str | None = typer.Option(
        None, "--agent-module",
        help="Python module path containing the @agent function and the env "
             "factory. Format: 'module.path:function_name,module.path:env_factory'. "
             "For Ray runs the env_factory is REQUIRED to be a no-arg callable "
             "(class or functools.partial), since each rollout actor builds "
             "its own env instance. If omitted, a built-in default agent + "
             "env factory is used based on cfg.env.name.",
    ),
) -> None:
    """Run training across a Ray cluster.

    Single-machine sanity check (CPU mock, no GPU, no real cluster):
        viberl train-ray examples/bfcl_ray/config.yaml

    Multi-node:
        # On the head node:
        ray start --head
        # On every other node:
        ray start --address=<head-ip>:6379
        # Then on the head node:
        viberl train-ray examples/bfcl_ray/config.yaml --address=auto
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = ViberlConfig.from_yaml(config_path)

    # Apply CLI overrides via ``validated_update`` so the cross-config
    # invariants re-fire (raw model_copy would silently produce e.g.
    # TP > num_gpus configurations).
    updates: dict[str, Any] = {}
    if num_steps is not None:
        updates["training"] = {"num_steps": num_steps}
    if address is not None or not cfg.ray.enabled:
        # Force ray.enabled=True if we got --address; CLI invocation of
        # train-ray always means "use Ray".
        ray_update: dict[str, Any] = {"enabled": True}
        if address is not None:
            ray_update["address"] = address
        updates["ray"] = ray_update
    if updates:
        cfg = cfg.validated_update(updates)

    agent_fn, env_factory = _resolve_agent_and_env_factory(cfg, agent_module)

    from viberl.distributed import RayTrainer
    RayTrainer(cfg).fit(agent_fn, env_factory=env_factory, num_steps=cfg.training.num_steps)


@app.command()
def version() -> None:
    """Print the installed viberl version."""
    typer.echo(__version__)


@app.command()
def doctor() -> None:
    """Check the local environment for viberl's runtime dependencies.

    Reports versions for:
      - python, torch (+ CUDA build / device count)
      - viberl
      - vllm, sglang, ray (each is optional — "missing" is not an error)
      - peft (LoRA), transformers, pydantic
    Exit code 0 if torch + transformers are importable; 1 otherwise.
    """
    import platform
    typer.echo(f"viberl: {__version__}")
    typer.echo(f"python: {platform.python_version()} ({platform.platform()})")

    def _ver(modname: str) -> str:
        try:
            mod = importlib.import_module(modname)
            return getattr(mod, "__version__", "(no __version__)")
        except Exception as exc:  # noqa: BLE001 — best-effort
            return f"(missing: {exc.__class__.__name__})"

    torch_status = _ver("torch")
    typer.echo(f"torch: {torch_status}")
    try:
        import torch as _t
        if _t.cuda.is_available():
            typer.echo(f"  cuda: build={_t.version.cuda} devices={_t.cuda.device_count()}")
        else:
            typer.echo("  cuda: not available (CPU-only torch)")
    except Exception:  # noqa: BLE001
        pass
    typer.echo(f"transformers: {_ver('transformers')}")
    typer.echo(f"pydantic: {_ver('pydantic')}")
    typer.echo(f"vllm: {_ver('vllm')}")
    typer.echo(f"sglang: {_ver('sglang')}")
    typer.echo(f"ray: {_ver('ray')}")
    typer.echo(f"peft: {_ver('peft')}")

    if "missing" in torch_status or "missing" in _ver("transformers"):
        typer.echo("\nFAIL: torch and transformers are mandatory.", err=True)
        raise typer.Exit(code=1)
    typer.echo("\nOK: minimal stack present.")


@app.command()
def eval(
    config_path: Path = typer.Argument(..., help="Path to an viberl yaml config."),  # noqa: B008,A002
    num_rollouts: int = typer.Option(32, "--num-rollouts"),
    agent_module: str | None = typer.Option(
        None, "--agent-module",
        help="Optional 'module:fn,module:factory' override; same form as `viberl train`.",
    ),
) -> None:
    """Run rollout-only evaluation against the val split.

    Builds the agent + env, runs ``num_rollouts`` greedy
    episodes (temperature=0), prints mean reward + pass@1. Does NOT
    train or write checkpoints; useful as a smoke test before / after
    a training run.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = ViberlConfig.from_yaml(config_path)
    cfg = cfg.model_copy(
        update={
            "rollout": cfg.rollout.model_copy(update={"temperature": 0.0}),
            "training": cfg.training.model_copy(update={
                "num_steps": 1,
                "eval_freq": 0,
            }),
        }
    )

    agent_fn, env = _resolve_agent_and_env(cfg, agent_module)

    from viberl.trainer import Trainer
    trainer = Trainer(cfg)
    # Build a Trainer just for its event loop wiring + InterceptingLLM,
    # but only use the validation path. Re-uses the same plumbing as
    # ``Trainer._validate``; this CLI exposes it without running fit().
    import asyncio
    trainer._loop, trainer._loop_thread = _start_loop_helper()
    try:
        cfg2 = trainer._config.model_copy(
            update={"training": cfg.training.model_copy(update={"num_eval_rollouts": num_rollouts})},
        )
        trainer._config = cfg2
        from viberl.trainer import _make_tokenizer
        meta_model = getattr(getattr(agent_fn, "viberl_agent_meta", None), "model", cfg.model.name)
        trainer._tokenizer = _make_tokenizer(meta_model, cfg.inference.engine)
        metrics = asyncio.run(trainer._validate(agent_fn, env))
    finally:
        from viberl.trainer import _stop_background_loop
        _stop_background_loop(trainer._loop, trainer._loop_thread)
    typer.echo(f"eval/mean_reward: {metrics['eval/mean_reward']:.4f}")
    typer.echo(f"eval/pass_at_1:   {metrics['eval/pass_at_1']:.4f}")
    typer.echo(f"eval/n:           {int(metrics['eval/n'])}")


def _start_loop_helper():
    from viberl.trainer import _start_background_loop
    return _start_background_loop()


# ---------------------------------------------------------------------------
# Agent / env resolution
# ---------------------------------------------------------------------------

def _resolve_agent_and_env(cfg: ViberlConfig, agent_module: str | None) -> tuple[Any, Any]:
    """Figure out which @agent function and which env to run.

    Two modes:

    1. `--agent-module <mod>:<fn>,<envmod>:<factory>`: load both from user modules.
    2. No `--agent-module`: use a built-in minimum-viable agent (one llm.chat
       call, return the content) and construct the env from `cfg.env`.

    Built-in envs:
        env.name="gsm8k"   -> GSM8KEnv(split=cfg.env.split, seed=cfg.env.seed)
        env.name="bfcl"    -> BFCLEnv(seed=cfg.env.seed)
        env.name="mock"    -> a no-op fixture env (for minimal_mock example)
    """
    if agent_module:
        return _load_from_module(agent_module)

    from viberl.agent import agent

    @agent(model=cfg.model.name)
    def default_agent(state, llm):
        return llm.chat(state.observation).content

    env = _make_builtin_env(cfg)
    return default_agent, env


def _load_from_module(spec: str) -> tuple[Any, Any]:
    """Parse 'mod.path:fn,envmod:factory' and import both."""
    try:
        agent_spec, env_spec = spec.split(",", 1)
    except ValueError:
        typer.echo(
            f"--agent-module must have the form 'agent_module:agent_fn,env_module:env_factory'. "
            f"Got: {spec!r}",
            err=True,
        )
        raise typer.Exit(code=2) from None

    agent_fn = _import_attr(agent_spec)
    env_factory = _import_attr(env_spec)
    env = env_factory()
    return agent_fn, env


def _import_attr(spec: str) -> Any:
    try:
        mod_name, attr_name = spec.split(":", 1)
    except ValueError:
        typer.echo(f"Bad --agent-module spec part {spec!r}; expected 'module.path:name'.", err=True)
        raise typer.Exit(code=2) from None
    mod = importlib.import_module(mod_name)
    try:
        return getattr(mod, attr_name)
    except AttributeError:
        typer.echo(f"Module {mod_name!r} has no attribute {attr_name!r}.", err=True)
        raise typer.Exit(code=2) from None


def _resolve_agent_and_env_factory(
    cfg: ViberlConfig, agent_module: str | None,
) -> tuple[Any, Any]:
    """Like ``_resolve_agent_and_env`` but returns ``(agent_fn, env_factory)``
    where ``env_factory`` is a no-arg callable that produces a fresh env.

    Used by the Ray runner: each rollout actor builds its own env via this
    factory, so we can't just pass an already-instantiated env (envs may
    hold dataset handles, sandboxes, etc., and cross-actor sharing would
    corrupt their state).
    """
    if agent_module:
        # User supplied 'agent_mod:fn,env_mod:factory'. The env_spec is
        # already a factory in that case (it's the second slot — a callable
        # that returns an env when invoked).
        try:
            agent_spec, env_spec = agent_module.split(",", 1)
        except ValueError:
            typer.echo(
                f"--agent-module must have the form 'agent_module:agent_fn,"
                f"env_module:env_factory'. Got: {agent_module!r}",
                err=True,
            )
            raise typer.Exit(code=2) from None
        agent_fn = _import_attr(agent_spec)
        env_factory = _import_attr(env_spec)
        if not callable(env_factory):
            typer.echo(
                f"env_factory {env_spec!r} is not callable. Pass a class or "
                f"a functools.partial that produces an Environment.",
                err=True,
            )
            raise typer.Exit(code=2)
        return agent_fn, env_factory

    from viberl.agent import agent

    @agent(model=cfg.model.name)
    def default_agent(state, llm):
        return llm.chat(state.observation).content

    # Bind cfg into a closure-free factory by snapshotting the relevant
    # fields. The factory must be picklable for Ray to ship it to actors;
    # closing over `cfg` directly would also be picklable since ViberlConfig
    # is frozen Pydantic, but a bare class/partial is cleanest.
    env_factory = _make_builtin_env_factory(cfg)
    return default_agent, env_factory


def _make_builtin_env_factory(cfg: ViberlConfig) -> Any:
    """Return a no-arg callable that produces the built-in env for cfg.env.name."""
    name = cfg.env.name
    seed = cfg.env.seed
    if name == "gsm8k":
        from functools import partial

        from viberl.env import GSM8KEnv
        use_fixture = bool(cfg.env.extra.get("use_fixture", False))
        return partial(GSM8KEnv, split=cfg.env.split, seed=seed, use_fixture=use_fixture)
    if name == "bfcl":
        from functools import partial

        from viberl.env import BFCLEnv
        return partial(BFCLEnv, seed=seed)
    if name == "mock":
        return _build_inline_mock_env
    raise ValueError(
        f"Unknown env.name={name!r}. Built-in envs: 'gsm8k', 'bfcl', 'mock'."
    )


def _make_builtin_env(cfg: ViberlConfig) -> Any:
    name = cfg.env.name
    seed = cfg.env.seed
    if name == "gsm8k":
        from viberl.env import GSM8KEnv
        use_fixture = bool(cfg.env.extra.get("use_fixture", False))
        return GSM8KEnv(split=cfg.env.split, seed=seed, use_fixture=use_fixture)
    if name == "bfcl":
        from viberl.env import BFCLEnv
        return BFCLEnv(seed=seed)
    if name == "mock":
        # A tiny fixture env used by minimal_mock — defined inline because
        # it has zero real content and would be noise if broken out.
        return _build_inline_mock_env()
    raise ValueError(
        f"Unknown env.name={name!r}. Built-in envs: 'gsm8k', 'bfcl', 'mock'. "
        f"For a custom env, pass --agent-module with 'envmod:factory' that "
        f"constructs your Environment subclass."
    )


def _build_inline_mock_env() -> Any:
    """A single-turn env that always says "say hi" and scores by content length.

    Used exclusively by examples/minimal_mock/. Placed here rather than as a
    separate file because it is a 15-line triviality and putting it in its
    own module would inflate the directory with uninteresting code.
    """
    from viberl.env.base import PromptState, SingleTurnEnv

    class _MockEnv(SingleTurnEnv):
        async def reset(self, seed: int | None = None) -> PromptState:
            return PromptState(
                observation="say hi",
                messages=[{"role": "user", "content": "say hi"}],
                tools=[],
                turn_index=0,
                max_turns=1,
                metadata={},
            )

        async def score(self, response: str, state: PromptState) -> float:
            return min(1.0, len(response) / 10.0)

    return _MockEnv()


def main() -> None:
    """Entry point for `viberl ...` (wired in pyproject.toml)."""
    app()


if __name__ == "__main__":
    sys.exit(app())
