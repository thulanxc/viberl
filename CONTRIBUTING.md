# Contributing to viberl

Thanks for your interest! This file is short on purpose; the full picture lives in [`AGENTS.md`](AGENTS.md) (codebase shape + invariants) and [`experiences.md`](experiences.md) (operational lessons).

## Before you write code

1. **Read [`AGENTS.md`](AGENTS.md).** It explains what exists, what the code enforces at runtime, and the conventions we follow. Most "this looks weird" reactions are answered there.
2. **Read [`experiences.md`](experiences.md).** Real operational lessons from previous work. Saves time on "library X version Y has bug Z" rediscoveries.
3. If you're adding a feature that touches algorithms / inference engines / training backends / environments, please look at how the upstream frameworks (verl, slime, AReaL, NeMo-RL, …) handle the same problem before designing your version. Most of viberl's design decisions are direct ports or deliberate divergences from those projects.

## What to send

- **Bug fix**: smallest possible diff + a regression test under `tests/`. If the bug is non-obvious (race, off-by-one, numerical), explain the reproduction in the PR body.
- **New env / new loss / new backend**: follow the recipe in `docs/adding-{env,algorithm,backend}.md`. The codebase is intentionally registry-free — extend by adding a file, not by registering into a global table.
- **Doc / cleanup**: welcome. Just keep the "every claim must be checkable" rule; speculative knowledge in docs creates wrong lore that wastes the next reader's time.

## What we won't merge

- Hidden global state (module-level mutable singletons, registries that auto-discover plugins).
- Decorators that mutate class state at import time.
- Deep inheritance chains (the codebase max is two levels: `ToolEnv -> MultiTurnEnv -> Environment`).
- Code that only runs on a GPU. CPU mock paths are mandatory; GPU-only code goes behind `@pytest.mark.gpu`.
- Changes that break the bilingual-docs convention (every user-facing doc has both EN and 中文).
- "Helpful" refactors of audit-fixed code without reading the comment + research note that motivated the fix. Many of those comments cite specific verl/slime/AReaL bugs; reverting them re-introduces the bug.

## Test + lint

```bash
uv run pytest               # < 90 s on a laptop
uv run ruff check .
uv run ruff format .
uv run mypy src/viberl
```

CI is not yet wired; please run these locally before opening a PR.

## Filing issues

When reporting a bug, include:
- viberl version (`viberl version`) + Python version
- The exact YAML config (or a minimal one that reproduces)
- The first 50 lines of stderr/stdout
- Whether it's a CPU-only or GPU repro

Operational lessons (NCCL timeouts, vLLM version surprises, Ray quirks, etc.) belong in [`experiences.md`](experiences.md), not the issue tracker.
