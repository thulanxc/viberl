# Adding an RL algorithm variant to viberl

viberl's loss math lives in `src/viberl/training/losses.py` as pure functions.
Adding a variant (a new IS correction or a new flavor) is a four-step change.

## The four changes

### 1. Add the name to the `Literal`

Open `src/viberl/core/config.py`. If you're adding an IS correction
(applied to the ratio), extend `IsCorrection`; if you're adding a
flavor (how ratio+advantage become loss), extend `LossFlavor`. Bind
the name to a short literal string.

```python
# Before
IsCorrection = Literal["none", "tis"]
# After
IsCorrection = Literal["none", "tis", "topr"]
```

### 2. Write the pure function in `losses.py`

Put it next to the existing loss helpers. Cite the paper. Make the
signature take torch tensors in and return a torch tensor (or a modified
ratio tensor).

```python
def topr_ratio(
    ratio: "torch.Tensor",
    advantage: "torch.Tensor",
    positive_clip: float,
    negative_clip: float,
) -> "torch.Tensor":
    """Tapered Off-Policy REINFORCE ratio.

    Reference: Lyu et al., arxiv 2503.14286.
    ...
    """
    # pure math here
```

### 3. Dispatch in `unified_pg_loss`

Find the existing if/elif branches (one for IS correction, one for
flavor). Add your case. Fail loud with `ConfigError` for anything still
unimplemented — this keeps the error messages consistent.

```python
if config.is_correction == "none":
    effective_ratio = ratio
elif config.is_correction == "tis":
    effective_ratio = tis_ratio(ratio, config.tis_max_ratio)
elif config.is_correction == "topr":
    effective_ratio = topr_ratio(
        ratio, advantages_bt,
        config.topr_positive_clip,
        config.topr_negative_clip,
    )
else:
    raise ConfigError(...)
```

### 4. Add a numerical test in `tests/test_losses.py`

The tests for existing variants are hand-computed fixtures — two-three
entries with clear expected values. Mirror that. For your new variant:

```python
def test_topr_positive_advantage_clipped() -> None:
    ratio = torch.tensor([3.0, 1.0, 0.5])
    adv = torch.tensor([1.0, 1.0, 1.0])
    out = topr_ratio(ratio, adv, positive_clip=1.5, negative_clip=1.0)
    assert out.tolist() == pytest.approx([1.5, 1.0, 0.5])
```

The test is the executable spec for the variant. If it's not obvious
how to compute the expected value by hand, the implementation is probably
doing too much; simplify.

## Which variants are already in the roadmap

From the design docs and the design proposal, these
variants are called out as worth shipping:

- **TOPR** — tapered off-policy REINFORCE (Lyu et al., 2503.14286).
- **CISPO** — clipped IS policy optimization with stop-gradient.
- **Kimi15** — proprietary variant from the Kimi team.
- **OPSM** — off-policy sample masking (drop negative-advantage off-policy
  samples entirely).
- **DAPO** — decoupled clip + dynamic sampling + token-level PG +
  overlong reward shaping (NeMo-RL implements this in `algorithms/grpo.py`;
  worth reading for reference).

None of these are implemented in Phase 0. Adding any is a "follow the
four steps above" change.

## Common mistakes

- **Mutating the ratio tensor in place**. The downstream code expects the
  ratio to be readable after the IS-correction step (it's used for the
  `mean_ratio` metric). Return a new tensor; don't do `ratio.clamp_(...)`.
- **Forgetting to add a test**. A loss variant without a test is one that
  works by luck. The agent reading your PR should have a clear way to
  check that the variant still does what the paper says.
- **Silent fallbacks**. If a config asks for `flavor="myvariant"` and the
  dispatch in `unified_pg_loss` doesn't have a branch, raise `ConfigError`
  with a clear hint. Don't fall through to a default flavor.

## Where to look for reference implementations

- ROLL  has
  the richest IS toolkit across competitor frameworks: TIS, TOPR, CISPO,
  Kimi15 all live together there.
- NeMo-RL has DAPO and a clean unified `ClippedPGLossFn`.
- verl's `core_algos.py` is the traditional reference for PPO-family
  losses; we mirror its branch shape inside `unified_pg_loss`.

When adding a new loss variant, look at how these upstream projects
implement it first.
