# Task 4 Lane 1 to Lane 2 Handoff

Status: Lane 1 is complete at commit `342f3ca`.
The owned module is `project_code/encoder/similarity_region/batch.py`.
The behavioral specification is `tests/test_batch_region.py` with 15 tests.
Lane 1 stops at this seam.
Lane 2 owns `project_code/main.py`, `project_code/eval.py`, and all training logic.

## 1. The Seam

Import only these public names from `project_code.encoder.similarity_region.batch`:

```python
from project_code.encoder.similarity_region.batch import (
    BatchRegion,
    build_batch_region,
    project_to_region,
)
```

Exact signatures:

```python
def build_batch_region(
    formula: Formula | str,
    X: torch.Tensor,                      # float32 [B, N]
    continuous_features: Sequence[int],
    categorical_features: Sequence[Sequence[int]],
) -> BatchRegion: ...

def project_to_region(
    x_cand: torch.Tensor,                 # float32 [B, K, N]
    region: BatchRegion,
    snap_categoricals: bool = False,
) -> torch.Tensor:                        # float32 [B, K, N]
```

`BatchRegion` fields:

| Field | Shape / type | Meaning |
|---|---|---|
| `x_orig` | `float32 [B, N]` | Reference individual for each batch row. |
| `x_lb` | `float32 [B, K, N]` | Lower bound per sample and branch. |
| `x_ub` | `float32 [B, K, N]` | Upper bound per sample and branch. |
| `feasible` | `bool [B, K]` | Branch is non-empty and intersects every active norm budget. |
| `free_cat_blocks` | `tuple[K]` of `tuple[int, ...]` tuples | Free categorical blocks per branch. |
| `budgets` | `tuple[K]` of `tuple[NormBudget, ...]` | Active `L1` and `L2` budgets per branch. |

`NormBudget` has fields `indices`, `epsilon`, `p`, and `guards`.
`p` is `1.0` or `2.0`.
`BatchRegion.__getitem__` slices the batch dimension.
It keeps `free_cat_blocks` and `budgets` shared across the batch.

## 2. Interface Agreements

Lane 2 must honor these rules.

- **R1, region scope**: Build the region from the same `X` that you attack.
  `build_batch_region` is independent of network weights.
  You may precompute the training region once and slice it with `region[indices]`.
- **R2, dtype**: Pass `X` as `torch.float32`.
  The bounds inherit the dtype and device of `X`.
- **R3, margins**: `x_lb` and `x_ub` already include the `1e-5` inward nudge for strict `<` and `>`.
  Never add another epsilon or margin.
- **R4, feasibility**: `feasible[b, k]` is authoritative.
  Mask infeasible branches during branch selection.
  Never select an infeasible branch.
- **R5, infeasible sanitization**: For `feasible[b, k] == False`, `x_lb[b, k] == x_ub[b, k] == x_orig[b]`.
  Any call to `project_to_region` returns `x_orig[b]` for that branch.
- **R6, projector shape**: `x_cand` must have shape `[B, K, N]` and match the row order of `region.x_orig`.
  The projector does not select branches.
- **R7, relaxed output**: `snap_categoricals=False` is for PGD iterates only.
  These outputs can hold fractional categorical values.
  Never score them, never report them as adversarial examples.
- **R8, scored output**: `snap_categoricals=True` is required for validation and final adversarial accuracy.
  Only these outputs are valid model inputs.
- **R9, no second clamp**: Do not plain-clamp the output of `project_to_region` when a branch has `budgets`.
  The projector already enforces box and norm together.
  A second clamp can push a point back outside the norm ball.
- **R10, branch choice**: Attack all `K` branches.
  Score every feasible branch.
  Return the highest-loss feasible candidate as `float32 [B, N]`.

Required branch selection logic:

```python
losses = per_branch_losses(candidates_snapped)          # [B, K]
losses = losses.masked_fill(~region.feasible, -math.inf)
k_best = losses.argmax(dim=1)                           # [B]
x_adv = candidates_snapped[torch.arange(B), k_best]     # [B, N]
```

Every sample in all 10 graded specs has at least one feasible branch.
The Lane 1 tests assert `region.feasible.any(dim=1).all()` for the full datasets.

## 3. Current Lane 2 Code Violates This Contract

`project_code/main.py:191-205` still uses a single branch and a raw clamp:

```python
lb = region.x_lb[:, 0]
ub = region.x_ub[:, 0]
...
x_adv = torch.max(torch.min(x_adv, ub), lb)
```

That code ignores `feasible`, `project_to_region`, `free_cat_blocks`, `budgets`, and `snap_categoricals`.
`project_code/eval.py:41` calls the same function with `steps=200`.
The reported adversarial accuracy therefore uses the weak attack.

Consequences:

- For `feasible[b, 0] == False`, branch 0 is collapsed to `x_orig[b]`.
  The attack returns the clean point for that sample.
  Adversarial accuracy is inflated by the fraction of such samples.
- Branch 0 is not guaranteed to be the highest-loss branch.
  `task4_5` and `task4_8` contain branches that restrict different coordinates.
  No branch contains another, so branch 0 is not representative.
- Fractional categorical values from relaxed iterates do not match the one-hot inputs used in training.
  Scoring them gives no valid adversarial accuracy.

Measured branch-0 coverage on the full datasets:

| Spec | `K` | `feasible[:, 0]` fraction | Mean feasible branches per sample |
|---|---|---|---|
| `task4_1` | 1 | 1.000 | 1.00 |
| `task4_2` | 1 | 1.000 | 1.00 |
| `task4_3` | 1 | 1.000 | 1.00 |
| `task4_4` | 1 | 1.000 | 1.00 |
| `task4_5` | 3 | 1.000 | 3.00 |
| `task4_6` | 4 | 0.599 | 1.76 |
| `task4_7` | 1 | 1.000 | 1.00 |
| `task4_8` | 4 | 1.000 | 4.00 |
| `task4_9` | 3 | 0.672 | 1.88 |
| `task4_10` | 3 | 0.672 | 1.88 |

On `task4_6`, the current attack returns the clean point for about `40.1%` of samples.
On `task4_9` and `task4_10`, it does so for about `32.8%` of samples.

## 4. Divergences From the Issue #1 Map

### D1, probe points are `+-1e6`, not `0` and `1`

The map proposed compiling at dummy origins `0.0` and `1.0`.
The implementation compiles at `[_PROBE_M] * N` and `[-_PROBE_M] * N` with `_PROBE_M = 1e6`.
Relative bounds are recovered as `eps_l = M - lb_plus` and `eps_u = ub_minus + M`.
Absolute thresholds are read from the opposite probe.
This isolates relative offsets from absolute thresholds when both are fused into one guard scope.
The branch count `K` and the recovered bounds match the map on all 10 specs.

### D2, feasibility also checks box and norm intersection

The map defined `feasible` as `(x_lb <= x_ub).all(dim=-1)`.
The implementation also requires the closest box point to satisfy every active `L1` and `L2` budget:

```python
x_closest = clamp(x_orig, x_lb[:, k], x_ub[:, k])
feasible[:, k] &= norm(x_closest - x_orig, p) <= epsilon
```

This is strictly more conservative than the map.
It catches threshold branches whose box is non-empty but whose norm ball is disjoint from it.
The graded specs currently contain no `NormBudget`.
The check exists for hidden specs that combine Level 5 thresholds with Level 6 budgets.

### D3, projection order is not clamp then norm then clamp

The map proposed box clamp, then norm projection, then a second box clamp.
That order can violate the norm budget when `x_orig` lies outside the box.
The implementation uses this order:

1. Project active `L1` and `L2` budgets around `x_orig`.
2. Clamp to `[x_lb, x_ub]`.
3. Correct any remaining box and norm conflict.
   For `L1`, subtract the norm cost of the closest box point and project the remainder.
   For `L2`, scale along the segment from the closest box point to the clamped candidate.
4. Project free categorical blocks, with simplex or one-hot snap.
5. Clamp to `[x_lb, x_ub]` once more.

The final clamp is safe because every bound interval contains the closest box point.
It cannot increase the distance to that point.
Do not replace this path with a raw clamp in Lane 2.

### D4, `BatchRegion.__getitem__` was added

The map defined a frozen dataclass without indexing.
Lane 1 added batch slicing so Lane 2 can precompute one region and reuse it across epochs.
This is additive and does not change the field contract.

### D5, `K` matches the map

`K = 1` for `task4_1`, `task4_2`, `task4_3`, `task4_4`, and `task4_7`.
`K = 3` for `task4_5`, `task4_9`, and `task4_10`.
`K = 4` for `task4_6` and `task4_8`.
No divergence here.

## 5. Assumptions Carried From the Map

These assumptions hold for all 10 graded specs.
They are not enforced by `build_batch_region`.

- A categorical block is either fully pinned or fully free.
  The current specs never pin a partial block.
- Absolute thresholds target continuous features.
  Free categorical blocks therefore span the full probability simplex.
- Norm budgets never touch categorical indices.
  `compile_region` already rejects that case.

If a future spec breaks one of these assumptions, Lane 1 must be extended.
Do not work around it in Lane 2.

## 6. Verification and Timing

Run the Lane 1 tests with the project virtual environment:

```sh
/Users/diekgbbtt/rtai-robustness-certification-project/.venv/bin/python -m pytest tests/test_batch_region.py
```

Result: `15 passed`.

Related suites:

```sh
/Users/diekgbbtt/rtai-robustness-certification-project/.venv/bin/python -m pytest \
  tests/test_batch_region.py \
  tests/test_similarity_region.py \
  tests/integration/test_similarity_region_contracts.py
```

Result: `34 passed`.
The full suite result is `87 passed`.

Measured at `B = 128` on CPU:

- `task4_1`: `build_batch_region` in `29.8 ms`, `K = 1`.
- `task4_6`: `build_batch_region` in `12.8 ms`, `K = 4`.
- `task4_7`: `build_batch_region` in `1.6 ms`, `K = 1`.

## 7. Lane 2 Handoff Checklist

- Replace the branch-0 attack in `project_code/main.py:191-205`.
- Expand candidates to `[B, K, N]`.
- Initialize inside `[x_lb, x_ub]` for every branch.
- Call `project_to_region` at every PGD step with `snap_categoricals=False`.
- Produce the final candidate set with `snap_categoricals=True`.
- Mask `~region.feasible` before branch selection.
- Select the worst feasible branch and return `[B, N]`.
- Use the same attacker for training and for the 200-step evaluation.
- Test on `task4_5`, `task4_6`, `task4_8`, `task4_9`, and `task4_10`.
  These specs expose branch selection and infeasibility. `task4_1` and `task4_2` do not.
- Keep clean accuracy measured on `X` and adversarial accuracy measured on the snapped candidate.
- Do not commit trained weights.
