from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch

from project_code.encoder.output.protocol import (
    STRICT_MARGIN_TAU,
    _enumerate_guard_assignments,
)
from project_code.encoder.similarity_region.compiler import compile_region
from project_code.encoder.similarity_region.region import (
    BoundClause,
    GuardId,
    NormBudget,
)
from project_code.utils.formula_parsing import Formula, parse as parse_formula

_PROBE_M = 1e6
_PROBE_HALF = 5e5


@dataclass(frozen=True)
class BatchRegion:
    x_orig: torch.Tensor
    x_lb: torch.Tensor
    x_ub: torch.Tensor
    feasible: torch.Tensor
    free_cat_blocks: tuple[tuple[tuple[int, ...], ...], ...]
    budgets: tuple[tuple[NormBudget, ...], ...]

    def __getitem__(self, idx) -> "BatchRegion":
        return BatchRegion(
            x_orig=self.x_orig[idx],
            x_lb=self.x_lb[idx],
            x_ub=self.x_ub[idx],
            feasible=self.feasible[idx],
            free_cat_blocks=self.free_cat_blocks,
            budgets=self.budgets,
        )


def _clause_map(
    clauses: Sequence[BoundClause],
    active: frozenset[GuardId],
    n: int,
) -> tuple[list[float], list[float], list[float], list[float]]:
    non_strict_lb = [-math.inf] * n
    non_strict_ub = [math.inf] * n
    strict_lb = [-math.inf] * n
    strict_ub = [math.inf] * n

    for c in clauses:
        if c.guards and not (set(c.guards) <= active):
            continue
        i = c.index
        if c.closed_strict:
            if c.lb is not None:
                strict_lb[i] = max(strict_lb[i], c.lb + STRICT_MARGIN_TAU)
            if c.ub is not None:
                strict_ub[i] = min(strict_ub[i], c.ub - STRICT_MARGIN_TAU)
        else:
            if c.lb is not None:
                non_strict_lb[i] = max(non_strict_lb[i], c.lb)
            if c.ub is not None:
                non_strict_ub[i] = min(non_strict_ub[i], c.ub)

    return non_strict_lb, non_strict_ub, strict_lb, strict_ub


def build_batch_region(
    formula: Formula | str,
    X: torch.Tensor,
    continuous_features: Sequence[int],
    categorical_features: Sequence[Sequence[int]],
) -> BatchRegion:
    if X.ndim != 2:
        raise ValueError(f"X must be a 2D tensor [B, N], got shape {tuple(X.shape)}")
    bsz, n = X.shape
    device = X.device
    dtype = X.dtype

    ast = parse_formula(formula) if isinstance(formula, str) else formula
    r_plus = compile_region(ast, [_PROBE_M] * n, continuous_features, categorical_features)
    r_minus = compile_region(ast, [-_PROBE_M] * n, continuous_features, categorical_features)

    cat_blocks = r_plus.categorical_blocks
    cat_set = {i for block in cat_blocks for i in block}
    active_branches = _enumerate_guard_assignments(r_plus)
    k_count = len(active_branches)

    rel_lb = torch.full((1, k_count, n), -math.inf, dtype=dtype, device=device)
    rel_ub = torch.full((1, k_count, n), math.inf, dtype=dtype, device=device)
    abs_lb = torch.full((1, k_count, n), -math.inf, dtype=dtype, device=device)
    abs_ub = torch.full((1, k_count, n), math.inf, dtype=dtype, device=device)

    free_cat_per_branch: list[tuple[tuple[int, ...], ...]] = []
    budgets_per_branch: list[tuple[NormBudget, ...]] = []

    for k, active in enumerate(active_branches):
        ns_lb_p, ns_ub_p, st_lb, st_ub = _clause_map(r_plus.bound_clauses, active, n)
        ns_lb_m, ns_ub_m, _, _ = _clause_map(r_minus.bound_clauses, active, n)

        pinned_indices: set[int] = set()
        for i in range(n):
            if ns_lb_p[i] > _PROBE_HALF:
                eps_l = _PROBE_M - ns_lb_p[i]
                rel_lb[0, k, i] = -eps_l
            else:
                eps_l = math.inf

            if ns_ub_m[i] < -_PROBE_HALF:
                eps_u = ns_ub_m[i] + _PROBE_M
                rel_ub[0, k, i] = eps_u
            else:
                eps_u = math.inf

            if abs(eps_l) <= 1e-12 and abs(eps_u) <= 1e-12:
                pinned_indices.add(i)

            a_lb = ns_lb_m[i] if ns_lb_m[i] > -_PROBE_HALF else -math.inf
            a_ub = ns_ub_p[i] if ns_ub_p[i] < _PROBE_HALF else math.inf
            a_lb = max(a_lb, st_lb[i])
            a_ub = min(a_ub, st_ub[i])

            if i in cat_set and i not in pinned_indices:
                a_lb = max(a_lb, 0.0)
                a_ub = min(a_ub, 1.0)

            abs_lb[0, k, i] = a_lb
            abs_ub[0, k, i] = a_ub

        branch_free_blocks = tuple(
            block for block in cat_blocks if any(i not in pinned_indices for i in block)
        )
        free_cat_per_branch.append(branch_free_blocks)

        branch_budgets = tuple(
            b for b in r_plus.norm_budgets if not b.guards or set(b.guards) <= active
        )
        budgets_per_branch.append(branch_budgets)

    x_exp = X.unsqueeze(1)
    x_lb = torch.maximum(x_exp + rel_lb, abs_lb)
    x_ub = torch.minimum(x_exp + rel_ub, abs_ub)

    feasible = (x_lb <= x_ub + 1e-7).all(dim=-1)
    # Collapse numerical noise when pinned bounds match within float32 tolerance
    x_lb = torch.minimum(x_lb, x_ub)

    for block in cat_blocks:
        idx = list(block)
        lb_b = x_lb[:, :, idx]
        ub_b = x_ub[:, :, idx]
        must_be_one = lb_b > 1e-7
        can_be_one = (ub_b >= 1.0 - 1e-7) & (lb_b <= 1.0 + 1e-7)
        can_be_zero = (lb_b <= 1e-7) & (ub_b >= -1e-7)
        n_forced_one = must_be_one.sum(dim=-1, keepdim=True)
        all_can_be_zero = can_be_zero.all(dim=-1, keepdim=True)
        other_can_be_zero = (can_be_zero | must_be_one).all(dim=-1, keepdim=True)
        valid_onehot = can_be_one & (
            ((n_forced_one == 0) & all_can_be_zero)
            | ((n_forced_one == 1) & must_be_one & other_can_be_zero)
        )
        valid_count = valid_onehot.sum(dim=-1, keepdim=True)
        feasible = feasible & (valid_count.squeeze(-1) > 0)
        x_lb[:, :, idx] = torch.where(
            (valid_count == 1) & valid_onehot,
            torch.ones_like(lb_b),
            torch.zeros_like(lb_b),
        )
        x_ub[:, :, idx] = torch.where(
            valid_onehot,
            torch.ones_like(ub_b),
            torch.zeros_like(ub_b),
        )

    for k, budgets in enumerate(budgets_per_branch):
        if not budgets:
            continue
        x_closest_k = torch.clamp(X, x_lb[:, k, :], x_ub[:, k, :])
        for b in budgets:
            idx = list(b.indices)
            d_base = x_closest_k[:, idx] - X[:, idx]
            if b.p == 1.0:
                dist = d_base.abs().sum(dim=-1)
            else:
                dist = torch.linalg.vector_norm(d_base, ord=2, dim=-1)
            feasible[:, k] = feasible[:, k] & (dist <= b.epsilon + 1e-7)

    if not torch.all(feasible):
        infeasible_mask = (~feasible).unsqueeze(-1).expand_as(x_lb)
        x_orig_broad = x_exp.expand_as(x_lb)
        x_lb = torch.where(infeasible_mask, x_orig_broad, x_lb)
        x_ub = torch.where(infeasible_mask, x_orig_broad, x_ub)

    return BatchRegion(
        x_orig=X,
        x_lb=x_lb,
        x_ub=x_ub,
        feasible=feasible,
        free_cat_blocks=tuple(free_cat_per_branch),
        budgets=tuple(budgets_per_branch),
    )


def _project_simplex(v: torch.Tensor, s: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Euclidean projection of last dimension onto the simplex of radius s."""
    u, _ = torch.sort(v, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - s
    ind = torch.arange(1, v.shape[-1] + 1, device=v.device, dtype=v.dtype)
    cond = u - cssv / ind > 0
    rho = cond.to(torch.int64).sum(dim=-1, keepdim=True).clamp(min=1)
    theta = torch.gather(cssv, -1, rho - 1) / rho.to(v.dtype)
    return torch.clamp(v - theta, min=0.0)


def _project_l1_ball(delta: torch.Tensor, eps: float | torch.Tensor) -> torch.Tensor:
    if isinstance(eps, (int, float)) and eps <= 0.0:
        return torch.zeros_like(delta)
    abs_d = delta.abs()
    exceed = abs_d.sum(dim=-1, keepdim=True) > eps
    if not torch.any(exceed):
        return delta
    projected_mag = _project_simplex(abs_d, s=eps)
    if isinstance(eps, torch.Tensor):
        projected_mag = torch.where(eps > 0.0, projected_mag, torch.zeros_like(projected_mag))
    return torch.where(exceed, delta.sign() * projected_mag, delta)


def _project_l2_ball(delta: torch.Tensor, eps: float) -> torch.Tensor:
    if eps <= 0.0:
        return torch.zeros_like(delta)
    norm = torch.linalg.vector_norm(delta, ord=2, dim=-1, keepdim=True)
    scale = torch.clamp(eps / norm.clamp(min=1e-12), max=1.0)
    return delta * scale


def project_to_region(
    x_cand: torch.Tensor,
    region: BatchRegion,
    snap_categoricals: bool = False,
) -> torch.Tensor:
    out = x_cand.clone()
    for k, budgets in enumerate(region.budgets):
        for b in budgets:
            idx = list(b.indices)
            orig_slice = region.x_orig[:, idx]
            delta = out[:, k, idx] - orig_slice
            if b.p == 1.0:
                delta = _project_l1_ball(delta, b.epsilon)
            else:
                delta = _project_l2_ball(delta, b.epsilon)
            out[:, k, idx] = orig_slice + delta

    out = torch.clamp(out, region.x_lb, region.x_ub)

    for k, budgets in enumerate(region.budgets):
        if not budgets:
            continue
        x_closest_k = torch.clamp(region.x_orig, region.x_lb[:, k, :], region.x_ub[:, k, :])
        for b in budgets:
            idx = list(b.indices)
            orig_slice = region.x_orig[:, idx]
            closest_slice = x_closest_k[:, idx]
            d_base = closest_slice - orig_slice
            d_free = out[:, k, idx] - closest_slice
            if b.p == 1.0:
                base_l1 = d_base.abs().sum(dim=-1, keepdim=True)
                rem_eps = torch.clamp(b.epsilon - base_l1, min=0.0)
                out[:, k, idx] = closest_slice + _project_l1_ball(d_free, rem_eps)
            else:
                total_d = out[:, k, idx] - orig_slice
                exceed = torch.linalg.vector_norm(total_d, ord=2, dim=-1, keepdim=True) > b.epsilon
                if torch.any(exceed):
                    a = (d_free * d_free).sum(dim=-1, keepdim=True)
                    half_b = (d_base * d_free).sum(dim=-1, keepdim=True)
                    c = (d_base * d_base).sum(dim=-1, keepdim=True) - b.epsilon * b.epsilon
                    disc = torch.clamp(half_b * half_b - a * c, min=0.0)
                    alpha = torch.clamp(
                        (-half_b + torch.sqrt(disc)) / a.clamp(min=1e-12),
                        min=0.0,
                        max=1.0,
                    )
                    scaled = closest_slice + alpha * d_free
                    out[:, k, idx] = torch.where(exceed, scaled, out[:, k, idx])

    for k, blocks in enumerate(region.free_cat_blocks):
        for block in blocks:
            idx = list(block)
            raw_slice = x_cand[:, k, idx]
            active_cat = region.x_ub[:, k, idx] > 0.5
            safe_active = torch.where(
                active_cat.any(dim=-1, keepdim=True),
                active_cat,
                torch.ones_like(active_cat),
            )
            if snap_categoricals:
                masked_raw = torch.where(
                    safe_active,
                    raw_slice.clamp(min=torch.finfo(raw_slice.dtype).min),
                    torch.full_like(raw_slice, -math.inf),
                )
                best = masked_raw.argmax(dim=-1, keepdim=True)
                snapped = torch.zeros_like(raw_slice).scatter_(-1, best, 1.0)
                out[:, k, idx] = snapped
            else:
                v_min = raw_slice.masked_fill(~safe_active, math.inf).amin(dim=-1, keepdim=True) - 2.0
                v_work = torch.where(safe_active, raw_slice, v_min)
                proj = _project_simplex(v_work, s=1.0)
                out[:, k, idx] = torch.where(safe_active, proj, torch.zeros_like(proj))
    return torch.clamp(out, region.x_lb, region.x_ub)
