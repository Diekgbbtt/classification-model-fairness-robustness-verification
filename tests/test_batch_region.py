import torch
import pytest

from project_code.encoder.similarity_region.batch import (
    BatchRegion,
    build_batch_region,
    project_to_region,
)


def test_build_batch_region_single_branch_relative_bounds_and_pinned_categoricals():
    formula = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0 ∧ x[2:4] = x_orig[2:4]) "
        "∧ (||x[0:1] - x_orig[0:1]||_inf <= 0.25)"
    )
    X = torch.tensor(
        [
            [0.5, -0.5, 1.0, 0.0],
            [-0.2, 0.3, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    region = build_batch_region(
        formula=formula,
        X=X,
        continuous_features=[0, 1],
        categorical_features=[[2, 3]],
    )

    assert isinstance(region, BatchRegion)
    assert region.x_orig.shape == (2, 4)
    assert region.x_lb.shape == (2, 1, 4)
    assert region.x_ub.shape == (2, 1, 4)
    assert region.feasible.shape == (2, 1)
    assert torch.all(region.feasible)

    expected_lb = torch.tensor(
        [
            [[0.25, -1.5, 1.0, 0.0]],
            [[-0.45, -0.7, 0.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    expected_ub = torch.tensor(
        [
            [[0.75, 0.5, 1.0, 0.0]],
            [[0.05, 1.3, 0.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(region.x_lb, expected_lb, atol=1e-6)
    assert torch.allclose(region.x_ub, expected_ub, atol=1e-6)
    assert region.free_cat_blocks == ((),)
    assert region.budgets == ((),)

    sub = region[torch.tensor([1])]
    assert sub.x_orig.shape == (1, 4)
    assert torch.allclose(sub.x_lb, expected_lb[1:], atol=1e-6)
    assert torch.allclose(sub.x_ub, expected_ub[1:], atol=1e-6)



def test_build_batch_region_disjunctive_thresholds_strict_nudge_and_infeasible_sanitization():
    formula = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ ("
        "(x[0] < -0.5 ∧ ||x[0:2] - x_orig[0:2]||_inf <= 0.1 ∧ x[2:4] = x_orig[2:4]) "
        "∨ (x[0] >= -0.5 ∧ ||x[0:2] - x_orig[0:2]||_inf <= 0.1 ∧ x[4:6] = x_orig[4:6])"
        ")"
    )
    X = torch.tensor(
        [
            [-0.55, 0.0, 1.0, 0.0, 0.0, 1.0],  # reaches branch 0 and branch 1
            [0.20, 0.0, 1.0, 0.0, 0.0, 1.0],   # branch 0 infeasible, branch 1 feasible
        ],
        dtype=torch.float32,
    )
    region = build_batch_region(
        formula=formula,
        X=X,
        continuous_features=[0, 1],
        categorical_features=[[2, 3], [4, 5]],
    )

    assert region.x_lb.shape == (2, 2, 6)
    assert region.x_ub.shape == (2, 2, 6)
    assert torch.equal(
        region.feasible,
        torch.tensor([[True, True], [False, True]], dtype=torch.bool),
    )

    # Branch 0 has free block (4, 5); Branch 1 has free block (2, 3)
    assert region.free_cat_blocks == (((4, 5),), ((2, 3),))

    # Sample 0, Branch 0: x[0] in [-0.65, -0.5 - 1e-5], block [2,3] pinned, block [4,5] in [0,1]
    assert torch.allclose(
        region.x_lb[0, 0],
        torch.tensor([-0.65, -0.1, 1.0, 0.0, 0.0, 0.0]),
        atol=1e-6,
    )
    assert torch.allclose(
        region.x_ub[0, 0],
        torch.tensor([-0.5 - 1e-5, 0.1, 1.0, 0.0, 1.0, 1.0]),
        atol=1e-6,
    )

    # Sample 0, Branch 1: x[0] in [max(-0.65, -0.5), -0.45] = [-0.5, -0.45], block [2,3] free, block [4,5] pinned
    assert torch.allclose(
        region.x_lb[0, 1],
        torch.tensor([-0.5, -0.1, 0.0, 0.0, 0.0, 1.0]),
        atol=1e-6,
    )
    assert torch.allclose(
        region.x_ub[0, 1],
        torch.tensor([-0.45, 0.1, 1.0, 1.0, 0.0, 1.0]),
        atol=1e-6,
    )

    # Sample 1, Branch 0 is infeasible -> sanitized to X[1]
    assert torch.allclose(region.x_lb[1, 0], X[1], atol=1e-6)
    assert torch.allclose(region.x_ub[1, 0], X[1], atol=1e-6)


def test_project_to_region_simplex_and_one_hot_categorical_projection():
    formula = "(||x[0:2] - x_orig[0:2]||_inf <= 0.5 ∧ x[2:4] = x_orig[2:4])"
    X = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    region = build_batch_region(
        formula=formula,
        X=X,
        continuous_features=[0, 1],
        categorical_features=[[2, 3], [4, 5]],
    )

    # Candidate perturbs continuous [0,1], pinned [2,3], and free [4,5]
    x_cand = torch.tensor(
        [
            [[0.9, -0.2, 0.1, 0.9, 0.8, 0.6]],
            [[-0.8, 0.3, 0.7, 0.2, -0.5, -0.1]],
        ],
        dtype=torch.float32,
    )

    proj_relax = project_to_region(x_cand, region, snap_categoricals=False)
    expected_relax = torch.tensor(
        [
            [[0.5, -0.2, 1.0, 0.0, 0.6, 0.4]],
            [[-0.5, 0.3, 0.0, 1.0, 0.3, 0.7]],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(proj_relax, expected_relax, atol=1e-6)

    proj_snap = project_to_region(x_cand, region, snap_categoricals=True)
    expected_snap = torch.tensor(
        [
            [[0.5, -0.2, 1.0, 0.0, 1.0, 0.0]],
            [[-0.5, 0.3, 0.0, 1.0, 0.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(proj_snap, expected_snap, atol=1e-6)


def test_partial_categorical_pin_and_categorical_thresholds_preserve_one_hot_and_simplex():
    from project_code.utils.formula_parsing import parse as parse_formula
    from project_code.utils.point_check import formula_holds

    # 1. Partial pin x[2:3] = x_orig[2:3] on block [2, 3] with x_orig[2:4] = [1, 0]
    # and on 3-category block [4, 5, 6] with x[4:5] = x_orig[4:5] where x_orig[4:7] = [0, 1, 0]
    formula_partial = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 0.5) ∧ "
        "x[2:3] = x_orig[2:3] ∧ x[4:5] = x_orig[4:5]"
    )
    X = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
    region = build_batch_region(formula_partial, X, [0, 1], [[2, 3], [4, 5, 6]])
    assert torch.equal(region.feasible, torch.tensor([[True]]))

    # Candidate prefers forbidden categories x[3]=1.0 and x[4]=10.0
    cand = torch.tensor([[[0.2, -0.1, 0.0, 1.0, 10.0, 0.2, 0.8]]], dtype=torch.float32)
    relax = project_to_region(cand, region, snap_categoricals=False)
    snap = project_to_region(cand, region, snap_categoricals=True)

    # Block [2, 3] must stay [1, 0]; block [4, 5, 6] must zero out index 4 and project [5, 6]
    assert torch.allclose(relax[0, 0, 2:4], torch.tensor([1.0, 0.0]), atol=1e-6)
    assert torch.allclose(relax[0, 0, 4:7], torch.tensor([0.0, 0.2, 0.8]), atol=1e-6)
    assert torch.allclose(snap[0, 0, 2:4], torch.tensor([1.0, 0.0]), atol=1e-6)
    assert torch.allclose(snap[0, 0, 4:7], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)
    assert formula_holds(parse_formula(formula_partial), tuple(snap[0, 0].tolist()), tuple(X[0].tolist()))

    # 2. Categorical threshold x[2] >= 0.5 and constant equality x[2] = 1 on block [2, 3]
    for formula_cat in [
        "(||x[0:2] - x_orig[0:2]||_inf <= 0.5) ∧ x[2] >= 0.5",
        "(||x[0:2] - x_orig[0:2]||_inf <= 0.5) ∧ x[2] = 1",
    ]:
        X_cat = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
        reg_cat = build_batch_region(formula_cat, X_cat, [0, 1], [[2, 3]])
        assert torch.equal(reg_cat.feasible, torch.tensor([[True]]))
        cand_cat = torch.tensor([[[0.1, 0.1, -1.0, 5.0]]], dtype=torch.float32)
        snap_cat = project_to_region(cand_cat, reg_cat, snap_categoricals=True)
        assert torch.allclose(snap_cat[0, 0, 2:4], torch.tensor([1.0, 0.0]), atol=1e-6)
        assert formula_holds(parse_formula(formula_cat), tuple(snap_cat[0, 0].tolist()), tuple(X_cat[0].tolist()))

    # 3. Mutually exclusive categorical thresholds x[2] >= 0.6 and x[3] >= 0.6 -> branch infeasible
    formula_infeas = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 0.5) ∧ "
        "((x[2] >= 0.6 ∧ x[3] >= 0.6) ∨ ||x[0:2] - x_orig[0:2]||_inf <= 0.2)"
    )
    X_inf = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
    reg_inf = build_batch_region(formula_infeas, X_inf, [0, 1], [[2, 3]])
    assert torch.equal(reg_inf.feasible, torch.tensor([[False, True]]))
    assert torch.allclose(reg_inf.x_lb[0, 0], X_inf[0], atol=1e-6)
    assert torch.allclose(reg_inf.x_ub[0, 0], X_inf[0], atol=1e-6)



def test_project_to_region_enforces_l1_and_l2_norm_budgets():
    # L2 budget on [0:2] with eps=0.5
    formula_l2 = "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ (||x[0:2] - x_orig[0:2]||_2 <= 0.5)"
    X_l2 = torch.tensor([[1.0, 2.0], [1.0, 2.0]], dtype=torch.float32)
    region_l2 = build_batch_region(formula_l2, X_l2, [0, 1], [])
    cand_l2 = torch.tensor([[[1.3, 2.4]], [[1.6, 2.8]]], dtype=torch.float32)
    proj_l2 = project_to_region(cand_l2, region_l2)
    assert torch.allclose(
        proj_l2,
        torch.tensor([[[1.3, 2.4]], [[1.3, 2.4]]], dtype=torch.float32),
        atol=1e-6,
    )

    # L1 budget on [0:2] with eps=0.4
    formula_l1 = "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ (||x[0:2] - x_orig[0:2]||_1 <= 0.4)"
    X_l1 = torch.tensor([[0.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
    region_l1 = build_batch_region(formula_l1, X_l1, [0, 1], [])
    cand_l1 = torch.tensor([[[0.5, -0.3]], [[0.1, -0.2]]], dtype=torch.float32)
    proj_l1 = project_to_region(cand_l1, region_l1)
    assert torch.allclose(
        proj_l1,
        torch.tensor([[[0.3, -0.1]], [[0.1, -0.2]]], dtype=torch.float32),
        atol=1e-6,
    )


def test_threshold_branch_with_l1_and_l2_budgets_feasibility_and_projection():
    from project_code.utils.formula_parsing import parse as parse_formula
    from project_code.utils.point_check import formula_holds

    # Branch 0: x[0] >= 0.4 and x[1] >= 0.4 -> closest point to (0,0) is (0.4, 0.4), L2 = 0.5657 > 0.5 (infeasible)
    # Branch 1: x[0] >= 0.3 and x[1] <= 0.3 -> closest point to (0,0) is (0.3, 0.0), L2 = 0.3 <= 0.5 (feasible)
    formula_l2 = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ ("
        "(x[0] >= 0.4 ∧ x[1] >= 0.4 ∧ ||x[0:2] - x_orig[0:2]||_2 <= 0.5) "
        "∨ (x[0] >= 0.3 ∧ x[1] <= 0.3 ∧ ||x[0:2] - x_orig[0:2]||_2 <= 0.5)"
        ")"
    )
    X = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    region_l2 = build_batch_region(formula_l2, X, [0, 1], [])
    assert torch.equal(region_l2.feasible, torch.tensor([[False, True]]))
    assert torch.allclose(region_l2.x_lb[0, 0], X[0], atol=1e-6)
    assert torch.allclose(region_l2.x_ub[0, 0], X[0], atol=1e-6)

    # Candidate [0.1, 0.45] has L2 norm 0.461 <= 0.5 before box clamp, but clamping x[0] to 0.3 would push L2 > 0.5
    cand_l2 = torch.tensor([[[0.45, 0.45], [0.1, 0.45]]], dtype=torch.float32)
    proj_l2 = project_to_region(cand_l2, region_l2)
    assert torch.all(proj_l2[0, 1] >= region_l2.x_lb[0, 1] - 1e-6)
    assert torch.all(proj_l2[0, 1] <= region_l2.x_ub[0, 1] + 1e-6)
    assert float(torch.linalg.vector_norm(proj_l2[0, 1] - X[0], ord=2)) <= 0.5 + 1e-6
    assert formula_holds(parse_formula(formula_l2), tuple(proj_l2[0, 1].tolist()), (0.0, 0.0))

    # L1 budget with threshold x[0] >= 0.3: candidate [0.1, 0.35] must clamp x[0]=0.3 and cap x[1]=0.2
    formula_l1 = (
        "(||x[0:2] - x_orig[0:2]||_inf <= 1.0) ∧ "
        "(x[0] >= 0.3 ∧ ||x[0:2] - x_orig[0:2]||_1 <= 0.5)"
    )
    region_l1 = build_batch_region(formula_l1, X, [0, 1], [])
    assert torch.equal(region_l1.feasible, torch.tensor([[True]]))
    cand_l1 = torch.tensor([[[0.1, 0.35]]], dtype=torch.float32)
    proj_l1 = project_to_region(cand_l1, region_l1)
    assert torch.allclose(proj_l1, torch.tensor([[[0.3, 0.2]]], dtype=torch.float32), atol=1e-6)
    assert formula_holds(parse_formula(formula_l1), tuple(proj_l1[0, 0].tolist()), (0.0, 0.0))



@pytest.mark.parametrize(
    "spec_name,expected_k",
    [
        ("task4_1.toml", 1),
        ("task4_2.toml", 1),
        ("task4_3.toml", 1),
        ("task4_4.toml", 1),
        ("task4_5.toml", 3),
        ("task4_6.toml", 4),
        ("task4_7.toml", 1),
        ("task4_8.toml", 4),
        ("task4_9.toml", 3),
        ("task4_10.toml", 3),
    ],
)
def test_all_task4_specs_build_and_project_valid_points(spec_name, expected_k):
    import numpy as np
    from project_code.utils.formula_parsing import parse as parse_formula
    from project_code.utils.point_check import formula_holds
    from project_code.utils.task_parsing import parse_testcase

    spec = parse_testcase(f"test_cases/task4/{spec_name}")
    data = np.load(spec.input.dataset_path)
    X_full = torch.from_numpy(data["X"]).float()

    # Check full dataset build_batch_region feasibility
    full_region = build_batch_region(
        spec.general_info.formula,
        X_full,
        spec.input.continuous_features,
        spec.input.categorical_features,
    )
    assert full_region.x_lb.shape == (len(X_full), expected_k, spec.input.total_num_features)
    assert full_region.feasible.any(dim=1).all()
    assert torch.all(full_region.x_lb <= full_region.x_ub)

    # Check random candidate projections on first 32 samples against formula_holds
    X_sub = X_full[:32]
    region = build_batch_region(
        spec.general_info.formula,
        X_sub,
        spec.input.continuous_features,
        spec.input.categorical_features,
    )
    gen = torch.Generator().manual_seed(42)
    x_cand = torch.randn(
        (32, expected_k, spec.input.total_num_features),
        generator=gen,
        dtype=torch.float32,
    )
    x_proj = project_to_region(x_cand, region, snap_categoricals=True)
    ast = parse_formula(spec.general_info.formula)

    for b in range(32):
        x_orig_tup = tuple(float(v) for v in X_sub[b].tolist())
        for k in range(expected_k):
            if not bool(region.feasible[b, k]):
                assert torch.allclose(x_proj[b, k], X_sub[b], atol=1e-6)
                continue
            x_tup = tuple(float(v) for v in x_proj[b, k].tolist())
            for block in spec.input.categorical_features:
                vals = [x_tup[i] for i in block]
                assert abs(sum(vals) - 1.0) <= 1e-6
                assert all(min(abs(v), abs(v - 1.0)) <= 1e-6 for v in vals)
            assert formula_holds(ast, x_tup, x_orig_tup), (
                f"{spec_name} sample {b} branch {k} failed formula_holds"
            )




