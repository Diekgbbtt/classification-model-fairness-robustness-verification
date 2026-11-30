import argparse
import sys
from pathlib import Path

import gurobipy as gp
import torch
import torch.nn as nn
import numpy as np
import time
import math

from .encoder.network import encode_network
from .encoder.output.protocol import TargetBox, Verdict, verify_box
from .encoder.similarity_region.compiler import compile_region
from .encoder.similarity_region.encoder import encode_region
from .encoder.similarity_region.region import SimilarityRegion
from .networks import get_network
from .utils.point_check import formula_holds
from .utils.task_parsing import Task, Task1, Task2, Task3, Task4, parse_testcase
from .utils.formula_parsing import parse as parse_formula, Formula

from .deeppoly import verify_label
import torch.nn.functional as F
from .encoder.similarity_region.batch import build_batch_region, project_to_region

DEVICE = "cpu"
# Verification tolerance: verified iff every Box Face margin is at most this.
_FACE_TOL = 1e-6


def _make_forward_fn(net: nn.Module):
    def forward_fn(x_vals: tuple[float, ...]) -> tuple[float, ...]:
        with torch.no_grad():
            out = net(torch.tensor(x_vals, dtype=torch.float32).unsqueeze(0)).squeeze(0)
        return tuple(float(v) for v in out.numpy())

    return forward_fn


def _confirm_witness(formula, region, net, lb, ub):
    """Witness confirmation: the point must satisfy the formula strictly and
    push the real network output outside the Target Box."""

    def confirm(x_vals):
        x = tuple(float(v) for v in x_vals)
        if not formula_holds(formula, x, region.x_orig):
            return False
        with torch.no_grad():
            out = net(torch.tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0)
        out = out.numpy().astype(float)
        lb_arr, ub_arr = np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)
        violation = np.maximum(out - ub_arr, lb_arr - out)
        return bool(np.max(violation) > _FACE_TOL)

    return confirm


def task1_verdict(
    spec: Task1,
) -> tuple[Verdict, SimilarityRegion, nn.Module]:
    """Run the full Task 1 pipeline and return the verdict plus its context.

    ``task1`` keeps the public boolean contract. This helper exists so tests and
    the QA harness can inspect the margin, solve count, status, and witness of
    the same run instead of only the final boolean.
    """
    in_dim = spec.input.total_num_features
    encoder = get_network(
        spec.network.descriptor,
        in_dim=in_dim,
        num_class=50,
        weight_path=spec.network.weight_path,
        device=DEVICE,
    )
    parsed_formula = parse_formula(spec.general_info.formula)
    region = compile_region(
        spec.general_info.formula,
        spec.input.input,
        spec.input.continuous_features,
        spec.input.categorical_features,
    )
    target_box = TargetBox.from_flat(spec.input.target)
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    model = gp.Model("task1", env=env)
    try:
        region_encoding = encode_region(region, model)
        model.update()
        network_encoding = encode_network(encoder, region_encoding.xp, model)
        model.update()

        verdict = verify_box(
            model,
            network_encoding.outputs,
            target_box.lb,
            target_box.ub,
            float(spec.general_info.time),
            _FACE_TOL,
            inputs=region_encoding.xp,
            confirm=_confirm_witness(
                parsed_formula, region, encoder, target_box.lb, target_box.ub
            ),
            region=region,
            region_encoding=region_encoding,
            forward_fn=_make_forward_fn(encoder),
        )
    finally:
        env.dispose()
    return verdict, region, encoder


def task1(
    spec: Task1,
) -> bool:
    verdict, _region, _encoder = task1_verdict(spec)
    # Fail safe: only a proven verdict is verified. Witness candidates were
    # already confirmed on the strict formula and the real network.
    return bool(verdict.verified)


def task2(
    spec: Task2,
) -> bool:

    in_dim = spec.input.latent_dim
    latent_lb = torch.tensor(spec.input.box_lower, dtype=torch.float32, device=DEVICE)
    latent_ub = torch.tensor(spec.input.box_upper, dtype=torch.float32, device=DEVICE)
    center = (latent_lb + latent_ub) / 2
    classifier = get_network(
        spec.network.descriptor,
        in_dim=in_dim,
        num_class=2,
        weight_path=spec.network.weight_path,
        device=DEVICE,
    )
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any latent representation z' within the box
    # defined by latent_lb and latent_ub, the classifier predicts a consistent label (i.e. the label of the center point)
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false

    return verify_label(classifier, center_label, latent_lb, latent_ub, 0.8 * spec.general_info.time)


def task3(
    spec: Task3,
) -> bool:
    in_dim = spec.input.total_num_features
    encoder = get_network(
        spec.encoder.descriptor,
        in_dim=in_dim,
        num_class=50,
        weight_path=spec.encoder.weight_path,
        device=DEVICE,
    )
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=50,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
    )

    formula = spec.general_info.formula
    parsed_formula = parse_formula(formula)
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features
    input_x = torch.tensor(spec.input.input, dtype=torch.float32, device=DEVICE)

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any input x' within the perturbation
    # bounds specified by formula (w.r.t., input_x), the composed model classifier(encoder(x')) predicts a consistent label
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false

    network = nn.Sequential(*encoder, *classifier)
    region = compile_region(formula, spec.input.input, continuous_features, categorical_features)
    bounds = region.global_bounds()
    lb = torch.tensor([bound[0] for bound in bounds], dtype=torch.float64)
    ub = torch.tensor([bound[1] for bound in bounds], dtype=torch.float64)

    with torch.no_grad():
        label = network(input_x.unsqueeze(0)).argmax().item()

    return verify_label(network, label, lb, ub, 0.8 * spec.general_info.time)


def search_categoricals(network, x, y, region, grad, top):
    # for every branch and every free categorical block, we try the allowed categories with
    # everything else fixed and keep the one with the highest loss.
    for k, blocks in enumerate(region.free_cat_blocks):
        for block in blocks:
            idx = list(block)
            n = len(idx)
            allowed = region.x_ub[:, k, idx] > 0.5
            if top is not None and top + 1 < n:
                short = grad[:, k, idx].masked_fill(~allowed, -float("inf")).topk(top, dim=1).indices
                options = torch.cat([short, x[:, k, idx].argmax(1, keepdim=True)], dim=1)
            else:
                options = torch.arange(n).expand(len(x), n)
            n_options = options.shape[1]
            candidates = x[:, k].unsqueeze(1).repeat(1, n_options, 1)
            candidates[:, :, idx] = F.one_hot(options, n).to(x.dtype)
            with torch.no_grad():
                losses = F.cross_entropy(network(candidates.flatten(0, 1)), y.repeat_interleave(n_options), reduction="none")
            losses = losses.view(len(x), n_options).masked_fill(~allowed.gather(1, options), -float("inf"))
            best = options.gather(1, losses.argmax(1, keepdim=True)).squeeze(1)
            x[:, k, idx] = F.one_hot(best, n).to(x.dtype)
    return x


def pgd_attack(network, X, y, region, steps=5, restarts=1, search_every=None, top=None):
    lb = region.x_lb
    ub = region.x_ub
    n_branches = lb.shape[1]
    y_branches = y.repeat_interleave(n_branches)
    has_categoricals = any(len(blocks) > 0 for blocks in region.free_cat_blocks)
    search_every = search_every or steps

    # gradient steps only move the continuous features, the free categorical blocks are searched
    step_size = 1.25 * (ub - lb) / steps
    for k, blocks in enumerate(region.free_cat_blocks):
        for block in blocks:
            step_size[:, k, list(block)] = 0.0

    worst = None
    worst_loss = None
    for _ in range(restarts):
        # random start, with the categorical blocks at their original category
        x_adv = lb + torch.rand_like(lb) * (ub - lb)
        for k, blocks in enumerate(region.free_cat_blocks):
            for block in blocks:
                idx = list(block)
                x_adv[:, k, idx] = X[:, idx] + 0.5 * (ub[:, k, idx] > 0.5)
        x_adv = project_to_region(x_adv, region, snap_categoricals=True)

        for i in range(steps):
            x_adv.requires_grad_(True)
            loss = F.cross_entropy(network(x_adv.flatten(0, 1)), y_branches)
            (grad,) = torch.autograd.grad(loss, x_adv)
            x_adv = x_adv.detach()
            if has_categoricals and i % search_every == 0:
                x_adv = search_categoricals(network, x_adv, y, region, grad, top)
            x_adv = x_adv + step_size * grad.sign()
            x_adv = project_to_region(x_adv, region, snap_categoricals=True)
        if has_categoricals:
            x_adv.requires_grad_(True)
            loss = F.cross_entropy(network(x_adv.flatten(0, 1)), y_branches)
            (grad,) = torch.autograd.grad(loss, x_adv)
            x_adv = search_categoricals(network, x_adv.detach(), y, region, grad, top)

        # keep the branch with the highest loss
        with torch.no_grad():
            losses = F.cross_entropy(network(x_adv.flatten(0, 1)), y_branches, reduction="none")
        losses = losses.reshape(len(X), n_branches)
        losses = losses.masked_fill(~region.feasible, -float("inf"))
        branch_loss = losses.max(dim=1)
        candidate = x_adv[torch.arange(len(X)), branch_loss.indices]

        # keep the restart with the highest loss
        if worst is None:
            worst = candidate
            worst_loss = branch_loss.values
        else:
            better = branch_loss.values > worst_loss
            worst = torch.where(better[:, None], candidate, worst)
            worst_loss = torch.where(better, branch_loss.values, worst_loss)

    return worst


def train_encoder(spec, classifier, X, y, region, adv_weight, keep, deadline):
    encoder = get_network(
        spec.input.encoder_descriptor,
        in_dim=spec.input.total_num_features,
        num_class=50,
        weight_path="",
        device=DEVICE,
        train=True,
    )
    network = nn.Sequential(*encoder, *classifier)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-3)

    for epoch in range(30):
        for batch in torch.randperm(len(X)).split(128):
            x_batch = X[batch]
            y_batch = y[batch]
            x_adv = pgd_attack(network, x_batch, y_batch, region[batch], top=2)

            clean_loss = F.cross_entropy(network(x_batch), y_batch)
            adv_losses = F.cross_entropy(network(x_adv), y_batch, reduction="none")
            # the adversarial loss only counts the part of the batch that is easiest to keep robust
            n_keep = max(1, round(keep * len(batch)))
            adv_loss = adv_losses.topk(n_keep, largest=False).values.mean()
            loss = (1 - adv_weight) * clean_loss + adv_weight * adv_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if time.time() > deadline:
            break

    return encoder


def target_score(clean_margin, adv_margin):
    # log of the chance that both targets are met, if each margin is uncertain by about 2 points
    def phi(z):
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    return math.log(max(phi(clean_margin / 0.02), 1e-12)) + math.log(max(phi(adv_margin / 0.02), 1e-12))


def task4(
    spec: Task4,
) -> nn.Module:
    start = time.time()
    input_dim = spec.input.total_num_features
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features
    base_model = get_network(
        spec.input.encoder_descriptor,
        in_dim=input_dim,
        num_class=50,
        weight_path="",
        device=DEVICE,
        train=True,
    )

    formula = spec.general_info.formula
    base_accuracy_clean = spec.general_info.base_accuracy_clean
    base_accuracy_adv = spec.general_info.base_accuracy_adv
    target_accuracy_clean = spec.general_info.target_accuracy_clean
    target_accuracy_adv = spec.general_info.target_accuracy_adv

    data = np.load(spec.input.dataset_path)
    X, y = data["X"], data["y"]
    print(f"Loaded dataset from {spec.input.dataset_path} with {len(X)} samples.")

    # Placeholder: real training logic goes here.
    # In particular your task is to train the base_model on the dataset located at dataset_path
    # such that after training the model achieves higher than target_accuracy_clean on clean samples
    # and higher than target_accuracy_adv on adversarial samples generated within the perturbation bounds specified by formula.

    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=50,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
    )

    for param in classifier.parameters():
        param.requires_grad_(False)

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y).long()

    region = build_batch_region(formula, X, continuous_features, categorical_features)
    # hold back 20% of the data
    order = torch.randperm(len(X))
    n_val = int(len(X) * 0.2)
    val = order[:n_val]
    train = order[n_val:]

    # the time fractions and the settings below were chosen from experiments on the given test cases
    time_limit = spec.general_info.time
    deadline = start + 0.85 * time_limit

    # (adversarial weight, part of each batch that gets the adversarial loss)
    settings = [
        (0.5, target_accuracy_adv - 0.03),
        (0.5, 1.0),
        (0.5, target_accuracy_adv + 0.02),
        (0.3, 1.0),
        (0.5, target_accuracy_adv + 0.08),
    ]

    best_model = base_model
    best_score = -float("inf")
    best_setting = None
    fit_time = 0.0
    for adv_weight, keep in settings:
        keep = min(1.0, keep)
        # leave room for this training and for the final training on all the data
        if best_setting is not None and time.time() - start + 2.35 * fit_time > 0.6 * time_limit:
            break

        fit_start = time.time()
        encoder = train_encoder(spec, classifier, X[train], y[train], region[train], adv_weight, keep, deadline)
        fit_time = max(fit_time, time.time() - fit_start)
        network = nn.Sequential(*encoder, *classifier)

        # how far is this encoder above both targets
        x_adv = pgd_attack(network, X[val], y[val], region[val], steps=20, restarts=2, search_every=5)
        with torch.no_grad():
            clean_acc = (network(X[val]).argmax(1) == y[val]).float().mean().item()
            adv_acc = (network(x_adv).argmax(1) == y[val]).float().mean().item()
        score = target_score(clean_acc - target_accuracy_clean, adv_acc - target_accuracy_adv)
        if score > best_score:
            best_score = score
            best_model = encoder
            best_setting = (adv_weight, keep)

    # train again on all the data with the best setting, if there is time left
    if time.time() - start + 1.35 * fit_time < 0.8 * time_limit:
        best_model = train_encoder(spec, classifier, X, y, region, best_setting[0], best_setting[1], deadline)

    return best_model


def main():
    # THIS FUNCTION SHOULD NOT BE CHANGED - IT DEFINES THE FORMAT WE EXPECT TO RUN YOUR CODE WITH. ALL INFORMATION ABOUT THE TASK IS PASSED VIA THE SPEC FILE.
    parser = argparse.ArgumentParser(description="RTAI26 Project - Fair Representations")
    parser.add_argument(
        "--spec",
        type=str,
        help="Path to the specification file describing the task",
    )
    args = parser.parse_args()

    spec = parse_testcase(args.spec)

    # The task itself will not see the verified field, so we remove it here (our final testcases will not even contain the field).
    # It is to aid you in developing, i.e., to compare your analysis result with the reference label.
    reference_verified = getattr(spec.general_info, "verified", None)
    if hasattr(spec.general_info, "verified"):
        spec.general_info.verified = None

    if spec.general_info.task_type in ["type1", "type2", "type3"]:
        if spec.general_info.task_type == "type1":
            result = task1(spec)  # type: ignore
        elif spec.general_info.task_type == "type2":
            result = task2(spec)  # type: ignore
        elif spec.general_info.task_type == "type3":
            result = task3(spec)  # type: ignore

        print("verified" if result else "not verified")
        if reference_verified is not None and reference_verified != result:
            print(
                f"[warning] analysis result ({result}) differs from reference verified label ({reference_verified})",
                file=sys.stderr,
            )
    elif spec.general_info.task_type == "type4":
        trained_model = task4(spec)  # type: ignore
        save_path = Path("trained_model.pth")
        torch.save(trained_model.state_dict(), save_path)
        print(f"Trained model saved to {save_path}")
    else:
        print(f"Unknown task type: {spec.general_info.type!r}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
