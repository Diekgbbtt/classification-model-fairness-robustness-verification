import argparse
import sys
from pathlib import Path

import gurobipy as gp
import torch
import torch.nn as nn
import numpy as np
import time

from .encoder.network import encode_network
from .encoder.output.protocol import TargetBox, Verdict, verify_box
from .encoder.similarity_region.compiler import compile_region
from .encoder.similarity_region.encoder import encode_region
from .encoder.similarity_region.region import SimilarityRegion
from .networks import get_network
from .utils.point_check import formula_holds
from .utils.task_parsing import Task, Task1, Task2, Task3, Task4, parse_testcase
from .utils.formula_parsing import parse as parse_formula, Formula

from .networks import ResidualBlock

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

GELU_ARGMIN = -0.752463
GELU_MIN = -0.1700408   

def interval_bounds(layers, lb, ub):
    for layer in layers:
        if isinstance(layer, nn.Flatten):
            continue
        
        elif isinstance(layer, nn.Linear):
            weight = layer.weight.double()
            bias = layer.bias.double()
            pos_weights = weight.clamp(min=0)   
            neg_weights = weight.clamp(max=0)  
            
            new_lb = pos_weights @ lb + neg_weights @ ub + bias
            new_ub = pos_weights @ ub + neg_weights @ lb + bias
            lb = new_lb
            ub = new_ub
        
        elif isinstance(layer, nn.ReLU):
            lb = lb.clamp(min=0)
            ub = ub.clamp(min=0)
        
        elif isinstance(layer, nn.GELU):
            gelu = nn.GELU(approximate="tanh")
            gelu_lb = gelu(lb)
            gelu_ub = gelu(ub)
            contains_min = (lb <= GELU_ARGMIN) & (ub >= GELU_ARGMIN)

            new_lb = torch.minimum(gelu_lb, gelu_ub)
            new_lb[contains_min] = GELU_MIN - 1e-6

            lb = new_lb
            ub = torch.maximum(gelu_lb, gelu_ub)
        
        elif isinstance(layer, ResidualBlock):
            path_lb, path_ub = interval_bounds(layer.path, lb, ub)
            lb = lb + path_lb
            ub = ub + path_ub
        
    return lb, ub

def flatten(layers):
    ops = []
    for layer in layers:
        if isinstance(layer, nn.Flatten):
            continue

        elif isinstance(layer, nn.Linear):
            ops.append(("linear", layer.weight.double(), layer.bias.double()))

        elif isinstance(layer, nn.ReLU):
            ops.append(("relu",))

        elif isinstance(layer, nn.GELU):
            ops.append(("gelu",))

        elif isinstance(layer, ResidualBlock):
            ops.append(("skip_start",))
            ops.extend(flatten(layer.path))
            ops.append(("skip_end",))
    
    return ops

def relu_lines(lb, ub):
    crossing = (lb < 0) & (ub > 0)
    lam = ub / (ub - lb).clamp(min=1e-12)
    # upper line
    ub_s = torch.where(crossing, lam, (lb >= 0).double())
    ub_i = torch.where(crossing, -lam * lb, torch.zeros_like(lb))
    # lower line
    lb_s = torch.where(crossing, (ub > -lb).double(), (lb >= 0).double())
    lb_i = torch.zeros_like(lb)
    return lb_s, lb_i, ub_s, ub_i

def gelu_lines(lb, ub):
    gelu = nn.GELU(approximate="tanh")
    width = (ub - lb).clamp(min=1e-12)

    # chose 200 sample points per neuron
    t = torch.linspace(0, 1, 200, dtype=torch.float64)
    xs = lb.unsqueeze(1) + width.unsqueeze(1) * t
    gs = gelu(xs)
    
    # chose 1 > second derivative of GELU
    slack = 1.0 * (width / (200 - 1)) ** 2 / 8 + 1e-9
    
    mid = (lb + ub) / 2
    mid = mid.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        (tangent,) = torch.autograd.grad(nn.GELU(approximate="tanh")(mid).sum(), mid)
    diff = gs - tangent.unsqueeze(1) * xs
    tangent_lb_i = diff.min(dim=1).values - slack   # shifted down until below the curve
    tangent_ub_i = diff.max(dim=1).values + slack

    chord = (gelu(ub) - gelu(lb)) / width
    diff = gs - chord.unsqueeze(1) * xs
    chord_lb_i = diff.min(dim=1).values - slack  
    chord_ub_i = diff.max(dim=1).values + slack

    # keep the candidate that is closer to the curve at the midpoint
    tangent_lower_better = tangent * mid + tangent_lb_i > chord * mid + chord_lb_i
    tangent_upper_better = tangent * mid + tangent_ub_i < chord * mid + chord_ub_i
    lb_s = torch.where(tangent_lower_better, tangent, chord)
    lb_i = torch.where(tangent_lower_better, tangent_lb_i, chord_lb_i)
    ub_s = torch.where(tangent_upper_better, tangent, chord)
    ub_i = torch.where(tangent_upper_better, tangent_ub_i, chord_ub_i)
    return lb_s, lb_i, ub_s, ub_i


def backsubstitute(ops, lines, A, c, in_lb, in_ub, lower):
    skip_A = None
    for i in range(len(ops) - 1, -1, -1):
        if ops[i][0] == "linear":
            _, weight, bias = ops[i]
            c = c + A @ bias
            A = A @ weight
        elif ops[i][0] in ("relu", "gelu"):
            lb_s, lb_i, ub_s, ub_i = lines[i]
            A_pos, A_neg = A.clamp(min=0), A.clamp(max=0)
            if lower:   
                c = c + A_pos @ lb_i + A_neg @ ub_i
                A = A_pos * lb_s + A_neg * ub_s
            else:      
                c = c + A_pos @ ub_i + A_neg @ lb_i
                A = A_pos * ub_s + A_neg * lb_s
        elif ops[i][0] == "skip_end":
            skip_A = A              
        elif ops[i][0]== "skip_start" and skip_A is not None:
            A = A + skip_A     
            skip_A = None
    A_pos, A_neg = A.clamp(min=0), A.clamp(max=0)
    if lower:
        return A_pos @ in_lb + A_neg @ in_ub + c, A
    return A_pos @ in_ub + A_neg @ in_lb + c, A

def deeppoly(ops, in_lb, in_ub):
    lines = {}
    for i, op in enumerate(ops):
        if op[0] in ("relu", "gelu"):
            n = [s for s in ops[:i] if s[0] == "linear"][-1][1].shape[0]
            eye = torch.eye(n, dtype=torch.float64)
            zero = torch.zeros(n, dtype=torch.float64)
            lb, _ = backsubstitute(ops[:i], lines, eye, zero, in_lb, in_ub, lower=True)
            ub, _ = backsubstitute(ops[:i], lines, eye, zero, in_lb, in_ub, lower=False)
            lines[i] = relu_lines(lb, ub) if op[0] == "relu" else gelu_lines(lb, ub)

    bound, A = backsubstitute(ops, lines, torch.ones(1, 1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64),
                              in_lb, in_ub, lower=True)
    return bound.item(), A[0]                         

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


def verify_label(classifier, center_label, latent_lb, latent_ub, time_limit):
    start = time.time()

    with torch.no_grad():
        # Box intervals
        hidden_lb, hidden_ub = interval_bounds(list(classifier)[:-1], latent_lb.double(), latent_ub.double())
        last = list(classifier)[-1]
        
        weight = (last.weight[center_label] - last.weight[1 - center_label]).double()
        bias = (last.bias[center_label] - last.bias[1 - center_label]).double()
        
        pos_weights = weight.clamp(min=0)   
        neg_weights = weight.clamp(max=0)   

        lower_bound = (pos_weights @ hidden_lb  + neg_weights @ hidden_ub + bias).item()
        if lower_bound > 1e-6:
            return True

        # DeepPoly with splitting
        ops = flatten(list(classifier)[:-1])
        ops.append(("linear", weight.unsqueeze(0), bias.unsqueeze(0)))  
    
        time_left = time_limit - (time.time() - start)

        boxes = [(latent_lb.double(), latent_ub.double())]
        while boxes:
            if time.time() - start > time_left:
                return False
            lb, ub = boxes.pop()
            bound, A = deeppoly(ops, lb, ub)
            if bound > 1e-6:
                continue                    
    
            # the corner where the DeepPoly bound is smallest 
            corner = torch.where(A > 0, lb, ub).float()
            out = classifier(corner.unsqueeze(0))[0]
            if out[center_label] <= out[1 - center_label]:
                return False
    
            # split the coordinate that contributes most to the looseness
            j = int(torch.argmax((ub - lb) * A.abs()))
            mid = (lb[j] + ub[j]) / 2
            left_ub = ub.clone()
            left_ub[j] = mid
            right_lb = lb.clone()
            right_lb[j] = mid
            boxes.append((lb, left_ub))
            boxes.append((right_lb, ub))
        
    return True
    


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


def task4(
    spec: Task4,
) -> nn.Module:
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

    trained_model = base_model  # Replace with actual trained model
    return trained_model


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
