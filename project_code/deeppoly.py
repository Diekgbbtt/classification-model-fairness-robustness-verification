import time

import torch
import torch.nn as nn

from .networks import ResidualBlock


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
