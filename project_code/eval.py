import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn

from .encoder.similarity_region.batch import build_batch_region
from .main import pgd_attack, task4
from .networks import get_network
from .utils.task_parsing import parse_testcase


def evaluate(case, seed):
    spec = parse_testcase(f"test_cases/task4/task4_{case}.toml")
    data = np.load(spec.input.dataset_path)
    X, y = data["X"], data["y"]

    # hold back 20% of the data
    order = np.random.default_rng(seed).permutation(len(X))
    test, train = order[: len(X) // 5], order[len(X) // 5 :]
    with tempfile.NamedTemporaryFile(suffix=".npz") as f:
        np.savez(f.name, X=X[train], y=y[train])
        spec.input.dataset_path = f.name
        torch.manual_seed(seed)
        start = time.time()
        encoder = task4(spec)
        train_time = time.time() - start

    classifier = get_network(spec.classifier.descriptor, in_dim=50, num_class=2,
                             weight_path=spec.classifier.weight_path)
    network = nn.Sequential(*encoder, *classifier).eval()
    for param in network.parameters():
        param.requires_grad_(False)

    X_test = torch.tensor(X[test], dtype=torch.float32)
    y_test = torch.tensor(y[test]).long()
    region = build_batch_region(spec.general_info.formula, X_test, spec.input.continuous_features,
                                spec.input.categorical_features)
    x_adv = pgd_attack(network, X_test, y_test, region, steps=200)
    clean = (network(X_test).argmax(1) == y_test).float().mean().item()
    adv = (network(x_adv).argmax(1) == y_test).float().mean().item()
    return spec, clean, adv, train_time


if __name__ == "__main__":
    case = sys.argv[1]
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    results = []
    for seed in range(seeds):
        spec, clean, adv, train_time = evaluate(case, seed)
        results.append((clean, adv))
        print(f"seed {seed}: clean {clean:.3f}  adv {adv:.3f}  time {train_time:.1f}s")
    info = spec.general_info
    clean, adv = np.mean(results, axis=0)
    print(f"mean:   clean {clean:.3f}  adv {adv:.3f}")
    print(f"target: clean {info.target_accuracy_clean}  adv {info.target_accuracy_adv}")
    print(f"base:   clean {info.base_accuracy_clean}  adv {info.base_accuracy_adv}")
