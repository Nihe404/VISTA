                      
                                                   

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from baselines.scalable_agc.configs import config_for_dataset
from baselines.scalable_official.adapter_common import (
    load_masked_graph,
    method_preprocess,
    parse_adapter_args,
    scipy_adjacency,
    set_seed,
    write_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MS2CAG_ROOT = PROJECT_ROOT / "baselines/upstream/S2CAG"
sys.path.insert(0, str(MS2CAG_ROOT / "src"))

from func import KSI_decompose_B, SNEM_rounding              


def power_iteration(features, adjacency, power, alpha):
    original = features.copy()
    if alpha == 1.0:
        factor = float(power)
    else:
        factor = (1.0 - alpha) / (1.0 - np.power(alpha, power + 1))
    for step in range(power):
        features = alpha * (adjacency.dot(features) + original)
        print(f"M-S2CAG propagation {step + 1}/{power}", flush=True)
    return factor * features


def main():
    args = parse_adapter_args()
    started = time.time()
    set_seed(args.seed)
    config = config_for_dataset("ms2cag", args.dataset)
    graph, features, _ = load_masked_graph(
        args.dataset, args.missing_rate, args.seed
    )
    adjacency = scipy_adjacency(
        graph.edge_index, graph.num_nodes, undirected=True
    )
    transition, feature_matrix = method_preprocess(
        adjacency, features, tfidf=True
    )
    feature_matrix = feature_matrix.toarray().astype(np.float32, copy=False)

    feature_sum = feature_matrix.sum(axis=0)
    degree = feature_matrix @ feature_sum
    degree[degree == 0] = 1.0
    normalized_features = sp.diags(
        1.0 / np.sqrt(degree), format="csr"
    ).dot(feature_matrix)
    representation = power_iteration(
        normalized_features,
        transition,
        int(config["T"]),
        float(config["alpha"]),
    )
    print("M-S2CAG starting modularity decomposition", flush=True)
    embedding = KSI_decompose_B(
        representation,
        dim=graph.num_classes,
        tau=int(config["tau"]),
        gamma=float(config["gamma"]),
    )
    print("M-S2CAG starting sparse-safe SNEM rounding", flush=True)
    predictions = SNEM_rounding(
        embedding,
        T=int(config["snem_iterations"]),
    )

    write_result(
        args=args,
        method="M-S2CAG",
        method_key="ms2cag",
        started=started,
        implementation=str(MS2CAG_ROOT / "src/run.py"),
        predictions=predictions,
        labels=graph.y,
        num_classes=graph.num_classes,
        details={
            "adapter": "NumPy/SciPy execution using original func.py operators",
            "cluster_assignment": "original SNEM_rounding",
            "compatibility_fix": "sparse-left product (Y.T @ V).T replaces V.T.dot(Y)",
            "feature_preprocess": "released TF-IDF/L2",
        },
    )


if __name__ == "__main__":
    main()
