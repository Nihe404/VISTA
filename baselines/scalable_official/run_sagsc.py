                      
                                                                        

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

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
SAGSC_ROOT = PROJECT_ROOT / "baselines/upstream/SAGSC"


def square_feature_map(values, bias):
    transformer = PolynomialFeatures(include_bias=True)
    output = transformer.fit_transform(values).astype(np.float32, copy=False)
    coefficients = np.ones(len(transformer.powers_), dtype=np.float32)
    degree_two = (transformer.powers_ == 1).sum(axis=1) == 2
    degree_one = (transformer.powers_ == 1).sum(axis=1) == 1
    coefficients[degree_two] = np.sqrt(2.0)
    coefficients[degree_one] = np.sqrt(2.0 * bias)
    coefficients[0] = bias
    output *= coefficients
    return output


def main():
    args = parse_adapter_args()
    started = time.time()
    set_seed(args.seed)
    config = config_for_dataset("sagsc", args.dataset)
    graph, features, _ = load_masked_graph(
        args.dataset, args.missing_rate, args.seed
    )
    adjacency = scipy_adjacency(
        graph.edge_index, graph.num_nodes, undirected=True
    )
    transition, feature_matrix = method_preprocess(
        adjacency, features, tfidf=True
    )
    propagated = feature_matrix.toarray().astype(np.float32, copy=False)
    power = int(config["propagation_steps"])
    for step in range(power):
        propagated = transition.dot(propagated).astype(np.float32, copy=False)
        print(f"SAGSC propagation {step + 1}/{power}", flush=True)

    centered = StandardScaler(with_std=False).fit_transform(propagated)
    first = TruncatedSVD(graph.num_classes)
    first.fit(centered.T)
    left_vectors = first.components_.T.astype(np.float32, copy=False)
    kernel = square_feature_map(left_vectors, float(config["bias"]))
    row_degree = kernel @ kernel.sum(axis=0)
    row_degree = np.maximum(row_degree, 1e-12)
    kernel /= np.sqrt(row_degree)[:, None]
    second = TruncatedSVD(graph.num_classes + 1)
    second.fit(kernel.T)
    embedding = second.components_.T[:, 1 : graph.num_classes + 1]

    write_result(
        args=args,
        method="SAGSC",
        method_key="sagsc",
        started=started,
        implementation=str(SAGSC_ROOT / "run.py"),
        embeddings=embedding,
        labels=graph.y,
        num_classes=graph.num_classes,
        details={
            "adapter": "NumPy/SciPy execution of released SAGSC equations",
            "feature_preprocess": "released TF-IDF/L2",
        },
    )


if __name__ == "__main__":
    main()
