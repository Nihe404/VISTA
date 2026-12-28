                                                                       

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from baselines.common.data import load_graph_data, mask_node_attributes
from baselines.common.evaluation import clustering_metrics, evaluate_embeddings
from baselines.scalable_agc.configs import config_for_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYAGC_ROOT = PROJECT_ROOT / "baselines/upstream/PyAGC"
if str(PYAGC_ROOT) not in sys.path:
    sys.path.insert(0, str(PYAGC_ROOT))


DATASETS = ("Arxiv", "Reddit", "Products", "TwitchGamers")


def parse_adapter_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save_predictions", type=Path, default=None)
    parser.add_argument("--save_embeddings", type=Path, default=None)
    parser.add_argument("--max_duration_minutes", type=float, default=None)
    parser.add_argument(
        "--smoke_epochs",
        type=int,
        default=None,
        help="Test-only epoch cap; never set by the benchmark scheduler.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_masked_graph(dataset: str, missing_rate: float, seed: int):
    graph = load_graph_data(dataset)
    features, missing_mask, _ = mask_node_attributes(
        graph.x,
        missing_rate=missing_rate,
        seed=seed,
    )
    return graph, features, missing_mask


def scipy_adjacency(edge_index: torch.Tensor, num_nodes: int, undirected=True):
    row = edge_index[0].cpu().numpy()
    col = edge_index[1].cpu().numpy()
    adjacency = sp.csr_matrix(
        (np.ones(row.size, dtype=np.float32), (row, col)),
        shape=(num_nodes, num_nodes),
    )
    adjacency.sum_duplicates()
    adjacency.data.fill(1.0)
    if undirected:
        adjacency = adjacency.maximum(adjacency.T).tocsr()
    return adjacency


def symmetric_normalize(adjacency: sp.spmatrix, add_self_loops=True):
    matrix = adjacency.tocsr().astype(np.float32)
    if add_self_loops:
        matrix = matrix + sp.eye(matrix.shape[0], dtype=np.float32, format="csr")
    degree = np.asarray(matrix.sum(axis=1)).reshape(-1)
    inv_sqrt = np.zeros_like(degree, dtype=np.float32)
    nonzero = degree > 0
    inv_sqrt[nonzero] = np.power(degree[nonzero], -0.5)
    scale = sp.diags(inv_sqrt, format="csr")
    return (scale @ matrix @ scale).tocsr()


def method_preprocess(
    adjacency: sp.spmatrix,
    features: torch.Tensor,
    *,
    tfidf: bool,
):
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.preprocessing import normalize

    sym = symmetric_normalize(adjacency, add_self_loops=True)
    row_augmented = sym + sp.eye(sym.shape[0], dtype=np.float32, format="csr")
    row_sum = np.asarray(row_augmented.sum(axis=1)).reshape(-1)
    inv = np.zeros_like(row_sum, dtype=np.float32)
    nonzero = row_sum != 0
    inv[nonzero] = 1.0 / row_sum[nonzero]
    transition = (sp.diags(inv, format="csr") @ row_augmented).tocsr()

    feature_matrix = sp.csr_matrix(features.cpu().numpy())
    if tfidf:
        feature_matrix = TfidfTransformer(norm="l2").fit_transform(feature_matrix)
    else:
        feature_matrix = normalize(feature_matrix, norm="l2")
    return transition, feature_matrix.astype(np.float32)


def write_result(
    *,
    args,
    method: str,
    method_key: str,
    started: float,
    implementation: str,
    embeddings=None,
    predictions=None,
    labels=None,
    num_classes: int | None = None,
    details: dict | None = None,
):
    if (embeddings is None) == (predictions is None):
        raise ValueError("Provide exactly one of embeddings or predictions")
    if labels is None or num_classes is None:
        raise ValueError("labels and num_classes are required")

    if predictions is not None:
        metrics = clustering_metrics(labels, predictions)
        evaluated_predictions = predictions
        backend = "method-native assignments"
    else:
        backend = "triton" if args.dataset == "Products" else "sklearn"
        metrics, evaluated_predictions = evaluate_embeddings(
            embeddings,
            labels,
            num_classes,
            seed=args.seed,
            n_init=20,
            backend=backend,
        )

    config = config_for_dataset(method_key, args.dataset)
    payload = {
        "method": method,
        "method_key": method_key,
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": args.missing_rate,
        "masked_nodes": int(len(labels) * args.missing_rate),
        "mask_protocol": "VISTA row-wise node masking; masked rows are zero",
        "evaluation_protocol": (
            "VISTA Hungarian ACC, arithmetic NMI, ARI, Hungarian macro-F1"
        ),
        "metrics": metrics,
        "config": config,
        "details": {
            "implementation": implementation,
            "parameter_source": config["config_source"],
            "effective_kmeans_backend": backend,
            **(details or {}),
        },
        "runtime_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.save_predictions is not None:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dataset": args.dataset,
                "seed": args.seed,
                "metrics": metrics,
                "labels": torch.as_tensor(labels).cpu(),
                "predictions": torch.as_tensor(evaluated_predictions).cpu(),
            },
            args.save_predictions,
        )
    print("VISTA_METRICS " + json.dumps(payload, sort_keys=True), flush=True)
    return payload
