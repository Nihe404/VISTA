                                                                                

from __future__ import annotations

import json
import os

import torch

from baselines.common.data import load_graph_data, mask_node_attributes
from baselines.common.evaluation import evaluate_embeddings


def load_dgl_graph(dataset_name):
    import dgl

    aliases = {
        "ogbn-arxiv": "Arxiv",
        "arxiv": "Arxiv",
        "reddit": "Reddit",
        "ogbn-products": "Products",
        "products": "Products",
        "twitchgamers": "TwitchGamers",
    }
    local_name = aliases.get(dataset_name.lower())
    if local_name is None:
        raise ValueError(f"Unsupported VISTA protocol dataset: {dataset_name}")
    source = load_graph_data(local_name)
    missing_rate = float(os.environ.get("VISTA_MISSING_RATE", "0.6"))
    seed = int(os.environ.get("VISTA_MASK_SEED", "0"))
    features, missing_mask, _ = mask_node_attributes(
        source.x,
        missing_rate=missing_rate,
        seed=seed,
    )
    graph = dgl.graph(
        (source.edge_index[0], source.edge_index[1]),
        num_nodes=source.num_nodes,
    )
    graph.ndata["feat"] = features
    empty = torch.empty(0, dtype=torch.long)
    return graph, source.y, empty, empty, empty, int(missing_mask.sum())


def evaluate_and_record(embeddings, labels, num_classes, seed):
    kmeans_backend = os.environ.get("VISTA_KMEANS_BACKEND", "sklearn")
    metrics, _ = evaluate_embeddings(
        embeddings,
        labels,
        num_classes,
        seed=int(seed),
        n_init=20,
        backend=kmeans_backend,
    )
    output = os.environ.get("VISTA_EVAL_JSONL")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "metrics": metrics,
                        "num_samples": int(len(labels)),
                        "kmeans_backend": kmeans_backend,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    print("VISTA_PROTOCOL_METRICS " + json.dumps(metrics, sort_keys=True))
    return metrics
