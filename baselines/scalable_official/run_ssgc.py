                      
                                                                            

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.utils import add_remaining_self_loops, to_undirected
from torch_sparse import SparseTensor

from baselines.scalable_agc.configs import config_for_dataset
from baselines.scalable_official.adapter_common import (
    load_masked_graph,
    parse_adapter_args,
    set_seed,
    write_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SSGC_ROOT = PROJECT_ROOT / "baselines/upstream/SSGC"


def normalized_sparse_adjacency(edge_index, num_nodes, device, extra_self_loop=False):
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
    adjacency = SparseTensor(
        row=edge_index[0],
        col=edge_index[1],
        sparse_sizes=(num_nodes, num_nodes),
    ).fill_value_(1.0).coalesce()
    if extra_self_loop:
        adjacency = adjacency.set_diag(
            adjacency.get_diag() + torch.ones(num_nodes)
        )
    degree = adjacency.sum(dim=1).float()
    inv_sqrt = degree.clamp_min_(1.0).pow_(-0.5)
    adjacency = adjacency.mul(inv_sqrt.view(-1, 1))
    adjacency = adjacency.mul(inv_sqrt.view(1, -1))
    return adjacency.to(device)


def main():
    args = parse_adapter_args()
    started = time.time()
    set_seed(args.seed)
    config = config_for_dataset("ssgc", args.dataset)
    graph, features, _ = load_masked_graph(
        args.dataset, args.missing_rate, args.seed
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.dataset == "Reddit":
        mean = features.mean(dim=0, keepdim=True)
        std = features.std(dim=0, keepdim=True).clamp_min_(1e-12)
        features = (features - mean) / std
    else:
        features = F.normalize(features, p=2, dim=1)
    features = features.to(device)

    adjacency = normalized_sparse_adjacency(
        graph.edge_index,
        graph.num_nodes,
        device,
        extra_self_loop=args.dataset == "Reddit",
    )
    alpha = float(config["alpha"])
    layers = int(config["num_layers"])
    embedding = features * alpha
    for step in range(layers):
        features = adjacency.matmul(features)
        if args.dataset == "Reddit":
            embedding = embedding + (1.0 - alpha) / layers * features
        else:
                                                                         
            embedding = embedding + features / layers
        print(f"SSGC propagation {step + 1}/{layers}", flush=True)

    write_result(
        args=args,
        method="SSGC",
        method_key="ssgc",
        started=started,
        implementation=(
            str(SSGC_ROOT / "utils.py")
            if args.dataset == "Reddit"
            else str(SSGC_ROOT / "ogb-iclr2021/arxiv/ssgc-mlp.py")
        ),
        embeddings=embedding.detach().cpu(),
        labels=graph.y,
        num_classes=graph.num_classes,
        details={
            "adapter": "original sparse SSGC propagation equation",
            "route": "released Reddit sparse path"
            if args.dataset == "Reddit"
            else "released OGB sparse path",
        },
    )


if __name__ == "__main__":
    main()
