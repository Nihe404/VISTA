                      
                                                               

from __future__ import annotations

import gc
import sys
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
MAGI_ROOT = PROJECT_ROOT / "baselines/upstream/MAGI"
sys.path.insert(0, str(MAGI_ROOT))

from magi.model import Encoder, Model              
from magi.neighbor_sampler import NeighborSampler              
from magi.utils import get_mask              


def main():
    args = parse_adapter_args()
    started = time.time()
    set_seed(args.seed)
    config = config_for_dataset("magi", args.dataset)
    graph, features, _ = load_masked_graph(
        args.dataset, args.missing_rate, args.seed
    )

    edge_index = to_undirected(
        add_remaining_self_loops(
            graph.edge_index,
            num_nodes=graph.num_nodes,
        )[0],
        num_nodes=graph.num_nodes,
    )
    adjacency = SparseTensor(
        row=edge_index[0],
        col=edge_index[1],
        sparse_sizes=(graph.num_nodes, graph.num_nodes),
    ).fill_value_(1.0)

    hidden = [int(value) for value in config["hidden_channels"]]
    sizes = [int(value) for value in config["neighbor_sizes"]]
    train_loader = NeighborSampler(
        edge_index,
        adjacency,
        is_train=True,
        node_idx=None,
        wt=int(config["num_walks"]),
        wl=int(config["walk_length"]),
        sizes=sizes,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        drop_last=True,
        num_workers=int(config["num_workers"]),
    )
    test_loader = NeighborSampler(
        edge_index,
        adjacency,
        is_train=False,
        node_idx=None,
        sizes=sizes,
        batch_size=int(config["inference_batch_size"]),
        shuffle=False,
        drop_last=False,
        num_workers=int(config["num_workers"]),
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    encoder = Encoder(
        graph.num_features,
        hidden_channels=hidden,
        dropout=float(config["dropout"]),
        ns=float(config["negative_slope"]),
    ).to(device)
    model = Model(
        encoder,
        in_channels=hidden[-1],
        project_hidden=None,
        tau=float(config["tau"]),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    features = features.to(device)
    epochs = int(args.smoke_epochs or config["epochs"])
    duration_minutes = (
        args.max_duration_minutes
        if args.max_duration_minutes is not None
        else config["max_duration_minutes"]
    )
    deadline = time.time() + float(duration_minutes) * 60.0

    for epoch in range(1, epochs):
        model.train()
        for (_, node_ids, sampled_adjs), batch_adjacency, _ in train_loader:
            sampled_adjs = (
                [sampled_adjs] if len(hidden) == 1 else list(sampled_adjs)
            )
            sampled_adjs = [item.to(device) for item in sampled_adjs]
            positive_mask = get_mask(batch_adjacency)
            optimizer.zero_grad(set_to_none=True)
            output = model(features[node_ids].to(device), adjs=sampled_adjs)
            output = F.normalize(output, p=2, dim=1)
            loss = model.loss(output, positive_mask)
            loss.backward()
            optimizer.step()
            print(
                f"epoch={epoch:04d} loss={float(loss):.6f}",
                flush=True,
            )
            if time.time() >= deadline:
                break
        if time.time() >= deadline:
            print(
                f"MAGI released {float(duration_minutes):g}-minute "
                "training cap reached",
                flush=True,
            )
            break

    model.eval()
    embeddings = []
    with torch.no_grad():
        for (_, node_ids, sampled_adjs), _, _ in test_loader:
            sampled_adjs = (
                [sampled_adjs] if len(hidden) == 1 else list(sampled_adjs)
            )
            sampled_adjs = [item.to(device) for item in sampled_adjs]
            output = model(features[node_ids].to(device), adjs=sampled_adjs)
            embeddings.append(output.detach().cpu().float())
    embedding = F.normalize(torch.cat(embeddings, dim=0), p=2, dim=1)
    if args.save_embeddings is not None:
        args.save_embeddings.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dataset": args.dataset,
                "seed": args.seed,
                "missing_rate": args.missing_rate,
                "training_epochs_completed": epoch if epochs > 1 else 0,
                "embedding": embedding.half(),
                "labels": graph.y.cpu(),
            },
            args.save_embeddings,
        )

                                                                          
                                                           
    del embeddings, model, encoder, optimizer, features, sampled_adjs, output
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    write_result(
        args=args,
        method="MAGI",
        method_key="magi",
        started=started,
        implementation=str(MAGI_ROOT / "train_sage.py"),
        embeddings=embedding,
        labels=graph.y,
        num_classes=graph.num_classes,
        details={
            "adapter": "original MAGI Model/NeighborSampler training loop",
            "large_graph_entry": "train_sage.py",
            "training_epochs_completed": epoch if epochs > 1 else 0,
            "max_duration_minutes": float(duration_minutes),
        },
    )


if __name__ == "__main__":
    main()
