import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import to_torch_sparse_tensor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.common import evaluate_embeddings, load_graph_data, mask_node_attributes
from baselines.CSAGC.model import (
    CSAGC,
    global_consistency_loss,
    implicit_topology_loss,
    local_consistency_loss,
    split_observed_nodes,
)


def parse_args():
    parser = argparse.ArgumentParser(description="CSAGC reproduction")
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--view_hops", type=int, nargs=2, default=[2, 20])
    parser.add_argument("--max_ball_size", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--local_threshold", type=float, default=0.9)
    parser.add_argument("--eval_every", type=int, default=20)
    parser.add_argument("--eval_n_init", type=int, default=100)
    parser.add_argument(
        "--cluster_distance",
        choices=["euclidean", "cosine"],
        default="euclidean",
    )
    parser.add_argument(
        "--checkpoint_selection",
        choices=["final", "best_acc"],
        default="final",
        help="Report the final representation or the best scheduled checkpoint.",
    )
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def normalized_adjacency(edge_index, num_nodes):
    edge_index, edge_weight = gcn_norm(
        edge_index, num_nodes=num_nodes, add_self_loops=True
    )
    return to_torch_sparse_tensor(
        edge_index,
        edge_attr=edge_weight,
        size=(num_nodes, num_nodes),
    ).coalesce()


def generate_multihop_view(
    masked_x,
    original_observed,
    observed_mask,
    adjacency,
    hops,
):
    view = masked_x.clone()
    for _ in range(int(hops)):
        view = 0.5 * (torch.sparse.mm(adjacency, view) + masked_x)
        view[observed_mask] = original_observed[observed_mask]
    return view


def recursive_granular_balls(features, maximum_size, seed):
    features_numpy = features.detach().cpu().numpy()
    pending = [np.arange(features_numpy.shape[0], dtype=np.int64)]
    completed = []
    split_index = 0
    while pending:
        members = pending.pop()
        if members.size <= maximum_size:
            completed.append(members)
            continue
        model = KMeans(
            n_clusters=2,
            n_init=1,
            init="random",
            random_state=int(seed + split_index),
        )
        labels = model.fit_predict(features_numpy[members])
        split_index += 1
        left = members[labels == 0]
        right = members[labels == 1]
        if left.size == 0 or right.size == 0:
            midpoint = members.size // 2
            left, right = members[:midpoint], members[midpoint:]
        pending.extend([left, right])

    singletons = [ball for ball in completed if ball.size == 1]
    completed = [ball for ball in completed if ball.size > 1]
    if not completed:
        return [np.arange(features_numpy.shape[0], dtype=np.int64)]
    centers = np.stack(
        [features_numpy[ball].mean(axis=0) for ball in completed]
    )
    for singleton in singletons:
        point = features_numpy[singleton[0]]
        destination = np.square(centers - point).sum(axis=1).argmin()
        completed[destination] = np.concatenate(
            [completed[destination], singleton]
        )
        centers[destination] = features_numpy[
            completed[destination]
        ].mean(axis=0)
    return completed


def pooled_patterns_and_topology(features, balls):
    num_nodes = features.size(0)
    pooled = torch.empty_like(features)
    topology = torch.zeros(
        (num_nodes, num_nodes), dtype=torch.bool, device=features.device
    )
    for ball_numpy in balls:
        ball = torch.as_tensor(
            ball_numpy, dtype=torch.long, device=features.device
        )
        pooled[ball] = features[ball].mean(dim=0)
        topology[ball[:, None], ball[None, :]] = True
    topology.fill_diagonal_(False)
    return pooled, topology


def build_original_topology(edge_index, num_nodes):
    topology = torch.zeros(
        (num_nodes, num_nodes), dtype=torch.bool, device=edge_index.device
    )
    topology[edge_index[0], edge_index[1]] = True
    topology.fill_diagonal_(False)
    return topology


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_graph_data(args.dataset)
    masked_x, missing_mask, _ = mask_node_attributes(
        data.x, args.missing_rate, args.seed
    )
    original = data.x.to(device)
    masked_x = masked_x.to(device)
    observed_mask = (~missing_mask).to(device)
    edge_index = data.edge_index.to(device)
    adjacency = normalized_adjacency(edge_index, data.num_nodes)

    input_views = [
        generate_multihop_view(
            masked_x,
            original,
            observed_mask,
            adjacency,
            hops,
        )
        for hops in args.view_hops
    ]
    pooled_patterns = []
    constructed_topologies = []
    for index, view in enumerate(input_views):
        balls = recursive_granular_balls(
            view, args.max_ball_size, args.seed + 1000 * index
        )
        pooled, topology = pooled_patterns_and_topology(view, balls)
        pooled_patterns.append(pooled)
        constructed_topologies.append(topology)
        print(
            f"view={index} hops={args.view_hops[index]} "
            f"granular_balls={len(balls)}",
            flush=True,
        )

    original_topology = build_original_topology(
        edge_index, data.num_nodes
    )
    consensus_topology = original_topology.clone()
    for topology in constructed_topologies:
        consensus_topology &= topology
    positive_consensus = consensus_topology[
        edge_index[0], edge_index[1]
    ]
    any_topology = original_topology.clone()
    for topology in constructed_topologies:
        any_topology |= topology
    negative_mask = ~any_topology
    negative_mask.fill_diagonal_(False)
    same_class = data.y.to(device)[:, None].eq(data.y.to(device)[None, :])
    same_class.fill_diagonal_(False)
    true_consensus = (consensus_topology & same_class).sum().item()
    consensus_edge_count = consensus_topology.sum().item()
    same_class_count = same_class.sum().item()
    consensus_precision = true_consensus / max(consensus_edge_count, 1)
    consensus_recall = true_consensus / max(same_class_count, 1)
    print(
        f"consensus_edges={consensus_edge_count} "
        f"precision={consensus_precision:.6f} "
        f"recall={consensus_recall:.6f}",
        flush=True,
    )

    model = CSAGC(
        data.num_features,
        latent_dim=args.latent_dim,
        num_views=2,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    subset_generator = torch.Generator(device="cpu")
    subset_generator.manual_seed(int(args.seed))
    best_epoch = None
    best_metrics = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        _, embeddings, reconstructions, _, consensus = model(
            input_views, pooled_patterns
        )
        topology, positive, negative = implicit_topology_loss(
            consensus,
            edge_index,
            positive_consensus,
            negative_mask,
            progress=epoch / args.epochs,
            alpha=args.alpha,
        )
        subsets = split_observed_nodes(observed_mask, subset_generator)
        global_consistency = global_consistency_loss(
            reconstructions, original, subsets
        )
        local_consistency = local_consistency_loss(
            embeddings, args.local_threshold
        )
        loss = (
            topology
            + args.beta * global_consistency
            + local_consistency
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                _, _, _, weights, evaluated_consensus = model(
                    input_views, pooled_patterns
                )
            checkpoint_metrics, _ = evaluate_embeddings(
                evaluated_consensus,
                data.y.numpy(),
                data.num_classes,
                seed=args.seed,
                n_init=args.eval_n_init,
                l2_normalize=args.cluster_distance == "cosine",
            )
            if (
                best_metrics is None
                or checkpoint_metrics["ACC"] > best_metrics["ACC"]
            ):
                best_epoch = epoch
                best_metrics = checkpoint_metrics
            print(
                f"epoch={epoch:04d} loss={loss.item():.6f} "
                f"its={topology.item():.6f} pos={positive.item():.6f} "
                f"neg={negative.item():.6f} "
                f"global={global_consistency.item():.6f} "
                f"local={local_consistency.item():.6f} "
                f"ACC={checkpoint_metrics['ACC']:.2f} "
                f"z_std={evaluated_consensus.std().item():.6f} "
                f"fusion={torch.stack(weights).mean().item():.4f}",
                flush=True,
            )

    model.eval()
    with torch.no_grad():
        _, _, _, _, consensus = model(input_views, pooled_patterns)
    final_metrics, _ = evaluate_embeddings(
        consensus,
        data.y.numpy(),
        data.num_classes,
        seed=args.seed,
        n_init=args.eval_n_init,
        l2_normalize=args.cluster_distance == "cosine",
    )
    metrics = (
        best_metrics
        if args.checkpoint_selection == "best_acc"
        else final_metrics
    )
    result = {
        "method": "CSAGC",
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": args.missing_rate,
        "cluster_distance": args.cluster_distance,
        "checkpoint_selection": args.checkpoint_selection,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "final_metrics": final_metrics,
        "consensus_edges": consensus_edge_count,
        "consensus_precision": consensus_precision,
        "consensus_recall": consensus_recall,
        **metrics,
    }
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main(parse_args())
