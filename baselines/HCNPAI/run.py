import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.HCNPAI.model import HCNPAI
from baselines.common import (
    MISSING_MECHANISMS,
    evaluate_embeddings,
    load_graph_data,
    mask_node_attributes_with_mechanism,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="HCN-PAI (ICCV 2025) paper-formula reproduction"
    )
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument(
        "--missing_mechanism",
        choices=MISSING_MECHANISMS,
        default="uniform",
    )
    parser.add_argument("--mechanism_strength", type=float, default=3.0)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--imputation_steps", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--smoothing_steps", type=int, default=8)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--eval_every", type=int, default=20)
    parser.add_argument("--kmeans_n_init", type=int, default=20)
    parser.add_argument(
        "--checkpoint_selection",
        choices=["best_acc", "final"],
        default="best_acc",
    )
    parser.add_argument(
        "--cluster_distance",
        choices=["euclidean", "cosine"],
        default="euclidean",
    )
    parser.add_argument(
        "--imputation_affinity",
        choices=["paper", "row_normalized"],
        default="paper",
        help=(
            "paper uses A=H D_E^-1 H^T exactly; row_normalized is only a "
            "numerical diagnostic and is not the default reproduction."
        ),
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


def two_uniform_hyperedges(edge_index):
    source, target = edge_index.detach().cpu().long()
    lower = torch.minimum(source, target)
    upper = torch.maximum(source, target)
    pairs = torch.stack((lower, upper), dim=1)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs = torch.unique(pairs, dim=0)
    if pairs.numel() == 0:
        raise ValueError("The graph contains no non-self edges")
    return pairs.T.contiguous()


def affinity_from_hyperedges(hyperedge_index, num_nodes, device):
                                                                   
    source, target = hyperedge_index.to(device)
    rows = torch.cat((source, source, target, target))
    columns = torch.cat((source, target, source, target))
    values = torch.full(
        (rows.numel(),),
        0.5,
        dtype=torch.float32,
        device=device,
    )
    affinity = torch.sparse_coo_tensor(
        torch.stack((rows, columns)),
        values,
        size=(num_nodes, num_nodes),
        device=device,
    ).coalesce()
    return affinity


def row_normalize_sparse(matrix):
    matrix = matrix.coalesce()
    rows, columns = matrix.indices()
    values = matrix.values()
    degree = torch.zeros(
        matrix.size(0),
        dtype=values.dtype,
        device=values.device,
    )
    degree.index_add_(0, rows, values)
    normalized = values / degree[rows].clamp_min(1e-12)
    return torch.sparse_coo_tensor(
        torch.stack((rows, columns)),
        normalized,
        matrix.size(),
        device=values.device,
    ).coalesce()


def symmetric_normalized_with_self_loops(matrix):
    matrix = matrix.coalesce()
    num_nodes = matrix.size(0)
    identity = torch.arange(num_nodes, device=matrix.device)
    indices = torch.cat(
        (matrix.indices(), torch.stack((identity, identity))),
        dim=1,
    )
    values = torch.cat(
        (
            matrix.values(),
            torch.ones(
                num_nodes,
                dtype=matrix.dtype,
                device=matrix.device,
            ),
        )
    )
    with_loops = torch.sparse_coo_tensor(
        indices,
        values,
        matrix.size(),
        device=matrix.device,
    ).coalesce()
    rows, columns = with_loops.indices()
    values = with_loops.values()
    degree = torch.zeros(
        num_nodes,
        dtype=values.dtype,
        device=values.device,
    )
    degree.index_add_(0, rows, values)
    inverse_sqrt = degree.clamp_min(1e-12).rsqrt()
    normalized = values * inverse_sqrt[rows] * inverse_sqrt[columns]
    return torch.sparse_coo_tensor(
        torch.stack((rows, columns)),
        normalized,
        matrix.size(),
        device=matrix.device,
    ).coalesce()


def higher_order_imputation(
    original,
    missing_mask,
    affinity,
    steps,
):
                                      
    missing_mask = missing_mask.to(original.device)
    initialized = original.clone()
    initialized[missing_mask] = 0.0
    current = initialized
    for _ in range(int(steps)):
        propagated = torch.sparse.mm(affinity, current)
        current = torch.where(
            missing_mask[:, None],
            propagated,
            initialized,
        )
    if not torch.isfinite(current).all():
        raise FloatingPointError("Non-finite values after HCN-PAI imputation")
    return current


def hypergraph_smoothing(features, affinity, alpha, steps):
                                                                        
    propagation = symmetric_normalized_with_self_loops(affinity)
    alpha = float(alpha)
    steps = int(steps)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if steps < 1:
        raise ValueError("smoothing_steps must be positive")

    propagated = features
    smoothed = alpha * features
    for layer in range(1, steps + 1):
        propagated = torch.sparse.mm(propagation, propagated)
        coefficient = (1.0 - alpha) ** layer
        if layer < steps:
            smoothed = smoothed + alpha * coefficient * propagated
        else:
            smoothed = smoothed + coefficient * propagated
    return smoothed


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_graph_data(args.dataset)
    masked, missing_mask, missing_index = mask_node_attributes_with_mechanism(
        data.x,
        args.missing_rate,
        args.seed,
        mechanism=args.missing_mechanism,
        edge_index=data.edge_index,
        strength=args.mechanism_strength,
    )
    del masked

    hyperedge_index = two_uniform_hyperedges(data.edge_index).to(device)
    affinity = affinity_from_hyperedges(
        hyperedge_index,
        data.num_nodes,
        device,
    )
    imputation_affinity = affinity
    if args.imputation_affinity == "row_normalized":
        imputation_affinity = row_normalize_sparse(affinity)

    reconstructed = higher_order_imputation(
        data.x.to(device),
        missing_mask,
        imputation_affinity,
        args.imputation_steps,
    )
    smoothed = hypergraph_smoothing(
        reconstructed,
        affinity,
        args.alpha,
        args.smoothing_steps,
    )
    affinity_dense = affinity.to_dense()

    model = HCNPAI(
        data.num_features,
        hidden_features=args.hidden_dim,
        out_features=args.embedding_dim,
        beta=args.beta,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_metrics = None
    best_epoch = None
    best_predictions = None
    best_embedding = None
    final_metrics = None
    final_predictions = None
    final_embedding = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss, node_loss, edge_loss, _, _ = model(
            smoothed,
            affinity_dense,
            hyperedge_index,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        should_eval = epoch % args.eval_every == 0 or epoch == args.epochs
        if not should_eval:
            continue
        model.eval()
        embedding = model.fused_embedding(smoothed)
        metrics, predictions = evaluate_embeddings(
            embedding,
            data.y.numpy(),
            data.num_classes,
            seed=args.seed,
            n_init=args.kmeans_n_init,
            l2_normalize=args.cluster_distance == "cosine",
        )
        final_metrics = metrics
        final_predictions = predictions
        final_embedding = embedding
        if best_metrics is None or metrics["ACC"] > best_metrics["ACC"]:
            best_metrics = metrics
            best_epoch = epoch
            best_predictions = predictions.copy()
            best_embedding = embedding.detach().clone()
        print(
            f"epoch={epoch:04d} loss={loss.item():.6f} "
            f"node={node_loss.item():.6f} edge={edge_loss.item():.6f} "
            f"ACC={metrics['ACC']:.2f} NMI={metrics['NMI']:.2f} "
            f"ARI={metrics['ARI']:.2f} F1={metrics['F1']:.2f}",
            flush=True,
        )

    if args.checkpoint_selection == "best_acc":
        selected_metrics = best_metrics
        selected_epoch = best_epoch
        selected_predictions = best_predictions
        selected_embedding = best_embedding
    else:
        selected_metrics = final_metrics
        selected_epoch = args.epochs
        selected_predictions = final_predictions
        selected_embedding = final_embedding

    result = {
        "method": "HCN-PAI",
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": args.missing_rate,
        "missing_mechanism": args.missing_mechanism,
        "mechanism_strength": args.mechanism_strength,
        "mask_protocol": (
            f"VISTA exact-count row-wise {args.missing_mechanism} masking; "
            "masked rows set to zero"
        ),
        "graph_adaptation": (
            "Each unique undirected graph edge is one two-node hyperedge"
        ),
        "num_nodes": data.num_nodes,
        "num_hyperedges": int(hyperedge_index.size(1)),
        "masked_nodes": int(missing_index.numel()),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "selected_epoch": selected_epoch,
        "checkpoint_selection": args.checkpoint_selection,
        "final_metrics": final_metrics,
        "config": {
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "hidden_dim": args.hidden_dim,
            "embedding_dim": args.embedding_dim,
            "imputation_steps": args.imputation_steps,
            "imputation_affinity": args.imputation_affinity,
            "alpha": args.alpha,
            "smoothing_steps": args.smoothing_steps,
            "beta": args.beta,
            "eval_every": args.eval_every,
            "kmeans_n_init": args.kmeans_n_init,
            "cluster_distance": args.cluster_distance,
            "checkpoint_selection": args.checkpoint_selection,
            "undisclosed_by_paper": [
                "MLP dimensions and activations",
                "learning rate and weight decay",
                "imputation iteration count",
                "selected alpha, smoothing depth, and beta per dataset",
                "KMeans n_init",
            ],
        },
        "diagnostics": {
            "reconstructed_abs_max": float(reconstructed.abs().max().item()),
            "smoothed_abs_max": float(smoothed.abs().max().item()),
            "embedding_std": float(selected_embedding.std().item()),
            "num_predicted_clusters": int(
                np.unique(selected_predictions).size
            ),
            "smallest_cluster": int(np.bincount(selected_predictions).min()),
            "largest_cluster": int(np.bincount(selected_predictions).max()),
        },
        "evaluation_protocol": (
            "VISTA Hungarian ACC, arithmetic NMI, ARI, Hungarian macro-F1"
        ),
        **selected_metrics,
    }
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main(parse_args())
