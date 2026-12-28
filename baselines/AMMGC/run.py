import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.AMMGC.model import AMMGC
from baselines.common import (
    MISSING_MECHANISMS,
    evaluate_embeddings,
    load_graph_data,
    mask_node_attributes_with_mechanism,
)
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import to_torch_sparse_tensor


def parse_args():
    parser = argparse.ArgumentParser(description="AMMGC reproduction")
    parser.add_argument("--dataset", default="Wiki")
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
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--imputation_steps", type=int, default=3)
    parser.add_argument("--filter_layers", type=int, default=3)
    parser.add_argument("--tradeoff", type=float, default=0.1)
    parser.add_argument("--confidence_ratio", type=float, default=0.5)
    parser.add_argument(
        "--guidance_warmup",
        type=int,
        default=0,
        help=(
            "Diagnostic number of structure-only epochs before enabling "
            "high-confidence guidance; the paper does not disclose a warm-up."
        ),
    )
    parser.add_argument(
        "--noise_std",
        type=float,
        default=0.01,
        help=(
            "Gaussian standard deviation. The paper writes N(0, 0.01) "
            "without clarifying whether 0.01 is variance or standard deviation."
        ),
    )
    parser.add_argument(
        "--mask_mode",
        choices=["independent", "shared"],
        default="shared",
        help=(
            "The project-local external reference uses one shared node mask; "
            "independent retains the paper-formula diagnostic protocol."
        ),
    )
    parser.add_argument(
        "--feature_norm",
        choices=["none", "l1", "l2", "log1p_l2"],
        default="none",
    )
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--kmeans_n_init", type=int, default=4)
    parser.add_argument(
        "--cluster_distance",
        choices=["euclidean", "cosine"],
        default="euclidean",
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
        edge_index,
        num_nodes=num_nodes,
        add_self_loops=True,
    )
    return to_torch_sparse_tensor(
        edge_index,
        edge_attr=edge_weight,
        size=(num_nodes, num_nodes),
    )


def context_aware_imputation(
    original,
    missing_masks,
    adjacency,
    steps,
    noise_std=0.1,
):
    noise = torch.randn_like(original) * noise_std
    raw_views = [original, original + noise]
    completed = []
    for raw_view, missing_mask in zip(raw_views, missing_masks):
        observed = ~missing_mask
        current = raw_view.clone()
        current[missing_mask] = 0.0
        for _ in range(steps):
            propagated = torch.sparse.mm(adjacency, current)
            current[missing_mask] = propagated[missing_mask]
            current[observed] = raw_view[observed]
        completed.append(current)
    return completed


def smooth_views(views, adjacency, layers):
    smoothed = []
    for view in views:
        for _ in range(layers):
            view = torch.sparse.mm(adjacency, view)
        smoothed.append(view)
    return smoothed


def normalize_features(features, mode):
    if mode == "none":
        return features
    if mode == "l1":
        return F.normalize(features, p=1, dim=1)
    if mode == "l2":
        return F.normalize(features, p=2, dim=1)
    if mode == "log1p_l2":
        return F.normalize(torch.log1p(features.clamp_min(0)), p=2, dim=1)
    raise ValueError(f"Unknown feature normalization: {mode}")


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_graph_data(args.dataset)
    features = normalize_features(data.x, args.feature_norm)
    _, first_missing_mask, _ = mask_node_attributes_with_mechanism(
        data.x,
        args.missing_rate,
        args.seed,
        mechanism=args.missing_mechanism,
        edge_index=data.edge_index,
        strength=args.mechanism_strength,
    )
    if args.mask_mode == "independent":
        _, second_missing_mask, _ = mask_node_attributes_with_mechanism(
            data.x,
            args.missing_rate,
            args.seed + 1,
            mechanism=args.missing_mechanism,
            edge_index=data.edge_index,
            strength=args.mechanism_strength,
        )
    else:
        second_missing_mask = first_missing_mask.clone()
    missing_masks = [
        first_missing_mask.to(device),
        second_missing_mask.to(device),
    ]

    adjacency = normalized_adjacency(data.edge_index, data.num_nodes).to(device)
    views = context_aware_imputation(
        features.to(device),
        missing_masks,
        adjacency,
        args.imputation_steps,
        noise_std=args.noise_std,
    )
    views = smooth_views(views, adjacency, args.filter_layers)
    structure_adjacency = adjacency.to_dense()

    model = AMMGC(
        data.num_features,
        hidden_features=args.hidden,
        out_features=args.embedding_dim,
        tradeoff=args.tradeoff,
        confidence_ratio=args.confidence_ratio,
        kmeans_seed=args.seed,
        kmeans_n_init=args.kmeans_n_init,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_metrics = None
    best_epoch = None
    best_predictions = None
    best_embedding_std = None
    final_metrics = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss, structure, guidance, _ = model(
            views,
            structure_adjacency,
            data.num_classes,
            use_guidance=epoch > args.guidance_warmup,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        should_eval = epoch % args.eval_every == 0 or epoch == args.epochs
        if not should_eval:
            continue

        model.eval()
        with torch.no_grad():
            _, embedding = model.encode(views)
        metrics, predictions = evaluate_embeddings(
            embedding,
            data.y.numpy(),
            data.num_classes,
            seed=args.seed,
            n_init=args.kmeans_n_init,
            l2_normalize=args.cluster_distance == "cosine",
        )
        final_metrics = metrics
        print(
            f"epoch={epoch:04d} loss={loss.item():.6f} "
            f"structure={structure.item():.6f} guidance={guidance.item():.6f} "
            f"ACC={metrics['ACC']:.2f} NMI={metrics['NMI']:.2f} "
            f"ARI={metrics['ARI']:.2f} F1={metrics['F1']:.2f}",
            flush=True,
        )
        if best_metrics is None or metrics["ACC"] > best_metrics["ACC"]:
            best_metrics = metrics
            best_epoch = epoch
            best_predictions = predictions.copy()
            best_embedding_std = float(embedding.std().item())

    result = {
        "method": "AMMGC",
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": args.missing_rate,
        "missing_mechanism": args.missing_mechanism,
        "mechanism_strength": args.mechanism_strength,
        "epochs": args.epochs,
        "eval_every": args.eval_every,
        "best_epoch": best_epoch,
        "mask_mode": args.mask_mode,
        "config": {
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "hidden_dim": args.hidden,
            "embedding_dim": args.embedding_dim,
            "imputation_steps": args.imputation_steps,
            "filter_layers": args.filter_layers,
            "tradeoff": args.tradeoff,
            "confidence_ratio": args.confidence_ratio,
            "noise_std": args.noise_std,
            "feature_norm": args.feature_norm,
            "kmeans_n_init": args.kmeans_n_init,
            "cluster_distance": args.cluster_distance,
        },
        "diagnostics": {
            "embedding_std": best_embedding_std,
            "num_predicted_clusters": int(np.unique(best_predictions).size),
            "smallest_cluster": int(np.bincount(best_predictions).min()),
            "largest_cluster": int(np.bincount(best_predictions).max()),
        },
        "final_metrics": final_metrics,
        **best_metrics,
    }
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main(parse_args())
