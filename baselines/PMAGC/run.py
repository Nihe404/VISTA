import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import subgraph, to_torch_sparse_tensor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.common import evaluate_embeddings, load_graph_data
from baselines.PMAGC.model import PMAGC, deterministic_kmeans


PAPER_CONFIGS = {
    "cora": {
        "sigma": 0.01,
        "lambda_alignment": 0.1,
        "lambda_contrastive": 0.1,
    },
    "citeseer": {
        "sigma": 0.001,
        "lambda_alignment": 1.0,
        "lambda_contrastive": 0.1,
    },
    "pubmed": {
        "sigma": 0.001,
        "lambda_alignment": 1.0,
        "lambda_contrastive": 0.01,
    },
    "photo": {
        "sigma": 0.001,
        "lambda_alignment": 0.1,
        "lambda_contrastive": 0.01,
    },
    "cs": {
        "sigma": 0.001,
        "lambda_alignment": 1.0,
        "lambda_contrastive": 0.01,
    },
    "physics": {
        "sigma": 0.001,
        "lambda_alignment": 0.01,
        "lambda_contrastive": 0.01,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="PMAGC reproduction")
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup_epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--edge_mask_rate", type=float, default=0.5)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--lambda_alignment", type=float, default=None)
    parser.add_argument("--lambda_contrastive", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument(
        "--edge_loss",
        choices=["sampled", "dense"],
        default="sampled",
    )
    parser.add_argument(
        "--edge_mask_mode",
        choices=["directed", "undirected"],
        default="directed",
    )
    parser.add_argument(
        "--prototype_weighting",
        choices=["uniform", "confidence"],
        default="uniform",
    )
    parser.add_argument(
        "--feature_norm",
        choices=["none", "l1", "l2"],
        default="none",
    )
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--kmeans_n_init", type=int, default=4)
    parser.add_argument(
        "--cluster_distance",
        choices=["euclidean", "cosine"],
        default="euclidean",
    )
    parser.add_argument(
        "--checkpoint_selection",
        choices=["best", "final"],
        default="best",
    )
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--save_embedding", type=str, default=None)
    return parser.parse_args()


def resolve_method_config(args):
    dataset = args.dataset.lower()
    paper = PAPER_CONFIGS.get(dataset, PAPER_CONFIGS["cora"])
    return {
        "sigma": paper["sigma"] if args.sigma is None else args.sigma,
        "lambda_alignment": (
            paper["lambda_alignment"]
            if args.lambda_alignment is None
            else args.lambda_alignment
        ),
        "lambda_contrastive": (
            paper["lambda_contrastive"]
            if args.lambda_contrastive is None
            else args.lambda_contrastive
        ),
    }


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
    ).coalesce()


def row_normalized_adjacency(edge_index, num_nodes):
    values = torch.ones(edge_index.size(1), device=edge_index.device)
    degree = torch.zeros(num_nodes, device=edge_index.device)
    degree.scatter_add_(0, edge_index[0], values)
    values = values / degree[edge_index[0]].clamp_min(1.0)
    return torch.sparse_coo_tensor(
        edge_index, values, (num_nodes, num_nodes)
    ).coalesce()


def mask_undirected_edges(edge_index, mask_rate, seed):
    source, target = edge_index
    keep_non_loop = source.ne(target)
    source = source[keep_non_loop]
    target = target[keep_non_loop]
    low = torch.minimum(source, target)
    high = torch.maximum(source, target)
    pairs = torch.unique(torch.stack([low, high], dim=1), dim=0)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    keep_count = max(1, int(pairs.size(0) * (1.0 - mask_rate)))
    order = torch.randperm(pairs.size(0), generator=generator)[:keep_count]
    pairs = pairs[order].to(edge_index.device)
    return torch.cat([pairs.T, pairs[:, [1, 0]].T], dim=1)


def mask_directed_edges(edge_index, mask_rate):
    keep_count = max(1, int(edge_index.size(1) * (1.0 - mask_rate)))
    order = torch.randperm(edge_index.size(1), device=edge_index.device)[:keep_count]
    return edge_index[:, order]


def dense_adjacency(edge_index, num_nodes, device):
    adjacency = torch.zeros((num_nodes, num_nodes), device=device)
    adjacency[edge_index[0], edge_index[1]] = 1.0
    adjacency.fill_diagonal_(1.0)
    return adjacency


def main(args):
    set_seed(args.seed)
    method_config = resolve_method_config(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_graph_data(args.dataset)
    features = data.x
    if args.feature_norm == "l1":
        features = F.normalize(features, p=1, dim=1)
    elif args.feature_norm == "l2":
        features = F.normalize(features, p=2, dim=1)
    torch.manual_seed(args.seed)
    num_missing = int(features.size(0) * args.missing_rate)
    missing_index = torch.randperm(features.size(0))[:num_missing]
    missing_mask = torch.zeros(features.size(0), dtype=torch.bool)
    missing_mask[missing_index] = True
    masked_x = features.clone()
    masked_x[missing_mask] = 0.0
    observed_mask = (~missing_mask).to(device)
    edge_index = data.edge_index.to(device)
    original = masked_x.to(device)

    propagation_adjacency = normalized_adjacency(
        edge_index, data.num_nodes
    )
    propagated = torch.sparse.mm(propagation_adjacency, original)

    observed_nodes = torch.where(observed_mask)[0]
    node_edge_index, _ = subgraph(
        observed_nodes,
        edge_index,
        relabel_nodes=True,
        num_nodes=data.num_nodes,
    )
    if args.edge_mask_mode == "directed":
        masked_edge_index = mask_directed_edges(
            edge_index, args.edge_mask_rate
        )
    else:
        masked_edge_index = mask_undirected_edges(
            edge_index, args.edge_mask_rate, args.seed
        )
    target_adjacency = None
    if args.edge_loss == "dense":
        target_adjacency = dense_adjacency(
            edge_index, data.num_nodes, device
        )

    model = PMAGC(
        data.num_features,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        sigma=method_config["sigma"],
        lambda_alignment=method_config["lambda_alignment"],
        lambda_contrastive=method_config["lambda_contrastive"],
        temperature=args.temperature,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_metrics = None
    best_epoch = None
    best_predictions = None
    best_embedding_std = None
    best_embedding = None
    final_metrics = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        (
            _,
            feature_embedding,
            node_embedding,
            edge_embedding,
        ) = model.encode_views(
            original,
            propagated,
            observed_mask,
            edge_index,
            node_edge_index,
            masked_edge_index,
        )
        if args.edge_loss == "sampled":
            reconstruction = model.sampled_reconstruction_loss(
                edge_embedding, edge_index
            )
        else:
            reconstruction = model.reconstruction_loss(
                edge_embedding, target_adjacency
            )
        with torch.no_grad():
            labels, _, confidence = deterministic_kmeans(
                feature_embedding.detach(),
                data.num_classes,
                seed=args.seed,
                n_init=args.kmeans_n_init,
            )
            if args.prototype_weighting == "uniform":
                confidence = torch.ones_like(confidence)
        alignment, contrastive = model.prototype_losses(
            feature_embedding,
            node_embedding,
            edge_embedding,
            labels,
            confidence,
            observed_mask,
            data.num_classes,
        )
        loss = model.total_loss(
            reconstruction,
            alignment,
            contrastive,
            warmup=epoch <= args.warmup_epochs,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        should_eval = epoch % args.eval_every == 0 or epoch == args.epochs
        if not should_eval:
            continue
        model.eval()
        with torch.no_grad():
            _, current_embedding, _, _ = model.encode_views(
                original,
                propagated,
                observed_mask,
                edge_index,
                node_edge_index,
                masked_edge_index,
            )
        metrics, predictions = evaluate_embeddings(
            current_embedding,
            data.y.numpy(),
            data.num_classes,
            seed=args.seed,
            n_init=args.kmeans_n_init,
            l2_normalize=args.cluster_distance == "cosine",
        )
        final_metrics = metrics
        print(
            f"epoch={epoch:04d} loss={loss.item():.6f} "
            f"edge={reconstruction.item():.6f} "
            f"align={alignment.item():.6f} "
            f"contrast={contrastive.item():.6f} "
            f"ACC={metrics['ACC']:.2f} NMI={metrics['NMI']:.2f} "
            f"ARI={metrics['ARI']:.2f} F1={metrics['F1']:.2f}",
            flush=True,
        )
        if best_metrics is None or metrics["ACC"] > best_metrics["ACC"]:
            best_metrics = metrics
            best_epoch = epoch
            best_predictions = predictions.copy()
            if args.save_embedding:
                best_embedding = current_embedding.detach().cpu().float().clone()
            best_embedding_std = float(current_embedding.std().item())

    if args.checkpoint_selection == "final":
        selected_metrics = final_metrics
        selected_epoch = args.epochs
        selected_predictions = predictions
        selected_embedding_std = float(current_embedding.std().item())
    else:
        selected_metrics = best_metrics
        selected_epoch = best_epoch
        selected_predictions = best_predictions
        selected_embedding_std = best_embedding_std
    result = {
        "method": "PMAGC",
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": args.missing_rate,
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "eval_every": args.eval_every,
        "best_epoch": best_epoch,
        "selected_epoch": selected_epoch,
        "checkpoint_selection": args.checkpoint_selection,
        "config": {
            **method_config,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "embedding_dim": args.embedding_dim,
            "dropout": args.dropout,
            "edge_mask_rate": args.edge_mask_rate,
            "temperature": args.temperature,
            "edge_loss": args.edge_loss,
            "edge_mask_mode": args.edge_mask_mode,
            "prototype_weighting": args.prototype_weighting,
            "feature_norm": args.feature_norm,
            "kmeans_n_init": args.kmeans_n_init,
            "cluster_distance": args.cluster_distance,
        },
        "assumptions": {
            "warmup_epochs": "external reproduction default; paper unspecified",
            "temperature": "fixed empirical default; paper update rule unspecified",
            "reconstruction": (
                "source-compatible sampled positive/negative edge BCE"
                if args.edge_loss == "sampled"
                else "class-balanced full-adjacency BCE"
            ),
        },
        "diagnostics": {
            "embedding_std": selected_embedding_std,
            "num_predicted_clusters": int(np.unique(selected_predictions).size),
            "smallest_cluster": int(np.bincount(selected_predictions).min()),
            "largest_cluster": int(np.bincount(selected_predictions).max()),
        },
        "final_metrics": final_metrics,
        **selected_metrics,
    }
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    if args.save_embedding:
        selected_embedding = (
            current_embedding.detach().cpu().float()
            if args.checkpoint_selection == "final" else best_embedding
        )
        if args.cluster_distance == "cosine":
            selected_embedding = F.normalize(selected_embedding, p=2, dim=1)
        target_path = Path(args.save_embedding)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "method": "PMAGC",
                "dataset": args.dataset,
                "seed": int(args.seed),
                "missing_rate": float(args.missing_rate),
                "best_epoch": int(best_epoch),
                "selected_epoch": int(selected_epoch),
                "checkpoint_selection": args.checkpoint_selection,
                "metrics": selected_metrics,
                "predictions": torch.as_tensor(selected_predictions).cpu(),
                "cluster_distance": args.cluster_distance,
                "embedding": selected_embedding,
                "labels": data.y.detach().cpu(),
                "missing_mask": missing_mask.detach().cpu(),
                "stage": "PMAGC KMeans input after evaluation normalization",
            },
            target_path,
        )
    return result


if __name__ == "__main__":
    main(parse_args())
