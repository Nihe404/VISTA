import argparse
import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from baselines.common import (
    MISSING_MECHANISMS,
    evaluate_embeddings,
    load_graph_data,
    mask_node_attributes_with_mechanism,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PreparedGraph:
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    num_nodes: int
    num_features: int
    num_classes: int
    missing_mask: torch.Tensor
    missing_mechanism: str = "uniform"
    mechanism_strength: float = 3.0
    feature_completion: str = "raw"
    unresolved_missing: int = 0
    mask_sha256: str = ""


def set_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested):
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def observed_neighbor_completion(masked_x, edge_index, missing_mask):
                                                                             
    num_nodes = masked_x.size(0)
    adjacency = sparse_adjacency(edge_index, num_nodes, device="cpu")
    observed = (~missing_mask).to(masked_x.dtype).unsqueeze(1)
    numerator = torch.sparse.mm(adjacency, masked_x * observed)
    denominator = torch.sparse.mm(adjacency, observed).squeeze(1)
    recoverable = missing_mask & denominator.gt(0)

    completed_x = masked_x.clone()
    completed_x[recoverable] = (
        numerator[recoverable] / denominator[recoverable].unsqueeze(1)
    )
    return completed_x, recoverable


def prepare_graph(
    dataset,
    seed,
    missing_rate,
    pca_dim=None,
    feature_completion="raw",
    missing_mechanism="uniform",
    mechanism_strength=3.0,
):
    data = load_graph_data(dataset)
    masked_x, missing_mask, _ = mask_node_attributes_with_mechanism(
        data.x,
        missing_rate=missing_rate,
        seed=seed,
        mechanism=missing_mechanism,
        edge_index=data.edge_index,
        strength=mechanism_strength,
    )
    if feature_completion == "neighbor_mean":
        masked_x, recoverable = observed_neighbor_completion(
            masked_x,
            data.edge_index,
            missing_mask,
        )
    elif feature_completion == "raw":
        recoverable = torch.zeros_like(missing_mask)
    else:
        raise ValueError(f"Unknown feature completion: {feature_completion}")
    if pca_dim is not None:
        output_dim = min(int(pca_dim), masked_x.size(0), masked_x.size(1))
        masked_x = torch.from_numpy(
            PCA(n_components=output_dim, random_state=int(seed)).fit_transform(
                masked_x.numpy()
            )
        ).float()
    return PreparedGraph(
        x=masked_x,
        y=data.y,
        edge_index=data.edge_index,
        num_nodes=data.num_nodes,
        num_features=masked_x.size(1),
        num_classes=data.num_classes,
        missing_mask=missing_mask,
        missing_mechanism=missing_mechanism,
        mechanism_strength=float(mechanism_strength),
        feature_completion=feature_completion,
        unresolved_missing=int((missing_mask & ~recoverable).sum()),
        mask_sha256=hashlib.sha256(missing_mask.numpy().tobytes()).hexdigest(),
    )


def dense_adjacency(edge_index, num_nodes, device="cpu"):
    adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=device)
    source, target = edge_index.to(device)
    adjacency[source, target] = 1.0
    adjacency = torch.maximum(adjacency, adjacency.t())
    adjacency.fill_diagonal_(0.0)
    return adjacency


def sparse_adjacency(edge_index, num_nodes, device="cpu"):
    edge_index = edge_index.to(device)
    reverse = edge_index.flip(0)
    indices = torch.cat([edge_index, reverse], dim=1)
    values = torch.ones(indices.size(1), dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(
        indices,
        values,
        (num_nodes, num_nodes),
        device=device,
    ).coalesce()


def normalize_sparse(adjacency, add_self_loops=True, symmetric=True):
    adjacency = adjacency.coalesce()
    n = adjacency.size(0)
    indices = adjacency.indices()
    values = adjacency.values()
    if add_self_loops:
        diagonal = torch.arange(n, device=indices.device)
        indices = torch.cat([indices, torch.stack([diagonal, diagonal])], dim=1)
        values = torch.cat([values, torch.ones(n, device=values.device)])
        adjacency = torch.sparse_coo_tensor(
            indices, values, adjacency.shape, device=values.device
        ).coalesce()
        indices = adjacency.indices()
        values = adjacency.values()
    degree = torch.zeros(n, device=values.device)
    degree.scatter_add_(0, indices[0], values)
    if symmetric:
        inv = degree.clamp_min(1e-12).pow(-0.5)
        values = values * inv[indices[0]] * inv[indices[1]]
    else:
        values = values / degree[indices[0]].clamp_min(1e-12)
    return torch.sparse_coo_tensor(
        indices, values, adjacency.shape, device=values.device
    ).coalesce()


def normalize_dense(adjacency, add_self_loops=True, symmetric=True):
    result = adjacency.clone()
    if add_self_loops:
        result.fill_diagonal_(1.0)
    degree = result.sum(dim=1)
    if symmetric:
        inv = degree.clamp_min(1e-12).pow(-0.5)
        result = inv[:, None] * result * inv[None, :]
    else:
        result = result / degree[:, None].clamp_min(1e-12)
    return result


def laplacian_filter(adjacency, features, steps):
    normalized = normalize_dense(
        adjacency,
        add_self_loops=True,
        symmetric=True,
    )
    output = features
    for _ in range(int(steps)):
        output = normalized @ output
    return output.float()


def ppr_diffusion(adjacency, alpha):
    normalized = normalize_dense(
        adjacency,
        add_self_loops=True,
        symmetric=True,
    )
    identity = torch.eye(adjacency.size(0), device=adjacency.device)
    return float(alpha) * torch.linalg.solve(
        identity - (1.0 - float(alpha)) * normalized,
        identity,
    )


def target_distribution(q):
    weight = q.square() / q.sum(dim=0).clamp_min(1e-12)
    return (weight.t() / weight.sum(dim=1).clamp_min(1e-12)).t()


def student_t(embedding, centers, freedom=1.0):
    distance = (embedding.unsqueeze(1) - centers).square().sum(dim=2)
    q = 1.0 / (1.0 + distance / float(freedom))
    q = q.pow((float(freedom) + 1.0) / 2.0)
    return q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)


def evaluate(embedding, graph, seed, n_init=20):
    return evaluate_embeddings(
        embedding,
        graph.y,
        graph.num_classes,
        seed=seed,
        n_init=n_init,
    )


def update_best(best, metrics, predictions, epoch, embedding=None):
    if best is None or metrics["ACC"] > best["metrics"]["ACC"]:
        result = {
            "epoch": int(epoch),
            "metrics": metrics,
            "predictions": np.asarray(predictions).tolist(),
        }
        if embedding is not None:
            result["embedding"] = embedding.detach().cpu().clone()
        return result
    return best


def print_metrics(epoch, loss, metrics):
    print(
        f"epoch={epoch:04d} loss={float(loss):.6f} "
        f"ACC={metrics['ACC']:.2f} NMI={metrics['NMI']:.2f} "
        f"ARI={metrics['ARI']:.2f} F1={metrics['F1']:.2f}",
        flush=True,
    )


def write_result(args, method, graph, config, best, final_metrics, extra=None):
    result = {
        "method": method,
        "dataset": args.dataset,
        "seed": int(args.seed),
        "missing_rate": float(args.missing_rate),
        "masked_nodes": int(graph.missing_mask.sum()),
        "missing_mechanism": graph.missing_mechanism,
        "mechanism_strength": graph.mechanism_strength,
        "feature_completion": graph.feature_completion,
        "unresolved_missing_nodes": int(graph.unresolved_missing),
        "mask_sha256": graph.mask_sha256,
        "mask_protocol": (
            f"VISTA exact-count row-wise {graph.missing_mechanism} masking; "
            + (
                "missing rows remain zero"
                if graph.feature_completion == "raw"
                else f"frontend={graph.feature_completion}; completion precedes method PCA"
            )
        ),
        "evaluation_protocol": (
            "VISTA Hungarian ACC, arithmetic NMI, ARI, Hungarian macro-F1"
        ),
        "best_epoch": best["epoch"],
        "best_metrics": best["metrics"],
        "final_metrics": final_metrics,
        "config": config,
    }
    if extra:
        result.update(extra)
    if getattr(args, "save_embeddings", None) and "embedding" in best:
        from baselines.common.embedding_export import save_embedding

        target = Path(args.save_embeddings)
        save_embedding(
            target, best["embedding"], graph.y, graph.missing_mask,
            method=method, dataset=args.dataset, seed=int(args.seed),
            missing_rate=float(args.missing_rate), epoch=int(best["epoch"]),
            metrics=best["metrics"], predictions=torch.as_tensor(best["predictions"]),
            selection="best_ACC",
            stage="sdcn_autoencoder_latent" if method == "SDCN" else "native_kmeans_input",
            metrics_source=(
                "SDCN graph prediction argmax"
                if method == "SDCN" and best["epoch"] > 0 else "KMeans"
            ),
            config=config,
        )
        result["embedding_path"] = str(target)
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def build_parser(method):
    parser = argparse.ArgumentParser(
        description=f"{method} with VISTA's 60% missing-attribute protocol"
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--feature_completion",
        choices=("raw", "neighbor_mean", "fp", "cmv_nd", "dtrgc", "vista", "vista2", "ax2"),
        default="raw",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Compatibility/testing override; defaults to the released source value.",
    )
    parser.add_argument(
        "--pretrain_epochs",
        type=int,
        default=None,
        help="Compatibility/testing override for methods requiring pretraining.",
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=None,
        help="Evaluation override; defaults to the released source interval.",
    )
    parser.add_argument(
        "--kmeans_n_init",
        type=int,
        default=None,
        help=(
            "Optional compatibility override. By default each adapter follows "
            "the clustering implementation and initialization policy in its "
            "released source."
        ),
    )
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--save_embeddings", type=str, default=None)
    return parser


def require_dense_capacity(graph, method, max_nodes=12000):
    allow_actual_attempt = os.environ.get("VISTA_ALLOW_DENSE_OOM") == "1"
    if graph.num_nodes > int(max_nodes) and not allow_actual_attempt:
        raise RuntimeError(
            f"{method} released full-batch code materializes O(N^2) tensors; "
            f"{graph.num_nodes} nodes exceed this adapter's {max_nodes}-node guard."
        )


def row_l2(features):
    return F.normalize(features, p=2, dim=1)
