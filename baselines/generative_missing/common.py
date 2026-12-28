import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, negative_sampling, to_undirected

from baselines.common import (
    evaluate_embeddings,
    load_graph_data,
    mask_node_attributes_with_mechanism,
)


@dataclass
class MissingGraph:
    x_true: torch.Tensor
    x_masked: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    observed: torch.Tensor
    missing: torch.Tensor
    validation: torch.Tensor
    test: torch.Tensor
    num_classes: int
    missing_mechanism: str
    mechanism_strength: float

    @property
    def num_nodes(self):
        return self.x_true.size(0)

    @property
    def num_features(self):
        return self.x_true.size(1)


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def prepare_graph(
    dataset,
    seed,
    missing_rate,
    missing_mechanism="uniform",
    mechanism_strength=3.0,
):
    data = load_graph_data(dataset)
    x_masked, missing_mask, missing_index = mask_node_attributes_with_mechanism(
        data.x,
        missing_rate=missing_rate,
        seed=seed,
        mechanism=missing_mechanism,
        edge_index=data.edge_index,
        strength=mechanism_strength,
    )
    observed = torch.where(~missing_mask)[0]
                                                                            
                                                                                 
    num_validation = int(data.num_nodes * 0.1)
    validation = missing_index[:num_validation]
    test = missing_index[num_validation:]
    return MissingGraph(
        x_true=data.x,
        x_masked=x_masked,
        y=data.y,
        edge_index=to_undirected(data.edge_index, num_nodes=data.num_nodes),
        observed=observed,
        missing=missing_index,
        validation=validation,
        test=test,
        num_classes=data.num_classes,
        missing_mechanism=missing_mechanism,
        mechanism_strength=float(mechanism_strength),
    )


def sparse_normalized_adjacency(edge_index, num_nodes, device):
    edge_index = to_undirected(edge_index.to(device), num_nodes=num_nodes)
    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    edge_index = torch.unique(edge_index, dim=1)
    row, col = edge_index
    values = torch.ones(row.numel(), device=device)
    degree = torch.zeros(num_nodes, device=device)
    degree.scatter_add_(0, row, values)
    inv = degree.clamp_min(1e-12).pow(-0.5)
    values = inv[row] * values * inv[col]
    return torch.sparse_coo_tensor(
        edge_index, values, (num_nodes, num_nodes), device=device
    ).coalesce()


def sparse_adjacency(edge_index, num_nodes, device):
    edge_index = to_undirected(edge_index.to(device), num_nodes=num_nodes)
    edge_index = torch.unique(edge_index, dim=1)
    values = torch.ones(edge_index.size(1), device=device)
    return torch.sparse_coo_tensor(
        edge_index, values, (num_nodes, num_nodes), device=device
    ).coalesce()


def dense_adjacency(edge_index, num_nodes, device, normalized=False):
    adjacency = torch.zeros((num_nodes, num_nodes), device=device)
    edge_index = to_undirected(edge_index.to(device), num_nodes=num_nodes)
    adjacency[edge_index[0], edge_index[1]] = 1.0
    if normalized:
        adjacency.fill_diagonal_(1.0)
        degree = adjacency.sum(1).clamp_min(1e-12)
        inv = degree.pow(-0.5)
        adjacency = inv[:, None] * adjacency * inv[None, :]
    return adjacency


def feature_propagation(x, adjacency, observed, steps):
    output = x.clone()
    anchors = x[observed].clone()
    for _ in range(int(steps)):
        output = torch.sparse.mm(adjacency, output)
        output[observed] = anchors
    return output


def balanced_bce(logits, target):
    positive_ratio = (target != 0).float().mean().clamp(1e-8, 1.0 - 1e-8)
    weights = torch.where(
        target != 0,
        torch.full_like(target, 1.0 / (2.0 * positive_ratio)),
        torch.full_like(target, 1.0 / (2.0 * (1.0 - positive_ratio))),
    )
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weights).mean()


def positive_weighted_bce(logits, target):
    positives = (target != 0).sum().clamp_min(1)
    positive_weight = (target == 0).sum().float() / positives.float()
    weights = torch.where(
        target != 0,
        torch.full_like(target, positive_weight),
        torch.ones_like(target),
    )
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weights).mean()


def recall_at_k(logits, target, k=10):
    k = min(int(k), logits.size(1))
    prediction = logits.topk(k, dim=1).indices
    selected = target.gather(1, prediction).sum(1)
    total = target.sum(1)
    valid = total > 0
    if not valid.any():
        return 0.0
    return float((selected[valid] / total[valid]).mean())


def sample_graph_edges(edge_index, num_nodes, seed):
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(int(seed))
    positive = to_undirected(edge_index.cpu(), num_nodes=num_nodes)
    positive, _ = add_self_loops(positive, num_nodes=num_nodes)
    positive = torch.unique(positive, dim=1)
    negative = negative_sampling(
        positive,
        num_nodes=num_nodes,
        num_neg_samples=positive.size(1),
        method="sparse",
    )
    torch.random.set_rng_state(generator_state)
    return positive, negative


def edge_bce(left, right, positive, negative):
    pos_logits = (left[positive[0]] * right[positive[1]]).sum(1)
    neg_logits = (left[negative[0]] * right[negative[1]]).sum(1)
    logits = torch.cat([pos_logits, neg_logits])
    labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)])
    return F.binary_cross_entropy_with_logits(logits, labels)


def complete_features(x_true, reconstructed, missing):
    completed = x_true.to(reconstructed.device).clone()
    completed[missing] = reconstructed[missing]
    return completed


def evaluate_candidates(candidates, graph, seed, n_init):
    results = {}
    predictions = {}
    for name, embedding in candidates.items():
        embedding = torch.nan_to_num(
            embedding.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_(-1e6, 1e6).cpu()
        if embedding.ndim != 2 or embedding.size(0) != graph.num_nodes:
            raise ValueError(
                f"Candidate {name} has shape {tuple(embedding.shape)}, "
                f"expected ({graph.num_nodes}, D)"
            )
        for normalized in (False, True):
            suffix = "cosine" if normalized else "euclidean"
            key = f"{name}:{suffix}"
            metrics, labels = evaluate_embeddings(
                embedding,
                graph.y,
                graph.num_classes,
                seed=seed,
                n_init=n_init,
                l2_normalize=normalized,
            )
            results[key] = metrics
            predictions[key] = labels.tolist()
    return results, predictions


def best_candidate(metrics):
    return max(
        metrics,
        key=lambda name: (
            metrics[name]["ACC"],
            metrics[name]["F1"],
            metrics[name]["NMI"],
        ),
    )
