from dataclasses import dataclass
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class GraphData:
    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor
    num_classes: int

    @property
    def num_nodes(self):
        return self.x.size(0)

    @property
    def num_features(self):
        return self.x.size(1)


def _load_project_utils():
    from vista import data
    return data


def load_graph_data(name):
    project_utils = _load_project_utils()
    data, num_classes = project_utils.load_data(name)
    return GraphData(
        x=data.x.detach().cpu().float().clone(),
        edge_index=data.edge_index.detach().cpu().long().clone(),
        y=data.y.detach().cpu().view(-1).long().clone(),
        num_classes=int(num_classes),
    )


def mask_node_attributes(x, missing_rate=0.6, seed=0, missing_value=0.0):
    return mask_node_attributes_with_mechanism(
        x,
        missing_rate=missing_rate,
        seed=seed,
        missing_value=missing_value,
    )


MISSING_MECHANISMS = ("uniform", "high_degree", "high_norm")


def _average_rank(values):
                                                                      
    values = values.detach().cpu().double().reshape(-1)
    count = values.numel()
    if count <= 1:
        return torch.zeros(count, dtype=torch.float64)

    order = torch.argsort(values, stable=True)
    sorted_values = values[order]
    _, group_ids, group_counts = torch.unique_consecutive(
        sorted_values,
        return_inverse=True,
        return_counts=True,
    )
    starts = torch.cumsum(group_counts, dim=0) - group_counts
    average = starts.to(torch.float64) + (group_counts.to(torch.float64) - 1.0) / 2.0
    sorted_ranks = average[group_ids] / float(count - 1)
    ranks = torch.empty_like(sorted_ranks)
    ranks[order] = sorted_ranks
    return ranks


def _undirected_degree(edge_index, num_nodes):
    edge_index = edge_index.detach().cpu().long()
    source, target = edge_index
    keep = source.ne(target)
    source = source[keep]
    target = target[keep]
    lower = torch.minimum(source, target)
    upper = torch.maximum(source, target)
    undirected_edges = torch.unique(torch.stack((lower, upper)), dim=1)
    return torch.bincount(
        undirected_edges.reshape(-1),
        minlength=int(num_nodes),
    ).to(torch.float64)


def _standardized_row_norm(x, chunk_size=2048):
                                                          

                                                                            
                                                                      
       
    features = x.detach().cpu().float()
    mean = features.mean(dim=0)
    variance = features.var(dim=0, unbiased=False)
    inverse_std = torch.zeros_like(variance)
    valid = variance > 1e-12
    inverse_std[valid] = variance[valid].rsqrt()
    scores = torch.empty(features.size(0), dtype=torch.float64)
    for start in range(0, features.size(0), int(chunk_size)):
        end = min(start + int(chunk_size), features.size(0))
        standardized = (features[start:end] - mean) * inverse_std
        scores[start:end] = standardized.square().sum(dim=1).sqrt().double()
    return scores


def select_missing_nodes(
    x,
    missing_rate=0.6,
    seed=0,
    mechanism="uniform",
    edge_index=None,
    strength=3.0,
):
                                                                            
    mechanism = str(mechanism).lower().replace("-", "_")
    if mechanism not in MISSING_MECHANISMS:
        raise ValueError(
            f"Unknown missing mechanism {mechanism!r}; expected one of "
            f"{MISSING_MECHANISMS}"
        )
    if not 0.0 <= float(missing_rate) <= 1.0:
        raise ValueError("missing_rate must lie in [0, 1]")
    if float(strength) < 0.0:
        raise ValueError("mechanism strength must be non-negative")

    num_nodes = int(x.size(0))
    num_missing = int(num_nodes * float(missing_rate))
    if num_missing == 0:
        return torch.empty(0, dtype=torch.long)
    if num_missing == num_nodes:
        return torch.arange(num_nodes, dtype=torch.long)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    if mechanism == "uniform":
                                                                         
        return torch.randperm(num_nodes, generator=generator)[:num_missing]

    if mechanism == "high_degree":
        if edge_index is None:
            raise ValueError("high_degree masking requires edge_index")
        score = torch.log1p(_undirected_degree(edge_index, num_nodes))
    else:
                                                                           
                                                                             
                                                                       
        score = _standardized_row_norm(x)

    rank = _average_rank(score)
    weights = torch.exp(float(strength) * rank)
    if not torch.isfinite(weights).all() or weights.sum().item() <= 0:
        raise FloatingPointError(f"Invalid sampling weights for {mechanism}")
    return torch.multinomial(
        weights,
        num_samples=num_missing,
        replacement=False,
        generator=generator,
    )


def mask_node_attributes_with_mechanism(
    x,
    missing_rate=0.6,
    seed=0,
    missing_value=0.0,
    mechanism="uniform",
    edge_index=None,
    strength=3.0,
):
    missing_index = select_missing_nodes(
        x,
        missing_rate=missing_rate,
        seed=seed,
        mechanism=mechanism,
        edge_index=edge_index,
        strength=strength,
    )
    missing_mask = torch.zeros(x.size(0), dtype=torch.bool)
    missing_mask[missing_index] = True

    masked_x = x.clone()
    masked_x[missing_mask] = missing_value
    return masked_x, missing_mask, missing_index
