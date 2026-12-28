import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import negative_sampling


class FeatureInitializer(nn.Module):
    def __init__(self, num_features, hidden_features):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(num_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, num_features),
        )

    def forward(self, propagated, observed_mask, original):
        initialized = original.clone()
        initialized[~observed_mask] = self.network(propagated[~observed_mask])
        return initialized


class SharedGCN(nn.Module):
    def __init__(self, num_features, embedding_dim, dropout):
        super().__init__()
        self.input_layer = GCNConv(num_features, embedding_dim)
                                                                                    
        self.middle_layer = GCNConv(embedding_dim, embedding_dim)
        self.output_layer = GCNConv(embedding_dim, embedding_dim)
        self.dropout = float(dropout)

    def forward(self, x, edge_index):
        x = F.elu(self.input_layer(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_layer(x, edge_index)


def _weighted_prototypes(
    embeddings,
    labels,
    confidence,
    num_classes,
    sample_mask=None,
):
    if sample_mask is None:
        sample_mask = torch.ones(
            embeddings.size(0), dtype=torch.bool, device=embeddings.device
        )
    prototypes = []
    for cluster in range(num_classes):
        members = sample_mask & labels.eq(cluster)
        if not members.any():
            members = sample_mask
        weights = confidence[members].unsqueeze(1)
        prototype = (weights * embeddings[members]).sum(dim=0)
        prototype = prototype / weights.sum().clamp_min(1e-12)
        prototypes.append(F.normalize(prototype, p=2, dim=0))
    return torch.stack(prototypes)


class PMAGC(nn.Module):
    def __init__(
        self,
        num_features,
        embedding_dim=256,
        dropout=0.4,
        sigma=0.01,
        lambda_alignment=0.1,
        lambda_contrastive=0.1,
        temperature=0.5,
    ):
        super().__init__()
        self.initializer = FeatureInitializer(num_features, embedding_dim)
        self.encoder = SharedGCN(num_features, embedding_dim, dropout)
        self.sigma = float(sigma)
        self.lambda_alignment = float(lambda_alignment)
        self.lambda_contrastive = float(lambda_contrastive)
        self.temperature = float(temperature)

    def encode_views(
        self,
        original,
        propagated,
        observed_mask,
        feature_edge_index,
        node_edge_index,
        masked_edge_index,
    ):
        initialized = self.initializer(propagated, observed_mask, original)
        feature_embedding = self.encoder(initialized, feature_edge_index)
        node_embedding = self.encoder(original[observed_mask], node_edge_index)
        edge_embedding = self.encoder(initialized, masked_edge_index)
        return initialized, feature_embedding, node_embedding, edge_embedding

    @staticmethod
    def reconstruction_loss(edge_embedding, target_adjacency):
        logits = edge_embedding @ edge_embedding.T
        positive = target_adjacency.sum()
        negative = target_adjacency.numel() - positive
        positive_weight = negative / positive.clamp_min(1.0)
        return F.binary_cross_entropy_with_logits(
            logits,
            target_adjacency,
            pos_weight=positive_weight,
        )

    @staticmethod
    def sampled_reconstruction_loss(edge_embedding, edge_index):
        positive_logits = (
            edge_embedding[edge_index[0]] * edge_embedding[edge_index[1]]
        ).sum(dim=1)
        negative_edges = negative_sampling(
            edge_index=edge_index,
            num_nodes=edge_embedding.size(0),
            num_neg_samples=edge_index.size(1),
        )
        negative_logits = (
            edge_embedding[negative_edges[0]] * edge_embedding[negative_edges[1]]
        ).sum(dim=1)
        positive_loss = F.binary_cross_entropy_with_logits(
            positive_logits, torch.ones_like(positive_logits)
        )
        negative_loss = F.binary_cross_entropy_with_logits(
            negative_logits, torch.zeros_like(negative_logits)
        )
        return 0.5 * (positive_loss + negative_loss)

    def prototype_losses(
        self,
        feature_embedding,
        node_embedding,
        edge_embedding,
        labels,
        confidence,
        observed_mask,
        num_classes,
    ):
        feature_prototypes = _weighted_prototypes(
            feature_embedding, labels, confidence, num_classes
        )
        edge_prototypes = _weighted_prototypes(
            edge_embedding, labels, confidence, num_classes
        )
        node_prototypes = _weighted_prototypes(
            node_embedding,
            labels[observed_mask],
            confidence[observed_mask],
            num_classes,
        )
        robust_node = F.normalize(
            node_prototypes + self.sigma * torch.randn_like(node_prototypes),
            p=2,
            dim=1,
        )

        alignment = (
            F.mse_loss(feature_prototypes, robust_node, reduction="sum")
            + F.mse_loss(edge_prototypes, robust_node, reduction="sum")
        ) / num_classes

        positive = (
            feature_prototypes * edge_prototypes
        ).sum(dim=1) / self.temperature
        same_view = (
            feature_prototypes @ feature_prototypes.T
        ) / self.temperature
        diagonal = torch.eye(
            num_classes, dtype=torch.bool, device=same_view.device
        )
        negative = same_view.masked_fill(diagonal, float("-inf"))
        denominator = torch.logsumexp(
            torch.cat([positive[:, None], negative], dim=1),
            dim=1,
        )
        contrastive = -(positive - denominator).mean()
        return alignment, contrastive

    def total_loss(self, reconstruction, alignment, contrastive, warmup):
        if warmup:
            return reconstruction
        return (
            reconstruction
            + self.lambda_alignment * alignment
            + self.lambda_contrastive * contrastive
        )


@torch.no_grad()
def _single_kmeans(embeddings, num_classes, seed, max_iter):
    generator = torch.Generator(device=embeddings.device)
    generator.manual_seed(int(seed))
    n = embeddings.size(0)
    first = torch.randint(n, (1,), generator=generator, device=embeddings.device)
    centers = [embeddings[first.item()]]
    minimum_distance = torch.full(
        (n,), float("inf"), device=embeddings.device
    )
    for _ in range(1, num_classes):
        distance = torch.sum((embeddings - centers[-1]) ** 2, dim=1)
        minimum_distance = torch.minimum(minimum_distance, distance)
        probabilities = minimum_distance / minimum_distance.sum().clamp_min(1e-12)
        index = torch.multinomial(
            probabilities, 1, generator=generator
        ).item()
        centers.append(embeddings[index])
    centers = torch.stack(centers)

    labels = torch.zeros(n, dtype=torch.long, device=embeddings.device)
    for _ in range(max_iter):
        distances = torch.cdist(embeddings, centers).square()
        new_labels = distances.argmin(dim=1)
        new_centers = centers.clone()
        for cluster in range(num_classes):
            members = new_labels.eq(cluster)
            if members.any():
                new_centers[cluster] = embeddings[members].mean(dim=0)
            else:
                farthest = distances.min(dim=1).values.argmax()
                new_centers[cluster] = embeddings[farthest]
        if torch.equal(labels, new_labels) and torch.allclose(
            centers, new_centers, atol=1e-4, rtol=0
        ):
            labels = new_labels
            centers = new_centers
            break
        labels = new_labels
        centers = new_centers

    distances = torch.cdist(embeddings, centers).square()
    posterior = torch.softmax(-distances, dim=1)
    confidence = posterior[
        torch.arange(n, device=embeddings.device), labels
    ]
    inertia = distances.min(dim=1).values.sum()
    return labels, centers, confidence, float(inertia.item())


@torch.no_grad()
def deterministic_kmeans(
    embeddings,
    num_classes,
    seed,
    n_init=4,
    max_iter=100,
):
    best = None
    for initialization in range(n_init):
        candidate = _single_kmeans(
            embeddings,
            num_classes,
            seed=int(seed) + initialization,
            max_iter=max_iter,
        )
        if best is None or candidate[3] < best[3]:
            best = candidate
    return best[:3]
