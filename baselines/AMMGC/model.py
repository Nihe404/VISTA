import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedMLP(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ELU(),
            nn.Linear(hidden_features, out_features),
        )

    def forward(self, x):
        return self.layers(x)


@torch.no_grad()
def _single_kmeans(embedding, num_classes, generator, max_iter):
    first = torch.randint(
        embedding.size(0),
        (1,),
        generator=generator,
        device=embedding.device,
    )
    centers = [embedding[first.item()]]
    closest = torch.full(
        (embedding.size(0),), float("inf"), device=embedding.device
    )
    for _ in range(1, num_classes):
        distance = (embedding - centers[-1]).square().sum(dim=1)
        closest = torch.minimum(closest, distance)
        probability = closest / closest.sum().clamp_min(1e-12)
        index = torch.multinomial(probability, 1, generator=generator)
        centers.append(embedding[index.item()])
    centers = torch.stack(centers)

    labels = torch.zeros(
        embedding.size(0), dtype=torch.long, device=embedding.device
    )
    for _ in range(max_iter):
        distances = torch.cdist(embedding, centers).square()
        updated_labels = distances.argmin(dim=1)
        updated_centers = centers.clone()
        for cluster in range(num_classes):
            members = updated_labels.eq(cluster)
            if members.any():
                updated_centers[cluster] = embedding[members].mean(dim=0)
        if torch.equal(labels, updated_labels):
            labels = updated_labels
            centers = updated_centers
            break
        labels = updated_labels
        centers = updated_centers
    inertia = torch.cdist(embedding, centers).square().min(dim=1).values.sum()
    return labels, centers, inertia


@torch.no_grad()
def deterministic_kmeans(
    embedding,
    num_classes,
    seed=0,
    n_init=4,
    max_iter=100,
):
    best = None
    for initialization in range(n_init):
        generator = torch.Generator(device=embedding.device)
        generator.manual_seed(int(seed) + initialization)
        labels, centers, inertia = _single_kmeans(
            embedding,
            num_classes,
            generator,
            max_iter,
        )
        if best is None or inertia.item() < best[2]:
            best = labels, centers, inertia.item()
    return best[0], best[1]


class AMMGC(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=512,
        out_features=256,
        tradeoff=0.1,
        confidence_ratio=0.5,
        kmeans_seed=42,
        kmeans_n_init=4,
    ):
        super().__init__()
        self.encoder = SharedMLP(in_features, hidden_features, out_features)
        self.view_weight = nn.Parameter(torch.ones(2))
        self.tradeoff = float(tradeoff)
        self.confidence_ratio = float(confidence_ratio)
        self.kmeans_seed = int(kmeans_seed)
        self.kmeans_n_init = int(kmeans_n_init)

    def encode(self, views):
        embeddings = [self.encoder(view) for view in views]
        denominator = self.view_weight.sum() + 1e-12
        fused = (
            self.view_weight[0] * embeddings[0]
            + self.view_weight[1] * embeddings[1]
        ) / denominator
        return embeddings, fused

    @staticmethod
    def structure_loss(fused, embeddings, adjacency):
        fused = F.normalize(fused, p=2, dim=1)
        loss = fused.new_zeros(())
        for embedding in embeddings:
            cross_similarity = fused @ F.normalize(embedding, p=2, dim=1).T
            loss = loss + F.mse_loss(cross_similarity, adjacency)
        return loss

    def high_confidence_loss(self, fused, num_classes):
        with torch.no_grad():
            pseudo_labels, centers = deterministic_kmeans(
                fused.detach(),
                num_classes=num_classes,
                seed=self.kmeans_seed,
                n_init=self.kmeans_n_init,
            )
            distances = torch.cdist(fused.detach(), centers)
            assigned_distance = distances[
                torch.arange(fused.size(0), device=fused.device), pseudo_labels
            ]
            reliable = torch.zeros_like(pseudo_labels, dtype=torch.bool)
            for cluster in range(num_classes):
                members = torch.where(pseudo_labels == cluster)[0]
                if members.numel() == 0:
                    continue
                keep = max(1, int(np.ceil(members.numel() * self.confidence_ratio)))
                selected = members[torch.argsort(assigned_distance[members])[:keep]]
                reliable[selected] = True

        distance = torch.cdist(fused, centers.detach())
        assignment = (1.0 + distance).reciprocal()
        assignment = assignment / assignment.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return F.nll_loss(
            assignment[reliable].clamp_min(1e-12).log(),
            pseudo_labels[reliable],
        )

    def forward(self, views, adjacency, num_classes, use_guidance=True):
        embeddings, fused = self.encode(views)
        structure = self.structure_loss(fused, embeddings, adjacency)
        if use_guidance:
            guidance = self.high_confidence_loss(fused, num_classes)
        else:
            guidance = structure.new_zeros(())
        return structure + self.tradeoff * guidance, structure, guidance, fused
