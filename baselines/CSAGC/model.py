import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPEncoder(nn.Module):
    def __init__(self, num_features, latent_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(num_features, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.network(x)


class MLPDecoder(nn.Module):
    def __init__(self, latent_dim, num_features):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, num_features),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.network(x)


class ViewBranch(nn.Module):
    def __init__(self, num_features, latent_dim):
        super().__init__()
        self.fusion_weight = nn.Linear(2 * num_features, 1)
        self.encoder = MLPEncoder(num_features, latent_dim)
        self.decoder = MLPDecoder(latent_dim, num_features)

    def forward(self, input_view, cross_view_pattern):
        weight = torch.sigmoid(
            self.fusion_weight(
                torch.cat([input_view, cross_view_pattern], dim=1)
            )
        )
        augmented = input_view + weight * cross_view_pattern
        embedding = self.encoder(augmented)
        reconstruction = self.decoder(embedding)
        return augmented, embedding, reconstruction, weight


class CSAGC(nn.Module):
    def __init__(self, num_features, latent_dim=256, num_views=2):
        super().__init__()
        self.branches = nn.ModuleList(
            ViewBranch(num_features, latent_dim) for _ in range(num_views)
        )

    def forward(self, input_views, pooled_patterns):
        augmented_views = []
        embeddings = []
        reconstructions = []
        weights = []
        for index, branch in enumerate(self.branches):
            cross_index = (index + 1) % len(self.branches)
            augmented, embedding, reconstruction, weight = branch(
                input_views[index],
                pooled_patterns[cross_index],
            )
            augmented_views.append(augmented)
            embeddings.append(embedding)
            reconstructions.append(reconstruction)
            weights.append(weight)
        consensus = torch.stack(embeddings).mean(dim=0)
        return (
            augmented_views,
            embeddings,
            reconstructions,
            weights,
            consensus,
        )


def implicit_topology_loss(
    consensus,
    positive_edge_index,
    positive_consensus,
    negative_mask,
    progress,
    alpha,
):
    normalized = F.normalize(consensus, p=2, dim=1)
    source, target = positive_edge_index
    positive_similarity = (normalized[source] * normalized[target]).sum(dim=1)
    gate = 1.0 - float(progress) * (~positive_consensus).float()
    positive = -F.softplus(gate * positive_similarity).mean()

    all_similarity = normalized @ normalized.T
    negative = float(alpha) * F.softplus(
        all_similarity[negative_mask]
    ).mean()
    return positive + negative, positive, negative


def split_observed_nodes(observed_mask, generator):
    observed = torch.where(observed_mask)[0]
    draw = torch.rand(
        observed.numel(),
        generator=generator,
        device="cpu",
    ).to(observed.device)
    first = observed[draw < 0.5]
    second = observed[draw >= 0.5]
    if first.numel() == 0:
        first = observed[:1]
    if second.numel() == 0:
        second = observed[-1:]
    return [first, second]


def global_consistency_loss(reconstructions, original, subsets):
    losses = []
    for reconstruction, subset in zip(reconstructions, subsets):
        squared_error = (reconstruction[subset] - original[subset]).square()
                                                                    
                                                      
        losses.append(squared_error.sum(dim=1).mean())
    return torch.stack(losses).sum()


def local_consistency_loss(embeddings, threshold=0.9):
    losses = []
    for left in range(len(embeddings)):
        for right in range(left + 1, len(embeddings)):
            similarity = F.cosine_similarity(
                embeddings[left], embeddings[right], dim=1
            )
            active = similarity <= float(threshold)
            if active.any():
                losses.append(F.softplus(-similarity[active]).mean())
    if not losses:
        return embeddings[0].new_zeros(())
    return torch.stack(losses).sum()
