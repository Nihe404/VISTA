import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNEncoder(nn.Module):
    def __init__(self, num_features, hidden_dim, embedding_dim, dropout):
        super().__init__()
        self.input_layer = nn.Linear(num_features, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, embedding_dim)
        self.dropout = float(dropout)
        self.reset_parameters()

    def reset_parameters(self):
                                                                              
        nn.init.xavier_uniform_(self.input_layer.weight)
        nn.init.zeros_(self.input_layer.bias)
        nn.init.xavier_uniform_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x, adjacency):
        x = torch.sparse.mm(adjacency, x)
        x = F.relu(self.input_layer(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = torch.sparse.mm(adjacency, x)
        return self.output_layer(x)


class Discriminator(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_subclusters):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_subclusters + 1),
        )

    def forward(self, x):
        return self.network(x)


class EdgeAttentionLayer(nn.Module):
    def __init__(self, embedding_dim, attention_scaling="paper"):
        super().__init__()
        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.scale = embedding_dim**0.5
        self.attention_scaling = attention_scaling

    def forward(self, x, adjacency_without_loops):
        query = F.normalize(self.query(x), p=2, dim=1)
        key = F.normalize(self.key(x), p=2, dim=1)
        value = self.value(x)
        neighbor_key = torch.sparse.mm(adjacency_without_loops, key)
        weights = torch.softmax(
            query * neighbor_key / self.scale,
            dim=1,
        )
        if self.attention_scaling == "unit_mean":
            weights = weights * weights.size(1)
        return value * weights, weights


def soft_subcluster_assignment(embedding, subcenters):
    distance = torch.cdist(embedding, subcenters).square()
    affinity = (1.0 + distance).reciprocal()
    return affinity / affinity.sum(dim=1, keepdim=True).clamp_min(1e-12)


def estimate_distributions(embedding, assignment):
    mass = assignment.sum(dim=0).clamp_min(1e-12)
    means = assignment.T @ embedding / mass.unsqueeze(1)
    centered = embedding[:, None, :] - means[None, :, :]
    covariance = torch.einsum(
        "nm,nmd,nme->mde",
        assignment,
        centered,
        centered,
    )
    covariance = covariance / mass[:, None, None]
    covariance = 0.5 * (
        covariance + covariance.transpose(-1, -2)
    )
    identity = torch.eye(
        embedding.size(1),
        dtype=embedding.dtype,
        device=embedding.device,
    )
    covariance = covariance + 1e-5 * identity.unsqueeze(0)
    return means, covariance


def subcluster_volume_loss(covariance):
                                                                        
                                                       
    return torch.linalg.det(covariance.double()).mean()


def generative_imputation(
    embedding,
    assignment,
    means,
    covariance,
    observed_mask,
    sample=True,
):
    sampled_per_cluster = means.unsqueeze(0).expand(
        embedding.size(0), -1, -1
    )
    if sample:
        epsilon = torch.randn_like(embedding)
        cholesky, info = torch.linalg.cholesky_ex(covariance)
        if info.any():
            identity = torch.eye(
                covariance.size(-1),
                dtype=covariance.dtype,
                device=covariance.device,
            )
            for jitter in (1e-4, 1e-3, 1e-2):
                repaired = covariance + jitter * identity.unsqueeze(0)
                candidate, candidate_info = torch.linalg.cholesky_ex(
                    repaired
                )
                failed = info.ne(0)
                cholesky = torch.where(
                    failed[:, None, None], candidate, cholesky
                )
                info = torch.where(failed, candidate_info, info)
                if not info.any():
                    break
        if info.any():
            raise RuntimeError(
                "CGIR covariance remained non-positive-definite after "
                "adaptive jitter"
            )
        sampled_per_cluster = sampled_per_cluster + torch.einsum(
            "mde,ne->nmd", cholesky, epsilon
        )
    generated = (assignment[:, :, None] * sampled_per_cluster).sum(dim=1)
    result = embedding.clone()
    result[~observed_mask] = 0.5 * (
        embedding[~observed_mask] + generated[~observed_mask]
    )
    return result


def soft_cross_entropy(logits, targets):
    return -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def generator_adversarial_loss(logits, assignment):
    targets = F.pad(assignment, (0, 1))
    return soft_cross_entropy(logits, targets)


def discriminator_loss(logits, assignment, observed_mask):
    targets = F.pad(assignment.detach(), (0, 1))
    targets = targets.clone()
    targets[~observed_mask] = 0.0
    targets[~observed_mask, -1] = 1.0
    observed_loss = soft_cross_entropy(
        logits[observed_mask], targets[observed_mask]
    )
    missing_loss = soft_cross_entropy(
        logits[~observed_mask], targets[~observed_mask]
    )
    return observed_loss + missing_loss


def supervised_contrastive_weights(weights, pseudo_labels, temperature):
    normalized = F.normalize(weights, p=2, dim=1)
    logits = normalized @ normalized.T / float(temperature)
    same_cluster = pseudo_labels[:, None].eq(pseudo_labels[None, :])
    log_denominator = torch.logsumexp(logits, dim=1)
    positive_logits = logits.masked_fill(~same_cluster, float("-inf"))
    log_numerator = torch.logsumexp(positive_logits, dim=1)
    return -(log_numerator - log_denominator).mean()


class CGIR(nn.Module):
    def __init__(
        self,
        num_features,
        num_subclusters,
        hidden_dim=256,
        embedding_dim=64,
        dropout=0.2,
        ean_layers=1,
        temperature=0.1,
        attention_scaling="paper",
    ):
        super().__init__()
        self.encoder = GCNEncoder(
            num_features, hidden_dim, embedding_dim, dropout
        )
        self.discriminator = Discriminator(
            embedding_dim, hidden_dim, num_subclusters
        )
        self.edge_attention = nn.ModuleList(
            EdgeAttentionLayer(embedding_dim, attention_scaling)
            for _ in range(ean_layers)
        )
        self.temperature = float(temperature)

    def refine(self, embedding, adjacency_without_loops, pseudo_labels):
        weights_per_layer = []
        output = embedding
        for layer in self.edge_attention:
            output, weights = layer(output, adjacency_without_loops)
            weights_per_layer.append(weights)
        contrastive = torch.stack(
            [
                supervised_contrastive_weights(
                    weights, pseudo_labels, self.temperature
                )
                for weights in weights_per_layer
            ]
        ).mean()
        return output, contrastive
