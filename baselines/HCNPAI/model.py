import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionMLP(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, out_features),
        )

    def forward(self, features):
        return self.layers(features)


class HCNPAI(nn.Module):
                                                     

    def __init__(
        self,
        in_features,
        hidden_features=256,
        out_features=256,
        beta=1.0,
    ):
        super().__init__()
        self.first_mlp = ProjectionMLP(
            in_features,
            hidden_features,
            out_features,
        )
        self.second_mlp = ProjectionMLP(
            in_features,
            hidden_features,
            out_features,
        )
        self.beta = float(beta)

    def encode(self, features):
        first = F.normalize(self.first_mlp(features), p=2, dim=1)
        second = F.normalize(self.second_mlp(features), p=2, dim=1)
        return first, second

    def forward(self, features, affinity, hyperedge_index):
        first, second = self.encode(features)
        similarity = first @ second.T

        node_loss = (similarity - affinity).square().mean()

        source, target = hyperedge_index
        edge_similarity = (
            similarity[source, source]
            + similarity[source, target]
            + similarity[target, source]
            + similarity[target, target]
        )
        edge_loss = (edge_similarity - 2.0).square().mean()
        loss = node_loss + self.beta * edge_loss
        return loss, node_loss, edge_loss, first, second

    @torch.no_grad()
    def fused_embedding(self, features):
        first, second = self.encode(features)
        return 0.5 * (first + second)

