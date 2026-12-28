import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder_Net(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        cluster_num,
        temperature=0.5,
    ):
        super(Encoder_Net, self).__init__()
        self.layers1 = nn.Linear(input_dim, hidden_dim)
        self.prototypes = nn.Parameter(torch.empty(cluster_num, hidden_dim))
        self.temperature = temperature
        nn.init.xavier_uniform_(self.prototypes)

    def forward(self, x):
        z = self.layers1(x)
        z = F.normalize(z, dim=1, p=2)

        prototypes = F.normalize(self.prototypes, dim=1, p=2)
        logits = torch.matmul(z, prototypes.t()) / self.temperature
        return z, logits
