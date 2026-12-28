import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from baselines.HyperAE.utils import create_activation, create_norm


class HGATConv(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        residual=False,
        activation=None,
        norm=None,
        attn_drop=0.1,
    ):
        super().__init__()
        self.residual = residual
        self.activation = activation
        self.attn_drop = attn_drop
        self.fc = nn.Linear(in_dim, out_dim)
        self.attn_node = nn.Parameter(torch.empty(out_dim, 1))
        self.attn_edge = nn.Parameter(torch.empty(out_dim, 1))
        nn.init.xavier_uniform_(self.attn_node, gain=1.414)
        nn.init.xavier_uniform_(self.attn_edge, gain=1.414)
        self.norm = create_norm(norm)(out_dim) if norm else nn.Identity()
        self.res_fc = None
        if residual and in_dim != out_dim:
            self.res_fc = nn.Linear(in_dim, out_dim, bias=False)
            nn.init.xavier_uniform_(self.res_fc.weight, gain=1.414)

    def forward(self, graph, x):
        transformed = self.fc(x)
        nodes = graph.node_index
        hyperedges = graph.hyperedge_index

        node_logits = transformed @ self.attn_node
        incidence_logits = node_logits[nodes]
        incidence_logits = incidence_logits - incidence_logits.max()
        node_to_edge_attention = F.dropout(
            F.softmax(incidence_logits, dim=0),
            p=self.attn_drop,
            training=self.training,
        )
        hyperedge_features = scatter(
            transformed[nodes] * node_to_edge_attention,
            hyperedges,
            dim=0,
            dim_size=graph.num_nodes("hyperedge"),
            reduce="sum",
        )

        hyperedge_logits = hyperedge_features @ self.attn_edge
        edge_to_node_logits = hyperedge_logits[hyperedges] + node_logits[nodes]
        edge_to_node_logits = edge_to_node_logits - edge_to_node_logits.max()
        edge_to_node_attention = F.dropout(
            F.softmax(edge_to_node_logits, dim=0),
            p=self.attn_drop,
            training=self.training,
        )
        output = scatter(
            hyperedge_features[hyperedges] * edge_to_node_attention,
            nodes,
            dim=0,
            dim_size=graph.num_nodes("node"),
            reduce="sum",
        )

        if self.res_fc is not None:
            output = output + self.res_fc(x)
        output = self.norm(output)
        if self.activation is not None:
            output = self.activation(output)
        return output


class HGAT(nn.Module):
    def __init__(
        self,
        in_dim,
        num_hidden,
        out_dim,
        num_layers,
        activation,
        dropout,
        residual,
        norm,
        attn_drop=0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        activation_layer = create_activation(activation)
        dimensions = [in_dim]
        if num_layers > 1:
            dimensions.extend([num_hidden] * (num_layers - 1))
        dimensions.append(out_dim)
        self.hgat_layers = nn.ModuleList(
            HGATConv(
                dimensions[index],
                dimensions[index + 1],
                residual=residual,
                activation=activation_layer if index < num_layers - 1 else None,
                norm=norm,
                attn_drop=attn_drop,
            )
            for index in range(num_layers)
        )

    def forward(self, graph, x):
        for layer in self.hgat_layers:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = layer(graph, x)
            if torch.isnan(x).any():
                raise ValueError("HGAT produced NaN values")
        return x
