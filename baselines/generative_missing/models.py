import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class SparseGraphConv(nn.Module):
                                                                           

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.weight, gain=math.sqrt(2.0))

    def forward(self, x, adjacency):
        hidden = torch.sparse.mm(x, self.weight) if x.is_sparse else x @ self.weight
        return F.elu(torch.sparse.mm(adjacency, hidden))


class DenseGATLayer(nn.Module):
                                                                 

    def __init__(self, in_features, out_features, dropout=0.0, alpha=0.2):
        super().__init__()
        self.dropout = float(dropout)
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.attn_left = nn.Parameter(torch.empty(out_features, 1))
        self.attn_right = nn.Parameter(torch.empty(out_features, 1))
        nn.init.xavier_uniform_(self.weight, gain=math.sqrt(2.0))
        nn.init.xavier_uniform_(self.attn_left, gain=math.sqrt(2.0))
        nn.init.xavier_uniform_(self.attn_right, gain=math.sqrt(2.0))
        self.leaky_relu = nn.LeakyReLU(alpha)

    def forward(self, x, adjacency):
        hidden = torch.sparse.mm(x, self.weight) if x.is_sparse else x @ self.weight
        scores = self.leaky_relu(
            hidden @ self.attn_left + (hidden @ self.attn_right).t()
        )
        scores = scores.masked_fill(adjacency <= 0, -9e15)
        attention = F.softmax(scores, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        return F.elu(attention @ hidden)


class SVGA(nn.Module):
    def __init__(self, num_nodes, num_features, hidden_dim, dropout):
        super().__init__()
                                                                            
                                                                        
        self.node_weight = nn.Parameter(torch.empty(num_nodes, hidden_dim))
        self.node_bias = nn.Parameter(torch.zeros(hidden_dim))
        self.hidden = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.hidden_bias = nn.Parameter(torch.zeros(hidden_dim))
        self.x_decoder = nn.Linear(hidden_dim, num_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.node_weight)

    def forward(self, adjacency):
        hidden = torch.sparse.mm(adjacency, self.node_weight) + self.node_bias
        hidden = F.relu(hidden)
        hidden = self.dropout(hidden)
        hidden = (
            torch.sparse.mm(adjacency, self.hidden(hidden))
            + self.hidden_bias
        )
        latent = F.normalize(hidden, p=2, dim=1)
        logits = self.x_decoder(self.dropout(latent))
        return latent, logits


class TDAR(nn.Module):
    def __init__(self, input_features, output_features, hidden_dim, dropout):
        super().__init__()
        self.encoder = nn.Linear(input_features, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, output_features, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, propagated_features):
        latent = F.normalize(self.encoder(propagated_features), p=2, dim=1)
        logits = self.decoder(self.dropout(latent))
        return latent, logits


class AmerMLP(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dims,
        output_dim,
        *,
        final_relu=False,
        final_sigmoid=False,
    ):
        super().__init__()
        dimensions = [input_dim, *hidden_dims, output_dim]
        self.layers = nn.ModuleList(
            [
                nn.Linear(dimensions[index], dimensions[index + 1])
                for index in range(len(dimensions) - 1)
            ]
        )
        self.final_relu = bool(final_relu)
        self.final_sigmoid = bool(final_sigmoid)

    def forward(self, features):
        for layer in self.layers[:-1]:
            features = F.relu(layer(features))
        features = self.layers[-1](features)
        if self.final_relu:
            features = F.relu(features)
        if self.final_sigmoid:
            features = torch.sigmoid(features)
        return features


def _amer_adjacency_mm(adjacency, features):
    if adjacency.layout == torch.strided:
        return adjacency @ features
    return torch.sparse.mm(adjacency, features)


class AmerGCNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.first = nn.Linear(input_dim, hidden_dim, bias=False)
        self.second = nn.Linear(hidden_dim, output_dim, bias=False)

    def forward(self, features, adjacency):
        hidden = _amer_adjacency_mm(adjacency, self.first(features))
        hidden = F.relu(hidden)
        return _amer_adjacency_mm(adjacency, self.second(hidden))


class AmerStructureEncoder(nn.Module):
                                                                    

    def __init__(self, num_nodes, hidden_dim, output_dim):
        super().__init__()
        self.node_weight = nn.Parameter(torch.empty(num_nodes, hidden_dim))
        self.second = nn.Linear(hidden_dim, output_dim, bias=False)
        nn.init.xavier_uniform_(self.node_weight)

    def forward(self, adjacency):
        hidden = F.relu(_amer_adjacency_mm(adjacency, self.node_weight))
        return _amer_adjacency_mm(adjacency, self.second(hidden))


class AMER(nn.Module):
                                                                       

    def __init__(
        self,
        num_nodes,
        num_features,
        latent_dim,
        hidden_dim,
        embedding_dim,
    ):
        super().__init__()
        self.generator = AmerMLP(
            latent_dim,
            [latent_dim, hidden_dim],
            num_features,
            final_relu=True,
        )
        self.overall_encoder = AmerGCNEncoder(
            num_features,
            hidden_dim,
            embedding_dim,
        )
        self.attribute_encoder = AmerMLP(
            num_features,
            [hidden_dim],
            embedding_dim,
        )
        self.structure_encoder = AmerStructureEncoder(
            num_nodes,
            hidden_dim,
            embedding_dim,
        )
        relationship_dim = embedding_dim * 2
        self.discriminator = AmerMLP(
            relationship_dim,
            [hidden_dim, hidden_dim],
            1,
        )
        self.statistic = AmerMLP(
            relationship_dim,
            [hidden_dim, hidden_dim],
            1,
            final_sigmoid=True,
        )

    def complete_features(self, x_observed, missing, latent_noise):
        generated = self.generator(latent_noise)
        completed = x_observed.clone()
        completed[missing] = generated
        return completed, generated


class MIGAutoEncoder(nn.Module):
    def __init__(
        self,
        num_features,
        num_nodes,
        mid_dim,
        latent_dim,
        dropout,
        encoder_name="GAT",
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.feature_encoder = nn.ModuleList(
            [nn.Linear(num_features, mid_dim), nn.Linear(mid_dim, latent_dim)]
        )
        layer = DenseGATLayer if encoder_name == "GAT" else SparseGraphConv
        self.node_encoder = nn.ModuleList(
            [
                layer(num_nodes, mid_dim, dropout)
                if encoder_name == "GAT"
                else layer(num_nodes, mid_dim),
                layer(mid_dim, latent_dim, dropout)
                if encoder_name == "GAT"
                else layer(mid_dim, latent_dim),
            ]
        )
        self.decoder = nn.ModuleList(
            [nn.Linear(latent_dim, mid_dim), nn.Linear(mid_dim, num_features)]
        )
        self.encoder_name = encoder_name

    def encode_features(self, x):
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.feature_encoder[0](x))
        x = F.dropout(x, self.dropout, training=self.training)
        return self.feature_encoder[1](x)

    def encode_nodes(self, identity, adjacency):
        x = self.node_encoder[0](identity, adjacency)
        x = F.dropout(x, self.dropout, training=self.training)
        return self.node_encoder[1](x, adjacency)

    def decode_features(self, latent):
        latent = F.relu(self.decoder[0](latent))
        latent = F.dropout(latent, self.dropout, training=self.training)
        return self.decoder[1](latent)

    def forward(self, observed_features, identity, adjacency):
        feature_z = self.encode_features(observed_features)
        node_z = self.encode_nodes(identity, adjacency)
        return (
            feature_z,
            node_z,
            self.decode_features(feature_z),
            self.decode_features(node_z),
        )


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_size=256):
        super().__init__()
        self.frequency_size = frequency_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, timesteps):
        half = self.frequency_size // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / half
        )
        angles = timesteps[:, None].float() * frequencies[None]
        embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        if self.frequency_size % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return self.mlp(embedding)


class SimpleAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.scale = math.sqrt(dim)

    def forward(self, x):
        score = torch.bmm(
            self.query(x).unsqueeze(1), self.key(x).unsqueeze(2)
        ) / self.scale
        return F.softmax(score, dim=-1).squeeze(-1) * self.value(x)


class MIGDenoiser(nn.Module):
    def __init__(
        self,
        num_nodes,
        observed,
        missing,
        latent_dim,
        mid_dim,
        encoder_name="GAT",
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.register_buffer("observed", observed.clone())
        self.register_buffer("missing", missing.clone())
        self.time_embedding = TimestepEmbedder(latent_dim)
        self.attention = SimpleAttention(latent_dim)
        self.condition = nn.Linear(2 * latent_dim, latent_dim)
        layer = DenseGATLayer if encoder_name == "GAT" else SparseGraphConv
        if encoder_name == "GAT":
            self.encoder = nn.ModuleList(
                [layer(latent_dim, mid_dim), layer(mid_dim, latent_dim)]
            )
            self.decoder = nn.ModuleList(
                [layer(latent_dim, mid_dim), layer(mid_dim, latent_dim)]
            )
        else:
            self.encoder = nn.ModuleList(
                [layer(latent_dim, mid_dim), layer(mid_dim, latent_dim)]
            )
            self.decoder = nn.ModuleList(
                [layer(latent_dim, mid_dim), layer(mid_dim, latent_dim)]
            )
        self.output = nn.Linear(latent_dim, latent_dim)

    def forward(self, noisy, feature_z, node_z_observed, timesteps, adjacency):
        latent = torch.zeros(
            self.num_nodes, noisy.size(1), device=noisy.device, dtype=noisy.dtype
        )
        condition = self.condition(torch.cat([feature_z, node_z_observed], dim=1))
        latent[self.missing] = noisy
        latent[self.observed] = self.attention(condition)
        encoded = self.encoder[1](self.encoder[0](latent, adjacency), adjacency)
        encoded = encoded.clone()
        encoded[self.missing] += self.time_embedding(timesteps)
        decoded = self.decoder[1](
            self.decoder[0](encoded, adjacency), adjacency
        ) + encoded
        return self.output(decoded)


class MATEGNNEncoder(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        layers,
        dropout,
    ):
        super().__init__()
        channels = [in_channels]
        for index in range(layers):
            channels.append(out_channels if index == layers - 1 else hidden_channels)
        self.layers = nn.ModuleList(
            [GCNConv(channels[i], channels[i + 1]) for i in range(layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = self.dropout(x)
            x = F.elu(layer(x, edge_index))
        return x


class MATEProjector(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, layers, dropout):
        super().__init__()
        dimensions = [in_dim]
        for index in range(layers):
            dimensions.append(out_dim if index == layers - 1 else hidden_dim)
        self.layers = nn.ModuleList(
            [nn.Linear(dimensions[i], dimensions[i + 1]) for i in range(layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        for layer in self.layers:
            x = F.relu(layer(self.dropout(x)))
        return x


class MATEEdgeDecoder(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.first = nn.Linear(dim, dim)
        self.second = nn.Linear(dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, left, right, edges):
        x = left[edges[0]] * right[edges[1]]
        return self.second(F.relu(self.first(self.dropout(x)))).view(-1)


class MATE(nn.Module):
    def __init__(self, num_nodes, num_features, config):
        super().__init__()
        self.learned_features = nn.Parameter(torch.randn(num_nodes, num_features))
        self.encoder = MATEGNNEncoder(
            num_features,
            config["encoder_channels"],
            config["hidden_dim"],
            config["encoder_layers"],
            config["encoder_dropout"],
        )
        self.projector = MATEProjector(
            config["hidden_dim"],
            config["encoder_channels"],
            num_features,
            config["decoder_layers"],
            config["decoder_dropout"],
        )
        self.edge_decoder = MATEEdgeDecoder(
            config["hidden_dim"], config["edge_decoder_dropout"]
        )

    def representations(
        self,
        x_masked,
        diffused,
        normalized_adjacency,
        edge_index,
        missing,
    ):
        filled = x_masked.clone()
        filled[missing] = self.learned_features[missing]
        first_view = normalized_adjacency @ filled
        z1 = self.encoder(first_view, edge_index)
        z2 = self.encoder(diffused, edge_index)
        return z1, z2, 0.5 * (z1 + z2)

    def forward(
        self,
        x_masked,
        diffused,
        normalized_adjacency,
        edge_index,
        missing,
    ):
        z1, z2, latent = self.representations(
            x_masked, diffused, normalized_adjacency, edge_index, missing
        )
        return z1, z2, latent, self.projector(latent)


class ASDDiscriminator(nn.Module):
    def __init__(self, hidden_dim, num_features, dropout):
        super().__init__()
        self.dropout = float(dropout)
        self.first = nn.Linear(hidden_dim, hidden_dim)
        self.second = nn.Linear(hidden_dim, num_features)

    def forward(self, x):
        x = F.dropout(
            F.relu(self.first(x)), self.dropout, training=self.training
        )
        return torch.sigmoid(self.second(x))


class ASDVariationalAutoEncoder(nn.Module):
    def __init__(self, num_nodes, num_features, hidden_dim, dropout):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.dropout = float(dropout)
        self.feature_encoder_1 = nn.Linear(num_features, 200)
        self.feature_encoder_2 = nn.Linear(200, hidden_dim)
        self.structure_encoder_1 = SparseGraphConv(num_nodes, 200)
        self.structure_encoder_2 = SparseGraphConv(200, hidden_dim)
        self.common_encoder_1 = nn.Linear(hidden_dim, 200)
        self.common_encoder_2 = nn.Linear(200, hidden_dim * 4)
        self.feature_decoder_1 = nn.Linear(hidden_dim, 200)
        self.feature_decoder_2 = nn.Linear(200, num_features)
        self.adjacency_decoder_1 = nn.Linear(hidden_dim, num_nodes)
        self.adjacency_decoder_2 = nn.Linear(num_nodes, num_nodes)
        self.projection_x = nn.Linear(num_nodes, num_nodes)
        self.projection_a = nn.Linear(num_nodes, num_nodes)
        self.linear_x = nn.Linear(num_features, hidden_dim)
        self.linear_a = nn.Linear(num_nodes, hidden_dim)
        self.discriminator = ASDDiscriminator(
            hidden_dim, num_features, dropout
        )

    def _drop(self, x):
        return F.dropout(x, self.dropout, training=self.training)

    @staticmethod
    def _sample(mu, logvar):
                                                                     
                                                                             
                                                                  
        sample = torch.randn_like(logvar) * torch.exp(
            logvar.clamp(-10.0, 10.0)
        ) + mu
        return torch.nan_to_num(
            sample, nan=0.0, posinf=1e4, neginf=-1e4
        ).clamp(-1e4, 1e4)

    def forward(self, features, adjacency, identity):
        feature_hidden = F.relu(self.feature_encoder_1(self._drop(features)))
        self.z_x_star = self.feature_encoder_2(self._drop(feature_hidden))
        structure_hidden = self.structure_encoder_1(identity, adjacency)
        self.z_a_star = self.structure_encoder_2(
            self._drop(structure_hidden), adjacency
        )
        self.z_star = 3.0 * self.z_x_star * self.z_a_star
        common = F.relu(self.common_encoder_1(self._drop(self.z_star)))
        common = self.common_encoder_2(self._drop(common))
        chunks = torch.chunk(common, 4, dim=1)
        self.z_x_mu, self.z_x_logvar, self.z_a_mu, self.z_a_logvar = chunks
        self.z_x = self._sample(self.z_x_mu, self.z_x_logvar)
        self.z_a = self._sample(self.z_a_mu, self.z_a_logvar)
        x_hidden = F.relu(self.feature_decoder_1(self.z_x))
        self.x_reconstructed = torch.sigmoid(
            self.feature_decoder_2(self._drop(x_hidden))
        )
        a_hidden = F.relu(self.adjacency_decoder_1(self.z_a))
        self.a_reconstructed = torch.sigmoid(
            self.adjacency_decoder_2(self._drop(a_hidden))
        )
        similarity_x = self.projection_x(
            F.cosine_similarity(self.z_x_star, self.z_x, dim=1)
        )
        similarity_a = self.projection_a(
            F.cosine_similarity(self.z_a_star, self.z_a, dim=1)
        )
        self.q_z_x_v_x = self.z_x_star * similarity_x[:, None]
        self.q_z_a_v_a = self.z_a_star * similarity_a[:, None]
        self.q_z_v = self.q_z_x_v_x * self.q_z_a_v_a
        self.q_z_product = self.z_x * self.z_a
        dense_adjacency = adjacency.to_dense()
        self.q_z = (
            self.q_z_x_v_x * self.linear_x(features)
            + self.q_z_a_v_a * self.linear_a(dense_adjacency)
        )
        return self.x_reconstructed, self.a_reconstructed


class SATModel(nn.Module):
    def __init__(self, num_nodes, num_features, hidden_dim, dropout):
        super().__init__()
        self.dropout = float(dropout)
        self.feature_encoder_1 = nn.Linear(num_features, 200)
        self.feature_encoder_2 = nn.Linear(200, hidden_dim)
        self.graph_encoder_1 = SparseGraphConv(num_nodes, 200)
        self.graph_encoder_2 = SparseGraphConv(200, hidden_dim)
        self.feature_decoder_1 = nn.Linear(hidden_dim, 200)
        self.feature_decoder_2 = nn.Linear(200, num_features)
        self.graph_decoder_1 = nn.Linear(hidden_dim, hidden_dim)
        self.graph_decoder_2 = nn.Linear(hidden_dim, hidden_dim)
        self.discriminator_1 = nn.Linear(hidden_dim, hidden_dim)
        self.discriminator_2 = nn.Linear(hidden_dim, 1)

    def _drop(self, x):
        return F.dropout(x, self.dropout, training=self.training)

    def decode_features(self, latent):
        return self.feature_decoder_2(
            self._drop(F.relu(self.feature_decoder_1(latent)))
        )

    def decode_graph_latent(self, latent):
        return self.graph_decoder_2(
            self._drop(F.relu(self.graph_decoder_1(latent)))
        )

    def discriminate(self, latent):
        return self.discriminator_2(
            self._drop(F.relu(self.discriminator_1(latent)))
        ).view(-1)

    def forward(self, observed_features, adjacency, identity):
        ae_hidden = F.relu(self.feature_encoder_1(self._drop(observed_features)))
        ae_z = self.feature_encoder_2(self._drop(ae_hidden))
        graph_hidden = self.graph_encoder_1(identity, adjacency)
        graph_z = self.graph_encoder_2(self._drop(graph_hidden), adjacency)
        return {
            "ae_z": ae_z,
            "graph_z": graph_z,
            "ae_features": self.decode_features(ae_z),
            "graph_features": self.decode_features(graph_z),
            "ae_graph_z": self.decode_graph_latent(ae_z),
            "graph_graph_z": self.decode_graph_latent(graph_z),
        }


class ITRModel(nn.Module):
    def __init__(
        self,
        num_nodes,
        num_features,
        hidden_dim_1,
        hidden_dim_2,
        dropout,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.attribute_encoder_1 = SparseGraphConv(num_features, hidden_dim_1)
        self.attribute_encoder_2 = SparseGraphConv(hidden_dim_1, hidden_dim_2)
        self.structure_encoder_1 = SparseGraphConv(num_nodes, hidden_dim_1)
        self.structure_encoder_2 = SparseGraphConv(hidden_dim_1, hidden_dim_2)
        self.decoder_1 = SparseGraphConv(hidden_dim_2, hidden_dim_1)
        self.decoder_2 = SparseGraphConv(hidden_dim_1, num_features)

    def forward(
        self,
        observed_features,
        observed_adjacency,
        identity,
        adjacency,
        fusion,
        observed,
        missing,
    ):
        attribute_z = self.attribute_encoder_1(
            observed_features, observed_adjacency
        )
        attribute_z = self.attribute_encoder_2(
            F.dropout(attribute_z, self.dropout, training=self.training),
            observed_adjacency,
        )
        structure_z = self.structure_encoder_1(identity, adjacency)
        structure_z = self.structure_encoder_2(
            F.dropout(structure_z, self.dropout, training=self.training),
            adjacency,
        )
        initial = torch.zeros_like(structure_z)
        initial[observed] = attribute_z
        initial[missing] = structure_z[missing]
        refined = fusion @ initial
        latent = initial.clone()
        latent[missing] = refined[missing]
        adjacency_left = latent
        adjacency_right = structure_z
        decoded = self.decoder_1(latent, adjacency)
        decoded = F.dropout(decoded, self.dropout, training=self.training)
        x_hat = self.decoder_2(F.relu(decoded), adjacency)
        return x_hat, adjacency_left, adjacency_right, F.relu(latent)


class MEGAE(nn.Module):
                                                             

    def __init__(self, num_features, hidden_dim, bottleneck_dim):
        super().__init__()
        self.encoder_first = nn.ModuleList(
            [
                nn.Linear(num_features, hidden_dim, bias=False)
                for _ in range(5)
            ]
        )
        self.encoder_second = nn.ModuleList(
            [
                nn.Linear(hidden_dim, hidden_dim, bias=True)
                for _ in range(5)
            ]
        )
        self.decoder_first = nn.ModuleList(
            [
                nn.Linear(hidden_dim, bottleneck_dim, bias=True)
                for _ in range(5)
            ]
        )
        self.decoder_second = nn.ModuleList(
            [
                nn.Linear(bottleneck_dim, num_features, bias=True)
                for _ in range(5)
            ]
        )
        self.concat = nn.Linear(num_features * 5, num_features, bias=True)

    def forward(self, filtered_features, inverse_filters):
        latents = []
        reconstructions = []
        for index in range(5):
            hidden = F.leaky_relu(
                self.encoder_first[index](filtered_features[index])
            )
                                                                      
            second_index = 3 if index == 4 else index
            latent = F.leaky_relu(
                self.encoder_second[second_index](hidden)
            )
            decoded = inverse_filters[index] @ latent
            decoded = F.leaky_relu(self.decoder_first[index](decoded))
            decoded = F.leaky_relu(self.decoder_second[index](decoded))
            latents.append(latent)
            reconstructions.append(decoded)
        reconstructed = F.leaky_relu(
            self.concat(torch.cat(reconstructions, dim=1))
        )
        return reconstructed, latents
