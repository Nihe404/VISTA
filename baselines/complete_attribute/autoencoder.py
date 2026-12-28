import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset

from baselines.common import clustering_metrics

from .common import (
    dense_adjacency,
    evaluate,
    normalize_sparse,
    ppr_diffusion,
    prepare_graph,
    print_metrics,
    require_dense_capacity,
    resolve_device,
    set_seed,
    sparse_adjacency,
    student_t,
    target_distribution,
    update_best,
    write_result,
)


def _mm(adjacency, features):
    if adjacency.layout == torch.sparse_coo:
        return torch.sparse.mm(adjacency, features)
    return adjacency @ features


def _internal_kmeans(embedding, num_classes, seed):
    model = KMeans(
        n_clusters=int(num_classes),
        n_init=20,
        random_state=int(seed),
    )
    labels = model.fit_predict(embedding.detach().cpu().numpy())
    centers = torch.from_numpy(model.cluster_centers_).float().to(embedding.device)
    return labels, centers


class ReluAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=10):
        super().__init__()
        self.enc_1 = nn.Linear(input_dim, 500)
        self.enc_2 = nn.Linear(500, 500)
        self.enc_3 = nn.Linear(500, 2000)
        self.latent = nn.Linear(2000, latent_dim)
        self.dec_1 = nn.Linear(latent_dim, 2000)
        self.dec_2 = nn.Linear(2000, 500)
        self.dec_3 = nn.Linear(500, 500)
        self.output = nn.Linear(500, input_dim)

    def encode(self, features):
        h1 = F.relu(self.enc_1(features))
        h2 = F.relu(self.enc_2(h1))
        h3 = F.relu(self.enc_3(h2))
        latent = self.latent(h3)
        return h1, h2, h3, latent

    def decode(self, latent):
        hidden = F.relu(self.dec_1(latent))
        hidden = F.relu(self.dec_2(hidden))
        hidden = F.relu(self.dec_3(hidden))
        return self.output(hidden)

    def forward(self, features):
        h1, h2, h3, latent = self.encode(features)
        return self.decode(latent), h1, h2, h3, latent


def pretrain_relu_autoencoder(model, features, epochs, lr):
    dataset = TensorDataset(features.detach().cpu())
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    device = features.device
    for _ in range(int(epochs)):
        model.train()
        for (batch,) in loader:
            batch = batch.to(device)
            reconstruction, _, _, _, _ = model(batch)
            loss = F.mse_loss(reconstruction, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


class GraphLayer(nn.Module):
    def __init__(self, input_dim, output_dim, activation="relu"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
        nn.init.xavier_uniform_(self.weight)
        self.activation = activation

    def forward(self, features, adjacency, active=True):
        output = _mm(adjacency, features @ self.weight)
        if active:
            if self.activation == "relu":
                output = F.relu(output)
            elif self.activation == "tanh":
                output = torch.tanh(output)
            elif self.activation != "identity":
                raise ValueError(f"Unknown graph activation: {self.activation}")
        return output


class SDCN(nn.Module):
    def __init__(self, input_dim, num_classes, latent_dim=10):
        super().__init__()
        self.autoencoder = ReluAutoencoder(input_dim, latent_dim)
        self.gnn_1 = GraphLayer(input_dim, 500)
        self.gnn_2 = GraphLayer(500, 500)
        self.gnn_3 = GraphLayer(500, 2000)
        self.gnn_4 = GraphLayer(2000, latent_dim)
        self.gnn_5 = GraphLayer(latent_dim, num_classes)
        self.centers = nn.Parameter(torch.empty(num_classes, latent_dim))
        nn.init.xavier_normal_(self.centers)

    def forward(self, features, adjacency):
        reconstruction, h1, h2, h3, latent = self.autoencoder(features)
        sigma = 0.5
        graph = self.gnn_1(features, adjacency)
        graph = self.gnn_2((1 - sigma) * graph + sigma * h1, adjacency)
        graph = self.gnn_3((1 - sigma) * graph + sigma * h2, adjacency)
        graph = self.gnn_4((1 - sigma) * graph + sigma * h3, adjacency)
        graph = self.gnn_5(
            (1 - sigma) * graph + sigma * latent,
            adjacency,
            active=False,
        )
        prediction = F.softmax(graph, dim=1)
        assignment = student_t(latent, self.centers)
        return reconstruction, assignment, prediction, latent


def run_sdcn(args, config):
    set_seed(args.seed)
    device = resolve_device(args.device)
    graph = prepare_graph(
        args.dataset,
        args.seed,
        args.missing_rate,
        pca_dim=config["pca_dim"],
        feature_completion=getattr(args, "feature_completion", "raw"),
        missing_mechanism=getattr(args, "missing_mechanism", "uniform"),
        mechanism_strength=getattr(args, "mechanism_strength", 3.0),
    )
    adjacency = normalize_sparse(
        sparse_adjacency(graph.edge_index, graph.num_nodes, device),
        add_self_loops=True,
        symmetric=False,
    )
    features = graph.x.to(device)
    model = SDCN(
        graph.num_features,
        graph.num_classes,
        config["n_z"],
    ).to(device)
    pretrain_relu_autoencoder(
        model.autoencoder,
        features,
        config["pretrain_epochs"],
        config["pretrain_lr"],
    )
    with torch.no_grad():
        _, _, _, _, latent = model.autoencoder(features)
    _, centers = _internal_kmeans(latent, graph.num_classes, args.seed)
    model.centers.data.copy_(centers)
    initial_metrics, initial_predictions = evaluate(
        latent,
        graph,
        args.seed,
        config["kmeans_n_init"],
    )
    best = update_best(
        None, initial_metrics, initial_predictions, 0,
        latent if getattr(args, "save_embeddings", None) else None,
    )
    final_metrics = initial_metrics
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        _, assignment, _, _ = model(features, adjacency)
        target = target_distribution(assignment.detach())
        reconstruction, assignment, prediction, latent = model(features, adjacency)
        kl_loss = F.kl_div(
            assignment.clamp_min(1e-12).log(),
            target,
            reduction="batchmean",
        )
        ce_loss = F.kl_div(
            prediction.clamp_min(1e-12).log(),
            target,
            reduction="batchmean",
        )
        reconstruction_loss = F.mse_loss(reconstruction, features)
        loss = reconstruction_loss + 0.1 * kl_loss + 0.01 * ce_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        if epoch % config["eval_every"] != 0 and epoch != config["epochs"]:
            continue
        predictions = prediction.argmax(dim=1).detach().cpu().numpy()
        metrics = clustering_metrics(graph.y, predictions)
        final_metrics = metrics
        best = update_best(
            best, metrics, predictions, epoch,
            latent if getattr(args, "save_embeddings", None) else None,
        )
        print_metrics(epoch, last_loss, metrics)
    config = dict(config)
    config["evaluation_head"] = "released SDCN graph prediction argmax"
    return write_result(
        args,
        "SDCN",
        graph,
        config,
        best,
        final_metrics,
    )


class LeakyAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.enc_1 = nn.Linear(input_dim, 128)
        self.enc_2 = nn.Linear(128, 256)
        self.enc_3 = nn.Linear(256, 512)
        self.latent = nn.Linear(512, latent_dim)
        self.dec_1 = nn.Linear(latent_dim, 512)
        self.dec_2 = nn.Linear(512, 256)
        self.dec_3 = nn.Linear(256, 128)
        self.output = nn.Linear(128, input_dim)

    def encode(self, features):
        hidden = F.leaky_relu(self.enc_1(features), 0.2)
        hidden = F.leaky_relu(self.enc_2(hidden), 0.2)
        hidden = F.leaky_relu(self.enc_3(hidden), 0.2)
        return self.latent(hidden)

    def decode(self, latent):
        hidden = F.leaky_relu(self.dec_1(latent), 0.2)
        hidden = F.leaky_relu(self.dec_2(hidden), 0.2)
        hidden = F.leaky_relu(self.dec_3(hidden), 0.2)
        return self.output(hidden)


class DFCNGraphLayer(GraphLayer):
                                                                              

    def forward(self, features, adjacency, active=True):
        support = features @ self.weight
        if active:
            if self.activation == "tanh":
                support = torch.tanh(support)
            elif self.activation != "identity":
                raise ValueError(f"Unknown DFCN activation: {self.activation}")
        return _mm(adjacency, support)


class ImprovedGraphAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim, return_intermediate=False,
                 layer_type=GraphLayer, activation="tanh"):
        super().__init__()
        self.encoder_layers = nn.ModuleList(
            [
                layer_type(input_dim, 128, activation),
                layer_type(128, 256, activation),
                layer_type(256, latent_dim, activation),
            ]
        )
        self.decoder_layers = nn.ModuleList(
            [
                layer_type(latent_dim, 256, activation),
                layer_type(256, 128, activation),
                layer_type(128, input_dim, activation),
            ]
        )
        self.return_intermediate = return_intermediate

    def _stack(self, features, adjacency, layers, last_active):
        propagated = []
        embeddings = []
        hidden = features
        for index, layer in enumerate(layers):
            active = index < len(layers) - 1 or last_active
            hidden = layer(hidden, adjacency, active=active)
            embeddings.append(hidden)
            propagated.append(_mm(adjacency, hidden))
        return hidden, propagated, embeddings

    def encode(self, features, adjacency):
        latent, propagated, embeddings = self._stack(
            features,
            adjacency,
            self.encoder_layers,
            last_active=False,
        )
        reconstructed_adjacency = torch.sigmoid(latent @ latent.t())
        return latent, reconstructed_adjacency, propagated, embeddings

    def decode(self, latent, adjacency):
        reconstructed, propagated, embeddings = self._stack(
            latent,
            adjacency,
            self.decoder_layers,
            last_active=True,
        )
        reconstructed_adjacency = torch.sigmoid(
            reconstructed @ reconstructed.t()
        )
        return reconstructed, reconstructed_adjacency, propagated, embeddings


class DFCN(nn.Module):
    def __init__(self, input_dim, latent_dim, num_classes, num_nodes,
                 graph_activation="tanh"):
        super().__init__()
        self.autoencoder = LeakyAutoencoder(input_dim, latent_dim)
        self.graph_autoencoder = ImprovedGraphAutoencoder(
            input_dim, latent_dim, layer_type=DFCNGraphLayer,
            activation=graph_activation,
        )
        self.mix = nn.Parameter(torch.full((num_nodes, latent_dim), 0.5))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.centers = nn.Parameter(torch.empty(num_classes, latent_dim))
        nn.init.xavier_normal_(self.centers)

    def forward(self, features, adjacency):
        attribute = self.autoencoder.encode(features)
        graph, graph_adjacency, _, _ = self.graph_autoencoder.encode(
            features, adjacency
        )
        mixed = self.mix * attribute + (1.0 - self.mix) * graph
        local = _mm(adjacency, mixed)
        similarity = F.softmax(local @ local.t(), dim=1)
        global_embedding = similarity @ local
        embedding = self.gamma * global_embedding + local
        reconstructed_features = self.autoencoder.decode(embedding)
        graph_reconstruction, decoded_adjacency, _, _ = (
            self.graph_autoencoder.decode(embedding, adjacency)
        )
        adjacency_reconstruction = graph_adjacency + decoded_adjacency
        assignments = (
            student_t(embedding, self.centers),
            student_t(attribute, self.centers),
            student_t(graph, self.centers),
        )
        return (
            reconstructed_features,
            graph_reconstruction,
            adjacency_reconstruction,
            attribute,
            graph,
            assignments,
            embedding,
        )


def _dfcn_reconstruction_loss(
    output,
    features,
    adjacency,
    gamma,
):
    reconstructed, graph_reconstruction, adjacency_reconstruction = output[:3]
    feature_loss = F.mse_loss(reconstructed, features)
    graph_loss = F.mse_loss(graph_reconstruction, _mm(adjacency, features))
    adjacency_loss = F.mse_loss(
        adjacency_reconstruction,
        adjacency.to_dense(),
    )
    return feature_loss + graph_loss + float(gamma) * adjacency_loss


def _pretrain_dfcn(model, features, adjacency, epochs, lr, gamma):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(int(epochs)):
        output = model(features, adjacency)
        loss = _dfcn_reconstruction_loss(output, features, adjacency, gamma)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def run_dfcn(args, config):
    set_seed(args.seed)
    device = resolve_device(args.device)
    graph = prepare_graph(
        args.dataset,
        args.seed,
        args.missing_rate,
        pca_dim=config["pca_dim"],
        feature_completion=getattr(args, "feature_completion", "raw"),
        missing_mechanism=getattr(args, "missing_mechanism", "uniform"),
        mechanism_strength=getattr(args, "mechanism_strength", 3.0),
    )
    require_dense_capacity(graph, "DFCN", max_nodes=8000)
    adjacency = normalize_sparse(
        sparse_adjacency(graph.edge_index, graph.num_nodes, device),
        add_self_loops=True,
        symmetric=False,
    )
    features = graph.x.to(device)
    model = DFCN(
        graph.num_features,
        config["n_z"],
        graph.num_classes,
        graph.num_nodes,
        graph_activation="identity" if args.dataset == "HHAR" else "tanh",
    ).to(device)
    _pretrain_dfcn(
        model,
        features,
        adjacency,
        config["pretrain_epochs"],
        config["pretrain_lr"],
        config["gamma"],
    )
    with torch.no_grad():
        output = model(features, adjacency)
        embedding = output[-1]
    _, centers = _internal_kmeans(embedding, graph.num_classes, args.seed)
    model.centers.data.copy_(centers)
    initial_metrics, initial_predictions = evaluate(
        embedding,
        graph,
        args.seed,
        config["kmeans_n_init"],
    )
    best = update_best(None, initial_metrics, initial_predictions, 0)
    final_metrics = initial_metrics
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        output = model(features, adjacency)
        assignments = output[-2]
        target = target_distribution(assignments[0].detach())
        reconstruction = _dfcn_reconstruction_loss(
            output,
            features,
            adjacency,
            config["gamma"],
        )
        clustering = F.kl_div(
            (
                assignments[0].clamp_min(1e-12).log()
                + assignments[1].clamp_min(1e-12).log()
                + assignments[2].clamp_min(1e-12).log()
            )
            / 3,
            target,
            reduction="batchmean",
        )
        loss = reconstruction + config["lambda"] * clustering
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        if epoch % config["eval_every"] != 0 and epoch != config["epochs"]:
            continue
        embedding = output[-1]
        metrics, predictions = evaluate(
            embedding,
            graph,
            args.seed,
            config["kmeans_n_init"],
        )
        final_metrics = metrics
        best = update_best(best, metrics, predictions, epoch)
        print_metrics(epoch, last_loss, metrics)
    config = dict(config)
    config["pretraining_note"] = (
        "The released repository provides dataset-specific complete-data "
        "checkpoints but no Cora checkpoint; this adapter runs the released "
        "reconstruction objective on the masked input."
    )
    return write_result(
        args,
        "DFCN",
        graph,
        config,
        best,
        final_metrics,
        extra={
            "implementation_revision": "dfcn-official-graph-activation-v1",
            "graph_activation_order": "activation_before_aggregation",
            "graph_activation": "identity" if args.dataset == "HHAR" else "tanh",
        },
    )


class Readout(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = int(groups)

    def forward(self, embedding):
        outputs = []
        step = max(1, embedding.size(0) // self.groups)
        for start in range(0, embedding.size(0), step):
            if embedding.size(0) - start < 2 * step:
                outputs.append(embedding[start:].mean(dim=0))
                break
            outputs.append(embedding[start : start + step].mean(dim=0))
        return torch.cat(outputs).view(1, -1)


class DCRN(nn.Module):
    def __init__(self, input_dim, latent_dim, num_classes, num_nodes):
        super().__init__()
        self.autoencoder = LeakyAutoencoder(input_dim, latent_dim)
        self.graph_autoencoder = ImprovedGraphAutoencoder(
            input_dim,
            latent_dim,
            return_intermediate=True,
        )
        self.attribute_mix = nn.Parameter(
            torch.full((num_nodes, latent_dim), 0.5)
        )
        self.graph_mix = nn.Parameter(torch.full((num_nodes, latent_dim), 0.5))
        self.alpha = nn.Parameter(torch.zeros(1))
        self.centers = nn.Parameter(torch.empty(num_classes, latent_dim))
        nn.init.xavier_normal_(self.centers)
        self.readout = Readout(num_classes)

    def forward(self, feature_a, adjacency_a, feature_b, adjacency_b):
        attribute_a = self.autoencoder.encode(feature_a)
        attribute_b = self.autoencoder.encode(feature_b)
        graph_a, adjacency_hat_a, propagated_a, graph_layers_a = (
            self.graph_autoencoder.encode(feature_a, adjacency_a)
        )
        graph_b, adjacency_hat_b, propagated_b, graph_layers_b = (
            self.graph_autoencoder.encode(feature_b, adjacency_b)
        )
        attribute_readout_a = self.readout(attribute_a)
        attribute_readout_b = self.readout(attribute_b)
        graph_readout_a = self.readout(graph_a)
        graph_readout_b = self.readout(graph_b)
        attribute = (attribute_a + attribute_b) / 2
        graph = (graph_a + graph_b) / 2
        mixed = self.attribute_mix * attribute + self.graph_mix * graph
        local = _mm(adjacency_a, mixed)
        global_embedding = F.softmax(local @ local.t(), dim=1) @ local
        embedding = self.alpha * global_embedding + local
        reconstructed_features = self.autoencoder.decode(embedding)
        graph_reconstruction, decoded_adjacency, decoded_prop, decoded_layers = (
            self.graph_autoencoder.decode(embedding, adjacency_a)
        )
        similarity = (adjacency_hat_a + adjacency_hat_b) / 2
        adjacency_reconstruction = similarity + decoded_adjacency
        assignments = (
            student_t(embedding, self.centers),
            student_t(attribute, self.centers),
            student_t(graph, self.centers),
        )
        encoded_prop = [
            [(a + b) / 2 for a, b in zip(propagated_a, propagated_b)],
            decoded_prop,
        ]
        encoded_layers = [
            [(a + b) / 2 for a, b in zip(graph_layers_a, graph_layers_b)],
            decoded_layers,
        ]
        return {
            "feature_reconstruction": reconstructed_features,
            "graph_reconstruction": graph_reconstruction,
            "adjacency_reconstruction": adjacency_reconstruction,
            "similarity": similarity,
            "attribute_views": [
                attribute_a,
                attribute_b,
                attribute_readout_a,
                attribute_readout_b,
            ],
            "graph_views": [
                graph_a,
                graph_b,
                graph_readout_a,
                graph_readout_b,
            ],
            "assignments": assignments,
            "embedding": embedding,
            "propagated": encoded_prop,
            "layers": encoded_layers,
        }


def _off_diagonal(matrix):
    n = matrix.size(0)
    return matrix.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def _correlation_loss(first, second):
    similarity = F.normalize(first, dim=1) @ F.normalize(second, dim=1).t()
    return (
        torch.diagonal(similarity).sub(1).square().mean()
        + _off_diagonal(similarity).square().mean()
    )


def _propagation_regularization(propagated, layers):
    loss = 0.0
    for view in range(2):
        for layer in range(3):
            p = F.softmax(propagated[view][layer], dim=1)
            q = F.softmax(layers[view][layer], dim=1)
            mean_log = ((p + q) / 2).clamp_min(1e-12).log()
                                                                           
            loss = loss + F.kl_div(mean_log, p, reduction="batchmean")
    return loss


def _dcrn_correlation_loss(output, gamma):
    attribute = output["attribute_views"]
    graph = output["graph_views"]
    sample_attribute = _correlation_loss(attribute[0], attribute[1])
    sample_graph = _correlation_loss(graph[0], graph[1])
    feature_attribute = _correlation_loss(
        attribute[2].t(),
        attribute[3].t(),
    )
    feature_graph = _correlation_loss(graph[2].t(), graph[3].t())
    sample = 0.1 * sample_attribute + 5.0 * sample_graph
    feature = feature_attribute + feature_graph
    propagation = _propagation_regularization(
        output["propagated"],
        output["layers"],
    )
    return sample + feature + float(gamma) * propagation


def _dcrn_reconstruction_loss(output, features, normalized_adjacency):
    feature = F.mse_loss(output["feature_reconstruction"], features)
    graph = F.mse_loss(
        output["graph_reconstruction"],
        _mm(normalized_adjacency, features),
    )
    adjacency = F.mse_loss(
        output["adjacency_reconstruction"],
        normalized_adjacency.to_dense(),
    )
    return feature + graph + 0.1 * adjacency


def _pretrain_dcrn(model, features, normalized_adjacency, epochs, lr):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(int(epochs)):
        output = model(
            features,
            normalized_adjacency,
            features,
            normalized_adjacency,
        )
        loss = _dcrn_reconstruction_loss(
            output,
            features,
            normalized_adjacency,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def _remove_edges(adjacency, similarity, remove_rate, device):
    num_nodes = adjacency.size(0)
    count = int(round(float(remove_rate) * num_nodes))
    removed = adjacency.clone()
    columns = torch.argsort(similarity.detach().cpu(), dim=1)[:, :count]
    rows = torch.arange(num_nodes)[:, None].expand_as(columns)
    removed[rows, columns] = 0.0
    degree = removed.sum(dim=1).clamp_min(1e-12)
    normalized = removed / degree[:, None]
    return normalized.to(device).to_sparse().coalesce()


def run_dcrn(args, config):
    set_seed(args.seed)
    device = resolve_device(args.device)
    graph = prepare_graph(
        args.dataset,
        args.seed,
        args.missing_rate,
        pca_dim=config["pca_dim"],
        feature_completion=getattr(args, "feature_completion", "raw"),
        missing_mechanism=getattr(args, "missing_mechanism", "uniform"),
        mechanism_strength=getattr(args, "mechanism_strength", 3.0),
    )
    require_dense_capacity(graph, "DCRN", max_nodes=6000)
    raw_adjacency = dense_adjacency(graph.edge_index, graph.num_nodes)
    normalized_adjacency = normalize_sparse(
        sparse_adjacency(graph.edge_index, graph.num_nodes, device),
        add_self_loops=True,
        symmetric=False,
    )
    diffusion = ppr_diffusion(
        raw_adjacency,
        config["alpha"],
    ).to(device)
    features = graph.x.to(device)
    model = DCRN(
        graph.num_features,
        config["n_z"],
        graph.num_classes,
        graph.num_nodes,
    ).to(device)
    _pretrain_dcrn(
        model,
        features,
        normalized_adjacency,
        config["pretrain_epochs"],
        config["pretrain_lr"],
    )
    with torch.no_grad():
        initial_output = model(
            features,
            normalized_adjacency,
            features,
            normalized_adjacency,
        )
    _, centers = _internal_kmeans(
        initial_output["embedding"],
        graph.num_classes,
        args.seed,
    )
    model.centers.data.copy_(centers)
    masked_adjacency = _remove_edges(
        raw_adjacency,
        initial_output["similarity"],
        0.1,
        device,
    )
    initial_metrics, initial_predictions = evaluate(
        initial_output["embedding"],
        graph,
        args.seed,
        config["kmeans_n_init"],
    )
    best = update_best(None, initial_metrics, initial_predictions, 0)
    final_metrics = initial_metrics
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        noise_a = torch.from_numpy(
            np.random.normal(1, 0.1, size=features.shape)
        ).float().to(device)
        noise_b = torch.from_numpy(
            np.random.normal(1, 0.1, size=features.shape)
        ).float().to(device)
        output = model(
            features * noise_a,
            diffusion,
            features * noise_b,
            masked_adjacency,
        )
        correlation = _dcrn_correlation_loss(output, config["gamma"])
        reconstruction = _dcrn_reconstruction_loss(
            output,
            features,
            normalized_adjacency,
        )
        assignments = output["assignments"]
        target = target_distribution(assignments[0].detach())
        clustering = F.kl_div(
            (
                assignments[0].clamp_min(1e-12).log()
                + assignments[1].clamp_min(1e-12).log()
                + assignments[2].clamp_min(1e-12).log()
            )
            / 3,
            target,
            reduction="batchmean",
        )
        loss = correlation + reconstruction + config["lambda"] * clustering
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        if epoch % config["eval_every"] != 0 and epoch != config["epochs"]:
            continue
        metrics, predictions = evaluate(
            output["embedding"],
            graph,
            args.seed,
            config["kmeans_n_init"],
        )
        final_metrics = metrics
        best = update_best(best, metrics, predictions, epoch)
        print_metrics(epoch, last_loss, metrics)
    config = dict(config)
    config["pretraining_note"] = (
        "The released repository has no Cora checkpoint; its reconstruction "
        "pretraining objective is run on the masked Cora input."
    )
    return write_result(
        args,
        "DCRN",
        graph,
        config,
        best,
        final_metrics,
    )
