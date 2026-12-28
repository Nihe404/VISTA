import importlib.util
import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from baselines.common import clustering_metrics

from .common import (
    dense_adjacency,
    laplacian_filter,
    ppr_diffusion,
    prepare_graph,
    print_metrics,
    require_dense_capacity,
    resolve_device,
    set_seed,
    update_best,
    write_result,
)


def _activation(name):
    if name == "identity":
        return nn.Identity()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.2, inplace=True)
    raise ValueError(f"Unknown activation: {name}")


UPSTREAM_ROOT = Path(__file__).resolve().parents[1] / "upstream"


def _sklearn_kmeans(embedding, num_classes, seed, n_init):
    values = embedding.detach().cpu().numpy()
    model = KMeans(
        n_clusters=num_classes,
        n_init=int(n_init),
        random_state=int(seed),
    )
    labels = model.fit_predict(values)
    centers = torch.from_numpy(model.cluster_centers_).float().to(embedding.device)
    return labels, centers


@lru_cache(maxsize=None)
def _released_gpu_kmeans(method):
    source = UPSTREAM_ROOT / method / "kmeans_gpu.py"
    spec = importlib.util.spec_from_file_location(
        f"_vista_{method.lower()}_kmeans_gpu",
        source,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kmeans


def _source_cluster(embedding, graph, method, config, seed):
    if config.get("kmeans_backend") == "sklearn_override":
        labels, centers = _sklearn_kmeans(
            embedding,
            graph.num_classes,
            seed,
            config["kmeans_n_init"],
        )
    else:
        labels, centers = _released_gpu_kmeans(method)(
            X=embedding,
            num_clusters=graph.num_classes,
            distance="euclidean",
            device=embedding.device,
        )
        labels = labels.numpy()
    metrics = clustering_metrics(graph.y, labels)
    return metrics, labels, centers


class SampleAwareEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, activation, num_nodes):
        super().__init__()
        self.attribute_a = nn.Linear(input_dim, hidden_dim)
        self.attribute_b = nn.Linear(input_dim, hidden_dim)
        self.structure_a = nn.Linear(num_nodes, hidden_dim)
        self.structure_b = nn.Linear(num_nodes, hidden_dim)
        self.alpha = nn.Parameter(torch.tensor([0.99999]))
        self.activation = _activation(activation)
        self.register_buffer("positive_weight", torch.ones(num_nodes * 2))
        self.register_buffer(
            "pair_weight",
            torch.ones((num_nodes * 2, num_nodes * 2)),
        )

    def forward(self, features, adjacency):
        za = F.normalize(self.activation(self.attribute_a(features)), p=2, dim=1)
        zb = F.normalize(self.activation(self.attribute_b(features)), p=2, dim=1)
        ea = F.normalize(self.structure_a(adjacency), p=2, dim=1)
        eb = F.normalize(self.structure_b(adjacency), p=2, dim=1)
        return za, zb, ea, eb


def comprehensive_similarity(za, zb, ea, eb, alpha):
    attribute = torch.cat(
        [
            torch.cat([za @ za.t(), za @ zb.t()], dim=1),
            torch.cat([zb @ za.t(), zb @ zb.t()], dim=1),
        ],
        dim=0,
    )
    structure = torch.cat(
        [
            torch.cat([ea @ ea.t(), ea @ eb.t()], dim=1),
            torch.cat([eb @ ea.t(), eb @ eb.t()], dim=1),
        ],
        dim=0,
    )
    return alpha * attribute + (1.0 - alpha) * structure


def weighted_infonce(similarity, mask, pair_weight, positive_weight, num_nodes):
    positive_negative = mask * torch.exp(similarity * pair_weight)
    positive = torch.cat(
        [
            torch.diag(similarity, num_nodes),
            torch.diag(similarity, -num_nodes),
        ]
    )
    positive = torch.exp(positive * positive_weight)
    negative = positive_negative.sum(dim=1) - positive
    return (-torch.log(positive / (positive + negative))).sum() / (2 * num_nodes)


def _high_confidence(embedding, centers, confidence):
    zz = embedding.square().sum(dim=1, keepdim=True)
    cc = centers.square().sum(dim=1).unsqueeze(0)
    distance = zz + cc - 2 * embedding @ centers.t()
    score = F.softmax(distance, dim=1).min(dim=1).values
    count = max(1, int(embedding.size(0) * (1.0 - float(confidence))))
    threshold = torch.topk(score, count).values[-1]
    first = torch.where(score <= threshold)[0]
    both = torch.cat([first, first + embedding.size(0)])
    return both


def _hsan_weights(predictions, similarity, beta):
    labels = torch.as_tensor(predictions, device=similarity.device)
    labels = torch.cat([labels, labels])
    target = labels[:, None].eq(labels[None, :]).float()
    normalized = (similarity - similarity.min()) / (
        similarity.max() - similarity.min()
    ).clamp_min(1e-12)
    matrix = torch.abs(target - normalized).pow(float(beta))
    num_nodes = similarity.size(0) // 2
    positive = torch.cat(
        [torch.diag(matrix, num_nodes), torch.diag(matrix, -num_nodes)]
    )
    return positive, matrix


def _ragc_weights(predictions, similarity, beta, gamma):
    labels = torch.as_tensor(predictions, device=similarity.device)
    labels = torch.cat([labels, labels])
    target = labels[:, None].eq(labels[None, :]).float()
    normalized = (similarity - similarity.min()) / (
        similarity.max() - similarity.min()
    ).clamp_min(1e-12)
    positive_matrix = torch.exp(torch.abs(target - normalized).pow(beta) * target)
    negative_matrix = torch.exp(
        torch.abs(1.0 - normalized).pow(gamma) * (1.0 - target)
    )
    matrix = positive_matrix + negative_matrix
    num_nodes = similarity.size(0) // 2
    positive = torch.cat(
        [torch.diag(matrix, num_nodes), torch.diag(matrix, -num_nodes)]
    )
    return positive, matrix


def run_hsan(args, config):
    set_seed(args.seed)
    device = resolve_device(args.device)
    graph = prepare_graph(
        args.dataset,
        args.seed,
        args.missing_rate,
        pca_dim=config["pca_dim"],
        feature_completion=getattr(args, "feature_completion", "raw"),
    )
    require_dense_capacity(graph, "HSAN", max_nodes=8000)
    adjacency_cpu = dense_adjacency(graph.edge_index, graph.num_nodes)
    filtered = laplacian_filter(
        adjacency_cpu,
        graph.x,
        config["filter_steps"],
    )
    adjacency = adjacency_cpu.to(device)
    filtered = filtered.to(device)
    model = SampleAwareEncoder(
        graph.num_features,
        config["hidden_dim"],
        config["activation"],
        graph.num_nodes,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    pair_mask = (
        torch.ones((graph.num_nodes * 2, graph.num_nodes * 2), device=device)
        - torch.eye(graph.num_nodes * 2, device=device)
    )

    initial_metrics, initial_predictions, _ = _source_cluster(
        filtered,
        graph,
        "HSAN",
        config,
        args.seed,
    )
    best = update_best(None, initial_metrics, initial_predictions, 0)
    final_metrics = initial_metrics
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        za, zb, ea, eb = model(filtered, adjacency)
        similarity = comprehensive_similarity(za, zb, ea, eb, model.alpha)
        loss = weighted_infonce(
            similarity,
            pair_mask,
            model.pair_weight,
            model.positive_weight,
            graph.num_nodes,
        )
                                                                     
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())

        if epoch % config["eval_every"] != 0 and epoch != config["epochs"]:
            continue
        model.eval()
        with torch.no_grad():
            za, zb, ea, eb = model(filtered, adjacency)
            embedding = (za + zb) / 2
            metrics, predictions, centers = _source_cluster(
                embedding,
                graph,
                "HSAN",
                config,
                args.seed,
            )
            similarity = comprehensive_similarity(za, zb, ea, eb, model.alpha)
            selected = _high_confidence(
                embedding,
                centers,
                config["confidence"],
            )
            positive, matrix = _hsan_weights(
                predictions,
                similarity,
                config["beta"],
            )
            model.positive_weight[selected] = positive[selected]
            index = selected[:, None], selected[None, :]
            model.pair_weight[index] = matrix[index]
        final_metrics = metrics
        best = update_best(best, metrics, predictions, epoch)
        print_metrics(epoch, last_loss, metrics)

    config = dict(config)
    config["released_gradient_accumulation"] = True
    return write_result(
        args,
        "HSAN",
        graph,
        config,
        best,
        final_metrics,
    )


def _hybrid_augmentation(adjacency, features, config):
    normalized = adjacency.clone()
    normalized.fill_diagonal_(1.0)
    degree = normalized.sum(dim=1).clamp_min(1e-12).pow(-0.5)
    normalized = degree[:, None] * normalized * degree[None, :]
    noisy = features + torch.normal(
        mean=0.0,
        std=config["noise_std"],
        size=features.shape,
    )
    masked = features * (
        torch.rand(features.shape) > config["feature_mask_ratio"]
    ).float()
    for _ in range(config["local_steps"]):
        noisy = normalized @ noisy
    for _ in range(config["masked_steps"]):
        masked = normalized @ masked
    return ((noisy + masked) / 2).float()


def run_ragc(args, config):
    set_seed(args.seed)
    device = resolve_device(args.device)
    graph = prepare_graph(
        args.dataset,
        args.seed,
        args.missing_rate,
        pca_dim=config["pca_dim"],
        feature_completion=getattr(args, "feature_completion", "raw"),
    )
    require_dense_capacity(graph, "RAGC", max_nodes=8000)
    adjacency_cpu = dense_adjacency(graph.edge_index, graph.num_nodes)
    augmented = _hybrid_augmentation(adjacency_cpu, graph.x, config)
    adjacency = adjacency_cpu.to(device)
    augmented = augmented.to(device)
    model = SampleAwareEncoder(
        graph.num_features,
        config["hidden_dim"],
        config["activation"],
        graph.num_nodes,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    pair_mask = (
        torch.ones((graph.num_nodes * 2, graph.num_nodes * 2), device=device)
        - torch.eye(graph.num_nodes * 2, device=device)
    )
    dynamic_confidence = float(config["confidence"])

    initial_metrics, initial_predictions, _ = _source_cluster(
        augmented,
        graph,
        "RAGC",
        config,
        args.seed,
    )
    best = update_best(None, initial_metrics, initial_predictions, 0)
    final_metrics = initial_metrics
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        za, zb, ea, eb = model(augmented, adjacency)
        similarity = comprehensive_similarity(za, zb, ea, eb, model.alpha)
        loss = weighted_infonce(
            similarity,
            pair_mask,
            model.pair_weight,
            model.positive_weight,
            graph.num_nodes,
        )
                                                                     
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        with torch.no_grad():
            dynamic = za @ zb.t() + ea @ eb.t()
            dynamic = (dynamic - dynamic.min()) / (
                dynamic.max() - dynamic.min()
            ).clamp_min(1e-12)
            adjacency = dynamic * adjacency

        if epoch % config["eval_every"] != 0 and epoch != config["epochs"]:
            continue
        model.eval()
        with torch.no_grad():
            za, zb, ea, eb = model(augmented, adjacency)
            embedding = (za + zb) / 2
            metrics, predictions, centers = _source_cluster(
                embedding,
                graph,
                "RAGC",
                config,
                args.seed,
            )
            similarity = comprehensive_similarity(za, zb, ea, eb, model.alpha)
            selected = _high_confidence(
                embedding,
                centers,
                dynamic_confidence,
            )
            positive, matrix = _ragc_weights(
                predictions,
                similarity,
                config["beta"],
                config["gamma"],
            )
            model.positive_weight[selected] = positive[selected]
            index = selected[:, None], selected[None, :]
            model.pair_weight[index] = matrix[index]
            dynamic_confidence = max(
                config["confidence"] * 0.1,
                dynamic_confidence * 0.95,
            )
        final_metrics = metrics
        best = update_best(best, metrics, predictions, epoch)
        print_metrics(epoch, last_loss, metrics)

    config = dict(config)
    config["released_gradient_accumulation"] = True
    return write_result(
        args,
        "RAGC",
        graph,
        config,
        best,
        final_metrics,
    )


class CompactLearning(nn.Module):
    def __init__(self, components, stages, beta):
        super().__init__()
        self.components = int(components)
        self.stages = int(stages)
        self.beta = float(beta)
        initial = torch.empty(1, self.components)
        initial.normal_(0, math.sqrt(2.0 / self.components))
        initial = initial / initial.norm(dim=0, keepdim=True).clamp_min(1e-6)
        self.register_buffer("initial_mu", initial)

    def forward(self, embeddings):
        batch, _ = embeddings.shape
        mu = self.initial_mu.repeat(batch, 1)
        normalized = embeddings / embeddings.norm(
            dim=0, keepdim=True
        ).clamp_min(1e-6)
        reconstructed = normalized
        with torch.no_grad():
            for _ in range(self.stages):
                assignment = F.softmax(reconstructed.t() @ mu, dim=1)
                assignment = assignment / assignment.sum(
                    dim=0, keepdim=True
                ).clamp_min(1e-6)
                mu = normalized @ assignment
                mu = mu / mu.norm(dim=0, keepdim=True).clamp_min(1e-6)
        reconstructed = mu @ assignment.t()
        return self.beta * reconstructed + normalized


class CompactNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, activation, components, stages, beta):
        super().__init__()
        self.local = nn.Linear(input_dim, hidden_dim)
        self.global_view = nn.Linear(input_dim, hidden_dim)
        self.activation = _activation(activation)
        self.compact = CompactLearning(components, stages, beta)

    def forward(self, local_features, global_features):
        local = self.activation(self.local(local_features))
        global_view = self.activation(self.global_view(global_features))
        embedding = self.compact(torch.cat([local, global_view], dim=0))
        local, global_view = torch.chunk(embedding, 2, dim=0)
        return (
            F.normalize(local, p=2, dim=1),
            F.normalize(global_view, p=2, dim=1),
        )


class SimilarityMemory(nn.Module):
    def __init__(self, feature_dim, queue_size, temperature):
        super().__init__()
        self.queue_size = int(queue_size)
        self.temperature = float(temperature)
        self.index = 0
        bound = 1.0 / math.sqrt(feature_dim / 3.0)
        self.register_buffer(
            "memory",
            torch.rand(self.queue_size, feature_dim).mul_(2 * bound).add_(-bound),
        )

    def forward(self, embedding):
        sample_size = min(128, embedding.size(0))
        indices = random.sample(range(embedding.size(0)), sample_size)
        batch = embedding[torch.as_tensor(indices, device=embedding.device)]
        queue = self.memory.clone()
        logits = (queue.detach() @ batch.t()).t() / self.temperature
        with torch.no_grad():
            output_indices = (
                torch.arange(sample_size, device=embedding.device) + self.index
            ) % self.queue_size
            self.memory.index_copy_(0, output_indices.long(), batch)
            self.index = (self.index + sample_size) % self.queue_size
        return logits


class ConsistencyLoss(nn.Module):
    def __init__(self, feature_dim, queue_size, temperature):
        super().__init__()
        self.local = SimilarityMemory(feature_dim, queue_size, temperature)
        self.global_view = SimilarityMemory(feature_dim, queue_size, temperature)

    def forward(self, local, global_view):
        target = F.softmax(self.local(local), dim=1)
        prediction = F.log_softmax(self.global_view(global_view), dim=1)
        return F.kl_div(prediction, target, reduction="batchmean")


def run_coco(args, config):
    set_seed(args.seed)
    device = resolve_device(args.device)
    graph = prepare_graph(
        args.dataset,
        args.seed,
        args.missing_rate,
        pca_dim=config["pca_dim"],
        feature_completion=getattr(args, "feature_completion", "raw"),
    )
    require_dense_capacity(graph, "CoCo", max_nodes=6000)
    adjacency = dense_adjacency(graph.edge_index, graph.num_nodes)
    diffusion = ppr_diffusion(adjacency, config["diffusion_alpha"])
    local_features = laplacian_filter(
        adjacency,
        graph.x,
        config["filter_steps"],
    ).to(device)
    global_features = laplacian_filter(
        diffusion,
        graph.x,
        config["filter_steps"],
    ).to(device)
    model = CompactNetwork(
        graph.num_features,
        config["hidden_dim"],
        config["activation"],
        config["compact_components"],
        config["compact_stages"],
        config["compact_beta"],
    ).to(device)
    consistency = ConsistencyLoss(
        config["hidden_dim"],
        graph.num_nodes * 10,
        config["consistency_temperature"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    initial_metrics, initial_predictions, _ = _source_cluster(
        local_features,
        graph,
        "CoCo",
        config,
        args.seed,
    )
    best = update_best(None, initial_metrics, initial_predictions, 0)
    final_metrics = initial_metrics
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        local, global_view = model(local_features, global_features)
        loss = 0.5 * (
            consistency(local, global_view)
            + consistency(global_view, local)
        )
                                                                     
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        if epoch % config["eval_every"] != 0 and epoch != config["epochs"]:
            continue
        model.eval()
        with torch.no_grad():
            local, global_view = model(local_features, global_features)
            embedding = (local + global_view) / 2
            metrics, predictions, _ = _source_cluster(
                embedding,
                graph,
                "CoCo",
                config,
                args.seed,
            )
        final_metrics = metrics
        best = update_best(best, metrics, predictions, epoch)
        print_metrics(epoch, last_loss, metrics)

    config = dict(config)
    config["released_gradient_accumulation"] = True
    return write_result(
        args,
        "CoCo",
        graph,
        config,
        best,
        final_metrics,
    )
