import heapq
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import solve_sylvester
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.nn.models import MLP
from torch_geometric.utils import add_remaining_self_loops, to_undirected

from baselines.common.evaluation import clustering_metrics, evaluate_embeddings
from baselines.complete_attribute.common import normalize_sparse, sparse_adjacency
from pyagc.encoders import create_tuned_gnn
from pyagc.models import DinkNet, MAGI, MS2CAG, SAGSC, SSGC
from pyagc.models.s3gc import (
    SmallS3GCEncoder,
    compute_diffusion_matrix,
    compute_normalized_adjacency,
)


ROOT = Path(__file__).resolve().parents[2]


def _tfidf_l2_features(features, device):
    transformed = TfidfTransformer(norm="l2").fit_transform(
        sp.csr_matrix(features.cpu().numpy())
    )
    return torch.from_numpy(transformed.toarray()).float().to(device)


def _adjacency_lists(edge_index, num_nodes):
    undirected = to_undirected(edge_index, num_nodes=num_nodes).cpu().numpy()
    neighbors = [[] for _ in range(num_nodes)]
    for source, target in undirected.T:
        neighbors[int(source)].append(int(target))
    return [np.asarray(row or [idx], dtype=np.int64) for idx, row in enumerate(neighbors)]


def _random_walks(neighbors, starts, steps, rng):
    current = np.asarray(starts, dtype=np.int64).copy()
    walks = [current.copy()]
    for _ in range(int(steps)):
        random_values = rng.random(current.size)
        next_nodes = np.empty_like(current)
        for idx, node in enumerate(current):
            row = neighbors[int(node)]
            next_nodes[idx] = row[min(int(random_values[idx] * len(row)), len(row) - 1)]
        current = next_nodes
        walks.append(current.copy())
    return np.stack(walks, axis=1)


def _magi_positive_pairs(edge_index, num_nodes, num_walks, walk_length, seed):
    neighbors = _adjacency_lists(edge_index, num_nodes)
    rng = np.random.default_rng(int(seed))
    starts = np.tile(np.arange(num_nodes, dtype=np.int64), int(num_walks))
    walks = _random_walks(neighbors, starts, walk_length, rng)[:, 1:]
    walks = walks.reshape(int(num_walks), num_nodes, int(walk_length))
    walks = walks.transpose(1, 0, 2).reshape(num_nodes, -1)
    rows, cols = [], []
    for node in range(num_nodes):
        visited = np.unique(walks[node])
        visited = visited[visited != node]
        rows.extend([node] * len(visited))
        cols.extend(visited.tolist())
    return torch.tensor([rows, cols], dtype=torch.long)


def _magi_loss(z, positive_pairs, tau):
    similarity = z @ z.t() / float(tau)
    similarity = similarity - similarity.max(dim=1, keepdim=True).values.detach()
    diagonal_mask = ~torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    log_prob = similarity - torch.log(
        (torch.exp(similarity) * diagonal_mask).sum(dim=1, keepdim=True).clamp_min(1e-15)
    )
    source, target = positive_pairs
    selected = log_prob[source, target]
    sums = torch.zeros(z.size(0), device=z.device).scatter_add_(0, source, selected)
    counts = torch.zeros(z.size(0), device=z.device).scatter_add_(
        0, source, torch.ones_like(selected)
    )
    return -float(tau) * (sums / counts.clamp_min(1.0)).mean()


def _magi_sampled_loss(
    z,
    neighbors,
    sources,
    rng,
    walk_length,
    positive_walks,
    tau,
):
                                                                                 
    sources = np.asarray(sources, dtype=np.int64)
    repeated = np.repeat(sources, int(positive_walks))
    walks = _random_walks(neighbors, repeated, int(walk_length), rng)
    positive_targets = walks[:, -1].reshape(len(sources), int(positive_walks))
    for row, source in enumerate(sources):
        for column in range(positive_targets.shape[1]):
            if positive_targets[row, column] == source:
                candidates = neighbors[int(source)]
                candidates = candidates[candidates != source]
                if candidates.size:
                    positive_targets[row, column] = candidates[
                        rng.integers(0, candidates.size)
                    ]

    negatives = rng.integers(0, z.size(0), size=len(sources), dtype=np.int64)
    candidates = np.unique(
        np.concatenate([sources, positive_targets.reshape(-1), negatives])
    )
    global_to_local = np.full(z.size(0), -1, dtype=np.int64)
    global_to_local[candidates] = np.arange(candidates.size)

    source_tensor = torch.from_numpy(sources).to(z.device)
    candidate_tensor = torch.from_numpy(candidates).to(z.device)
    positive_local = torch.from_numpy(global_to_local[positive_targets]).to(z.device)
    self_local = torch.from_numpy(global_to_local[sources]).to(z.device)

    similarity = z[source_tensor] @ z[candidate_tensor].T / float(tau)
    similarity = similarity - similarity.max(dim=1, keepdim=True).values.detach()
    exp_similarity = torch.exp(similarity)
    rows = torch.arange(len(sources), device=z.device)
    denominator = (
        exp_similarity.sum(dim=1) - exp_similarity[rows, self_local]
    ).clamp_min(1e-15)
    positive_logits = similarity.gather(1, positive_local)
    log_probability = positive_logits - denominator.log().unsqueeze(1)
    return -float(tau) * log_probability.mean(), int(candidates.size)


class _MAGIEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout, negative_slope):
        super().__init__()
        self.convolution = GCNConv(in_channels, hidden_channels)
        self.dropout = float(dropout)
        self.negative_slope = float(negative_slope)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convolution(x, edge_index)
        return F.leaky_relu(x, negative_slope=self.negative_slope)


def run_magi_large(graph, config, device, seed, overrides):
                                                                               
    epochs = int(overrides.get("epochs") or config["epochs"])
    edge_index = to_undirected(
        add_remaining_self_loops(graph.edge_index, num_nodes=graph.num_nodes)[0],
        num_nodes=graph.num_nodes,
    )
    encoder = _MAGIEncoder(
        graph.num_features,
        config["large_hidden_channels"],
        config["large_dropout"],
        config["large_negative_slope"],
    )
    model = MAGI(
        encoder,
        tau=config["large_tau"],
        scale_embeddings=True,
    ).to(device)
    x, edges = graph.x.to(device), edge_index.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["large_lr"],
        weight_decay=config["large_weight_decay"],
    )
    neighbors = _adjacency_lists(graph.edge_index, graph.num_nodes)
    rng = np.random.default_rng(int(seed))
    permutation = rng.permutation(graph.num_nodes)
    cursor = 0
    final_loss = None
    candidate_count = 0
    batch_size = min(int(config["large_batch_size"]), graph.num_nodes)
    for epoch in range(1, epochs + 1):
        if cursor + batch_size > graph.num_nodes:
            permutation = rng.permutation(graph.num_nodes)
            cursor = 0
        sources = permutation[cursor : cursor + batch_size]
        cursor += batch_size
        model.train()
        optimizer.zero_grad()
        embedding = model.embed(x, edges)
        final_loss, candidate_count = _magi_sampled_loss(
            embedding,
            neighbors,
            sources,
            rng,
            config["large_walk_length"],
            config["large_positive_walks"],
            config["large_tau"],
        )
        final_loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 20 == 0:
            print(
                f"MAGI sampled_epoch={epoch:04d} "
                f"loss={final_loss.item():.6f} candidates={candidate_count}",
                flush=True,
            )
    model.eval()
    with torch.no_grad():
        embedding = model.embed(x, edges).cpu()
    metrics, predictions = evaluate_embeddings(
        embedding,
        graph.y,
        graph.num_classes,
        seed=seed,
        n_init=config["large_kmeans_n_init"],
    )
    return metrics, predictions, {
        "epochs": epochs,
        "final_loss": float(final_loss.detach()),
        "training_mode": "sampled_infonce_sparse_full_graph_encoder",
        "batch_size": batch_size,
        "positive_walks": config["large_positive_walks"],
        "walk_length": config["large_walk_length"],
        "last_candidate_count": candidate_count,
        "clusterer": "KMeans",
        "kmeans_n_init": config["large_kmeans_n_init"],
        "compatibility_note": (
            "Official large-graph schedule without torch-sparse/torch-cluster; "
            "sampled InfoNCE and KMeans are retained with a sparse full-graph GCN."
        ),
    }


def run_magi(graph, config, device, seed, overrides):
    if graph.num_nodes >= int(config["large_graph_threshold"]):
        return run_magi_large(graph, config, device, seed, overrides)
    epochs = int(overrides.get("epochs") or config["epochs"])
    edge_index = to_undirected(
        add_remaining_self_loops(graph.edge_index, num_nodes=graph.num_nodes)[0],
        num_nodes=graph.num_nodes,
    )
    positive_pairs = _magi_positive_pairs(
        edge_index,
        graph.num_nodes,
        config["num_walks"],
        config["walk_length"],
        seed,
    ).to(device)
    encoder = _MAGIEncoder(
        graph.num_features,
        config["hidden_channels"],
        config["dropout"],
        config["negative_slope"],
    )
    model = MAGI(encoder, tau=config["tau"], scale_embeddings=True).to(device)
    x, edges = graph.x.to(device), edge_index.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    final_loss = None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        z = model.embed(x, edges)
        final_loss = _magi_loss(z, positive_pairs, config["tau"])
        final_loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 20 == 0:
            print(f"MAGI epoch={epoch:04d} loss={final_loss.item():.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        embedding = model.embed(x, edges).cpu().numpy()
    affinity = embedding @ embedding.T
    predictions = SpectralClustering(
        n_clusters=graph.num_classes,
        affinity="precomputed",
        random_state=0,
    ).fit_predict(affinity)
    metrics = clustering_metrics(graph.y, predictions)
    return metrics, predictions, {
        "epochs": epochs,
        "final_loss": float(final_loss.detach()),
        "positive_pairs": int(positive_pairs.size(1)),
        "clusterer": "official spectral clustering on embedding Gram matrix",
    }


def run_dinknet(graph, config, device, seed, overrides):
    pretrain_epochs = int(overrides.get("pretrain_epochs") or config["pretrain_epochs"])
    finetune_epochs = int(overrides.get("epochs") or config["finetune_epochs"])
    encoder = create_tuned_gnn(
        gnn_type="gcn",
        in_channels=graph.num_features,
        hidden_channels=config["hidden_channels"],
        num_layers=config.get("num_layers", 1),
        dropout=0.0,
        act="prelu",
        act_last=True,
        cached=True,
    )
    projector = MLP(
        in_channels=config["hidden_channels"],
        hidden_channels=config["hidden_channels"],
        out_channels=config["hidden_channels"],
        num_layers=1,
    )
    model = DinkNet(
        encoder=encoder,
        projector=projector,
        n_clusters=graph.num_classes,
        hidden_channels=config["hidden_channels"],
        alpha=config["alpha"],
    ).to(device)
    x, edge_index = graph.x.to(device), graph.edge_index.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["pretrain_lr"],
        weight_decay=config["weight_decay"],
    )
    for epoch in range(1, pretrain_epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = model.loss(x, edge_index, pretrain=True).total
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 20 == 0:
            print(f"Dink-Net pretrain={epoch:04d} loss={loss.item():.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        embedding = F.normalize(model.embed(x, edge_index), p=2, dim=1)
    kmeans = KMeans(
        n_clusters=graph.num_classes,
        n_init=config["kmeans_n_init"],
        random_state=int(seed),
    ).fit(embedding.cpu().numpy())
    model.cluster_head.reset_cluster_centers(
        torch.from_numpy(kmeans.cluster_centers_).float().to(device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["finetune_lr"],
        weight_decay=config["weight_decay"],
    )
    best = None
    for epoch in range(1, finetune_epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = model.loss(x, edge_index, pretrain=False).total
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == finetune_epochs:
            model.eval()
            with torch.no_grad():
                predictions = model(x, edge_index).cpu().numpy()
            metrics = clustering_metrics(graph.y, predictions)
            if best is None or metrics["ACC"] > best[0]["ACC"]:
                best = (metrics, predictions.copy(), epoch)
            print(
                f"Dink-Net finetune={epoch:04d} loss={loss.item():.6f} "
                f"ACC={metrics['ACC']:.2f}",
                flush=True,
            )
    final_predictions = model(x, edge_index).detach().cpu().numpy()
    final_metrics = clustering_metrics(graph.y, final_predictions)
    return best[0], best[1], {
        "pretrain_epochs": pretrain_epochs,
        "finetune_epochs": finetune_epochs,
        "best_epoch": best[2],
        "final_metrics": final_metrics,
        "selection_note": "best reported checkpoint among source-style 10-epoch evaluations",
    }


class _S3GCCompat(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_nodes):
        super().__init__()
        self.encoder = SmallS3GCEncoder(in_channels, hidden_channels, num_nodes)

    def forward(self, ax, sx):
        return self.encoder(ax, sx)


def _s3gc_loss(z, pos_walks, neg_walks):
    pos_start = z[pos_walks[:, :1]]
    pos_rest = z[pos_walks[:, 1:]]
    pos_score = (pos_start * pos_rest).sum(dim=-1)
    pos_score = torch.logsumexp(pos_score, dim=-1)
    neg_start = z[neg_walks[:, :1]]
    neg_rest = z[neg_walks[:, 1:]]
    neg_score = (neg_start * neg_rest).sum(dim=-1)
    neg_score = torch.logsumexp(neg_score, dim=-1)
    denominator = torch.logsumexp(torch.stack([neg_score, pos_score], dim=1), dim=1)
    return -torch.exp(pos_score - denominator).mean()


def run_s3gc(graph, config, device, seed, overrides):
    epochs = int(overrides.get("epochs") or config["epochs"])
    x, edge_index = graph.x.to(device), graph.edge_index.to(device)
    normalized = compute_normalized_adjacency(
        edge_index, graph.num_nodes, add_self_loops=True
    )
    ax = torch.sparse.mm(normalized, x)
    sx = compute_diffusion_matrix(
        normalized,
        x,
        k=config["k_hop"],
        method=config["diffusion_method"],
        alpha=config["diffusion_alpha"],
    )
    model = _S3GCCompat(
        graph.num_features, config["hidden_channels"], graph.num_nodes
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    neighbors = _adjacency_lists(edge_index, graph.num_nodes)
    rng = np.random.default_rng(int(seed))
    starts = np.tile(
        np.arange(graph.num_nodes, dtype=np.int64), config["walks_per_node"]
    )
    for epoch in range(1, epochs + 1):
        positive = _random_walks(
            neighbors, starts, config["walk_length"] - 1, rng
        )
        negative = np.column_stack(
            [
                starts,
                rng.integers(
                    0,
                    graph.num_nodes,
                    size=(starts.size, config["walk_length"] - 1),
                    dtype=np.int64,
                ),
            ]
        )
        pos_walks = torch.from_numpy(positive).to(device)
        neg_walks = torch.from_numpy(negative).to(device)
        model.train()
        optimizer.zero_grad()
        z = model(ax, sx)
        loss = _s3gc_loss(z, pos_walks, neg_walks)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 20 == 0:
            print(f"S3GC epoch={epoch:04d} loss={loss.item():.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        embedding = F.normalize(model(ax, sx), p=2, dim=1)
    metrics, predictions = evaluate_embeddings(
        embedding,
        graph.y,
        graph.num_classes,
        seed=seed,
        n_init=config["kmeans_n_init"],
    )
    return metrics, predictions, {
        "epochs": epochs,
        "random_walk_backend": "PyTorch compatibility path (pyg-lib unavailable)",
    }


class _GGD(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.fc = nn.Linear(in_channels, hidden_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(hidden_channels))
        self.activation = nn.PReLU()
        self.discriminator = nn.Linear(hidden_channels, hidden_channels)
        nn.init.xavier_uniform_(self.fc.weight)

    def encode(self, x, adjacency):
        return self.activation(torch.sparse.mm(adjacency, self.fc(x)) + self.bias)

    def forward(self, original, corrupted, adjacency):
        z1 = self.encode(original, adjacency)
        z2 = self.encode(corrupted, adjacency)
        return torch.cat(
            [self.discriminator(z1).sum(dim=1), self.discriminator(z2).sum(dim=1)]
        )


def run_ggd(graph, config, device, seed, overrides):
    epochs = int(overrides.get("epochs") or config["epochs"])
    adjacency = normalize_sparse(
        sparse_adjacency(graph.edge_index, graph.num_nodes, device=device),
        add_self_loops=True,
        symmetric=True,
    )
    x = graph.x.to(device)
    x = x / x.sum(dim=1, keepdim=True).clamp_min(1e-12)
    model = _GGD(graph.num_features, config["hidden_channels"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    labels = torch.cat(
        [torch.ones(graph.num_nodes), torch.zeros(graph.num_nodes)]
    ).to(device)
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        feature_mask = torch.rand(graph.num_features, device=device) < config["feature_drop"]
        augmented = x.clone()
        augmented[:, feature_mask] = 0
        corrupted = augmented[torch.randperm(graph.num_nodes, device=device)]
        model.train()
        optimizer.zero_grad()
        logits = model(augmented, corrupted, adjacency)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 50 == 0:
            print(f"GGD epoch={epoch:04d} loss={loss.item():.6f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        original = model.encode(x, adjacency)
        propagated = original
        for _ in range(config["propagation_steps"]):
            propagated = torch.sparse.mm(adjacency, propagated)
        embedding = original + propagated
    metrics, predictions = evaluate_embeddings(
        embedding,
        graph.y,
        graph.num_classes,
        seed=seed,
        n_init=config["kmeans_n_init"],
    )
    return metrics, predictions, {
        "epochs": epochs,
        "best_training_loss": best_loss,
        "clusterer_note": "GGD source evaluates classification; KMeans is used for clustering.",
        "_embedding": embedding.detach().cpu(),
    }


def run_ssgc(graph, config, device, seed, overrides):
    del overrides
    model = SSGC(
        alpha=config["alpha"],
        K=config["num_layers"],
        cached=config["cached"],
        add_self_loops=config["add_self_loops"],
    ).to(device)
    with torch.no_grad():
        embedding = model.embed(
            graph.x.to(device),
            graph.edge_index.to(device),
        )
    metrics, predictions = evaluate_embeddings(
        embedding,
        graph.y,
        graph.num_classes,
        seed=seed,
        n_init=config["kmeans_n_init"],
        l2_normalize=True,
    )
    return metrics, predictions, {
        "training_free": True,
        "clusterer": "KMeans on L2-normalized SSGC embedding",
        "parameter_source": "official args_cora.py",
        "_embedding": F.normalize(embedding.detach().cpu(), p=2, dim=1),
    }


def _scipy_adjacency(edge_index, num_nodes):
    indices = edge_index.cpu().numpy()
    adjacency = sp.coo_matrix(
        (np.ones(indices.shape[1]), (indices[0], indices[1])),
        shape=(num_nodes, num_nodes),
    ).tocsr()
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency


def _cla3gc_optimize(features, anchors, config):
    identity = np.eye(anchors.shape[0])
    last_loss = 1e16
    for epoch in range(config["epochs"]):
        bbt = anchors @ anchors.T
        bht = anchors @ features.T
        b_sq = np.sum(anchors**2, axis=1, keepdims=True)
        h_sq = np.sum(features**2, axis=1, keepdims=True).T
        distances = b_sq + h_sq - 2 * (anchors @ features.T)
        coefficient = np.linalg.solve(
            bbt + (config["alpha"] + config["gamma"]) * identity,
            (1 + config["alpha"]) * bht - config["beta"] / 2 * distances,
        )
        loss = (
            np.linalg.norm(features.T - anchors.T @ coefficient, "fro") ** 2
            + config["alpha"] * np.linalg.norm(bht - coefficient, "fro") ** 2
            + config["beta"] * np.sum(coefficient * distances)
            + config["gamma"] * np.linalg.norm(coefficient, "fro") ** 2
        )
        if last_loss - loss < config["threshold"] * last_loss:
            break
        last_loss = loss
        anchors = solve_sylvester(
            coefficient @ coefficient.T,
            config["alpha"] * (features.T @ features),
            (coefficient @ features) * (1 + config["alpha"]),
        )
    return coefficient, epoch + 1


def run_cla3gc(graph, config, device, seed, overrides):
    del device
    x = graph.x.numpy()
    output_dim = min(config["pca_dim"], x.shape[0], x.shape[1])
    if x.shape[1] >= config["pca_dim"]:
        x = PCA(n_components=output_dim, random_state=12345).fit_transform(x)
    adjacency = _scipy_adjacency(graph.edge_index, graph.num_nodes)
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1) + 1
    inv = sp.diags(np.power(np.maximum(degree, 1e-12), -0.5))
    smooth = inv @ (adjacency + sp.eye(graph.num_nodes)) @ inv
    filter_matrix = (1 - config["filter_p"]) * sp.eye(graph.num_nodes) + config[
        "filter_p"
    ] * smooth
    filtered = x
    for _ in range(config["filter_steps"]):
        filtered = filter_matrix @ filtered
    anchor_count = min(config["anchors"], graph.num_nodes)
    anchor_kmeans = KMeans(
        n_clusters=anchor_count,
        random_state=config["anchor_seed"],
        n_init=10,
    ).fit(filtered)
    coefficient, actual_epochs = _cla3gc_optimize(
        np.asarray(filtered), anchor_kmeans.cluster_centers_, config
    )
    rank = min(max(graph.num_classes, 30), min(coefficient.shape) - 1)
    if coefficient.shape[0] <= max(graph.num_classes, 30):
        _, _, right = np.linalg.svd(coefficient, full_matrices=False)
    else:
        _, _, right = svds(coefficient, k=rank, which="LM")
    predictions = KMeans(
        n_clusters=graph.num_classes,
        random_state=config["cluster_seed"],
        n_init=config["kmeans_n_init"],
    ).fit_predict(right.T)
    metrics = clustering_metrics(graph.y, predictions)
    return metrics, predictions, {
        "optimization_epochs": actual_epochs,
        "fixed_parameter_note": (
            "No Cora defaults are released; fixed neutral values replace the "
            "source's label-selected grid."
        ),
    }


def run_sagsc(graph, config, device, seed, overrides):
    features = _tfidf_l2_features(graph.x, device)
    model = SAGSC(
        p=config["propagation_steps"], k=graph.num_classes, bias=config["bias"]
    ).to(device)
    with torch.no_grad():
        embedding = model.embed(features, graph.edge_index.to(device))
    metrics, predictions = evaluate_embeddings(
        embedding,
        graph.y,
        graph.num_classes,
        seed=seed,
        n_init=config["kmeans_n_init"],
        l2_normalize=True,
    )
    return metrics, predictions, {
        "training_free": True,
        "feature_preprocess": config["feature_preprocess"],
    }


def run_ms2cag(graph, config, device, seed, overrides):
    features = _tfidf_l2_features(graph.x, device)
    model = MS2CAG(
        n_clusters=graph.num_classes,
        T=config["T"],
        alpha=config["alpha"],
        gamma=config["gamma"],
        tau=config["tau"],
    ).to(device)
    with torch.no_grad():
        embedding = model.embed(features, graph.edge_index.to(device))
    metrics, predictions = evaluate_embeddings(
        embedding,
        graph.y,
        graph.num_classes,
        seed=seed,
        n_init=config["kmeans_n_init"],
        l2_normalize=True,
    )
    return metrics, predictions, {
        "training_free": True,
        "feature_preprocess": config["feature_preprocess"],
    }


def _ancka_exact_knn(features, k):
    import cupy as cp

    x = cp.asarray(features, dtype=cp.float32)
    x /= cp.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    similarity = x @ x.T
    count = min(int(k) + 1, x.shape[0])
    neighbors = cp.argpartition(similarity, -count, axis=1)[:, -count:]
    rows = cp.arange(x.shape[0])[:, None]
    distances = similarity[rows, neighbors]
    order = cp.argsort(distances, axis=1)[:, ::-1]
    return cp.asnumpy(distances[rows, order]), cp.asnumpy(neighbors[rows, order])


def _ancka_approx_knn(features, k, config):
                                                                        
    import faiss

    x = np.ascontiguousarray(features, dtype=np.float32)
    faiss.normalize_L2(x)
    index = faiss.IndexHNSWFlat(
        x.shape[1],
        32,
        faiss.METRIC_INNER_PRODUCT,
    )
    index.hnsw.efConstruction = int(config["faiss_ef_construction"])
    index.hnsw.efSearch = int(config["faiss_ef_search"])
    index.add(x)
    count = min(int(k) + 1, x.shape[0])
    return index.search(x, count)


def run_ancka(graph, config, device, seed, overrides):
    if device.type != "cuda":
        raise RuntimeError("ANCKA-GPU requires --device cuda")
    import cupy as cp
    from cupyx.scipy.sparse import csc_matrix, csr_matrix

    upstream = ROOT / "baselines" / "upstream" / "ANCKA"
    sys.path.insert(0, str(upstream))
    try:
        import config as upstream_config

        upstream_config.seed = int(seed)
        from gspectral import gdiscretize
    finally:
        sys.path.pop(0)

    adjacency = _scipy_adjacency(graph.edge_index, graph.num_nodes)
    transition = normalize(adjacency, norm="l1")
    if config.get("approx_knn", False):
        distances, neighbors = _ancka_approx_knn(
            graph.x.numpy(), config["knn_k"], config
        )
        knn_backend = (
            "FAISS HNSW32 approximate inner-product KNN "
            "(ANCKA --scale adapter)"
        )
    else:
        distances, neighbors = _ancka_exact_knn(
            graph.x.numpy(), config["knn_k"]
        )
        knn_backend = "CuPy exact inner-product KNN"
    indptr = np.arange(0, neighbors.size + 1, neighbors.shape[1])
    knn = sp.csr_matrix(
        (distances.ravel(), neighbors.ravel(), indptr),
        shape=(graph.num_nodes, graph.num_nodes),
    )
    knn.setdiag(0)
    q_feature = normalize(knn + knn.T, norm="l1")
    p_gpu, q_gpu = csr_matrix(transition), csr_matrix(q_feature)
    degree = np.asarray(adjacency.sum(axis=0)).reshape(-1)
    top_nodes = heapq.nlargest(
        graph.num_classes, range(graph.num_nodes), key=lambda index: degree[index]
    )
    pc = p_gpu[:, top_nodes]
    membership = pc
    for _ in range(config["init_iter"]):
        membership = (1 - config["alpha"]) * p_gpu.dot(membership) + pc
    scores = cp.asarray(membership.sum(axis=0)).reshape(-1)
    candidates = cp.argpartition(scores, -graph.num_classes)[-graph.num_classes:]
    membership = membership[:, candidates]
    labels = cp.asarray(membership.argmax(axis=1)).reshape(-1)
    indicator = csc_matrix(
        (
            cp.ones(graph.num_nodes),
            (cp.arange(graph.num_nodes), labels),
        ),
        shape=(graph.num_nodes, graph.num_classes),
    )
    scale = cp.sqrt(cp.asarray(indicator.sum(axis=0)).reshape(-1))
    scale[scale == 0] = 1
    basis = (indicator / scale).toarray()
    basis = cp.hstack([cp.ones((graph.num_nodes, 1)), basis])
    best_predictions, best_conductance, best_iteration = None, float("inf"), 0
    history = []
    for iteration in range(config["tmax"]):
        z = (1 - config["beta"]) * p_gpu.dot(basis) + config["beta"] * q_gpu.dot(basis)
        if iteration == 0:
            z = cp.around(z, 15)
        previous = basis
        basis, _ = cp.linalg.qr(z, mode="reduced")
        error = cp.linalg.norm(basis - previous) / cp.linalg.norm(basis)
        if (iteration + 1) % config["cluster_interval"] != 0:
            continue
        predicted, discrete = gdiscretize(basis[:, 1 : graph.num_classes + 1])
        z0 = config["alpha"] * discrete
        propagated = z0
        for _ in range(config["num_hop"]):
            propagated = (1 - config["alpha"]) * (
                (1 - config["beta"]) * p_gpu.dot(propagated)
                + config["beta"] * q_gpu.dot(propagated)
            ) + z0
        conductance = float(
            1.0
            - cp.trace(discrete.T @ propagated).item() / graph.num_classes
        )
        history.append(conductance)
        if conductance < best_conductance:
            best_conductance = conductance
            best_predictions = cp.asnumpy(predicted)
            best_iteration = iteration + 1
        if (
            len(history) > 3
            and history[-1] > history[-2] > history[-3]
        ) or float(error) <= config["q_epsilon"]:
            break
    if best_predictions is None:
        best_predictions = cp.asnumpy(labels)
    metrics = clustering_metrics(graph.y, best_predictions)
    return metrics, best_predictions, {
        "best_iteration": best_iteration,
        "best_conductance": best_conductance,
        "knn_backend": knn_backend,
        "large_graph_mode": bool(config.get("approx_knn", False)),
    }


RUNNERS = {
    "magi": run_magi,
    "dinknet": run_dinknet,
    "s3gc": run_s3gc,
    "ggd": run_ggd,
    "ssgc": run_ssgc,
    "cla3gc": run_cla3gc,
    "sagsc": run_sagsc,
    "ms2cag": run_ms2cag,
    "ancka": run_ancka,
}
