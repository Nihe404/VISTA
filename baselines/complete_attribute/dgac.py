import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from baselines.common import clustering_metrics

from .common import (
    normalize_sparse,
    prepare_graph,
    print_metrics,
    require_dense_capacity,
    resolve_device,
    set_seed,
    sparse_adjacency,
    update_best,
    write_result,
)


UPSTREAM_ROOT = Path(__file__).resolve().parents[1] / "upstream" / "DGAC"


def _load_source_model():
    if "torch_sparse" not in sys.modules:
        torch_sparse = types.ModuleType("torch_sparse")
        torch_sparse.SparseTensor = object
        torch_sparse.matmul = torch.matmul
        sys.modules["torch_sparse"] = torch_sparse
    upstream = str(UPSTREAM_ROOT)
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    spec = importlib.util.spec_from_file_location(
        "_vista_dgac_source_model",
        UPSTREAM_ROOT / "model.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dense_symmetric_normalize(adjacency):
    degree = adjacency.sum(dim=0)
    degree[degree == 0] = 1
    inv = degree.pow(-0.5)
    return inv[None, :] * adjacency * inv[:, None]


def _half_normalized_attribute_similarity(features):
    normalized = F.normalize(features, p=2, dim=1)
    degree = normalized @ normalized.sum(dim=0)
                                                                            
                                                                               
                                                                               
                                                             
    invalid = ~torch.isfinite(degree) | (degree <= 0)
    degree = degree.masked_fill(invalid, 1.0)
    return degree.rsqrt()[:, None] * normalized


def _cluster(embedding, num_classes, seed, centers=None):
    values = embedding.detach().cpu().numpy()
    if centers is None:
        model = KMeans(
            n_clusters=num_classes,
            n_init=20,
            random_state=int(seed),
        )
    else:
        model = KMeans(
            n_clusters=num_classes,
            init=np.asarray(centers),
            n_init=1,
            random_state=int(seed),
        )
    labels = model.fit_predict(values)
    return labels, model.cluster_centers_


def _assignment(labels, num_classes, device):
    result = torch.zeros(
        len(labels),
        num_classes,
        dtype=torch.float32,
        device=device,
    )
    result[torch.arange(len(labels), device=device), torch.as_tensor(
        labels,
        device=device,
    )] = 1.0
    return result


def _orthogonality(embedding):
    identity = torch.eye(embedding.size(1), device=embedding.device)
    return F.mse_loss(embedding.t() @ embedding, identity)


def _neighbor_loss(first, second, adjacency):
    return F.mse_loss(first, torch.sparse.mm(adjacency, second))


def _cluster_loss(first, second, assignment):
    normalized = F.normalize(assignment, p=1, dim=0)
    centers = normalized.t() @ second
    selected = centers[assignment.argmax(dim=1)]
    return F.mse_loss(first, selected)


def _centroid_contrastive(embedding, assignment, temperature):
    normalized_assignment = F.normalize(assignment, p=1, dim=0)
    centers = normalized_assignment.t() @ embedding
    embedding = F.normalize(embedding, p=2, dim=1)
    centers = F.normalize(centers, p=2, dim=1)
    similarity = (embedding @ centers.t()) * normalized_assignment
    labels = normalized_assignment.argmax(dim=1)
    return F.cross_entropy(similarity / float(temperature), labels)


def run_dgac(args, config):
    set_seed(args.seed)
    device = resolve_device(args.device)
    graph = prepare_graph(
        args.dataset,
        args.seed,
        args.missing_rate,
        feature_completion=getattr(args, "feature_completion", "raw"),
        missing_mechanism=getattr(args, "missing_mechanism", "uniform"),
        mechanism_strength=getattr(args, "mechanism_strength", 3.0),
    )
    require_dense_capacity(graph, "DGAC", max_nodes=9000)
    source = _load_source_model()
    adjacency = sparse_adjacency(graph.edge_index, graph.num_nodes, device)
    normalized_adjacency = normalize_sparse(
        adjacency,
        add_self_loops=True,
        symmetric=True,
    )
    no_loop_row = normalize_sparse(
        adjacency,
        add_self_loops=False,
        symmetric=False,
    )
    features = graph.x.to(device)
    normalized_features = F.normalize(features, p=2, dim=1)
    half_similarity = _half_normalized_attribute_similarity(features)

    input_encoder = config["input_encoder"]
    similarity_encoder = source.input_enc(
        input_encoder,
        graph.num_nodes,
        config["hidden_dim"],
        config["embedding_dim"],
    ).to(device)
    adjacency_encoder = source.input_enc(
        input_encoder,
        graph.num_nodes,
        config["hidden_dim"],
        config["embedding_dim"],
    ).to(device)
    feature_similarity = source.compute_attr_simi_mtx(
        features.detach().cpu(),
        1.0,
        0,
    ).to(device)
    normalized_similarity = _dense_symmetric_normalize(feature_similarity)
    if input_encoder == "svd":
        similarity_encoder.init_U(normalized_similarity, None)
        adjacency_encoder.init_U(normalized_adjacency, None)
    else:
        similarity_encoder.init_U(None, features @ features.t())
        adjacency_encoder.init_U(None, adjacency.to_dense())
    similarity_encoder.U = similarity_encoder.U.to(device)
    adjacency_encoder.U = adjacency_encoder.U.to(device)

    topology_model = source.top_agg_f(
        normalized_adjacency,
        config["top_alpha"],
        config["top_layers"],
        config["embedding_dim"],
        config["hidden_dim"],
        linear_prop="sgc",
        linear_trans=config["top_linear_transform"],
        norm=config["fusion_norm"],
    ).to(device)
    attribute_model = source.attr_agg_f(
        half_similarity,
        config["attr_alpha"],
        config["attr_layers"],
        config["embedding_dim"],
        config["hidden_dim"],
        linear_prop="sgc",
        linear_trans=config["attr_linear_transform"],
        norm=config["fusion_norm"],
    ).to(device)
    fusion = source.fusion(
        "add",
        config["fusion_beta"],
        config["hidden_dim"],
    ).to(device)
    assignment_propagation = source.C_agg_f(
        config["cprop_alpha"],
        config["cprop_layers"],
        normalized_adjacency,
    ).to(device)
    optimizer_topology = torch.optim.Adam(
        list(topology_model.parameters())
        + list(similarity_encoder.parameters()),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    optimizer_attribute = torch.optim.Adam(
        list(attribute_model.parameters())
        + list(adjacency_encoder.parameters()),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    propagated_features = normalized_features
    for _ in range(config["xprop_layers"]):
        propagated_features = (
            config["xprop_alpha"]
            * torch.sparse.mm(normalized_adjacency, propagated_features)
            + normalized_features
        )
    u, singular, _ = torch.svd_lowrank(
        propagated_features,
        q=config["embedding_dim"],
        niter=7,
    )
    propagated_features = F.normalize(u @ torch.diag(singular), p=2, dim=1)

    best = None
    final_metrics = None
    last_loss = 0.0
    centers = None
    for epoch in range(1, config["epochs"] + 1):
        optimizer_topology.zero_grad()
        optimizer_attribute.zero_grad()
        topology = topology_model(similarity_encoder())
        attribute = attribute_model(adjacency_encoder())
        embedding = fusion(topology, attribute)
        propagation_loss = (
            1
            - F.cosine_similarity(
                embedding,
                propagated_features,
                dim=1,
            )
        ).mean()
        cluster_embedding = embedding
        if config["rounding"]:
            cluster_embedding = torch.round(torch.tanh(embedding) * 7)
        if epoch == 1 and not config["rounding"]:
            _, initial_centers = _cluster(
                propagated_features,
                graph.num_classes,
                args.seed,
            )
            labels, centers = _cluster(
                cluster_embedding,
                graph.num_classes,
                args.seed,
                centers=initial_centers,
            )
        else:
            labels, centers = _cluster(
                cluster_embedding,
                graph.num_classes,
                args.seed + epoch,
            )
        assignment = _assignment(labels, graph.num_classes, device)
        assignment = F.normalize(
            assignment_propagation(assignment),
            p=2,
            dim=1,
        )
        kmeans_loss = _centroid_contrastive(
            embedding,
            assignment,
            config["temperature"],
        )
        topology_loss = topology
        attribute_loss = attribute
        if config["ssg_normalize"]:
            scale = float(topology.size(1)) ** 0.5
            topology_loss = (
                (topology - topology.mean(dim=0))
                / topology.std(dim=0).clamp_min(1e-12)
                / scale
            )
            attribute_loss = (
                (attribute - attribute.mean(dim=0))
                / attribute.std(dim=0).clamp_min(1e-12)
                / scale
            )
        orthogonality = _orthogonality(topology_loss) + _orthogonality(
            attribute_loss
        )
        invariant = F.mse_loss(topology_loss, attribute_loss)
        neighbor = _neighbor_loss(
            topology_loss,
            attribute_loss,
            no_loop_row,
        ) + _neighbor_loss(attribute_loss, topology_loss, no_loop_row)
        cluster = _cluster_loss(
            topology_loss,
            attribute_loss,
            assignment,
        ) + _cluster_loss(attribute_loss, topology_loss, assignment)
        ssg = config["lambda_ssg"]
        loss = (
            config["lambda_prop"] * propagation_loss
            + config["lambda_kmeans"] * kmeans_loss
            + ssg[0] * orthogonality
            + ssg[1] * invariant
            + ssg[2] * neighbor
            + ssg[3] * cluster
        )
        loss.backward()
        optimizer_topology.step()
        optimizer_attribute.step()
        last_loss = float(loss.detach())
        if epoch % config["eval_every"] != 0 and epoch != config["epochs"]:
            continue
        predictions = assignment.argmax(dim=1).detach().cpu().numpy()
        metrics = clustering_metrics(graph.y, predictions)
        final_metrics = metrics
        best = update_best(best, metrics, predictions, epoch)
        print_metrics(epoch, last_loss, metrics)

    config = dict(config)
    config["compatibility"] = (
        "Uses the released DGAC encoders, dataset-specific encoder/normalization "
        "settings, and propagation modules. The unused torch_sparse import is "
        "stubbed because this path uses native PyTorch sparse tensors."
    )
    return write_result(
        args,
        "DGAC",
        graph,
        config,
        best,
        final_metrics,
    )
