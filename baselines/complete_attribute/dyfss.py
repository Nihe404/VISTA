import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pymetis
import scipy.sparse as sp
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from torch import nn
import torch.nn.functional as F

from baselines.common import clustering_metrics

from .common import (
    prepare_graph,
    print_metrics,
    require_dense_capacity,
    resolve_device,
    set_seed,
    update_best,
    write_result,
)


UPSTREAM_ROOT = Path(__file__).resolve().parents[1] / "upstream" / "DyFSS" / "DyFSS"


class _SourceData:
    def __init__(self, features, labels, adjacency):
        self.features = features
        self.labels = labels
        self.adj = adjacency


def _torch_sparse_from_scipy(matrix, device):
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.vstack([coo.row, coo.col])).long()
    values = torch.from_numpy(coo.data).float()
    return torch.sparse_coo_tensor(
        indices,
        values,
        coo.shape,
        device=device,
    ).coalesce()


def _normalize_torch_adjacency(adjacency):
    adjacency = adjacency.coalesce()
    n = adjacency.size(0)
    diagonal = torch.arange(n, device=adjacency.device)
    indices = torch.cat(
        [adjacency.indices(), torch.stack([diagonal, diagonal])],
        dim=1,
    )
    values = torch.cat(
        [adjacency.values(), torch.ones(n, device=adjacency.device)]
    )
    adjacency = torch.sparse_coo_tensor(
        indices,
        values,
        adjacency.shape,
        device=adjacency.device,
    ).coalesce()
    degree = torch.zeros(n, device=adjacency.device)
    degree.scatter_add_(0, adjacency.indices()[0], adjacency.values())
    inv = degree.clamp_min(1e-12).pow(-0.5)
    values = (
        adjacency.values()
        * inv[adjacency.indices()[0]]
        * inv[adjacency.indices()[1]]
    )
    return torch.sparse_coo_tensor(
        adjacency.indices(),
        values,
        adjacency.shape,
        device=adjacency.device,
    ).coalesce()


def _install_source_compatibility_modules():
    deeprobust = types.ModuleType("deeprobust")
    graph = types.ModuleType("deeprobust.graph")
    graph_utils = types.ModuleType("deeprobust.graph.utils")

    def to_tensor(features, adjacency, labels, device="cpu"):
        feature_tensor = torch.as_tensor(
            features,
            dtype=torch.float32,
            device=device,
        )
        adjacency_tensor = _torch_sparse_from_scipy(adjacency, device)
        label_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)
        return feature_tensor, adjacency_tensor, label_tensor

    def normalize_adj_tensor(adjacency, sparse=True):
        del sparse
        return _normalize_torch_adjacency(adjacency)

    graph_utils.to_tensor = to_tensor
    graph_utils.normalize_adj_tensor = normalize_adj_tensor
    graph.utils = graph_utils
    deeprobust.graph = graph
    sys.modules["deeprobust"] = deeprobust
    sys.modules["deeprobust.graph"] = graph
    sys.modules["deeprobust.graph.utils"] = graph_utils

    metis = types.ModuleType("metis")

    def part_graph(adjacency, nparts, seed=0):
        options = pymetis.Options(seed=int(seed))
        result = pymetis.part_graph(
            int(nparts),
            adjacency=adjacency,
            options=options,
        )
        return result.edge_cuts, list(result.vertex_part)

    metis.part_graph = part_graph
    sys.modules["metis"] = metis

                                                            
    dgl = types.ModuleType("dgl")
    sys.modules["dgl"] = dgl

    metric = types.ModuleType("metric")

    def cluster_accuracy(predictions, labels, num_classes):
        del num_classes
        values = clustering_metrics(labels, predictions)
        return (
            values["ACC"] / 100.0,
            values["NMI"] / 100.0,
            values["F1"] / 100.0,
        )

    metric.cluster_accuracy = cluster_accuracy
    sys.modules["metric"] = metric

    numba = types.ModuleType("numba")
    numba.njit = lambda function=None, **_: (
        function if function is not None else (lambda value: value)
    )
    numba_typed = types.ModuleType("numba.typed")
    numba_typed.List = list
    numba.typed = numba_typed
    sys.modules["numba"] = numba
    sys.modules["numba.typed"] = numba_typed


def _load_source_symbols():
    _install_source_compatibility_modules()
    upstream = str(UPSTREAM_ROOT)
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    modules = {
        name: importlib.import_module(name)
        for name in ("MoeSSL", "vgae", "losses")
    }
    return modules


def _scipy_adjacency(edge_index, num_nodes):
    source, target = edge_index.numpy()
    adjacency = sp.coo_matrix(
        (np.ones(source.size, dtype=np.float32), (source, target)),
        shape=(num_nodes, num_nodes),
    ).tocsr()
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency


def _normalize_features(features):
    features = features - features.min()
    return features / features.sum(dim=1, keepdim=True).clamp_min(1.0)


def _source_reconstruction_loss(prediction, target, mu, logvar, adjacency):
    num_nodes = adjacency.shape[0]
    edge_count = float(adjacency.sum())
    positive_weight = float(num_nodes * num_nodes - edge_count) / max(
        edge_count, 1.0
    )
    norm = num_nodes * num_nodes / max(
        (num_nodes * num_nodes - edge_count) * 2,
        1.0,
    )
    weight = target * positive_weight
    reconstruction = norm * F.binary_cross_entropy_with_logits(
        prediction,
        target,
        pos_weight=weight,
    )
    divergence = -0.5 / num_nodes * torch.mean(
        torch.sum(
            1 + 2 * logvar - mu.square() - logvar.exp().square(),
            dim=1,
        )
    )
    return reconstruction + divergence


def _discriminator_loss(real, fake):
    return (
        F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
        + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))
    )


def _student_assignment(features, centers):
    q = 1.0 / (1.0 + (features[:, None] - centers).square().sum(dim=2))
    q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)
    weight = q.square() / q.sum(dim=0).clamp_min(1e-12)
    p = (weight.t() / weight.sum(dim=1).clamp_min(1e-12)).t().detach()
    return F.kl_div(q.clamp_min(1e-12).log(), p, reduction="mean"), p, q


def _sample_similarity(embedding):
    maximum = embedding.max(dim=1, keepdim=True).values
    minimum = embedding.min(dim=1, keepdim=True).values
    scaled = (embedding - minimum) / (maximum - minimum).clamp_min(1e-12)
    normalized = F.normalize(scaled, p=2, dim=1)
    return normalized @ normalized.t()


def _align_labels(reference, labels, num_classes):
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (labels, reference), 1)
    rows, columns = linear_sum_assignment(confusion.max() - confusion)
    mapping = dict(zip(rows.tolist(), columns.tolist()))
    return np.asarray([mapping[int(value)] for value in labels], dtype=np.int64)


def _best_from_predictions(best, predictions, graph, epoch):
    metrics = clustering_metrics(graph.y, predictions)
    return update_best(best, metrics, predictions, epoch), metrics


def run_dyfss(args, config):
    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type != "cuda":
        raise RuntimeError("The released DyFSS source contains CUDA-only operations.")
    graph = prepare_graph(args.dataset, args.seed, args.missing_rate)
    require_dense_capacity(graph, "DyFSS", max_nodes=6000)
    modules = _load_source_symbols()
    MoeSSL = modules["MoeSSL"].MoeSSL
    VGAE = modules["vgae"].VGAE
    SourceDiscriminator = modules["vgae"].Discriminator

    features = _normalize_features(graph.x).numpy()
    adjacency = _scipy_adjacency(graph.edge_index, graph.num_nodes)
    source_data = _SourceData(features, graph.y, adjacency)
    hidden_1, hidden_2, hidden_3 = config["hidden_dims"]
    encoder = VGAE(
        graph.num_features,
        hidden_1,
        hidden_2,
        0.0,
        graph.num_classes,
    )
    discriminator = SourceDiscriminator(hidden_1, hidden_2, hidden_3)
    source_args = types.SimpleNamespace(
        dataset=args.dataset.lower(),
        seed=int(args.seed),
        hid_dim=config["hidden_dims"],
        top_k=config["top_k"],
        pretrain_epochs=config["pretrain_epochs"],
        lr_pretrain=config["pretrain_lr"],
        w_ssl_stage_one=config["stage_one_weight"],
        save_ckpt=0,
        encoder="ARVGA",
    )
    tasks = ["PairwiseAttrSim", "PairwiseDistance", "Par", "Clu", "DGI"]
    model = MoeSSL(
        source_data,
        encoder,
        discriminator,
        tasks,
        source_args,
        device=str(device),
    ).to(device)

    processed = model.processed_data
    target = torch.from_numpy((adjacency + sp.eye(graph.num_nodes)).toarray())
    target = target.float().to(device)
    for epoch in range(1, config["pretrain_epochs"] + 1):
        model.encoder.train()
        model.optimizer_TotalSSL.zero_grad()
        hidden, _, mu, logvar, latent = model.encoder(
            processed.features,
            processed.adj_norm,
        )
        model.modeldis.train()
        for _ in range(10):
            real_latent = torch.randn(graph.num_nodes, hidden_2, device=device)
            real = model.modeldis(real_latent)
            fake = model.modeldis(mu)
            model.optimizer_dis.zero_grad()
            discriminator_loss = _discriminator_loss(real, fake)
            discriminator_loss.backward(retain_graph=True)
            model.optimizer_dis.step()
        reconstruction = _source_reconstruction_loss(
            model.encoder.dc(latent),
            target,
            mu,
            logvar,
            adjacency,
        )
        ssl_loss = model.get_ssl_loss_stage_one(hidden)
        loss = config["stage_one_weight"] * ssl_loss + reconstruction
        loss.backward()
        model.optimizer_TotalSSL.step()
        if epoch % max(1, config["pretrain_epochs"] // 10) == 0:
            print(
                f"pretrain_epoch={epoch:04d} loss={loss.item():.6f}",
                flush=True,
            )

    model.encoder.eval()
    with torch.no_grad():
        _, _, base_embedding, _, _ = model.encoder(
            processed.features,
            processed.adj_norm,
        )
    base_kmeans = KMeans(
        n_clusters=graph.num_classes,
        random_state=0,
    ).fit(base_embedding.cpu().numpy())
    base_predictions = base_kmeans.labels_
    distances = (
        base_embedding[:, None]
        - torch.from_numpy(base_kmeans.cluster_centers_).float().to(device)
    ).square().sum(dim=2)
    confidence = (1.0 + distances).reciprocal().max(dim=1).values
    threshold = np.percentile(
        confidence.detach().cpu().numpy(),
        config["pseudo_label_ratio"] * 100,
    )
    selected = torch.where(confidence >= float(threshold))[0]

    model.eval()
    with torch.no_grad():
        fusion, _, _ = model.FeatureFusionForward(base_embedding.detach())
    fusion_kmeans = KMeans(
        n_clusters=graph.num_classes,
        random_state=0,
    ).fit(fusion.detach().cpu().numpy())
    aligned = _align_labels(
        fusion_kmeans.labels_,
        base_predictions,
        graph.num_classes,
    )
    aligned = torch.from_numpy(aligned).long().to(device)
    cluster_centers = nn.Parameter(
        torch.from_numpy(fusion_kmeans.cluster_centers_).float().to(device)
    )
    trainable = list(model.gate.parameters()) + [cluster_centers]
    for agent in model.ssl_agent:
        if agent.disc2 is not None:
            trainable.extend(agent.disc2.parameters())
        if hasattr(agent, "gcn2"):
            trainable.extend(agent.gcn2.parameters())
    optimizer = torch.optim.Adam(trainable, lr=config["lr"], weight_decay=0.0)

    initial_best, initial_metrics = _best_from_predictions(
        None,
        fusion_kmeans.labels_,
        graph,
        0,
    )
    best = initial_best
    final_metrics = initial_metrics
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        fusion, _, _ = model.FeatureFusionForward(base_embedding.detach())
        similarity = _sample_similarity(fusion)
        similarity_loss = F.binary_cross_entropy_with_logits(
            similarity.flatten(),
            target.flatten(),
        )
        pq_loss, _, assignment = _student_assignment(fusion, cluster_centers)
        supervised = F.nll_loss(
            assignment[selected].clamp_min(1e-12).log(),
            aligned[selected],
        )
        ssl_loss = model.get_ssl_loss_stage_two(
            base_embedding.detach(),
            processed.adj_norm,
        )
        loss = (
            supervised
            + similarity_loss
            + pq_loss
            + config["stage_two_weight"] * ssl_loss
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        if epoch % config["eval_every"] != 0 and epoch != config["epochs"]:
            continue
        model.eval()
        with torch.no_grad():
            fusion, _, _ = model.FeatureFusionForward(base_embedding.detach())
            _, _, assignment = _student_assignment(fusion, cluster_centers)
            predictions = assignment.argmax(dim=1).cpu().numpy()
        best, metrics = _best_from_predictions(
            best,
            predictions,
            graph,
            epoch,
        )
        final_metrics = metrics
        print_metrics(epoch, last_loss, metrics)

    config = dict(config)
    config["compatibility"] = (
        "PyMetis replaces the released metis Python binding; tensor conversion "
        "replaces deeprobust, while the released DyFSS model/task classes are used."
    )
    return write_result(
        args,
        "DyFSS",
        graph,
        config,
        best,
        final_metrics,
    )
