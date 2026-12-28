import time

import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch import optim
from torch_geometric.utils import to_undirected

from .data import clustering_summary, generate_missing_mask, load_data, normalized_adj, setup_seed
from .kmeans import cluster
from .model import Encoder_Net
from .parser import parameter_parser


def set_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def normalize_features(x, mode):
    if mode == "none":
        return x
    if mode == "row_l1":
        return x / x.abs().sum(dim=1, keepdim=True).clamp_min(1e-12)
    if mode == "row_l2":
        return F.normalize(x, dim=1, p=2)
    if mode == "standard":
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True).clamp_min(1e-12)
        return (x - mean) / std
    raise ValueError(mode)


def recover_features(x_origin, x_masked, missing_mask, adjacency, steps):
    recovered = x_masked.clone()
    propagated = x_masked
    reachable = ~missing_mask
    for _ in range(int(steps)):
        propagated = torch.sparse.mm(adjacency, propagated)
        next_reachable = torch.sparse.mm(
            adjacency,
            reachable.to(dtype=propagated.dtype).unsqueeze(1),
        ).squeeze(1).gt(0)
        fill = missing_mask & ~reachable & next_reachable
        recovered[fill] = propagated[fill]
        reachable[fill] = True
    recovered[~missing_mask] = x_origin[~missing_mask]
    return recovered


def smooth(features, adjacency, steps):
    result = features
    for _ in range(int(steps)):
        result = torch.sparse.mm(adjacency, result)
    return result


def dropout_view(features, rate):
    if rate <= 0:
        return features
    keep = 1.0 - float(rate)
    mask = torch.rand_like(features).lt(keep)
    return features * mask.to(features.dtype) / keep


def build_views(base, topology, target_mask, feature_drop, topology_mix, training):
    view1 = base
    view2 = dropout_view(base, feature_drop) if training else base
    mix = torch.zeros((base.size(0), 1), device=base.device)
    mix[target_mask] = float(topology_mix)
    view2 = (1.0 - mix) * view2 + mix * topology
    return view1, F.normalize(view2, dim=1, p=2)


def prototype_loss(logits1, logits2):
    log_prob1 = F.log_softmax(logits1, dim=1)
    log_prob2 = F.log_softmax(logits2, dim=1)
    with torch.no_grad():
        target1 = F.softmax(logits1, dim=1)
        target2 = F.softmax(logits2, dim=1)
    first = -(target2 * log_prob1).sum(dim=1).mean()
    second = -(target1 * log_prob2).sum(dim=1).mean()
    return 0.5 * (first + second)


def prepare_data(args):
    data, num_classes = load_data(args.dataset)
    if args.graph_undirected:
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    data.x = normalize_features(data.x.float(), args.feature_norm)
    missing_mask = generate_missing_mask(
        data.num_nodes,
        args.missing_rate,
        seed=args.seed,
    )
    missing_mask = missing_mask.to(data.x.device)
    x_masked = data.x.clone()
    x_masked[missing_mask] = 0.0
    adjacency = normalized_adj(data).coalesce()
    recovered = recover_features(
        data.x,
        x_masked,
        missing_mask,
        adjacency,
        args.pre_ax_steps,
    )
    if args.pca_dim > 0:
        components = min(args.pca_dim, recovered.size(0), recovered.size(1))
        reduced = PCA(n_components=components).fit_transform(
            recovered.cpu().numpy()
        )
        recovered = torch.from_numpy(reduced).float()
    smoothed = smooth(recovered, adjacency, args.gnnlayers)
    topology = torch.sparse.mm(adjacency, smoothed)
    return data, num_classes, smoothed, topology


def cluster_features(base, embedding, args):
    mode = args.cluster_embedding
    if mode == "vista":
        return embedding
    if mode.endswith("_l2"):
        base = F.normalize(base, dim=1)
    residual = args.residual_alpha * embedding
    if mode.startswith("concat_"):
        return torch.cat([base, residual], dim=1)
    fused = base + residual
    return F.normalize(fused, dim=1) if mode == "residual_l2" else fused


def selection_score(metrics, criterion):
    if criterion == "last":
        return 0.0
    if criterion == "mean4":
        return sum(metrics.values()) / 4
    if criterion == "nmi_ari":
        return (metrics["NMI"] + metrics["ARI"]) / 2
    return metrics[criterion.upper()]


def train(args):
    setup_seed(args.seed)
    device = set_device(args.device)
    data, num_classes, base, topology = prepare_data(args)
    base = base.to(device)
    topology = topology.to(device)
    target_mask = torch.ones(data.num_nodes, dtype=torch.bool, device=device)
    model = Encoder_Net(
        base.size(1),
        args.hidden_dim or base.size(1),
        num_classes,
        temperature=args.temperature,
    ).to(device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    best = None
    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        first, second = build_views(
            base,
            topology,
            target_mask,
            args.view_feature_drop,
            args.view_topology_mix,
            True,
        )
        _, logits1 = model(first)
        _, logits2 = model(second)
        loss = prototype_loss(logits1, logits2)
        loss.backward()
        optimizer.step()
        if args.selection_metric == "last":
            if epoch != args.epochs - 1:
                continue
        elif epoch % args.eval_every != 0:
            continue
        model.eval()
        with torch.no_grad():
            first, second = build_views(
                base,
                topology,
                target_mask,
                args.view_feature_drop,
                args.view_topology_mix,
                False,
            )
            z1, _ = model(first)
            z2, _ = model(second)
            embedding = F.normalize((z1 + z2) / 2.0, dim=1, p=2)
            features = cluster_features(base, embedding, args)
            predictions = cluster(features, num_classes, args.cluster_distance, n_init=args.n_init)
        summary = clustering_summary(data.y.cpu().numpy(), predictions)
        metrics = {
            "ACC": summary["ClusteringAccuracy"].item(),
            "F1": summary["ClusteringF1"].item(),
            "NMI": summary["NMI"].item(),
            "ARI": summary["ARI"].item(),
        }
        score = selection_score(metrics, args.selection_metric)
        if best is None or score >= best["score"]:
            best = {"epoch": epoch, "score": score, "metrics": metrics}
        values = " ".join(f"{name}={value * 100:.2f}" for name, value in metrics.items())
        print(f"epoch={epoch} loss={loss.item():.6f} {values}")
    best["selection_metric"] = args.selection_metric
    best["runtime_seconds"] = time.time() - started
    best["dataset"] = args.dataset
    best["seed"] = args.seed
    best["missing_rate"] = args.missing_rate
    return best


def main():
    args = parameter_parser()
    result = train(args)
    print(result)


if __name__ == "__main__":
    main()
