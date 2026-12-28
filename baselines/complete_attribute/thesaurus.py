import importlib
from pathlib import Path
import sys
import types

import torch

from baselines.common import clustering_metrics

from .common import (
    prepare_graph,
    print_metrics,
    resolve_device,
    set_seed,
    update_best,
    write_result,
)


UPSTREAM_ROOT = Path(__file__).resolve().parents[1] / "upstream" / "THESAURUS"


class _SparseStorage:
    def __init__(self, owner):
        self.owner = owner

    def value(self):
        return self.owner.tensor.values()


class NativeSparseTensor:
                                                                           

    def __init__(
        self,
        row=None,
        col=None,
        value=None,
        sparse_sizes=None,
        tensor=None,
        **_,
    ):
        if tensor is None:
            indices = torch.stack([row, col])
            tensor = torch.sparse_coo_tensor(
                indices,
                value,
                sparse_sizes,
                device=value.device,
                check_invariants=False,
            )
        self.tensor = tensor.coalesce()
        self.storage = _SparseStorage(self)

    def set_value(self, value, layout="coo"):
        if layout != "coo":
            raise ValueError(f"Unsupported sparse layout: {layout}")
        return NativeSparseTensor(
            tensor=torch.sparse_coo_tensor(
                self.tensor.indices(),
                value,
                self.tensor.shape,
                device=value.device,
                check_invariants=False,
            ).coalesce()
        )

    def __matmul__(self, rhs):
        if rhs.ndim == 2:
            return torch.sparse.mm(self.tensor, rhs)
        if rhs.ndim == 3:
            return torch.stack(
                [torch.sparse.mm(self.tensor, matrix) for matrix in rhs],
                dim=0,
            )
        raise ValueError(f"Expected a 2D or 3D dense operand, got {rhs.shape}")


def _scatter_sum(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
    if reduce not in {"sum", "add"}:
        raise NotImplementedError(f"Unsupported scatter reduction: {reduce}")
    if out is None:
        shape = list(src.shape)
        shape[dim] = (
            int(dim_size)
            if dim_size is not None
            else int(index.max().item()) + 1
        )
        out = torch.zeros(shape, dtype=src.dtype, device=src.device)
    while index.ndim < src.ndim:
        index = index.unsqueeze(-1)
    return out.scatter_add_(dim, index.expand_as(src), src)


def _install_source_compatibility():
    try:
        import torch_sparse              
    except ImportError:
        torch_sparse = types.ModuleType("torch_sparse")
        torch_sparse.__path__ = []
        torch_sparse.SparseTensor = NativeSparseTensor
        torch_sparse.matmul = lambda left, right: left @ right
        torch_sparse.eye = lambda *args, **kwargs: None

        tensor_module = types.ModuleType("torch_sparse.tensor")
        tensor_module.SparseTensor = NativeSparseTensor
        matmul_module = types.ModuleType("torch_sparse.matmul")
        matmul_module.matmul = lambda left, right: left @ right
        sys.modules["torch_sparse"] = torch_sparse
        sys.modules["torch_sparse.tensor"] = tensor_module
        sys.modules["torch_sparse.matmul"] = matmul_module

    try:
        import torch_scatter              
    except ImportError:
        torch_scatter = types.ModuleType("torch_scatter")
        torch_scatter.scatter = _scatter_sum
        sys.modules["torch_scatter"] = torch_scatter

    try:
        import numba              
    except ImportError:
        numba = types.ModuleType("numba")

        def njit(*args, **_):
            if args and callable(args[0]):
                return args[0]
            return lambda function: function

        numba.njit = njit
        sys.modules["numba"] = numba

    source_path = str(UPSTREAM_ROOT)
    if source_path not in sys.path:
        sys.path.insert(0, source_path)

    importlib.import_module("gnng")
    if "gnng.ow" not in sys.modules:
        ow_package = types.ModuleType("gnng.ow")
        ow_package.__path__ = [str(UPSTREAM_ROOT / "gnng" / "ow")]
        sys.modules["gnng.ow"] = ow_package


def _source_classes():
    _install_source_compatibility()
    from gnng.nn.models.basic_gnn import GCN
    from gnng.nn.models.clustering import KMeans
    from gwclustering.losses import GWPseudoLabelLossv2, GWClusteringLossv2
    from gwclustering.models import GWGCDHead

    return GCN, KMeans, GWPseudoLabelLossv2, GWClusteringLossv2, GWGCDHead


def _normalize_features(features):
    output = features.clone()
    if output.numel() == 0:
        return output
    output = output - output.min()
    return output / output.sum(dim=-1, keepdim=True).clamp_min(1.0)


def _augment(features, edge_index, edge_probability, feature_probability):
    edge_drop_mask = (
        torch.rand(edge_index.size(1), device=edge_index.device)
        >= float(edge_probability)
    )
    feature_mask = (
        torch.rand(features.size(1), device=features.device)
        >= float(feature_probability)
    )
    augmented = features.clone()
    augmented[:, feature_mask] = 0.0
    return augmented, edge_index[:, ~edge_drop_mask]


def _sparse_topology(edge_index, num_nodes):
    values = torch.ones(
        edge_index.size(1),
        dtype=torch.float32,
        device=edge_index.device,
    )
    return NativeSparseTensor(
        row=edge_index[1],
        col=edge_index[0],
        value=values,
        sparse_sizes=(num_nodes, num_nodes),
    )


@torch.no_grad()
def _evaluate(backbone, projector, predictor, features, edge_index, labels,
              return_embedding=False):
    backbone.eval()
    projector.eval()
    embedding = backbone(features, edge_index=edge_index)
    context, _, _ = projector(embedding)
    context = context.mean(dim=0)
    predictions, _, _, _ = predictor.fit(context)
    metrics = clustering_metrics(labels, predictions)
    if return_embedding:
        return metrics, predictions.cpu(), context.detach()
    return metrics, predictions.cpu()


def run_thesaurus(args, config):
    set_seed(args.seed)
    device = resolve_device(args.device)
    graph = prepare_graph(
        args.dataset,
        args.seed,
        args.missing_rate,
        pca_dim=None,
        missing_mechanism=getattr(args, "missing_mechanism", "uniform"),
        mechanism_strength=getattr(args, "mechanism_strength", 3.0),
    )
    features = _normalize_features(graph.x).to(device)
    labels = graph.y.to(device)
    edge_index = graph.edge_index.to(device)

    (
        GCN,
        KMeans,
        GWPseudoLabelLossv2,
        GWClusteringLossv2,
        GWGCDHead,
    ) = _source_classes()

    backbone = GCN(
        in_channels=graph.num_features,
        hidden_channels=config["hidden_dim"],
        num_layers=config["gnn_layers"],
        out_channels=config["embedding_dim"],
        dropout=config["dropout"],
        act="elu",
        act_first=False,
        norm=None,
        jk=None,
        tape=False,
        num_pre_lin=0,
        num_post_lin=0,
        spec_norm=None,
        improved=False,
        cached=False,
        add_self_loops=None,
        normalize=True,
        bias=True,
        aggr="sum",
        flow="source_to_target",
        node_dim=-2,
        decomposed_layers=1,
    ).to(device)
    projector = GWGCDHead(
        in_channels=config["embedding_dim"],
        hidden_channels=config["hidden_dim"],
        out_channels=config["prototype_count"],
        bb_out_channels=config["embedding_dim"],
        num_heads=1,
        num_layers=config["projector_layers"],
        mlp_kwargs={"norm": "batchnorm"},
        init_proto_topo=None,
        init_proto_weight=None,
        proto_topo_identity_weight=0.0,
        proto_topo_momentum=config["prototype_topology_momentum"],
        proto_weight_momentum=config["prototype_weight_momentum"],
        proto_topo_with_struc=False,
    ).to(device)
    set_seed(args.seed)
    backbone.reset_parameters()
    projector.reset_parameters()

    pseudo_label_loss = GWPseudoLabelLossv2(
        temp=config["temperature"],
        gw_num_iters=config["gw_iterations"],
        gw_alpha=config["gw_alpha"],
        gw_epsilon=config["gw_epsilon"],
        rel_epsilon=config["relative_epsilon"],
        sinkhorn_num_iters=config["sinkhorn_iterations"],
        use_primal_sinkhorn=config["use_primal_sinkhorn"],
        use_KL_regularization=config["use_kl_regularization"],
    ).to(device)
    criterion = GWClusteringLossv2(
        sup_weight=config["supervised_weight"],
        loss_fn_gw_pseudo=pseudo_label_loss,
    ).to(device)
    optimizer = torch.optim.Adam(
        list(backbone.parameters()) + list(projector.parameters()),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    predictor = KMeans(
        k=graph.num_classes,
        tolerance=config["kmeans_tolerance"],
        max_iterations=config["kmeans_max_iter"],
        init="k-means++",
        n_init=config["kmeans_n_init"],
        random_state=args.seed,
        n_jobs=None,
        pairwise_batch_size=None,
        force_on_cpu=device.type != "cuda",
        device=device,
        impl="native",
        verbose=False,
        save_the_last_run=False,
        max_points_per_centroid=None,
    )

    best = None
    final_metrics = None
    final_predictions = None
    last_loss = 0.0
    for epoch in range(1, int(config["epochs"]) + 1):
        backbone.train()
        projector.train()
        criterion.train()
        projector.normalize_prototypes()

        view_features_1, view_edges_1 = _augment(
            features,
            edge_index,
            config["edge_keep_probability"],
            config["feature_keep_probability"],
        )
        view_features_2, view_edges_2 = _augment(
            features,
            edge_index,
            config["edge_keep_probability"],
            config["feature_keep_probability"],
        )
        topology_1 = _sparse_topology(view_edges_1, graph.num_nodes)
        topology_2 = _sparse_topology(view_edges_2, graph.num_nodes)

        embedding_1 = backbone(view_features_1, edge_index=view_edges_1)
        context_1, proto_topology_1, proto_weight_1 = projector(embedding_1)
        embedding_2 = backbone(view_features_2, edge_index=view_edges_2)
        context_2, proto_topology_2, proto_weight_2 = projector(embedding_2)

        original_embedding = backbone(features, edge_index=edge_index)
        original_context, _, _ = projector(original_embedding)
        view_context = torch.stack([context_1, context_2], dim=0)
        loss_output = criterion(
            view_logit=None,
            view_h=view_context,
            pred_logit=None,
            pred_h=original_context,
            current_epoch=epoch - 1,
            return_batch_size=False,
            proto_topo=[proto_topology_1, proto_topology_2],
            data_topo=[topology_1, topology_2],
            proto_weight=[proto_weight_1, proto_weight_2],
        )
        loss = loss_output["loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())

        should_evaluate = (
            epoch % int(config["eval_every"]) == 0
            or epoch == int(config["epochs"])
        )
        if should_evaluate:
            final_metrics, final_predictions, final_embedding = _evaluate(
                backbone,
                projector,
                predictor,
                features,
                edge_index,
                labels,
                return_embedding=True,
            )
            best = update_best(
                best, final_metrics, final_predictions, epoch,
                final_embedding if getattr(args, "save_embeddings", None) else None,
            )
            print_metrics(epoch, last_loss, final_metrics)

    return write_result(
        args,
        "THESAURUS",
        graph,
        config,
        best,
        final_metrics,
        extra={
            "paper_complete_attribute_cora": {
                "ACC": 80.72,
                "NMI": 62.92,
                "ARI": 63.61,
                "F1": 78.44,
            },
            "source_compatibility": (
                "Released model/head/FGW/KMeans; torch-sparse value updates "
                "and sparse-dense products use native torch.sparse.mm."
            ),
        },
    )
