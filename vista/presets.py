from typing import NamedTuple, Optional


class Preset(NamedTuple):
    feature_norm: str
    pre_ax_steps: int
    gnnlayers: int
    pca_dim: int
    lr: float
    temperature: float
    view_feature_drop: float
    view_topology_mix: float
    hidden_dim: Optional[int] = None
    graph_undirected: bool = False
    cluster_embedding: str = "vista"
    residual_alpha: float = 1.0
    cluster_distance: str = "cosine"
    selection_metric: str = "acc"


PRESETS = {
    "Cora": Preset("standard", 1, 9, 800, 0.00001, 0.3, 0.1, 0.7),
    "CiteSeer": Preset("none", 2, 5, 0, 0.001, 0.3, 0.2, 0.5),
    "DBLP": Preset("none", 3, 9, 800, 0.0001, 0.3, 0.1, 0.7),
    "PubMed": Preset("row_l2", 1, 22, 0, 0.001, 0.3, 0.1, 0.7),
    "Photo": Preset(
        "row_l1", 3, 4, 0, 0.005, 1, 0.1, 0.5,
        cluster_embedding="residual_l2",
        residual_alpha=0.2,
        selection_metric="nmi",
    ),
    "BlogCatalog": Preset(
        "row_l2", 1, 1, 256, 0.0005, 0.2, 0.3, 0.9,
        cluster_embedding="concat_raw",
        residual_alpha=0.3,
    ),
    "USPS": Preset(
        "standard", 1, 200, 0, 0.001, 0.5, 0.3, 0.9,
        graph_undirected=True,
        cluster_embedding="concat_l2",
        residual_alpha=0.1,
        cluster_distance="euclidean",
        selection_metric="mean4",
    ),
    "HHAR": Preset(
        "row_l2", 1, 90, 0, 0.001, 0.3, 0.3, 0.9,
        graph_undirected=True,
        cluster_embedding="concat_l2",
        residual_alpha=0.35,
        selection_metric="mean4",
    ),
    "EAT": Preset("standard", 1, 13, 0, 0.003, 0.2, 0.1, 0.7, hidden_dim=384),
    "BAT": Preset("standard", 1, 15, 0, 0.001, 0.3, 0.1, 0.7),
    "CoraFull": Preset("standard", 2, 7, 550, 0.001, 0.3, 0.1, 0.7, hidden_dim=1024),
    "Computers": Preset(
        "none", 3, 4, 0, 0.0015, 0.7, 0.075, 0.8,
        cluster_embedding="residual_l2",
        residual_alpha=0.8,
        cluster_distance="euclidean",
    ),
    "CS": Preset("row_l2", 2, 5, 256, 0.0015, 0.3, 0.1, 0.5),
    "Physics": Preset("none", 2, 18, 500, 0.003, 0.3, 0.4, 0.7),
    "Wiki": Preset(
        "row_l2", 1, 2, 0, 0.001, 0.5, 0, 0.7,
        graph_undirected=True,
        cluster_embedding="concat_l2",
        residual_alpha=0.02,
        selection_metric="nmi_ari",
    ),
    "UAT": Preset("standard", 1, 8, 0, 0.001, 0.5, 0.1, 0.9),
    "ACM": Preset(
        "standard", 3, 2, 0, 0.001, 0.3, 0.1, 0.7,
        cluster_embedding="residual_raw",
        residual_alpha=0.4,
    ),
}
