import random
import os
import zipfile
from urllib.request import urlretrieve
from torch_geometric.datasets import Actor
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics import f1_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
from torch_geometric.datasets import Amazon, AttributedGraphDataset, Coauthor, Planetoid, CitationFull, Flickr, Reddit
from torch_geometric.data import Data
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import dense_to_sparse, to_torch_sparse_tensor, to_undirected
from torch_geometric.datasets import HeterophilousGraphDataset
from torch_geometric.transforms import ToUndirected


PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
REPOSITORY_ROOT = os.path.dirname(PACKAGE_ROOT)
DATA_ROOT = os.environ.get(
    "VISTA_DATA_ROOT",
    os.path.join(REPOSITORY_ROOT, "data"),
)
TWITCH_GAMERS_URL = "https://snap.stanford.edu/data/twitch_gamers.zip"
NON_GRAPH_DATASET_IDS = {
    "usps": "1d-PBz2Hk3ZHbgr4QeaZuD7Dsk1Qw21jw",
    "hhar": "1bCBvv3ENYScXPf0uST9tZ1diaSnK5aLg",
}


def load_npy_graph_dataset(name):
    dataset_dir = os.path.join(DATA_ROOT, name.lower())
    prefix = name.lower()
    feat_path = os.path.join(dataset_dir, f"{prefix}_feat.npy")
    label_path = os.path.join(dataset_dir, f"{prefix}_label.npy")
    adj_path = os.path.join(dataset_dir, f"{prefix}_adj.npy")
    if not all(os.path.exists(path) for path in [feat_path, label_path, adj_path]):
        raise FileNotFoundError(f"Local {name} dataset files not found in {dataset_dir}")

    x = torch.from_numpy(np.load(feat_path)).float()
    y = torch.from_numpy(np.load(label_path)).view(-1).long()
    adj = torch.from_numpy(np.load(adj_path))
    edge_index, _ = dense_to_sparse(adj)
    edge_index = to_undirected(edge_index, num_nodes=x.size(0))
    data = Data(x=x, edge_index=edge_index, y=y)
    num_classes = int(y.max().item()) + 1
    return data, num_classes


def load_twitch_gamers_dataset():
    dataset_dir = os.path.join(DATA_ROOT, "twitch_gamers")
    processed_path = os.path.join(dataset_dir, "processed", "data.pt")
    if os.path.exists(processed_path):
        try:
            data = torch.load(processed_path, weights_only=False)
        except TypeError:
            data = torch.load(processed_path)
        return data, int(data.y.max().item()) + 1

    raw_dir = os.path.join(dataset_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    zip_path = os.path.join(raw_dir, "twitch_gamers.zip")
    if not os.path.exists(zip_path):
        urlretrieve(TWITCH_GAMERS_URL, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(raw_dir)

    import pandas as pd

    features_path = os.path.join(raw_dir, "large_twitch_features.csv")
    edges_path = os.path.join(raw_dir, "large_twitch_edges.csv")
    features = pd.read_csv(features_path).sort_values("numeric_id")
    features["created_at"] = pd.to_datetime(features["created_at"]).map(pd.Timestamp.toordinal)
    features["updated_at"] = pd.to_datetime(features["updated_at"]).map(pd.Timestamp.toordinal)
    features["language"] = features["language"].astype("category").cat.codes

    feature_columns = [
        "views",
        "life_time",
        "created_at",
        "updated_at",
        "dead_account",
        "language",
        "affiliate",
    ]
    x = torch.from_numpy(features[feature_columns].to_numpy(dtype=np.float32).copy())
    y = torch.from_numpy(features["mature"].to_numpy(dtype=np.int64).copy()).view(-1)

    edges = pd.read_csv(edges_path).to_numpy(dtype=np.int64).copy()
    edge_index = torch.from_numpy(edges.T).long()
    edge_index = to_undirected(edge_index, num_nodes=x.size(0))
    data = Data(x=x, edge_index=edge_index, y=y)

    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    torch.save(data, processed_path)
    return data, int(y.max().item()) + 1


def download_google_drive_file(file_id, output_path):
    if os.path.exists(output_path):
        return
    try:
        import gdown
    except ImportError as exc:
        raise ImportError("Downloading USPS/HHAR requires gdown. Install with: python -m pip install gdown") from exc
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    gdown.download(id=file_id, output=output_path, quiet=False)


def heat_kernel_knn_graph(x, k):
    x = x.astype(np.float32, copy=False)
    xy = np.matmul(x, x.T)
    xx = (x * x).sum(axis=1, keepdims=True)
    distance_sq = xx + xx.T - 2 * xy
    distance_sq[distance_sq < 1e-5] = 0
    weights = np.exp(-distance_sq / 2)
    weights = torch.from_numpy(weights)
    top_k, _ = torch.topk(weights, k)
    threshold = top_k.min(dim=-1).values.unsqueeze(-1)
    return torch.where(weights >= threshold, torch.ones_like(weights), torch.zeros_like(weights))


def load_non_graph_knn_dataset(name, neighbors=3):
    key = name.lower()
    dataset_dir = os.path.join(DATA_ROOT, key)
    processed_path = os.path.join(dataset_dir, f"{neighbors}NN", "processed", "data.pt")
    if os.path.exists(processed_path):
        try:
            data = torch.load(processed_path, weights_only=False)
        except TypeError:
            data = torch.load(processed_path)
        return data, int(data.y.max().item()) + 1

    raw_path = os.path.join(dataset_dir, "raw", f"{key.upper()}.npz")
    download_google_drive_file(NON_GRAPH_DATASET_IDS[key], raw_path)

    raw_data = np.load(raw_path, allow_pickle=True)
    x = raw_data["feature"].astype(np.float32, copy=False)
    y = raw_data["label"].astype(np.int64, copy=False)
    if key == "usps":
        graph = heat_kernel_knn_graph(x, neighbors)
        edge_index = graph.nonzero().t().contiguous().long()
    elif key == "hhar":
        graph = kneighbors_graph(
            x,
            n_neighbors=neighbors,
            mode="connectivity",
            metric="cosine",
            include_self=False,
            n_jobs=-1,
        )
        edge_index = torch.from_numpy(np.asarray(graph.nonzero(), dtype=np.int64))
    else:
        raise ValueError(f"Unsupported non-graph dataset: {name}")

    data = Data(
        x=torch.from_numpy(x.copy()).float(),
        edge_index=edge_index,
        y=torch.from_numpy(y.copy()).view(-1).long(),
    )
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    torch.save(data, processed_path)
    return data, int(data.y.max().item()) + 1


def load_data(name):
    if name == 'Cora':
        dataset = Planetoid(root=DATA_ROOT, name='Cora')

    elif name=="Actor":
        dataset = Actor(root=os.path.join(DATA_ROOT, 'Actor'))
    
    elif name == 'Roman-empire':
        dataset = HeterophilousGraphDataset(root=DATA_ROOT, name='Roman-empire', transform=ToUndirected())


    elif name in ['PubMed', 'Pubmed', 'pubmed']:
        dataset = Planetoid(root=DATA_ROOT, name='Pubmed')
    elif name in ['Photo']:
        dataset = Amazon(root=DATA_ROOT, name='Photo')
    elif name == 'Computers':
        dataset = Amazon(root=DATA_ROOT, name='Computers')
    elif name == 'CS':
        dataset = Coauthor(root=DATA_ROOT, name='CS')
    elif name == 'Physics':
        dataset = Coauthor(root=DATA_ROOT, name='Physics')
    elif name in ['Flickr', 'flickr']:
        dataset = Flickr(root=os.path.join(DATA_ROOT, 'Flickr'))
    elif name in ['BlogCatalog', 'Blogcatalog', 'blogcatalog', 'Blog']:
        dataset = AttributedGraphDataset(root=os.path.join(DATA_ROOT, 'AttributedGraph'), name='BlogCatalog')
    elif name in ['TwitchGamers', 'Twitch-Gamers', 'twitch_gamers', 'twitch-gamers']:
        return load_twitch_gamers_dataset()
    elif name in ['USPS', 'usps', 'USPS-3NN', 'usps-3nn']:
        return load_non_graph_knn_dataset('usps', neighbors=3)
    elif name in ['HHAR', 'hhar', 'HHAR-3NN', 'hhar-3nn']:
        return load_non_graph_knn_dataset('hhar', neighbors=3)
    elif name in ['DBLP', 'dblp']:
        dataset = CitationFull(root=DATA_ROOT, name='DBLP')
    elif name in ['CoraFull', 'Corafull', 'corafull', 'cora_full']:
        dataset = CitationFull(root=os.path.join(DATA_ROOT, 'CitationFull'), name='cora')
    elif name in ['CiteSeer', 'citeseer']:
        dataset = Planetoid(root=DATA_ROOT, name='CiteSeer')
    elif name in ['Reddit', 'reddit', 'reddeit']:
        processed_path = os.path.join(DATA_ROOT, 'Reddit', 'processed', 'data.pt')
        if os.path.exists(processed_path):
            try:
                data = torch.load(processed_path, weights_only=False)
            except TypeError:
                data = torch.load(processed_path)
            if isinstance(data, tuple):
                data = data[0]
            if isinstance(data, dict):
                data = Data(**data)
            num_classes = int(data.y.max().item()) + 1
            return data, num_classes
        dataset = Reddit(root=DATA_ROOT)
    elif name in ['Arxiv', 'arxiv', 'ogbn-arxiv', 'ogbn_arxiv']:
        try:
            from ogb.nodeproppred import PygNodePropPredDataset
        except ImportError as exc:
            raise ImportError(
                "ogbn-arxiv requires OGB. Install it with: "
                "/home/xhj/miniconda3/envs/gnc/bin/python -m pip install ogb"
            ) from exc

        dataset = PygNodePropPredDataset(name='ogbn-arxiv', root=DATA_ROOT)
        data = dataset[0]
        data.y = data.y.view(-1).long()
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        num_classes = dataset.num_classes
        return data, num_classes
    elif name in ['Products', 'products', 'ogbn-products', 'ogbn_products']:
        try:
            from ogb.nodeproppred import PygNodePropPredDataset
        except ImportError as exc:
            raise ImportError(
                "ogbn-products requires OGB. Install it with: "
                "/home/xhj/miniconda3/envs/gnc/bin/python -m pip install ogb"
            ) from exc

        dataset = PygNodePropPredDataset(name='ogbn-products', root=DATA_ROOT)
        data = dataset[0]
        data.y = data.y.view(-1).long()
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        num_classes = dataset.num_classes
        return data, num_classes
    elif name in ['Wiki', 'wiki', 'Wikipedia', 'wikipedia']:
        processed_path = os.path.join(DATA_ROOT, 'wiki', 'processed', 'data.pt')
        if not os.path.exists(processed_path):
            raise FileNotFoundError(f"Local wiki dataset not found: {processed_path}")
        try:
            data = torch.load(processed_path, weights_only=False)
        except TypeError:
            data = torch.load(processed_path)
        if isinstance(data, tuple):
            data = data[0]
        if isinstance(data, dict):
            data = Data(**data)
        data.y = data.y.view(-1).long()
        num_classes = int(data.y.max().item()) + 1
        return data, num_classes
    elif name in ['ACM', 'acm']:
        return load_npy_graph_dataset('acm')
    elif name in ['UAT', 'uat']:
        return load_npy_graph_dataset('uat')
    elif name in ['EAT', 'eat']:
        return load_npy_graph_dataset('eat')
    elif name in ['BAT', 'bat']:
        return load_npy_graph_dataset('bat')
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    data = dataset[0]
    num_classes = dataset.num_classes
    return data, num_classes


def laplacian_smoothing(data, t, adj_sparse=None):
    if adj_sparse is None:
        edge_index, edge_weight = gcn_norm(
            data.edge_index,
            num_nodes=data.num_nodes,
            add_self_loops=True
        )

        adj_sparse = to_torch_sparse_tensor(
            edge_index,
            edge_attr=edge_weight,
            size=(data.num_nodes, data.num_nodes)
        ).to(data.x.device)

    smooth_fea = data.x
    for _ in range(t):
        smooth_fea = torch.sparse.mm(adj_sparse, smooth_fea)
    return smooth_fea


def normalized_adj(data):
    edge_index, edge_weight = gcn_norm(
        data.edge_index,
        num_nodes=data.num_nodes,
        add_self_loops=True
    )

    return to_torch_sparse_tensor(
        edge_index,
        edge_attr=edge_weight,
        size=(data.num_nodes, data.num_nodes)
    ).to(data.x.device)


def generate_missing_mask(num_nodes, missing_rate, seed=None):
    if seed is not None:
        torch.manual_seed(seed)

    rand_indices = torch.randperm(num_nodes)
    num_missing = int(num_nodes * missing_rate)

    missing_idx = rand_indices[:num_missing]
    missing_mask = torch.zeros(num_nodes, dtype=torch.bool)

    missing_mask[missing_idx] = True

    return missing_mask


def clustering_summary(y_true, y_pred):
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    assert y_pred.size == y_true.size

    num_classes = max(int(y_pred.max()), int(y_true.max())) + 1
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for i in range(y_pred.size):
        conf_mat[y_pred[i], y_true[i]] += 1

    row_ind, col_ind = linear_sum_assignment(conf_mat.max() - conf_mat)
    acc = float(sum(conf_mat[i, j] for i, j in zip(row_ind, col_ind)) / y_pred.size)
    nmi = float(nmi_score(y_true, y_pred, average_method="arithmetic"))
    ari = float(ari_score(y_true, y_pred))

    remap = {pred_c: true_c for pred_c, true_c in zip(row_ind, col_ind)}
    y_pred_lsa = np.array([remap.get(int(c), -1) for c in y_pred], dtype=np.int64)
    f1 = float(f1_score(y_true, y_pred_lsa, average="macro"))
    assign_map = np.stack([row_ind, col_ind], axis=1)

    return {
        "ClusteringAccuracy": torch.tensor(acc),
        "NMI": torch.tensor(nmi),
        "ARI": torch.tensor(ari),
        "ClusteringF1": torch.tensor(f1),
        "ConfusionMatrix": torch.tensor(conf_mat.T),
        "y_pred_lsa": torch.tensor(y_pred_lsa),
        "assign_map": torch.tensor(assign_map),
        "y_true": torch.tensor(y_true),
    }


def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
