import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch import optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.common import evaluate_embeddings, load_graph_data, mask_node_attributes


class Graph:
    def __init__(self, edge_index, num_nodes, feat, label):
        self.edge_index = edge_index.long()
        self._num_nodes = int(num_nodes)
        self.ndata = {"feat": feat, "label": label}
        self.is_block = False

    def to(self, device):
        self.edge_index = self.edge_index.to(device)
        self.ndata = {key: value.to(device) for key, value in self.ndata.items()}
        return self

    def edges(self):
        return self.edge_index[0], self.edge_index[1]

    def num_edges(self):
        return self.edge_index.size(1)

    def number_of_nodes(self):
        return self._num_nodes

    def num_nodes(self):
        return self._num_nodes

    def in_degrees(self):
        return torch.bincount(self.edge_index[1], minlength=self._num_nodes)


def build_args():
    parser = argparse.ArgumentParser(description="GAT")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--missing_rate", type=float, required=True)
    parser.add_argument("--device", type=str, required=True)
    parser.add_argument("--max_epoch", type=int, required=True,
                        help="number of training epochs")

    parser.add_argument("--D_para", type=float, required=True)
    parser.add_argument("--E_para", type=float, required=True)
    parser.add_argument("--decoder_AS_type", type=str, required=True, choices=["cat", "mean"])
    parser.add_argument("--loss_E_S_para", type=float, required=True)
    parser.add_argument("--loss_E_A_para", type=float, required=True)
    parser.add_argument("--loss_E_Z_para", type=float, required=True)
    parser.add_argument("--loss_D_S_para", type=float, required=True)
    parser.add_argument("--loss_D_A_para", type=float, required=True)

    parser.add_argument("--lr", type=float, default=0.001,
                        help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=0,
                        help="weight decay")
    parser.add_argument("--optimizer", type=str, default="adam")

    parser.add_argument("--num_heads", type=int, default=4,
                        help="number of hidden attention heads")
    parser.add_argument("--num_out_heads", type=int, default=1,
                        help="number of output attention heads")
    parser.add_argument("--num_hidden", type=int, default=512,
                        help="number of hidden units")
    parser.add_argument("--num_layers", type=int, default=2,
                        help="number of hidden layers")
    parser.add_argument("--residual", action="store_true", default=False,
                        help="use residual connection")
    parser.add_argument("--attn_drop", type=float, default=.1,
                        help="attention dropout")
    parser.add_argument("--in_drop", type=float, default=.2,
                        help="input feature dropout")
    parser.add_argument("--norm", type=str, default=None)
    parser.add_argument("--negative_slope", type=float, default=0.2,
                        help="the negative slope of leaky relu")
    parser.add_argument("--encoder", type=str, default="gat")
    parser.add_argument("--decoder", type=str, default="mlp")
    parser.add_argument("--activation", type=str, default="prelu")
    parser.add_argument("--num_dec_layers", type=int, default=1)
    parser.add_argument(
        "--feature_norm",
        choices=["none", "l1", "l2"],
        default="none",
    )
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--eval_n_init", type=int, default=10)
    parser.add_argument(
        "--checkpoint_selection",
        choices=["final", "best_acc"],
        default="final",
    )
    parser.add_argument(
        "--cluster_embedding",
        choices=["adj", "similarity", "mean", "concat", "all"],
        default="adj",
    )
    parser.add_argument(
        "--cluster_distance",
        choices=["euclidean", "cosine", "both"],
        default="euclidean",
    )
    parser.add_argument("--output", type=str, default=None)

    args = parser.parse_args()
    return args


def create_activation(name):
    if name == "relu":
        return nn.ReLU()
    elif name == "gelu":
        return nn.GELU()
    elif name == "prelu":
        return nn.PReLU()
    elif name == "selu":
        return nn.SELU()
    elif name == "elu":
        return nn.ELU()
    elif name == "silu":
        return nn.SiLU()
    elif name is None:
        return nn.Identity()
    else:
        raise NotImplementedError(f"{name} is not implemented.")


def identity_norm(x):
    def func(x):
        return x

    return func


def create_norm(name):
    if name == "layernorm":
        return nn.LayerNorm
    elif name == "batchnorm":
        return nn.BatchNorm1d
    elif name == "identity":
        return identity_norm
    else:
        return None


def create_optimizer(opt, model, lr, weight_decay, get_num_layer=None, get_layer_scale=None):
    opt_lower = opt.lower()
    parameters = model.parameters()
    opt_args = dict(lr=lr, weight_decay=weight_decay)

    opt_split = opt_lower.split("_")
    opt_lower = opt_split[-1]

    if opt_lower == "adam":
        optimizer = optim.Adam(parameters, **opt_args)
    elif opt_lower == "adamw":
        optimizer = optim.AdamW(parameters, **opt_args)
    elif opt_lower == "adadelta":
        optimizer = optim.Adadelta(parameters, **opt_args)
    elif opt_lower == "sgd":
        opt_args["momentum"] = 0.9
        return optim.SGD(parameters, **opt_args)
    else:
        raise NotImplementedError("Invalid optimizer")

    return optimizer


                     
def mask_edge(graph, mask_prob):
    E = graph.num_edges()

    mask_rates = torch.ones(E) * mask_prob
    masks = torch.bernoulli(1 - mask_rates)
    mask_idx = masks.nonzero().squeeze(1)
    return mask_idx


def load_missing_graph_dataset(
    dataset_name,
    missing_rate=0.6,
    seed=0,
    show_details=True,
    feature_norm="none",
):
    names = {
        "cora": "Cora",
        "citeseer": "CiteSeer",
        "acm": "ACM",
        "amap": "Photo",
    }
    data = load_graph_data(names.get(dataset_name.lower(), dataset_name))
    features = data.x
    if feature_norm == "l1":
        features = torch.nn.functional.normalize(features, p=1, dim=1)
    elif feature_norm == "l2":
        features = torch.nn.functional.normalize(features, p=2, dim=1)
    feat_tensor, missing_mask, missing_index_tensor = mask_node_attributes(
        features, missing_rate=missing_rate, seed=seed
    )
    feat = feat_tensor.numpy()
    random_values = np.random.rand(*feat.shape) * 1e-6 + 1e-6
    feat[missing_mask.numpy()] = random_values[missing_mask.numpy()]
    label = data.y.numpy()
    adj = np.zeros((data.num_nodes, data.num_nodes), dtype=np.int8)
    edge_index_numpy = data.edge_index.numpy()
    adj[edge_index_numpy[0], edge_index_numpy[1]] = 1
    for i in range(adj.shape[0]):
        if np.all(adj[i, :] == 0):
            adj[i, i] = 1
    missing_index = missing_index_tensor.numpy()
    cluster_num = len(np.unique(label))
    node_num = feat.shape[0]
    if show_details:
        print("++++++++++++++++++++++++++++++")
        print("---details of graph dataset---")
        print("++++++++++++++++++++++++++++++")
        print("dataset name:   ", dataset_name)
        print("missing rate:   ", missing_rate)
        print("feature shape:  ", feat.shape)
        print("label shape:    ", label.shape)
        print("adj shape:      ", adj.shape)
        print("undirected edge num:   ", int(np.nonzero(adj)[0].shape[0] / 2))
        print("category num:          ", max(label) - min(label) + 1)
        print("category distribution: ")
        for i in range(max(label) + 1):
            print("label", i, end=":")
            print(len(label[np.where(label == i)]))
        print("++++++++++++++++++++++++++++++")

    similarity = get_similarity_mix_adj(feat, missing_index, adj, K=5)

    feat_tensor = torch.tensor(feat, dtype=torch.float32)
    similarity_tensor = torch.tensor(similarity, dtype=torch.int64)
    adj_tensor = torch.tensor(adj, dtype=torch.int64)

    label_tensor = torch.tensor(label, dtype=torch.int64)

    src_adj, dst_adj = adj_tensor.nonzero(as_tuple=True)
    src_similarity, dst_similarity = similarity_tensor.nonzero(as_tuple=True)

    self_loops = torch.arange(node_num)
    adj_edge_index = torch.cat(
        [torch.stack([src_adj, dst_adj]), torch.stack([self_loops, self_loops])],
        dim=1,
    )
    graph_adj = Graph(adj_edge_index, node_num, feat_tensor, label_tensor)
    graph_similarity = Graph(
        torch.stack([src_similarity, dst_similarity]),
        node_num,
        feat_tensor,
        label_tensor,
    )
    return graph_adj, graph_similarity, missing_index, (feat.shape[1], cluster_num)


def get_similarity_mix_adj(feat, missing_index, adj, K):
    feat_norm = np.linalg.norm(feat, axis=1, keepdims=True)
    feat_normalized = np.divide(
        feat,
        feat_norm,
        out=np.zeros_like(feat, dtype=np.float32),
        where=feat_norm > 0,
    )
    feat_normalized = np.nan_to_num(feat_normalized, copy=False)

    similarity_matrix = np.dot(feat_normalized, feat_normalized.T)

    noise = np.random.normal(0, 1e-6, similarity_matrix.shape)
    similarity_matrix += noise

    topk_indices = np.argsort(-similarity_matrix, axis=1)[:, :K + 1]

    knn_matrix = np.zeros_like(similarity_matrix)

    row_indices = np.arange(similarity_matrix.shape[0])[:, np.newaxis]
    knn_matrix[row_indices, topk_indices] = 1

    result_matrix = adj.copy()

    for idx in missing_index:
        result_matrix[idx] = knn_matrix[idx]

    for i in range(result_matrix.shape[0]):
        if np.sum(result_matrix[i, :]) == 0:
            max_sim_idx = np.argmax(similarity_matrix[i, :])
            result_matrix[i, max_sim_idx] = 1

    for j in range(result_matrix.shape[1]):
        if np.sum(result_matrix[:, j]) == 0:
            max_sim_idx = np.argmax(similarity_matrix[:, j])
            result_matrix[max_sim_idx, j] = 1

    return result_matrix


def cluster_probing_full_batch(model, graph, x, device, seed=0):
    model.eval()
    with torch.no_grad():
        x = model.embed(graph.to(device), x.to(device))

    labels = graph.ndata["label"]

    results_str, _ = evaluate_embeddings(
        x,
        labels.detach().cpu().numpy(),
        int(labels.max().item()) + 1,
        seed=seed,
        n_init=100,
    )

    return results_str
