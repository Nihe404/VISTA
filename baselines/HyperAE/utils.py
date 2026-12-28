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

    def number_of_nodes(self):
        return self._num_nodes

    def num_nodes(self):
        return self._num_nodes

    def in_degrees(self):
        return torch.bincount(self.edge_index[1], minlength=self._num_nodes)


class HyperGraph:
    def __init__(self, node_index, hyperedge_index, num_nodes, num_hyperedges):
        self.node_index = node_index.long()
        self.hyperedge_index = hyperedge_index.long()
        self._num_nodes = int(num_nodes)
        self._num_hyperedges = int(num_hyperedges)

    def to(self, device):
        self.node_index = self.node_index.to(device)
        self.hyperedge_index = self.hyperedge_index.to(device)
        return self

    def num_nodes(self, node_type):
        if node_type == "node":
            return self._num_nodes
        if node_type == "hyperedge":
            return self._num_hyperedges
        raise ValueError(node_type)

    def in_edges(self, hyperedge_id, etype="in"):
        if etype != "in":
            raise ValueError(etype)
        mask = self.hyperedge_index == hyperedge_id
        return self.node_index[mask], self.hyperedge_index[mask]
def kmeans_gpu(X, n_clusters, max_iter=300, tol=1e-4, device='cuda'):

    centers = X[torch.randint(0, X.shape[0], (n_clusters,))].clone()
    
    for _ in range(max_iter):
        dists = torch.cdist(X, centers)          
        labels = torch.argmin(dists, dim=1)
        
        new_centers = torch.stack([
            X[labels == k].mean(dim=0) if (labels == k).any() else centers[k]
            for k in range(n_clusters)
        ])
        
        if torch.norm(new_centers - centers) < tol:
            break
        centers = new_centers
    
    return labels

def build_args():
    parser = argparse.ArgumentParser(description="GAT")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--missing_rate", type=float, required=True)
    parser.add_argument("--device", type=str, required=True)
    parser.add_argument("--max_epoch", type=int, required=True,
                        help="number of training epochs")

    parser.add_argument("--APA_para", type=float, default=10)
    parser.add_argument("--DEG_para", type=float, default=10)
    parser.add_argument("--decoder_AH_type", type=str, required=True, choices=["cat", "mean"])
    parser.add_argument("--loss_DEG_A_para", type=float, default=1)
    parser.add_argument("--loss_DEG_Z_para", type=float, default=250)
    parser.add_argument("--loss_DEG_H_para", type=float, default=0.5)
    
    parser.add_argument("--loss_APA_A2H_para", type=float, default=0.1)
    parser.add_argument("--loss_APA_H2A_para", type=float, default=0.9)
    parser.add_argument(
        "--apa_h2a_loss",
        choices=["official", "paper"],
        default="official",
        help="Use the released source implementation by default; paper is diagnostic only.",
    )

    parser.add_argument("--hyperbuild", type=int, default=3, help="hypergraph build type")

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
        choices=["adj", "hyper", "mean", "concat", "all"],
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

def create_scheduler(optimizer):
    return optim.lr_scheduler.StepLR(
        optimizer, 
        step_size=10,
        gamma=0.9
    )

                     
def mask_edge(graph, mask_prob):
    E = graph.num_edges()

    mask_rates = torch.ones(E) * mask_prob
    masks = torch.bernoulli(1 - mask_rates)
    mask_idx = masks.nonzero().squeeze(1)
    return mask_idx

from scipy.sparse import lil_matrix
def load_missing_graph_dataset(
    dataset_name,
    missing_rate=0.6,
    seed=0,
    show_details=False,
    Hmask=1,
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
    feat_tensor, node_mask, missing_index_tensor = mask_node_attributes(
        features, missing_rate=missing_rate, seed=seed
    )
    feat = feat_tensor.numpy()
    random_values = np.random.rand(*feat.shape) * 1e-6 + 1e-6
    feat[node_mask.numpy()] = random_values[node_mask.numpy()]
    label = data.y.numpy()
    adj = np.zeros((data.num_nodes, data.num_nodes), dtype=np.int8)
    edges_numpy = data.edge_index.numpy()
    adj[edges_numpy[0], edges_numpy[1]] = 1
    
    for i in range(adj.shape[0]):
        if np.all(adj[i, :] == 0):
            adj[i, i] = 1
    
    missing_index = missing_index_tensor.numpy()
    
    cluster_num = len(np.unique(label))
    node_num = feat.shape[0]
    show_details=True
    if show_details:
        print("++++++++++++++++++++++++++++++")
        print("---details of graph dataset---")
        print("++++++++++++++++++++++++++++++")
        print("dataset name:   ", dataset_name)
        print("missing rate:   ", missing_rate)
        print("missing nodes:  ", len(missing_index), "/", node_num)
        print("feature shape:  ", feat.shape)
        print("label shape:    ", label.shape)
        print("adj shape:      ", adj.shape)
        print("undirected edge num:   ", int(np.nonzero(adj)[0].shape[0] / 2))
        print("category num:          ", cluster_num)
        print("category distribution: ")
        for i in range(cluster_num):
            count = np.sum(label == i)
            print(f"label {i}: {count} nodes")
        print("++++++++++++++++++++++++++++++")


    feat_tensor = torch.tensor(feat, dtype=torch.float32)
    adj_tensor = torch.tensor(adj, dtype=torch.int64)
    label_tensor = torch.tensor(label, dtype=torch.int64)

               
    src_adj, dst_adj = adj_tensor.nonzero(as_tuple=True)

    self_loops = torch.arange(node_num)
    graph_adj = Graph(
        torch.cat(
            [
                torch.stack([src_adj, dst_adj]),
                torch.stack([self_loops, self_loops]),
            ],
            dim=1,
        ),
        node_num,
        feat_tensor,
        label_tensor,
    )

    hypergraph_incidence = get_similarity_hypergraph(feat, missing_index, adj, Hmask)
    src, dst = hypergraph_incidence.nonzero()
    graph_hyper = HyperGraph(
        torch.from_numpy(src),
        torch.from_numpy(dst),
        node_num,
        hypergraph_incidence.shape[1],
    )
    return graph_adj, graph_hyper, missing_index, (feat.shape[1], cluster_num)

'''
def get_similarity_hypergraph(feat, missing_index, adj, K=5):
    N = feat.shape[0]
    H = np.zeros((N, 0), dtype=int)
    
    complete_nodes = np.setdiff1d(np.arange(N), missing_index)
    for u in complete_nodes:
        feat_u = feat[u] / (np.linalg.norm(feat[u]) + 1e-8)
        sim = np.dot(feat, feat_u) / (np.linalg.norm(feat, axis=1) + 1e-8)
        topk = np.argsort(-sim)[:K+1]
        H = np.hstack([H, np.zeros((N, 1), dtype=int)])
        H[topk, -1] = 1
    
    for u in missing_index:
        neighbors = np.where(adj[u] > 0)[0]
        if len(neighbors) == 0:
            neighbors = [u]
        H = np.hstack([H, np.zeros((N, 1), dtype=int)])
        H[neighbors, -1] = 1
    
    unique_edges = np.unique(H.T, axis=0)
    H = unique_edges.T.astype(int)
    return H 
'''

def get_similarity_hypergraph(feat, missing_index, adj, Hmask):
    print(Hmask)
    N = feat.shape[0]
    H_list = []
    adj_list=[]
    for u in range(N):
        adj_list.append(set(np.where(adj[u] > 0)[0]))

    hyperedge_set= set()
                                                          
    for u in range(N):
        neighbors = adj_list[u]
        second_neighbors = set()
        for neighbor in neighbors:
            second_neighbors |= adj_list[neighbor]
        second_neighbors -= neighbors | {u}

        third_neighbors = set()
        for second_neighbor in second_neighbors:
            third_neighbors |= adj_list[second_neighbor]
        third_neighbors -= neighbors | second_neighbors | {u}
        
        all_neighbors = set()
        if (Hmask   )&1: all_neighbors |= {u}
        if (Hmask>>1)&1: all_neighbors |= neighbors
        if (Hmask>>2)&1: all_neighbors |= second_neighbors
        if (Hmask>>3)&1: all_neighbors |= third_neighbors
        if not neighbors:all_neighbors |= {u}
        if not all_neighbors:continue
        hyperedge_tuple = tuple(sorted(all_neighbors))
        
        if hyperedge_tuple not in hyperedge_set:
            hyperedge_set.add(hyperedge_tuple)
            
            hyperedge_vector = np.zeros(N, dtype=int)
            hyperedge_vector[list(all_neighbors)] = 1
            
            H_list.append(hyperedge_vector)

    H = np.array(H_list).T if H_list else np.zeros((N, 0), dtype=int)
    return H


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


def clustering(embeds, labels, device):
    if not isinstance(embeds, torch.Tensor):
        embeds = torch.tensor(embeds, device=device)
    else:
        embeds = embeds.to(device)

    num_classes = torch.max(labels).item() + 1
    results = {"acc": 0, "nmi": 0, "ari": 0, "f1": 0}
    
    best_metrics = torch.zeros(10, 4, device='cpu')  
    
    for i in range(10):
        all_labels = []
        for _ in range(10):
            predY = kmeans_gpu(embeds, num_classes, device=device)
            all_labels.append(predY.cpu().numpy())
        
        for j, predY_np in enumerate(all_labels):
            gnd_Y = bestMap(predY_np, labels.cpu().numpy())
            acc, f1, nmi, ari, _ = clustering_metrics(gnd_Y, predY_np)
            if acc > best_metrics[i, 0]:
                best_metrics[i] = torch.tensor([acc, nmi, ari, f1])
    
    avg_metrics = best_metrics.mean(dim=0)
    results = {
        "acc": avg_metrics[0].item(),
        "nmi": avg_metrics[1].item(),
        "ari": avg_metrics[2].item(),
        "f1": avg_metrics[3].item()
    }
    
    return results


def bestMap(L1, L2):
       
                                                                 
              
                                                  
                                                  
               
                                                                  
                               
                                                 
       
    if L1.shape[0] != L2.shape[0] or len(L1.shape) > 1 or len(L2.shape) > 1:
        raise Exception('L1 shape must equal L2 shape')
        return
    Label1 = np.unique(L1)
    nClass1 = Label1.shape[0]
    Label2 = np.unique(L2)
    nClass2 = Label2.shape[0]
    nClass = max(nClass1, nClass2)
    G = np.zeros((nClass, nClass))
    for i in range(nClass1):
        for j in range(nClass2):
            G[j, i] = np.sum((np.logical_and(L1 == Label1[i], L2 == Label2[j])).astype(np.int64))
    c, t = linear_sum_assignment(-G)
    newL2 = np.zeros(L2.shape)
    for i in range(nClass2):
        try:
            newL2[L2 == Label2[i]] = Label1[t[i]]
        except:
            pass                                 
    return newL2


def clustering_metrics(true_label, pred_label):
    l1 = list(set(true_label))
    numclass1 = len(l1)

    l2 = list(set(pred_label))
    numclass2 = len(l2)
    if numclass1 != numclass2:
        print('Class Not equal, Error!!!!')
        return 0, 0, 0, 0, 0

    cost = np.zeros((numclass1, numclass2), dtype=int)
    for i, c1 in enumerate(l1):
        mps = [i1 for i1, e1 in enumerate(true_label) if e1 == c1]
        for j, c2 in enumerate(l2):
            mps_d = [i1 for i1 in mps if pred_label[i1] == c2]
            cost[i][j] = len(mps_d)

                                                       
    m = Munkres()
    cost = cost.__neg__().tolist()

    indexes = m.compute(cost)
    idx = indexes[2][1]
                           
    new_predict = np.zeros(len(pred_label))
    for i, c in enumerate(l1):
                                   
        c2 = l2[indexes[i][1]]
                                                            
        ai = [ind for ind, elm in enumerate(pred_label) if elm == c2]
        new_predict[ai] = c

    acc = metrics.accuracy_score(true_label, new_predict)
    f1_macro = metrics.f1_score(true_label, new_predict, average='macro')
    nmi = metrics.normalized_mutual_info_score(true_label, pred_label)
    ari = metrics.adjusted_rand_score(true_label, pred_label)

    return acc * 100, f1_macro * 100, nmi * 100, ari * 100, idx
