from torch_geometric.datasets import *
from torch_geometric.data import Data
import os
from pathlib import Path
import sys


SOURCE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.common import load_graph_data

GRAPH_DICT = {
    "cora": Planetoid,
    "citeseer": Planetoid,
    "pubmed": Planetoid,
}

NAME_DICT = {
    'cora': 'Cora',
    'citeseer': "CiteSeer",
    'pubmed': "PubMed",
}


def load_pyg_dataset(dataset_name):
    names = {
        "cora": "Cora",
        "citeseer": "CiteSeer",
        "pubmed": "PubMed",
        "dblp": "DBLP",
        "photo": "Photo",
        "flickr": "Flickr",
        "blogcatalog": "BlogCatalog",
        "usps": "USPS",
        "hhar": "HHAR",
        "eat": "EAT",
        "bat": "BAT",
        "corafull": "CoraFull",
        "computers": "Computers",
        "cs": "CS",
        "physics": "Physics",
        "wiki": "Wiki",
        "uat": "UAT",
        "acm": "ACM",
    }
    canonical_name = names.get(dataset_name.lower(), dataset_name)
    graph = load_graph_data(canonical_name)
    data = Data(
        x=graph.x,
        edge_index=graph.edge_index,
        y=graph.y,
    )
    num_nodes = data.x.shape[0]
    num_features = data.x.shape[1]
    num_classes = graph.num_classes

    return data, num_nodes, num_features, num_classes
