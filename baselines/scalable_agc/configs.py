import hashlib
import json


SOURCE_REVISIONS = {
    "magi": "MAGI@6313854c0748",
    "dinknet": "DinkNet@d0d47ad82002",
    "s3gc": "S3GC@5215c7e37a4c+PyAGC@24d3c780d7b9",
    "ggd": "GGD@7cf72db392a7",
    "ssgc": "SSGC@fb833a7149f4+PyAGC@24d3c780d7b9",
    "sagsc": "SAGSC@97a6e01f6608+PyAGC@24d3c780d7b9",
    "ms2cag": "S2CAG@51c567962ea2+PyAGC@24d3c780d7b9",
    "ancka": "ANCKA@46e01e30c09e",
}

METHOD_CONFIGS = {
    "magi": {
        "epochs": 400,
        "hidden_channels": 512,
        "dropout": 0.1,
        "negative_slope": 0.5,
        "num_walks": 100,
        "walk_length": 2,
        "tau": 0.3,
        "lr": 5e-4,
        "weight_decay": 1e-3,
        "clusterer": "spectral_precomputed",
        "large_graph_threshold": 30000,
        "large_batch_size": 2048,
        "large_positive_walks": 2,
        "large_walk_length": 5,
        "large_hidden_channels": 256,
        "large_tau": 0.9,
        "large_lr": 1e-2,
        "large_weight_decay": 0.0,
        "large_dropout": 0.0,
        "large_negative_slope": 0.1,
        "large_kmeans_n_init": 20,
    },
    "dinknet": {
        "pretrain_epochs": 200,
        "finetune_epochs": 50,
        "hidden_channels": 512,
        "alpha": 10.0,
        "pretrain_lr": 1e-2,
        "finetune_lr": 1e-3,
        "weight_decay": 0.0,
        "kmeans_n_init": 10,
    },
    "s3gc": {
        "epochs": 200,
        "hidden_channels": 256,
        "walk_length": 3,
        "walks_per_node": 10,
        "batch_size": 2708,
        "diffusion_method": "ppr",
        "diffusion_alpha": 0.2,
        "k_hop": 3,
        "lr": 1e-2,
        "weight_decay": 0.0,
        "kmeans_n_init": 10,
    },
    "ggd": {
        "epochs": 500,
        "patience": 500,
        "hidden_channels": 512,
        "feature_drop": 0.2,
        "propagation_steps": 5,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "kmeans_n_init": 20,
        "n_layers": 1,
        "proj_layers": 1,
        "gnn_encoder": "gcn",
    },
    "ssgc": {
        "num_layers": 16,
        "alpha": 0.05,
        "cached": False,
        "add_self_loops": True,
        "kmeans_n_init": 10,
    },
    "sagsc": {
        "propagation_steps": 5,
        "bias": 2 ** -0.5,
        "kmeans_n_init": 10,
        "feature_preprocess": "tfidf_l2",
    },
    "ms2cag": {
        "T": 16,
        "alpha": 1.2,
        "gamma": 1.0,
        "tau": 100,
        "kmeans_n_init": 10,
        "feature_preprocess": "tfidf_l2",
    },
    "ancka": {
        "alpha": 0.2,
        "beta": 0.5,
        "knn_k": 10,
        "init_iter": 25,
        "cluster_interval": 5,
        "tmax": 200,
        "num_hop": 3,
        "q_epsilon": 0.005,
    },
}


FALLBACK_CONFIG_DATASETS = {
    "magi": "official Cora defaults",
    "dinknet": "PyAGC Cora configuration",
    "s3gc": "PyAGC Cora configuration",
    "ggd": "official released defaults",
    "ssgc": "official Cora configuration",
    "sagsc": "PyAGC Cora configuration",
    "ms2cag": "PyAGC Cora configuration",
    "ancka": "official Cora GPU configuration",
}


DATASET_CONFIGS = {
    "magi": {
        "Cora": {},
        "CiteSeer": {},
        "Photo": {},
        "Computers": {},
        "Physics": {
            "epochs": 100,
            "large_hidden_channels": 512,
            "large_batch_size": 2048,
            "large_positive_walks": 20,
            "large_walk_length": 4,
            "large_tau": 0.7,
            "large_lr": 5e-4,
            "large_weight_decay": 1e-3,
            "large_dropout": 0.1,
            "large_negative_slope": 0.5,
        },
                                                                          
                                                                       
    },
    "dinknet": {
        "Cora": {},
        "CiteSeer": {
            "hidden_channels": 1536,
            "pretrain_epochs": 200,
            "pretrain_lr": 1e-2,
        },
        "Photo": {
            "pretrain_lr": 1e-3,
            "finetune_lr": 1e-4,
            "pretrain_epochs": 200,
            "finetune_epochs": 50,
            "hidden_channels": 1024,
            "alpha": 2.0,
        },
        "Physics": {
            "pretrain_lr": 1e-3,
            "finetune_lr": 1e-4,
            "pretrain_epochs": 200,
            "finetune_epochs": 100,
            "hidden_channels": 512,
            "alpha": 1.0,
        },
    },
    "s3gc": {
        "Cora": {},
        "Photo": {
            "epochs": 200, "hidden_channels": 256,
            "walk_length": 5, "walks_per_node": 10,
            "batch_size": 7650, "k_hop": 2,
        },
        "Physics": {
            "epochs": 50, "hidden_channels": 256,
            "walk_length": 5, "walks_per_node": 10,
            "batch_size": 34493, "k_hop": 2,
        },
    },
    "ggd": {
        "Cora": {}, "CiteSeer": {}, "PubMed": {}, "CS": {},
        "Physics": {}, "Computers": {}, "Photo": {},
    },
    "ssgc": {
        "Cora": {"num_layers": 16, "alpha": 0.05},
        "CiteSeer": {"num_layers": 16, "alpha": 0.05},
        "PubMed": {"num_layers": 16, "alpha": 0.05},
        "Photo": {"num_layers": 12, "alpha": 0.05},
        "Physics": {"num_layers": 20, "alpha": 0.05},
    },
    "sagsc": {
        "Cora": {"propagation_steps": 5},
        "ACM": {"propagation_steps": 2},
        "DBLP": {"propagation_steps": 2},
        "Computers": {"propagation_steps": 67},
        "Wiki": {"propagation_steps": 4},
        "PubMed": {"propagation_steps": 100},
        "Photo": {"propagation_steps": 2},
        "Physics": {"propagation_steps": 50},
    },
    "ms2cag": {
        "Cora": {},
        "ACM": {"T": 15, "alpha": 0.8, "gamma": 1.0, "tau": 50},
        "DBLP": {"T": 10, "alpha": 0.9, "gamma": 1.0, "tau": 50},
        "Wiki": {"T": 12, "alpha": 1.7, "gamma": 0.9, "tau": 50},
        "PubMed": {"T": 175, "alpha": 1.8, "gamma": 1.0, "tau": 50},
        "CoraFull": {"T": 7, "alpha": 1.4, "gamma": 1.0, "tau": 100},
        "CiteSeer": {"T": 40, "alpha": 0.8, "gamma": 0.9, "tau": 100},
        "Photo": {"T": 9, "alpha": 1.5, "gamma": 1.0, "tau": 50},
        "Physics": {"T": 50, "alpha": 1.2, "gamma": 1.0, "tau": 50},
    },
    "ancka": {
        "Cora": {"beta": 0.4, "knn_k": 50},
        "CiteSeer": {"beta": 0.4, "knn_k": 50},
        "Wiki": {"beta": 0.5, "knn_k": 50},
        "ACM": {"beta": 0.7, "knn_k": 50},
        "DBLP": {"beta": 0.1, "knn_k": 50},
        "Physics": {
            "knn_k": 10,
            "init_iter": 1,
            "approx_knn": True,
            "faiss_index": "HNSW32",
            "faiss_ef_construction": 80,
            "faiss_ef_search": 64,
        },
    },
}


CONFIG_SOURCE_TIERS = {
    ("s3gc", "Cora"): "released_implementation_exact",
    ("sagsc", "Cora"): "released_implementation_exact",
    ("ms2cag", "Cora"): "released_implementation_exact",
    ("magi", "Physics"): "released_implementation_exact",
    ("magi" ): "released_implementation_exact",
    ("dinknet", "CiteSeer"): "official_partial",
    ("ms2cag", "Photo"): "official_exact",
    ("ancka", "Physics"): "official_scale_adapter",
}
for _method in ("dinknet", "s3gc", "ssgc", "sagsc", "ms2cag"):
    for _dataset in ("Photo", "Physics"):
        CONFIG_SOURCE_TIERS.setdefault(
            (_method, _dataset), "released_implementation_exact"
        )


def _fingerprint(config):
    payload = {key: value for key, value in config.items() if key != "config_fingerprint"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def algorithm_config(config):
    metadata = {
        "config_match", "official_config_dataset", "config_source",
        "source_revision", "config_fingerprint",
    }
    return {key: value for key, value in config.items() if key not in metadata}


def refresh_fingerprint(config):
    config["config_fingerprint"] = _fingerprint(config)
    return config


def config_for_dataset(method, dataset):
    config = dict(METHOD_CONFIGS[method])
    exact = dataset in DATASET_CONFIGS.get(method, {})
    if exact:
        config.update(DATASET_CONFIGS[method][dataset])
        config["config_match"] = CONFIG_SOURCE_TIERS.get(
            (method, dataset), "official_exact"
        )
        config["official_config_dataset"] = dataset
        config["config_source"] = f"released {dataset} configuration"
    else:
        config["config_match"] = "official_fallback"
        config["official_config_dataset"] = FALLBACK_CONFIG_DATASETS[method]
        config["config_source"] = FALLBACK_CONFIG_DATASETS[method]
    config["source_revision"] = SOURCE_REVISIONS[method]
    return refresh_fingerprint(config)


DISPLAY_NAMES = {
    "magi": "MAGI",
    "dinknet": "Dink-Net",
    "s3gc": "S3GC",
    "ggd": "GGD",
    "ssgc": "SSGC + KMeans",
    "sagsc": "SAGSC",
    "ms2cag": "M-S2CAG",
    "ancka": "ANCKA-GPU",
}

SOURCE_NOTES = {
    "magi": (
        "Official MAGI parameters where released; Physics uses the pinned "
        "PyAGC dataset schedules through the sparse compatibility path."
    ),
    "dinknet": "Pinned source/PyAGC implementation with per-dataset schedules.",
    "s3gc": (
        "PyAGC equations/configuration with a PyTorch random-walk fallback because "
        "the official repository does not publish code and pyg-lib is unavailable."
    ),
    "ggd": "Official GGD model and released dataset-compatible defaults.",
    "ssgc": (
        "Official citation parameters where available and pinned PyAGC "
        "per-dataset propagation parameters elsewhere, followed by KMeans."
    ),
    "sagsc": "Released propagation orders with official TF-IDF/L2 preprocessing.",
    "ms2cag": "Released M-S2CAG parameters with official TF-IDF/L2 preprocessing.",
    "ancka": "Official per-dataset ANCKA parameters and CuPy orthogonal iteration.",
}

ACTIVE_METHODS = (
    "magi",
    "dinknet",
    "s3gc",
    "ggd",
    "ssgc",
    "sagsc",
    "ms2cag",
    "ancka",
)
