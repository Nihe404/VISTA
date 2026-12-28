                                                                             

import hashlib
import json
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYAGC_CONFIG_DIRS = {
    "magi": "MAGI",
    "dinknet": "DinkNet",
    "s3gc": "S3GC",
    "ssgc": "SSGC",
    "sagsc": "SAGSC",
    "ms2cag": "MS2CAG",
}


LARGE_GRAPH_CONFIGS = {
    "magi": {
        "Arxiv": {
            "epochs": 400, "max_duration_minutes": 60,
            "hidden_channels": [1024, 256], "neighbor_sizes": [10, 10],
            "batch_size": 2048, "inference_batch_size": 10000,
            "num_workers": 6, "num_walks": 20, "walk_length": 5,
            "tau": 0.9, "negative_slope": 0.1, "dropout": 0.0,
            "lr": 0.01, "weight_decay": 0.0,
        },
        "Reddit": {
            "epochs": 400, "max_duration_minutes": 60,
            "hidden_channels": [1024, 256], "neighbor_sizes": [10, 10],
            "batch_size": 2048, "inference_batch_size": 10000,
            "num_workers": 6, "num_walks": 20, "walk_length": 5,
            "tau": 0.5, "negative_slope": 0.5, "dropout": 0.0,
            "lr": 0.01, "weight_decay": 0.0,
        },
        "Products": {
            "epochs": 400, "max_duration_minutes": 60,
            "hidden_channels": [1024, 1024, 256],
            "neighbor_sizes": [10, 10, 10],
            "batch_size": 2048, "inference_batch_size": 10000,
            "num_workers": 6, "num_walks": 20, "walk_length": 4,
            "tau": 0.9, "negative_slope": 0.1, "dropout": 0.0,
            "lr": 0.01, "weight_decay": 0.0,
        },
    },
    "dinknet": {
        "Arxiv": {
            "pretrain_epochs": 10, "finetune_epochs": 30,
            "pretrain_lr": 1e-4, "finetune_lr": 1e-4,
            "hidden_channels": 1500, "num_layers": 3,
            "batch_size": 8192, "eval_interval": 1,
            "dropout": 0.2, "tradeoff": 1e-10,
            "activation": "prelu", "projector_layers": 1,
            "batch_size_note": "released ogbn-arxiv batch size",
        },
        "Reddit": {
            "pretrain_epochs": 10, "finetune_epochs": 1,
            "pretrain_lr": 1e-4, "finetune_lr": 1e-5,
            "hidden_channels": 512, "num_layers": 1,
            "batch_size": 10240, "eval_interval": 1,
            "dropout": 0.2, "tradeoff": 1e-10,
            "activation": "prelu", "projector_layers": 1,
            "batch_size_note": "Dink-Net paper Appendix Table 4",
        },
        "Products": {
            "pretrain_epochs": 10, "finetune_epochs": 10,
            "pretrain_lr": 1e-3, "finetune_lr": 1e-2,
            "hidden_channels": 1024, "num_layers": 1,
            "batch_size": 8192, "eval_interval": 10,
            "dropout": 0.2, "tradeoff": 1e-10,
            "activation": "prelu", "projector_layers": 1,
            "batch_size_note": "Dink-Net paper Appendix Table 4",
        },
    },
    "ssgc": {
        "Arxiv": {"num_layers": 10, "alpha": 0.05},
        "Reddit": {"num_layers": 10, "alpha": 0.05},
        "Products": {"num_layers": 10, "alpha": 0.05},
    },
    "sagsc": {
        "Arxiv": {"propagation_steps": 54, "bias": 2 ** -0.5},
        "Reddit": {"propagation_steps": 2, "bias": 2 ** -0.5},
        "Products": {"propagation_steps": 2, "bias": 2 ** -0.5},
    },
    "ms2cag": {
        "Arxiv": {
            "T": 30, "alpha": 2.5, "gamma": 1.0, "tau": 50,
            "snem_iterations": 100,
        },
        "Reddit": {
            "T": 10, "alpha": 0.9, "gamma": 0.9, "tau": 7,
            "snem_iterations": 100,
        },
        "Products": {
            "T": 10, "alpha": 0.9, "gamma": 0.9, "tau": 7,
            "snem_iterations": 100,
        },
    },
}


LARGE_GRAPH_CONFIG_META = {
    ("magi", dataset): (
        "official_large_exact", dataset,
        "MAGI README train_sage.py released command",
        "baselines/upstream/MAGI/train_sage.py",
    )
    for dataset in ("Arxiv", "Reddit", "Products")
}
LARGE_GRAPH_CONFIG_META.update({
    ("dinknet", "Arxiv"): (
        "official_large_exact", "Arxiv",
        "Dink-Net released ogbn-arxiv batch commands",
        "baselines/upstream/DinkNet/main.py",
    ),
    ("dinknet", "Reddit"): (
        "official_large_exact", "Reddit",
        "Dink-Net paper Appendix Table 4",
        "baselines/upstream/DinkNet/main.py",
    ),
    ("dinknet", "Products"): (
        "official_large_exact", "Products",
        "Dink-Net paper Appendix Table 4",
        "baselines/upstream/DinkNet/main.py",
    ),
    ("ssgc", "Arxiv"): (
        "official_large_exact", "Arxiv",
        "SSGC released OGB Arxiv defaults",
        "baselines/upstream/SSGC/ogb-iclr2021/arxiv/ssgc-mlp.py",
    ),
    ("ssgc", "Reddit"): (
        "official_standard_default", "standard implementation defaults",
        "SSGC released Reddit sparse path with parser defaults",
        "baselines/upstream/SSGC/utils.py",
    ),
    ("ssgc", "Products"): (
        "official_large_default", "large implementation defaults",
        "SSGC released OGB sparse path defaults",
        "baselines/upstream/SSGC/ogb-iclr2021/arxiv/ssgc-mlp.py",
    ),
    ("sagsc", "Arxiv"): (
        "official_exact", "Arxiv", "SAGSC README released Arxiv power",
        "baselines/upstream/SAGSC/run.py",
    ),
    ("ms2cag", "Arxiv"): (
        "official_exact", "Arxiv", "M-S2CAG released run.sh command",
        "baselines/upstream/S2CAG/src/run.py",
    ),
})
for _method in ("sagsc", "ms2cag"):
    for _dataset in ("Reddit", "Products"):
        LARGE_GRAPH_CONFIG_META[(_method, _dataset)] = (
            "official_standard_default",
            "standard implementation defaults",
            f"{_method} released parser defaults",
            "baselines/upstream/SAGSC/run.py"
            if _method == "sagsc"
            else "baselines/upstream/S2CAG/src/run.py",
        )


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
    "cla3gc": {
        "filter_steps": 2,
        "filter_p": 0.5,
        "pca_dim": 200,
        "anchors": 100,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 1.0,
        "epochs": 100,
        "threshold": 1e-5,
        "anchor_seed": 1234,
        "cluster_seed": 20,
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
        "Flickr": {
            "epochs": 100,
            "large_hidden_channels": 256,
            "large_batch_size": 2048,
            "large_positive_walks": 20,
            "large_walk_length": 4,
            "large_tau": 0.5,
            "large_lr": 1e-2,
            "large_weight_decay": 0.0,
            "large_dropout": 0.0,
            "large_negative_slope": 0.5,
        },
                                                                          
                                                                       
        "Arxiv": {
            "epochs": 400,
            "large_hidden_channels": 256,
            "large_batch_size": 2048,
            "large_positive_walks": 20,
            "large_walk_length": 5,
            "large_tau": 0.9,
            "large_lr": 1e-2,
            "large_weight_decay": 0.0,
            "large_dropout": 0.0,
            "large_negative_slope": 0.1,
        },
        "Reddit": {
            "epochs": 400,
            "large_hidden_channels": 256,
            "large_batch_size": 2048,
            "large_positive_walks": 20,
            "large_walk_length": 5,
            "large_tau": 0.5,
            "large_lr": 1e-2,
            "large_weight_decay": 0.0,
            "large_dropout": 0.0,
            "large_negative_slope": 0.5,
        },
        "Products": {
            "epochs": 400,
            "large_hidden_channels": 256,
            "large_batch_size": 2048,
            "large_positive_walks": 20,
            "large_walk_length": 4,
            "large_tau": 0.9,
            "large_lr": 1e-2,
            "large_weight_decay": 0.0,
            "large_dropout": 0.0,
            "large_negative_slope": 0.1,
            "large_kmeans_n_init": 20,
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
        "Flickr": {
            "pretrain_lr": 1e-3,
            "finetune_lr": 1e-4,
            "pretrain_epochs": 200,
            "finetune_epochs": 50,
            "hidden_channels": 512,
            "alpha": 1.0,
            "num_layers": 2,
        },
        "Arxiv": {
            "pretrain_epochs": 10,
            "finetune_epochs": 30,
            "hidden_channels": 1500,
            "num_layers": 3,
            "pretrain_lr": 1e-4,
            "finetune_lr": 1e-4,
            "batch_size": 8192,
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
        "Flickr": {
            "epochs": 50, "hidden_channels": 256,
            "walk_length": 5, "walks_per_node": 10,
            "batch_size": 2048, "k_hop": 3,
        },
    },
    "ggd": {
        "Cora": {}, "CiteSeer": {}, "PubMed": {}, "CS": {},
        "Physics": {}, "Computers": {}, "Photo": {},
        "Arxiv": {
            "epochs": 1,
            "hidden_channels": 256,
            "feature_drop": 0.1,
            "propagation_steps": 10,
            "lr": 1e-4,
            "n_layers": 3,
            "proj_layers": 1,
        },
        "Products": {
            "epochs": 1,
            "hidden_channels": 1024,
            "feature_drop": 0.2,
            "propagation_steps": 10,
            "lr": 1e-4,
            "n_layers": 4,
            "proj_layers": 4,
        },
    },
    "ssgc": {
        "Cora": {"num_layers": 16, "alpha": 0.05},
        "CiteSeer": {"num_layers": 16, "alpha": 0.05},
        "PubMed": {"num_layers": 16, "alpha": 0.05},
        "Photo": {"num_layers": 12, "alpha": 0.05},
        "Physics": {"num_layers": 20, "alpha": 0.05},
        "Flickr": {"num_layers": 10, "alpha": 0.05},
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
        "Flickr": {"propagation_steps": 10},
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
        "Flickr": {"T": 10, "alpha": 2.0, "gamma": 1.0, "tau": 50},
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
        "Flickr": {
            "knn_k": 10,
            "init_iter": 1,
            "approx_knn": True,
            "faiss_index": "HNSW32",
            "faiss_ef_construction": 80,
            "faiss_ef_search": 64,
        },
        "Arxiv": {
            "knn_k": 10,
            "init_iter": 1,
            "approx_knn": True,
        },
        "Reddit": {
            "knn_k": 10,
            "init_iter": 1,
            "approx_knn": True,
        },
        "Products": {
            "knn_k": 10,
            "init_iter": 1,
            "approx_knn": True,
        },
    },
}


CONFIG_SOURCE_TIERS = {
    ("s3gc", "Cora"): "released_implementation_exact",
    ("sagsc", "Cora"): "released_implementation_exact",
    ("ms2cag", "Cora"): "released_implementation_exact",
    ("magi", "Physics"): "released_implementation_exact",
    ("magi", "Flickr"): "released_implementation_exact",
    ("magi", "Arxiv"): "official_large_schedule_compat",
    ("magi", "Reddit"): "official_large_schedule_compat",
    ("magi", "Products"): "official_large_schedule_compat",
    ("dinknet", "Arxiv"): "official_large_schedule_compat",
    ("ggd", "Arxiv"): "official_large_exact",
    ("ggd", "Products"): "official_large_exact",
    ("dinknet", "CiteSeer"): "official_partial",
    ("ms2cag", "Photo"): "official_exact",
    ("ancka", "Physics"): "official_scale_adapter",
    ("ancka", "Flickr"): "official_scale_adapter",
    ("ancka", "Arxiv"): "official_scale_adapter",
    ("ancka", "Reddit"): "official_scale_adapter",
    ("ancka", "Products"): "official_scale_adapter",
}
for _method in ("dinknet", "s3gc", "ssgc", "sagsc", "ms2cag"):
    for _dataset in ("Photo", "Physics", "Flickr"):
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


def _deep_update(base, overrides):
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = value
    return result


def _pyagc_dataset_config(method, dataset):
    directory = PYAGC_CONFIG_DIRS[method]
    path = (
        PROJECT_ROOT
        / "baselines/upstream/PyAGC/benchmark"
        / directory
        / "train.conf.yaml"
    )
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = dict(payload.get("default", {}))
    exact = dataset in payload
    if exact:
        config = _deep_update(config, payload[dataset] or {})
    config["config_match"] = (
        "released_implementation_exact" if exact else "released_default"
    )
    config["official_config_dataset"] = dataset if exact else "default"
    config["config_source"] = f"PyAGC {directory}/train.conf.yaml"
    config["source_revision"] = SOURCE_REVISIONS[method]
    config["implementation_entry"] = (
        f"baselines/upstream/PyAGC/benchmark/{directory}/main.py"
    )
    return refresh_fingerprint(config)


def config_for_dataset(method, dataset):
    if dataset == "TwitchGamers":
        return twitch_default_config(method)
    if method in LARGE_GRAPH_CONFIGS and dataset in LARGE_GRAPH_CONFIGS[method]:
        config = dict(LARGE_GRAPH_CONFIGS[method][dataset])
        match, config_dataset, source, entry = LARGE_GRAPH_CONFIG_META[
            (method, dataset)
        ]
        config["config_match"] = match
        config["official_config_dataset"] = config_dataset
        config["config_source"] = source
        config["implementation_entry"] = entry
        config["source_revision"] = SOURCE_REVISIONS[method]
        return refresh_fingerprint(config)

    if method == "s3gc" and dataset in {"Arxiv", "Reddit", "Products"}:
        pyagc_name = "ArXiv" if dataset == "Arxiv" else dataset
        return _pyagc_dataset_config(method, pyagc_name)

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
    if method == "ancka" and dataset in {"Arxiv", "Reddit", "Products"}:
        config["config_match"] = "official_scale_default"
        config["official_config_dataset"] = "official --scale defaults"
        config["config_source"] = "ANCKA.py parser defaults with --scale"
    config["source_revision"] = SOURCE_REVISIONS[method]
    return refresh_fingerprint(config)


def twitch_default_config(method):
                                                                                  
    if method == "s3gc":
        return _pyagc_dataset_config(method, "TwitchGamers")
    entries = {
        "magi": "baselines/upstream/MAGI/train_sage.py",
        "dinknet": "baselines/upstream/DinkNet/main.py",
        "ggd": "baselines/upstream/GGD/GGD_ogbn_product_1epoch/train_product_to_release.py",
        "ssgc": "baselines/upstream/SSGC/ogb-iclr2021/arxiv/ssgc-mlp.py",
        "sagsc": "baselines/upstream/SAGSC/run.py",
        "ms2cag": "baselines/upstream/S2CAG/src/run.py",
        "ancka": "baselines/upstream/ANCKA/ANCKA.py",
    }
    defaults = {
        "magi": dict(epochs=100, max_duration_minutes=60,
                     hidden_channels=[512, 256], neighbor_sizes=[10, 10],
                     batch_size=2048, inference_batch_size=10000, num_workers=6,
                     num_walks=20, walk_length=4, tau=0.5, negative_slope=0.5,
                     dropout=0.0, lr=0.01, weight_decay=0.0),
        "dinknet": dict(pretrain_epochs=200, finetune_epochs=200,
                        pretrain_lr=0.01, finetune_lr=0.01, hidden_channels=1536,
                        num_layers=1, batch_size=-1, eval_interval=10, dropout=0.2,
                        tradeoff=1e-10, activation="prelu", projector_layers=1,
                        batch_size_note="No released Twitch batch size; -1 means one full-graph batch"),
        "ggd": dict(METHOD_CONFIGS["ggd"]),
        "ssgc": dict(num_layers=10, alpha=0.05),
        "sagsc": dict(propagation_steps=2, bias=2 ** -0.5),
        "ms2cag": dict(T=10, alpha=0.9, gamma=0.9, tau=7, snem_iterations=100),
        "ancka": dict(METHOD_CONFIGS["ancka"], init_iter=1, approx_knn=True),
    }
    config = defaults[method]
    config.update(
        config_match="official_scale_default" if method == "ancka" else "official_entry_default",
        official_config_dataset="default (no TwitchGamers-specific configuration)",
        config_source=entries[method] + " parser defaults"
                      + ("; pretrain/pretrain.py defaults; full-graph batching" if method == "dinknet" else ""),
        implementation_entry=entries[method],
        source_revision=SOURCE_REVISIONS[method],
    )
    return refresh_fingerprint(config)

DISPLAY_NAMES = {
    "magi": "MAGI",
    "dinknet": "Dink-Net",
    "s3gc": "S3GC",
    "ggd": "GGD",
    "ssgc": "SSGC + KMeans",
    "cla3gc": "CLA3GC",
    "sagsc": "SAGSC",
    "ms2cag": "M-S2CAG",
    "ancka": "ANCKA-GPU",
}

SOURCE_NOTES = {
    "magi": (
        "Official MAGI parameters where released; Physics/Flickr use the pinned "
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
    "cla3gc": (
        "Official CLA3GC objective with fixed alpha=beta=gamma=1 and 100 anchors. "
        "The released code supplies no Cora setting and label-selects a grid; this "
        "adapter deliberately does not use labels for hyperparameter selection."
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
