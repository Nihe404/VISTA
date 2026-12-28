import hashlib
import json


SOURCE_COMMITS = {
    "SDCN": "da6bb007b7d07362ac04db3e146b4944e2acb883",
    "DFCN": "4bdd381fcc8e945af7e8482624bfd0601a79891e",
    "DCRN": "189f6f389a3e4f13d4b855b0d1035560238ecbf8",
    "HSAN": "e9ad59beb3a6afbe16bbc3d8ee046038c06b0932",
    "THESAURUS": "ff92bea93c47cd575d7a7186b633b56bdb743666",
    "DGAC": "2800029ee19cbf8774a7fa62163402ae15c430d9",
    "RAGC": "2947c45eb1f3d049c6c7d321d1b6fa934a7d3d04",
    "CoCo": "c294970a89af01b4fc8fb65079032dc989b79478",
}


CONFIGS = {
    "SDCN": {
        "epochs": 200,
        "eval_every": 1,
        "kmeans_n_init": 20,
        "pretrain_epochs": 30,
        "pretrain_lr": 1e-3,
        "lr": 1e-3,
        "n_z": 10,
        "pca_dim": None,
        "config_source": (
            "released defaults; Cora is not listed, so the released generic "
            "learning rate and native feature dimension are used"
        ),
    },
    "DFCN": {
        "epochs": 200,
        "eval_every": 1,
        "kmeans_n_init": 20,
        "pretrain_epochs": 30,
        "pretrain_lr": 1e-3,
        "lr": 1e-4,
        "n_z": 20,
        "pca_dim": 100,
        "gamma": 0.1,
        "lambda": 10.0,
        "config_source": (
            "released CITE configuration used as the nearest citation-network "
            "fallback because the official repository has no Cora entry"
        ),
    },
    "DCRN": {
        "epochs": 400,
        "eval_every": 1,
        "kmeans_n_init": 20,
        "pretrain_epochs": 30,
        "pretrain_lr": 1e-3,
        "lr": 1e-5,
        "n_z": 20,
        "pca_dim": 100,
        "alpha": 0.2,
        "lambda": 10.0,
        "gamma": 1e3,
        "config_source": (
            "released CORAFULL/CITE citation-network settings; the official "
            "repository has no separate Cora entry"
        ),
    },
    "HSAN": {
        "epochs": 400,
        "eval_every": 10,
        "kmeans_backend": "released_gpu",
        "kmeans_init_candidates": 20,
        "lr": 1e-3,
        "pca_dim": 500,
        "filter_steps": 2,
        "hidden_dim": 1500,
        "activation": "identity",
        "confidence": 0.9,
        "beta": 1.0,
        "config_source": "released Cora setup.py entry",
    },
    "THESAURUS": {
        "epochs": 200,
        "eval_every": 1,
        "kmeans_backend": "released_native_gpu",
        "kmeans_n_init": 4,
        "kmeans_max_iter": 100,
        "kmeans_tolerance": 1e-5,
        "lr": 5e-4,
        "weight_decay": 5e-5,
        "hidden_dim": 256,
        "embedding_dim": 256,
        "gnn_layers": 3,
        "dropout": 0.4,
        "prototype_count": 18,
        "projector_layers": 3,
        "prototype_topology_momentum": 0.99,
        "prototype_weight_momentum": 0.999,
        "edge_keep_probability": 0.4,
        "feature_keep_probability": 0.4,
        "supervised_weight": 0.35,
        "temperature": 0.6,
        "gw_iterations": 15,
        "gw_alpha": 0.7,
        "gw_epsilon": 0.05,
        "relative_epsilon": False,
        "sinkhorn_iterations": 10,
        "use_primal_sinkhorn": True,
        "use_kl_regularization": True,
        "config_source": "released configs/cora.yaml",
    },
    "DGAC": {
        "epochs": 500,
        "eval_every": 1,
        "kmeans_n_init": 20,
        "lr": 1e-3,
        "weight_decay": 5e-4,
        "hidden_dim": 512,
        "embedding_dim": 64,
        "top_layers": 8,
        "top_alpha": 1.0,
        "attr_layers": 8,
        "attr_alpha": 1.0,
        "fusion_beta": 0.8,
        "xprop_layers": 8,
        "xprop_alpha": 1.0,
        "cprop_layers": 5,
        "cprop_alpha": 1.0,
        "temperature": 2.0,
        "lambda_kmeans": 0.02,
        "lambda_prop": 1.0,
        "lambda_ssg": [0.001, 0.00001, 0.00001, 0.00001],
        "input_encoder": "svd",
        "fusion_norm": "l2-norm",
        "top_linear_transform": "lin",
        "attr_linear_transform": "lin",
        "ssg_normalize": False,
        "rounding": False,
        "config_source": "released Cora command in run.sh",
    },
    "RAGC": {
        "epochs": 400,
        "eval_every": 5,
        "kmeans_backend": "released_gpu",
        "kmeans_init_candidates": 20,
        "lr": 1e-3,
        "pca_dim": 500,
        "local_steps": 2,
        "masked_steps": 2,
        "hidden_dim": 1500,
        "activation": "identity",
        "confidence": 0.85,
        "beta": 0.9,
        "gamma": 2.0,
        "noise_std": 0.001,
        "feature_mask_ratio": 0.005,
        "config_source": "released Cora setup.py and opt.py entries",
    },
    "CoCo": {
        "epochs": 1000,
        "eval_every": 1,
        "kmeans_backend": "released_gpu",
        "kmeans_init_candidates": 20,
        "lr": 1e-3,
        "pca_dim": 500,
        "filter_steps": 2,
        "hidden_dim": 1500,
        "activation": "leaky_relu",
        "compact_components": 64,
        "compact_stages": 10,
        "compact_beta": 10.0,
        "diffusion_alpha": 0.2,
        "consistency_temperature": 0.02,
        "config_source": (
            "released Cora setup.py; 1000 epochs follows the literal train.py "
            "loop rather than the unused 400-epoch CLI default"
        ),
    },
}


FALLBACK_CONFIG_DATASETS = {
    "SDCN": "released generic defaults",
    "DFCN": "CITE",
    "DCRN": "CITE/CORAFULL",
    "HSAN": "Cora",
    "THESAURUS": "Cora",
    "DGAC": "Cora",
    "RAGC": "Cora",
    "CoCo": "Cora",
}


DATASET_CONFIGS = {
    "SDCN": {
        "USPS": {"lr": 1e-3, "pca_dim": None},
        "HHAR": {"lr": 1e-3, "pca_dim": None},
        "ACM": {"lr": 1e-3, "pca_dim": None},
        "DBLP": {"lr": 1e-3, "pca_dim": None},
        "CiteSeer": {"lr": 1e-4, "pca_dim": None},
    },
    "DFCN": {
        "USPS": {"lr": 1e-3, "pca_dim": 30},
        "HHAR": {"lr": 1e-3, "pca_dim": 50},
        "ACM": {"lr": 5e-5, "pca_dim": 100},
        "DBLP": {"lr": 1e-4, "pca_dim": 50},
        "CiteSeer": {"lr": 1e-4, "pca_dim": 100},
    },
    "DCRN": {
        "ACM": {"lr": 5e-5, "pca_dim": 100, "alpha": 0.2},
        "DBLP": {"lr": 1e-4, "pca_dim": 50, "alpha": 0.2},
        "CiteSeer": {"lr": 1e-5, "pca_dim": 100, "alpha": 0.2},
        "PubMed": {"lr": 1e-5, "pca_dim": 100, "alpha": 0.1},
        "CoraFull": {"lr": 1e-5, "pca_dim": 100, "alpha": 0.2},
    },
    "HSAN": {
        "Cora": {
            "filter_steps": 2, "lr": 1e-3, "pca_dim": 500,
            "hidden_dim": 1500, "activation": "identity",
            "confidence": 0.9, "beta": 1.0,
        },
        "CiteSeer": {
            "filter_steps": 2, "lr": 1e-3, "pca_dim": 500,
            "hidden_dim": 1500, "activation": "sigmoid",
            "confidence": 0.3, "beta": 2.0,
        },
        "BAT": {
            "filter_steps": 6, "lr": 1e-3, "pca_dim": None,
            "hidden_dim": 1500, "activation": "identity",
            "confidence": 0.3, "beta": 5.0,
        },
        "EAT": {
            "filter_steps": 6, "lr": 1e-4, "pca_dim": None,
            "hidden_dim": 1500, "activation": "identity",
            "confidence": 0.7, "beta": 5.0,
        },
        "UAT": {
            "filter_steps": 6, "lr": 1e-4, "pca_dim": None,
            "hidden_dim": 500, "activation": "sigmoid",
            "confidence": 0.7, "beta": 5.0,
        },
    },
    "THESAURUS": {
        "ACM": {
            "epochs": 220, "lr": 5e-3, "weight_decay": 5e-4,
            "hidden_dim": 128, "embedding_dim": 128, "gnn_layers": 2,
            "dropout": 0.7, "prototype_count": 15, "projector_layers": 2,
            "kmeans_n_init": 1, "edge_keep_probability": 0.5,
            "feature_keep_probability": 0.4, "temperature": 0.25,
            "gw_alpha": 0.25, "gw_epsilon": 0.05,
        },
        "CiteSeer": {
            "epochs": 200, "lr": 5e-4, "weight_decay": 5e-4,
            "hidden_dim": 512, "embedding_dim": 512, "gnn_layers": 2,
            "dropout": 0.7, "prototype_count": 27, "projector_layers": 2,
            "kmeans_n_init": 4, "edge_keep_probability": 0.1,
            "feature_keep_probability": 0.3, "temperature": 0.8,
            "gw_alpha": 0.55, "gw_epsilon": 0.11,
        },
        "Cora": {},
        "CoraFull": {
            "epochs": 100, "lr": 5e-4, "weight_decay": 1e-4,
            "hidden_dim": 256, "embedding_dim": 256, "gnn_layers": 2,
            "dropout": 0.1, "prototype_count": 494, "projector_layers": 2,
            "kmeans_n_init": 4, "edge_keep_probability": 0.4,
            "feature_keep_probability": 0.4, "temperature": 0.4,
            "gw_alpha": 0.25, "gw_epsilon": 0.08,
        },
        "DBLP": {
            "epochs": 200, "lr": 1e-3, "weight_decay": 5e-3,
            "hidden_dim": 256, "embedding_dim": 256, "gnn_layers": 2,
            "dropout": 0.6, "prototype_count": 57, "projector_layers": 2,
            "kmeans_n_init": 1, "edge_keep_probability": 0.5,
            "feature_keep_probability": 0.3, "temperature": 0.2,
            "gw_alpha": 0.25, "gw_epsilon": 0.08,
        },
        "Photo": {
            "epochs": 200, "lr": 1e-3, "weight_decay": 0.0,
            "hidden_dim": 512, "embedding_dim": 512, "gnn_layers": 2,
            "dropout": 0.3, "prototype_count": 63, "projector_layers": 2,
            "kmeans_n_init": 4, "edge_keep_probability": 0.3,
            "feature_keep_probability": 0.3, "temperature": 0.6,
            "gw_alpha": 0.45, "gw_epsilon": 0.05,
        },
        "PubMed": {
            "epochs": 200, "lr": 1e-3, "weight_decay": 5e-3,
            "hidden_dim": 256, "embedding_dim": 256, "gnn_layers": 4,
            "dropout": 0.2, "prototype_count": 98, "projector_layers": 4,
            "kmeans_n_init": 4, "edge_keep_probability": 0.2,
            "feature_keep_probability": 0.0, "temperature": 0.15,
            "gw_alpha": 0.65, "gw_epsilon": 0.08,
        },
        "UAT": {
            "epochs": 220, "lr": 5e-3, "weight_decay": 0.0,
            "hidden_dim": 1024, "embedding_dim": 1024, "gnn_layers": 3,
            "dropout": 0.4, "prototype_count": 5, "projector_layers": 3,
            "kmeans_n_init": 1, "edge_keep_probability": 0.2,
            "feature_keep_probability": 0.5, "temperature": 0.65,
            "gw_alpha": 0.95, "gw_epsilon": 0.11,
        },
        "Wiki": {
            "epochs": 50, "lr": 1e-2, "weight_decay": 5e-5,
            "hidden_dim": 256, "embedding_dim": 256, "gnn_layers": 2,
            "dropout": 0.1, "prototype_count": 240, "projector_layers": 2,
            "kmeans_n_init": 1, "edge_keep_probability": 0.3,
            "feature_keep_probability": 0.5, "temperature": 0.25,
            "gw_alpha": 0.75, "gw_epsilon": 0.02,
        },
    },
    "DGAC": {
        "Cora": {},
        "CiteSeer": {
            "input_encoder": "svd", "fusion_norm": "none",
            "top_layers": 5, "top_alpha": 0.8,
            "attr_layers": 5, "attr_alpha": 0.8,
            "fusion_beta": 0.5, "xprop_layers": 5, "xprop_alpha": 0.8,
            "cprop_layers": 5, "cprop_alpha": 0.8,
            "lambda_kmeans": 0.02, "temperature": 2.0,
            "lambda_prop": 1.0,
            "lambda_ssg": [0.001, 0.00001, 0.00001, 0.00001],
        },
        "PubMed": {
            "input_encoder": "svd", "fusion_norm": "none",
            "top_layers": 1, "top_alpha": 0.8,
            "attr_layers": 1, "attr_alpha": 0.2,
            "fusion_beta": 0.5, "xprop_layers": 1, "xprop_alpha": 0.8,
            "cprop_layers": 1, "cprop_alpha": 0.8,
            "lambda_kmeans": 0.02, "temperature": 2.0,
            "lambda_prop": 2.0,
            "lambda_ssg": [0.0, 0.0001, 0.0001, 0.0001],
            "ssg_normalize": True,
        },
        "BlogCatalog": {
            "input_encoder": "mlp", "fusion_norm": "l2-norm",
            "top_linear_transform": "mlp", "attr_linear_transform": "mlp",
            "top_layers": 3, "top_alpha": 0.8,
            "attr_layers": 3, "attr_alpha": 0.8,
            "fusion_beta": 0.1, "xprop_layers": 3, "xprop_alpha": 0.8,
            "cprop_layers": 3, "cprop_alpha": 0.1,
            "lambda_kmeans": 0.006, "temperature": 4.0,
            "lambda_prop": 5.0,
            "lambda_ssg": [0.0001, 0.0001, 0.0001, 0.0001],
            "ssg_normalize": True,
        },
        "Flickr": {
            "input_encoder": "mlp", "fusion_norm": "l2-norm",
            "top_linear_transform": "mlp", "attr_linear_transform": "mlp",
            "top_layers": 1, "top_alpha": 0.8,
            "attr_layers": 1, "attr_alpha": 0.8,
            "fusion_beta": 0.1, "xprop_layers": 1, "xprop_alpha": 0.8,
            "cprop_layers": 1, "cprop_alpha": 0.1,
            "lambda_kmeans": 0.006, "temperature": 4.0,
            "lambda_prop": 5.0,
            "lambda_ssg": [0.0001, 0.0001, 0.0001, 0.0001],
            "ssg_normalize": True,
        },
        "BAT": {
            "input_encoder": "lin", "fusion_norm": "none",
            "top_layers": 3, "top_alpha": 1.0,
            "attr_layers": 1, "attr_alpha": 1.0,
            "fusion_beta": 1.0, "xprop_layers": 3, "xprop_alpha": 1.0,
            "cprop_layers": 3, "cprop_alpha": 1.0,
            "weight_decay": 0.0, "lambda_kmeans": 0.0,
            "temperature": 2.0, "lambda_prop": 0.0,
            "lambda_ssg": [0.0, 0.001, 0.0, 0.0001],
            "ssg_normalize": True,
        },
        "UAT": {
            "input_encoder": "lin", "fusion_norm": "none",
            "top_layers": 3, "top_alpha": 1.0,
            "attr_layers": 1, "attr_alpha": 1.0,
            "fusion_beta": 1.0, "xprop_layers": 3, "xprop_alpha": 1.0,
            "cprop_layers": 3, "cprop_alpha": 1.0,
            "weight_decay": 0.0, "lambda_kmeans": 0.02,
            "temperature": 2.0, "lambda_prop": 0.0,
            "lambda_ssg": [0.0, 0.0001, 0.0, 0.0001],
            "ssg_normalize": True, "rounding": True,
        },
    },
    "RAGC": {
        "Cora": {},
        "CiteSeer": {
            "local_steps": 3, "masked_steps": 1, "lr": 1e-3,
            "pca_dim": 500, "hidden_dim": 1500,
            "activation": "sigmoid", "confidence": 0.9,
            "beta": 0.9, "gamma": 1.0,
        },
        "BAT": {
            "local_steps": 5, "masked_steps": 6, "lr": 1e-3,
            "pca_dim": None, "hidden_dim": 1500,
            "activation": "identity", "confidence": 0.15,
            "beta": 0.9, "gamma": 1.0,
        },
        "EAT": {
            "local_steps": 6, "masked_steps": 6, "lr": 1e-4,
            "pca_dim": None, "hidden_dim": 1500,
            "activation": "identity", "confidence": 0.95,
            "beta": 0.7, "gamma": 5.0,
        },
        "UAT": {
            "local_steps": 6, "masked_steps": 6, "lr": 1e-4,
            "pca_dim": None, "hidden_dim": 1000,
            "activation": "sigmoid", "confidence": 0.1,
            "beta": 0.8, "gamma": 5.0,
        },
    },
    "CoCo": {
        "Cora": {},
        "CiteSeer": {
            "filter_steps": 2, "lr": 1e-3, "pca_dim": 500,
            "hidden_dim": 1500, "activation": "leaky_relu",
            "compact_beta": 9.0,
        },
        "BAT": {
            "filter_steps": 6, "lr": 1e-3, "pca_dim": None,
            "hidden_dim": 1500, "activation": "sigmoid",
            "compact_beta": 5.0,
        },
        "EAT": {
            "filter_steps": 3, "lr": 1e-4, "pca_dim": None,
            "hidden_dim": 1500, "activation": "identity",
            "compact_beta": 4.0,
        },
        "UAT": {
            "filter_steps": 3, "lr": 1e-3, "pca_dim": None,
            "hidden_dim": 500, "activation": "identity",
            "compact_beta": 3.0,
        },
    },
}


def _fingerprint(config):
    payload = {key: value for key, value in config.items() if key != "config_fingerprint"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def config_for_dataset(method, dataset):
    config = dict(CONFIGS[method])
    exact = dataset in DATASET_CONFIGS.get(method, {})
    if exact:
        config.update(DATASET_CONFIGS[method][dataset])
        config["config_match"] = "official_exact"
        config["official_config_dataset"] = dataset
        config["config_source"] = f"released {dataset} configuration"
    else:
        config["config_match"] = "official_fallback"
        config["official_config_dataset"] = FALLBACK_CONFIG_DATASETS[method]
    config["source_commit"] = SOURCE_COMMITS[method]
    config["config_fingerprint"] = _fingerprint(config)
    return config


def resolved_config(method, args):
    config = config_for_dataset(method, args.dataset)
    if args.epochs is not None:
        config["epochs"] = int(args.epochs)
        config["epochs_override"] = True
    if args.pretrain_epochs is not None and "pretrain_epochs" in config:
        config["pretrain_epochs"] = int(args.pretrain_epochs)
        config["pretrain_epochs_override"] = True
    if args.eval_every is not None:
        config["eval_every"] = int(args.eval_every)
        config["eval_every_override"] = True
    if args.kmeans_n_init is not None:
        config["kmeans_n_init"] = int(args.kmeans_n_init)
        config["kmeans_backend"] = (
            "released_native_gpu_override"
            if method == "THESAURUS"
            else "sklearn_override"
        )
    config["config_fingerprint"] = _fingerprint(config)
    return config
