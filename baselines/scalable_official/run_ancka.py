                      
                                                                              

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import scipy.sparse as sp

from baselines.common.data import load_graph_data, mask_node_attributes
from baselines.scalable_agc.configs import config_for_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANCKA_ROOT = PROJECT_ROOT / "baselines/upstream/ANCKA"
CACHE_ROOT = PROJECT_ROOT / "baselines/cache/ancka_official_scale"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("Arxiv", "Reddit", "Products", "TwitchGamers"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def prepare_files(dataset, seed, missing_rate, config):
    graph = load_graph_data(dataset)
    features, _, _ = mask_node_attributes(
        graph.x,
        missing_rate=missing_rate,
        seed=seed,
    )
    dataset_cache = CACHE_ROOT / dataset.lower()
    dataset_cache.mkdir(parents=True, exist_ok=True)
    graph_path = dataset_cache / "graph.npz"
    if not graph_path.exists():
        source, target = graph.edge_index.numpy()
        adjacency = sp.csr_matrix(
            (np.ones(source.size, dtype=np.float32), (source, target)),
            shape=(graph.num_nodes, graph.num_nodes),
        )
        adjacency.sum_duplicates()
        sp.save_npz(graph_path, adjacency)

    key = f"vista_{dataset.lower()}_seed{seed}"
    data_dir = ANCKA_ROOT / "data/npz" / key
    index_dir = ANCKA_ROOT / "data/INDEX"
    data_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)
    linked_graph = data_dir / "graph.npz"
    linked_graph.unlink(missing_ok=True)
    linked_graph.symlink_to(graph_path)

    feature_array = np.ascontiguousarray(features.numpy(), dtype=np.float32)
    sp.save_npz(data_dir / "features.npz", sp.csr_matrix(feature_array))
    np.save(data_dir / "labels.npy", graph.y.numpy())

    normalized = feature_array.copy()
    faiss.normalize_L2(normalized)
    hnsw_m = 32
    index = faiss.IndexHNSWFlat(
        normalized.shape[1], hnsw_m, faiss.METRIC_INNER_PRODUCT
    )
    index.hnsw.efConstruction = int(config.get("faiss_ef_construction", 80))
    index.hnsw.efSearch = int(config.get("faiss_ef_search", 64))
    faiss.omp_set_num_threads(max(1, min(16, os.cpu_count() or 1)))
    index.add(normalized)
    index_path = index_dir / f"{key}_cpu.index"
    faiss.write_index(index, str(index_path))
    return key, data_dir, index_path


def main():
    args = parse_args()
    config = config_for_dataset("ancka", args.dataset)
    metrics_jsonl = args.output.with_suffix(".metrics.jsonl")
    metrics_jsonl.unlink(missing_ok=True)
    key, data_dir, index_path = prepare_files(
        args.dataset, args.seed, args.missing_rate, config
    )
    command = [
        sys.executable,
        "ANCKA.py",
        "--dataset",
        key,
        "--network_type",
        "UG",
        "--scale",
        "--seeds",
        str(args.seed),
        "--alpha",
        str(config["alpha"]),
        "--beta",
        str(config["beta"]),
        "--knn_k",
        str(config["knn_k"]),
        "--tmax",
        str(config["tmax"]),
        "--interval",
        str(config["cluster_interval"]),
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT), str(ANCKA_ROOT), environment.get("PYTHONPATH", "")]
    )
    environment["VISTA_EVAL_JSONL"] = str(metrics_jsonl)
    environment["PYTHONUNBUFFERED"] = "1"
    started = time.time()
    try:
        process = subprocess.run(command, cwd=ANCKA_ROOT, env=environment, text=True)
        if process.returncode != 0:
            raise SystemExit(process.returncode)
        records = [
            json.loads(line)
            for line in metrics_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not records:
            raise RuntimeError("Released ANCKA implementation produced no VISTA metrics")
        result = {
            "method": "ANCKA",
            "method_key": "ancka",
            "dataset": args.dataset,
            "seed": args.seed,
            "missing_rate": args.missing_rate,
            "metrics": records[-1]["metrics"],
            "config": config,
            "details": {
                "implementation": str(ANCKA_ROOT / "ANCKA.py"),
                "parameter_source": config["config_source"],
                "scale_flag": True,
                "faiss_index": "Faiss HNSW32 approximate IP index",
                "faiss_ef_construction": int(
                    config.get("faiss_ef_construction", 80)
                ),
                "faiss_ef_search": int(config.get("faiss_ef_search", 64)),
            },
            "runtime_seconds": time.time() - started,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print("VISTA_METRICS " + json.dumps(result, sort_keys=True), flush=True)
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)
        index_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
