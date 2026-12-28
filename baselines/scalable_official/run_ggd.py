                      
                                                                           

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from baselines.scalable_agc.configs import config_for_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GGD_ROOT = PROJECT_ROOT / "baselines/upstream/GGD"
PYAGC_ROOT = PROJECT_ROOT / "baselines/upstream/PyAGC"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("Arxiv", "Reddit", "Products", "TwitchGamers"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    config = config_for_dataset("ggd", args.dataset)
    metrics_jsonl = args.output.with_suffix(".metrics.jsonl")
    metrics_jsonl.unlink(missing_ok=True)

    if args.dataset == "Arxiv":
        workdir = GGD_ROOT / "GGD_ogbn_arxiv_1epoch"
        script = "train_arxiv_ready.py"
        source_name = "ogbn-arxiv"
    else:
        workdir = GGD_ROOT / "GGD_ogbn_product_1epoch"
        script = "train_product_to_release.py"
        source_name = "ogbn-products" if args.dataset == "Products" else args.dataset

    command = [
        sys.executable,
        script,
        "--dataset_name",
        source_name,
        "--dataset",
        source_name,
        "--gpu",
        "0",
        "--ggd-lr",
        str(config["lr"]),
        "--drop_feat",
        str(config["feature_drop"]),
        "--n-hidden",
        str(config["hidden_channels"]),
        "--n-layers",
        str(config["n_layers"]),
        "--proj_layers",
        str(config["proj_layers"]),
        "--gnn_encoder",
        str(config["gnn_encoder"]),
        "--n-ggd-epochs",
        str(config["epochs"]),
        "--n_trails",
        "1",
    ]
    if args.dataset == "Products":
        command.append("--self-loop")

    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(PROJECT_ROOT),
            str(PYAGC_ROOT),
            str(workdir),
            environment.get("PYTHONPATH", ""),
        ]
    )
    environment["DGL_SKIP_GRAPHBOLT"] = "1"
    environment["VISTA_PROTOCOL"] = "1"
    environment["VISTA_MISSING_RATE"] = str(args.missing_rate)
    environment["VISTA_MASK_SEED"] = str(args.seed)
    environment["VISTA_EVAL_JSONL"] = str(metrics_jsonl)
    environment["PYTHONUNBUFFERED"] = "1"
    if args.dataset == "Products":
        environment["VISTA_KMEANS_BACKEND"] = "torch"
    environment.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    (workdir / "pkl").mkdir(exist_ok=True)
    (workdir / "result").mkdir(exist_ok=True)
    started = time.time()
    process = subprocess.run(command, cwd=workdir, env=environment, text=True)
    if process.returncode != 0:
        raise SystemExit(process.returncode)
    records = [
        json.loads(line)
        for line in metrics_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise RuntimeError("Released GGD implementation produced no VISTA metrics")
    result = {
        "method": "GGD",
        "method_key": "ggd",
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": args.missing_rate,
        "metrics": records[-1]["metrics"],
        "config": config,
        "details": {
            "implementation": str(workdir / script),
            "parameter_source": config["config_source"],
            "upstream_trials": 1,
            "evaluation_kmeans_backend": records[-1].get(
                "kmeans_backend", "sklearn"
            ),
        },
        "runtime_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
