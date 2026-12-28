                      
                                                                              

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
PYAGC_ROOT = PROJECT_ROOT / "baselines/upstream/PyAGC"
METHOD_DIRS = {
    "magi": "MAGI",
    "dinknet": "DinkNet",
    "s3gc": "S3GC",
    "ssgc": "SSGC",
    "sagsc": "SAGSC",
    "ms2cag": "MS2CAG",
}
DATASET_NAMES = {
    "Arxiv": "ArXiv",
    "Reddit": "Reddit",
    "Products": "Products",
    "TwitchGamers": "TwitchGamers",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=tuple(METHOD_DIRS))
    parser.add_argument("--dataset", required=True, choices=tuple(DATASET_NAMES))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    source_dataset = DATASET_NAMES[args.dataset]
    method_dir = METHOD_DIRS[args.method]
    benchmark_dir = PYAGC_ROOT / "benchmark" / method_dir
    metrics_jsonl = args.output.with_suffix(".metrics.jsonl")
    metrics_jsonl.unlink(missing_ok=True)

    device = "cuda:0" if args.device.startswith("cuda") else "cpu"
    command = [
        sys.executable,
        "main.py",
        "--dataset",
        source_dataset,
        "--seed",
        str(args.seed),
        "--device",
        device,
        "--root",
        str(PROJECT_ROOT / "data"),
        "--runs",
        "1",
        "--log_dir",
        str(args.output.parent / "upstream_logs"),
    ]
    if args.method in {"magi", "dinknet", "s3gc"}:
        command.extend(
            ["--ckpt_dir", str(args.output.parent / "upstream_ckpts")]
        )
    if args.dataset == "TwitchGamers" and args.method == "s3gc":
                                                                                 
        command.extend(["--cache_dir", str(args.output.parent / "upstream_cache")])

    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT), str(PYAGC_ROOT), environment.get("PYTHONPATH", "")]
    )
    environment["VISTA_PROTOCOL"] = "1"
    environment["VISTA_MISSING_RATE"] = str(args.missing_rate)
    environment["VISTA_MASK_SEED"] = str(args.seed)
    environment["VISTA_EVAL_JSONL"] = str(metrics_jsonl)
    environment["PYTHONUNBUFFERED"] = "1"
    environment.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    if args.dataset == "Products":
                                                                           
                                                                            
        environment["PYAGC_KMEANS_BACKEND"] = "triton"

    started = time.time()
    process = subprocess.run(
        command,
        cwd=benchmark_dir,
        env=environment,
        text=True,
    )
    if process.returncode != 0:
        raise SystemExit(process.returncode)

    records = [
        json.loads(line)
        for line in metrics_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise RuntimeError("Released implementation produced no VISTA metrics")
    metrics = records[-1]["metrics"]
    config = config_for_dataset(args.method, args.dataset)
    result = {
        "method": method_dir,
        "method_key": args.method,
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": args.missing_rate,
        "masked_nodes": int(records[-1]["num_samples"] * args.missing_rate),
        "mask_protocol": "VISTA row-wise node masking; masked rows are zero",
        "evaluation_protocol": (
            "VISTA Hungarian ACC, arithmetic NMI, ARI, Hungarian macro-F1"
        ),
        "metrics": metrics,
        "config": config,
        "details": {
            "implementation": str(benchmark_dir / "main.py"),
            "parameter_source": config["config_source"],
            "upstream_runs": 1,
            "effective_kmeans_backend": environment.get(
                "PYAGC_KMEANS_BACKEND", config.get("kmeans_backend", "torch")
            ),
        },
        "runtime_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
