import argparse
import csv
import json
import time
import traceback
from pathlib import Path

import torch

from .common import (
    best_candidate,
    evaluate_candidates,
    prepare_graph,
    set_seed,
)
from .configs import CONFIGS, DISPLAY_NAMES, SOURCE_COMMITS
from .methods import METHOD_RUNNERS


DEFAULT_METHODS = [
    "svga",
    "tdar",
    "migdiff",
    "mate",
    "amer",
    "sat",
    "itr",
    "pcfi",
]


def _resolve_device(requested):
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _output_root(args):
    if args.output_dir:
        return Path(args.output_dir)
    dataset = args.dataset.lower().replace("-", "_")
    return Path("baselines/results") / (
        f"generative_missing_{dataset}_seed{args.seed}"
    )


def _write_summary(output_dir, results):
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
    fields = [
        "method",
        "status",
        "best_embedding",
        "ACC",
        "NMI",
        "ARI",
        "F1",
        "runtime_seconds",
    ]
    with (output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            metrics = result.get("best_metrics", {})
            writer.writerow(
                {
                    "method": result["method"],
                    "status": result["status"],
                    "best_embedding": result.get("best_embedding", ""),
                    "ACC": metrics.get("ACC", ""),
                    "NMI": metrics.get("NMI", ""),
                    "ARI": metrics.get("ARI", ""),
                    "F1": metrics.get("F1", ""),
                    "runtime_seconds": result.get("runtime_seconds", ""),
                }
            )


def summarize_existing(output_dir):
    output_dir = Path(output_dir)
    results = []
    for method in DEFAULT_METHODS:
        result_path = output_dir / f"{method}.json"
        if result_path.exists():
            results.append(json.loads(result_path.read_text()))
    _write_summary(output_dir, results)
    return results


def run_experiment(args):
    methods = (
        DEFAULT_METHODS
        if args.methods == ["all"]
        else [method.lower() for method in args.methods]
    )
    unknown = sorted(set(methods) - set(METHOD_RUNNERS))
    if unknown:
        raise ValueError(f"Unknown methods: {', '.join(unknown)}")
    output_dir = _output_root(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        return summarize_existing(output_dir)
    device = _resolve_device(args.device)
    graph = prepare_graph(
        args.dataset,
        args.seed,
        args.missing_rate,
        missing_mechanism=args.missing_mechanism,
        mechanism_strength=args.mechanism_strength,
    )
    if args.reevaluate_only:
        results = []
        for method in methods:
            result_path = output_dir / f"{method}.json"
            embedding_path = output_dir / f"{method}_embeddings.pt"
            if not result_path.exists() or not embedding_path.exists():
                raise FileNotFoundError(
                    f"Missing saved result/embeddings for {method} in "
                    f"{output_dir}"
                )
            result = json.loads(result_path.read_text())
            candidates = torch.load(
                embedding_path,
                map_location="cpu",
                weights_only=True,
            )
            metrics, predictions = evaluate_candidates(
                candidates,
                graph,
                args.seed,
                args.kmeans_n_init,
            )
            selected = best_candidate(metrics)
            result["evaluation_protocol"] = (
                "VISTA Hungarian ACC, arithmetic NMI, ARI and Hungarian "
                f"macro-F1; sklearn KMeans n_init={args.kmeans_n_init}"
            )
            result["candidate_metrics"] = metrics
            result["best_embedding"] = selected
            result["best_metrics"] = metrics[selected]
            result["predictions"] = predictions
            result["clustering_reevaluated"] = True
            result_path.write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
            results.append(result)
        _write_summary(output_dir, results)
        return results
    results = []
    for method in methods:
        set_seed(args.seed)
        config = dict(CONFIGS[method])
        if args.epochs is not None:
            if "epochs" not in config:
                raise ValueError(f"{method} has no epoch-based training loop")
            config["epochs"] = int(args.epochs)
            if method == "asdvae":
                config["imputer_updates"] = max(1, int(args.epochs) // 4)
            config["epochs_override"] = True
        started = time.time()
        print(
            f"\n=== {DISPLAY_NAMES[method]} | {args.dataset} | "
            f"seed={args.seed} | missing={args.missing_rate:.2f} ===",
            flush=True,
        )
        try:
            candidates, details = METHOD_RUNNERS[method](
                graph, config, device, args.seed
            )
            metrics, predictions = evaluate_candidates(
                candidates,
                graph,
                args.seed,
                args.kmeans_n_init,
            )
            selected = best_candidate(metrics)
            runtime = time.time() - started
            result = {
                "method": DISPLAY_NAMES[method],
                "method_key": method,
                "status": "success",
                "dataset": args.dataset,
                "seed": int(args.seed),
                "missing_rate": float(args.missing_rate),
                "missing_mechanism": args.missing_mechanism,
                "mechanism_strength": float(args.mechanism_strength),
                "masked_nodes": int(graph.missing.numel()),
                "observed_nodes": int(graph.observed.numel()),
                "validation_nodes": int(graph.validation.numel()),
                "test_nodes": int(graph.test.numel()),
                "mask_protocol": (
                    "VISTA exact-count row-wise "
                    f"{args.missing_mechanism} masking; complete feature "
                    "rows are set to zero"
                ),
                "evaluation_protocol": (
                    "VISTA Hungarian ACC, arithmetic NMI, ARI and Hungarian "
                    f"macro-F1; sklearn KMeans n_init={args.kmeans_n_init}"
                ),
                "source_commit": SOURCE_COMMITS[method],
                "config": config,
                "candidate_metrics": metrics,
                "best_embedding": selected,
                "best_metrics": metrics[selected],
                "details": details,
                "runtime_seconds": runtime,
                "predictions": predictions,
            }
            torch.save(
                {
                    key: value.detach().cpu()
                    for key, value in candidates.items()
                },
                output_dir / f"{method}_embeddings.pt",
            )
            print(
                "VISTA_METRICS "
                + json.dumps(
                    {
                        key: value
                        for key, value in result.items()
                        if key != "predictions"
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        except Exception as error:
            runtime = time.time() - started
            result = {
                "method": DISPLAY_NAMES[method],
                "method_key": method,
                "status": "failed",
                "dataset": args.dataset,
                "seed": int(args.seed),
                "missing_rate": float(args.missing_rate),
                "source_commit": SOURCE_COMMITS[method],
                "config": config,
                "runtime_seconds": runtime,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            print(result["traceback"], flush=True)
            if not args.continue_on_error:
                raise
        (output_dir / f"{method}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        results.append(result)
        _write_summary(output_dir, results)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run source-aligned generative attribute-missing methods under "
            "VISTA's common clustering protocol."
        )
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["all"],
        choices=["all", *sorted(METHOD_RUNNERS)],
    )
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument(
        "--missing_mechanism",
        choices=("uniform", "high_degree", "high_norm"),
        default="uniform",
    )
    parser.add_argument("--mechanism_strength", type=float, default=3.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kmeans_n_init", type=int, default=20)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Smoke-test override; omit for released source epoch counts.",
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--summarize_only",
        action="store_true",
        help="Rebuild summary.json/csv from existing per-method JSON files.",
    )
    parser.add_argument(
        "--reevaluate_only",
        action="store_true",
        help=(
            "Recluster saved embeddings with the requested KMeans settings "
            "without retraining."
        ),
    )
    parser.add_argument(
        "--continue_on_error",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main():
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
