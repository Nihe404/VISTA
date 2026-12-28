import json
import time
from pathlib import Path

from baselines.complete_attribute.common import (
    build_parser,
    prepare_graph,
    resolve_device,
    set_seed,
)
from baselines.scalable_agc.configs import (
    DISPLAY_NAMES,
    SOURCE_NOTES,
    config_for_dataset,
    refresh_fingerprint,
)
from baselines.scalable_agc.methods import RUNNERS


def run_method(method, args):
    method = method.lower()
    if method not in RUNNERS:
        raise ValueError(f"Unknown method: {method}")
    set_seed(args.seed)
    device = resolve_device(args.device)
    graph = prepare_graph(
        args.dataset, args.seed, args.missing_rate,
        feature_completion=getattr(args, "feature_completion", "raw"),
        missing_mechanism=getattr(args, "missing_mechanism", "uniform"),
        mechanism_strength=getattr(args, "mechanism_strength", 3.0),
    )
    config = config_for_dataset(method, args.dataset)
    if args.kmeans_n_init is not None and "kmeans_n_init" in config:
        config["kmeans_n_init"] = int(args.kmeans_n_init)
        config["kmeans_override"] = True
        refresh_fingerprint(config)
    overrides = {
        "epochs": args.epochs,
        "pretrain_epochs": args.pretrain_epochs,
        "eval_every": args.eval_every,
        "kmeans_n_init": args.kmeans_n_init,
    }
    started = time.time()
    metrics, predictions, details = RUNNERS[method](
        graph, config, device, args.seed, overrides
    )
    export_embedding = details.pop("_embedding", None)
    result = {
        "method": DISPLAY_NAMES[method],
        "method_key": method,
        "dataset": args.dataset,
        "seed": int(args.seed),
        "missing_rate": float(args.missing_rate),
        "masked_nodes": int(graph.missing_mask.sum()),
        "mask_sha256": graph.mask_sha256,
        "feature_completion": graph.feature_completion,
        "unresolved_missing_nodes": graph.unresolved_missing,
        "mask_protocol": f"VISTA node-wise {graph.missing_mechanism}; frontend={graph.feature_completion}",
        "evaluation_protocol": (
            "VISTA Hungarian ACC, arithmetic NMI, ARI, Hungarian macro-F1"
        ),
        "metrics": metrics,
        "config": config,
        "source_note": SOURCE_NOTES[method],
        "details": details,
        "runtime_seconds": time.time() - started,
        "predictions": predictions.tolist(),
    }
    console_result = {key: value for key, value in result.items() if key != "predictions"}
    print(
        "VISTA_METRICS " + json.dumps(console_result, sort_keys=True),
        flush=True,
    )
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.save_embeddings is not None and export_embedding is not None:
        from baselines.common.embedding_export import save_embedding

        save_embedding(
            args.save_embeddings,
            export_embedding,
            graph.y,
            graph.missing_mask,
            method=DISPLAY_NAMES[method], dataset=args.dataset,
            seed=int(args.seed), missing_rate=float(args.missing_rate),
            stage="native_kmeans_input", selection="method-native-final",
            metrics=metrics, config=config,
        )
    return result


def main_for(method):
    parser = build_parser(DISPLAY_NAMES[method])
    args = parser.parse_args()
    run_method(method, args)
