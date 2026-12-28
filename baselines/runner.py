import argparse
import subprocess
import sys
from pathlib import Path


from vista.presets import PRESETS


COMPLETION = ("svga", "tdar", "migdiff", "mate", "amer", "sat", "itr", "pcfi")
METHOD_MODULES = {
    **dict.fromkeys(COMPLETION, "baselines.generative_missing.runner"),
    "amgc": "baselines.AMGC.main",
    "mvcg": "baselines.MVCG.main_full_batch",
    "ammgc": "baselines.AMMGC.run",
    "pmagc": "baselines.PMAGC.run",
    "cgir": "baselines.CGIR.run",
    "csagc": "baselines.CSAGC.run",
    "hcnpai": "baselines.HCNPAI.run",
    "sdcn": "baselines.SDCN.run",
    "dfcn": "baselines.DFCN.run",
    "dcrn": "baselines.DCRN.run",
    "hsan": "baselines.HSAN.run",
    "thesaurus": "baselines.THESAURUS.run",
    "dgac": "baselines.DGAC.run",
    "ragc": "baselines.RAGC.run",
    "coco": "baselines.CoCo.run",
    "ancka": "baselines.ANCKA.run",
    "dinknet": "baselines.DinkNet.run",
    "ggd": "baselines.GGD.run",
    "magi": "baselines.MAGI.run",
    "ms2cag": "baselines.MS2CAG.run",
    "s3gc": "baselines.S3GC.run",
    "sagsc": "baselines.SAGSC.run",
    "ssgc": "baselines.SSGC.run",
    "hyperae": "baselines.HyperAE.main_full_batch",
}


DEFAULTS = {
    "amgc": (
        "--eval_every 20 "
    ),
    "mvcg": (
        "--encoder gat --decoder mlp --device cuda --lr 0.0005 --max_epoch 100 --E_para "
        "10 --D_para 10 --loss_E_S_para 0.5 --loss_E_A_para 1 --loss_E_Z_para 250 "
        "--decoder_AS_type mean --loss_D_S_para 0.5 --loss_D_A_para 0.5 --feature_norm "
        "none --num_heads 2 --num_hidden 512 --in_drop 0.15 --attn_drop 0.1 --eval_every "
        "10 --eval_n_init 10 --checkpoint_selection best_acc --cluster_embedding adj "
        "--cluster_distance cosine "
    ),
    "ammgc": (
        "--feature_norm none --epochs 400 --eval_every 10 --kmeans_n_init 4 "
        "--imputation_steps 4 --filter_layers 4 --lr 0.0015 --tradeoff 0.1 "
        "--confidence_ratio 0.5 --cluster_distance cosine "
    ),
    "pmagc": (
        "--feature_norm none --epochs 200 --warmup_epochs 30 --eval_every 10 "
        "--kmeans_n_init 4 --cluster_distance cosine "
    ),
    "cgir": (
        "--epochs 100 --lr 0.001 --hidden_dim 256 --embedding_dim 64 --dropout 0 "
        "--gcn_normalization symmetric --attention_scaling unit_mean --graph_pos_weight "
        "balanced --eval_every 5 --eval_n_init 20 --cluster_distance cosine "
        "--checkpoint_selection best_acc "
    ),
    "csagc": (
        "--epochs 200 --eval_every 10 --eval_n_init 100 --view_hops 5 30 --max_ball_size "
        "150 --alpha 2.25 --beta 0.01 --local_threshold 0.9 --lr 0.0015 "
        "--cluster_distance cosine --checkpoint_selection best_acc "
    ),
    "hyperae": (
        "--encoder gat --decoder mlp --device cuda --lr 0.0023 --max_epoch 100 --APA_para "
        "10 --DEG_para 10 --decoder_AH_type mean --loss_DEG_A_para 1 --loss_DEG_Z_para "
        "500 --loss_DEG_H_para 0.5 --loss_APA_A2H_para 0.1 --loss_APA_H2A_para 0.9 "
        "--feature_norm none --hyperbuild 1 --num_heads 2 --num_hidden 512 --eval_every "
        "10 --eval_n_init 10 --checkpoint_selection best_acc --cluster_embedding adj "
        "--cluster_distance cosine "
    ),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=sorted(METHOD_MODULES))
    parser.add_argument("--dataset", choices=PRESETS, default="Cora")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main():
    args = parse_args()
    command = [
        sys.executable,
        "-m",
        METHOD_MODULES[args.method],
        "--dataset",
        args.dataset,
        "--seed",
        str(args.seed),
    ]
    command.extend(DEFAULTS.get(args.method, "").split())
    if args.method == "cgir" and args.dataset == "UAT":
        command[command.index("--embedding_dim") + 1] = "4"
    if args.method == "amgc":
        command.extend(["--train_fts_ratio", str(1 - args.missing_rate), "--split_seed", str(args.seed)])
    else:
        command.extend(["--missing_rate", str(args.missing_rate)])
    if args.method in COMPLETION:
        command.extend(["--methods", args.method, "--no-continue_on_error"])
    if args.output is not None:
        flag = "--output_dir" if args.method in COMPLETION else "--output"
        command.extend([flag, str(args.output)])
    command.extend(args.extra[1:] if args.extra[:1] == ["--"] else args.extra)
    print(" ".join(command))
    if not args.dry_run:
        subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)


if __name__ == "__main__":
    main()
