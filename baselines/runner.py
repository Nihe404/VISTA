import argparse
import subprocess
import sys
from pathlib import Path


METHOD_MODULES = {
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
    "dyfss": "baselines.DyFSS.run",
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=sorted(METHOD_MODULES))
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.method is None:
        raise SystemExit("--method is required")
    command = [
        sys.executable,
        "-m",
        METHOD_MODULES[args.method],
        "--dataset",
        args.dataset,
        "--seed",
        str(args.seed),
    ]
    if args.method != "amgc":
        command.extend(["--missing_rate", str(args.missing_rate)])
    if args.output is not None:
        command.extend(["--output", str(args.output)])
    command.extend(args.extra)
    print(" ".join(command))
    if not args.dry_run:
        subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)


if __name__ == "__main__":
    main()
