import argparse

from .presets import PRESETS


def parameter_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=PRESETS, default="Cora")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--pre_ax_steps", type=int)
    parser.add_argument("--gnnlayers", type=int)
    parser.add_argument("--pca_dim", type=int)
    parser.add_argument("--hidden_dim", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--view_feature_drop", type=float)
    parser.add_argument("--view_topology_mix", type=float)
    parser.add_argument("--n_init", type=int, default=20)
    parser.add_argument(
        "--feature_norm",
        choices=["none", "row_l1", "row_l2", "standard"],
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--selection_metric", choices=["acc", "nmi", "mean4", "nmi_ari", "last"])
    dataset = parser.parse_known_args()[0].dataset
    parser.set_defaults(**PRESETS[dataset]._asdict())
    args = parser.parse_args()
    if min(args.epochs, args.eval_every, args.n_init) < 1:
        parser.error("epochs, eval_every and n_init must be positive")
    if not 0 <= args.missing_rate <= 1 or not 0 <= args.view_feature_drop < 1:
        parser.error("invalid missing rate or dropout probability")
    return args
