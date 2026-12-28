import argparse


def parameter_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--pre_ax_steps", type=int, default=2)
    parser.add_argument("--gnnlayers", type=int, default=2)
    parser.add_argument("--pca_dim", type=int, default=0)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--view_feature_drop", type=float, default=0.1)
    parser.add_argument("--view_topology_mix", type=float, default=0.7)
    parser.add_argument("--n_init", type=int, default=20)
    parser.add_argument(
        "--feature_norm",
        choices=["none", "row_l1", "row_l2", "standard"],
        default="none",
    )
    parser.add_argument("--device", default="auto")
    return parser.parse_args()
