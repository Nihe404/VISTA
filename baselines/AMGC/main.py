from baselines.AMGC.utils.misc import *
from baselines.AMGC.datasets.pyg_data_utils import load_pyg_dataset
from baselines.common import MISSING_MECHANISMS, select_missing_nodes
from baselines.AMGC.models import build_model
from baselines.AMGC.trains import pre_train
from baselines.AMGC.utils.evaluation import *
import argparse
import json
from pathlib import Path


def build_args():
    parser = argparse.ArgumentParser(
        description="Attrabution-Missing Graph Learning")
    parser.add_argument("--dataset", type=str, default="cora")
    parser.add_argument("--method", type=str, default="EM")
    parser.add_argument("--frame", type=str, default="pyg")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--tsne_seed", type=int, default=0)
    parser.add_argument("--c_init", type=int, default=20)
    parser.add_argument("--split_seed", type=int, default=72)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--train_fts_ratio", type=float, default=0.4)
    parser.add_argument(
        "--missing_mechanism",
        choices=MISSING_MECHANISMS,
        default="uniform",
    )
    parser.add_argument("--mechanism_strength", type=float, default=3.0)
    parser.add_argument("--encoder_name", type=str, help='SAT config  GCN/GAT/GraphSAGE', default="GCN")
    parser.add_argument("--dataset_type", type=str, default="one-hot")
    parser.add_argument("--cuda", type=bool, default=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=20)
    parser.add_argument(
        "--neighbor_batch_size",
        type=int,
        default=256,
        help=(
            "Batch missing-node neighbor searches without changing the AMGC "
            "neighbor rule. Set to 1 to use the released node-wise path."
        ),
    )
    parser.add_argument("--detect_anomaly", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--save_embedding", type=str, default=None)
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    parser.add_argument("--encoder_channels", type=int, default=512)
    parser.add_argument("--hidden_channels", type=int, default=256)
    parser.add_argument("--decoder_channels", type=int, default=64)
    parser.add_argument("--encoder_layers", type=int, default=2)
    parser.add_argument("--attribute_decoder_layers", type=int, default=2)
    parser.add_argument("--structure_decoder_layer", type=int, default=2)
    parser.add_argument("--encoder_dropout", type=float, default=0.4)
    parser.add_argument("--attribute_decoder_dropout", type=float, default=0.4)
    parser.add_argument("--structure_decoder_dropout", type=float, default=0.4)
    parser.add_argument("--m", type=float, default=0.999)
    parser.add_argument("--t", type=float, default=0.1)
    parser.add_argument("--K", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--p", type=float, default=0.7)
    parser.add_argument("--cluster_updating", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cos", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--layer", default="gcn")
    parser.add_argument("--bn", default="none")
    parser.add_argument("--encoder_activation", default="elu")
    args = parser.parse_args()
    return args


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pyg_graph, num_nodes, num_features, num_classes = load_pyg_dataset(args.dataset)

    if args.dataset.lower() in ['pubmed']:
        args.dataset_type = 'continuous'
    args.num_nodes = num_nodes
    args.in_features = num_features
    args.num_class = num_classes
    if args.missing_mechanism == "uniform":
        train_id, vali_id, test_id, vali_test_id = data_split(args, num_nodes)
    else:
        missing_index = select_missing_nodes(
            pyg_graph.x,
            missing_rate=1.0 - args.train_fts_ratio,
            seed=args.split_seed,
            mechanism=args.missing_mechanism,
            edge_index=pyg_graph.edge_index,
            strength=args.mechanism_strength,
        )
        missing_mask = torch.zeros(num_nodes, dtype=torch.bool)
        missing_mask[missing_index] = True
        train_id = torch.where(~missing_mask)[0]
        vali_test_id = missing_index
        vali_id = missing_index[: int(0.1 * num_nodes)]
        test_id = missing_index[int(0.1 * num_nodes) :]

    model = build_model(args)
    model = model.to(device)
    print(args)

    train_func = pre_train(args)
    print('------------------------------start training-------------------------------')
    acc, nmi, ari, f1 = train_func(args, model, pyg_graph, train_id, vali_test_id)

    return acc, nmi, ari, f1


if __name__ == "__main__":
    args = build_args()
    args.epoch = 200 if args.epochs is None else args.epochs
    set_random_seed(args.seed)
    acc, nmi, ari, f1 = main(args)
    result = {
        "method": "AMGC",
        "implementation": "upstream-source-official-data",
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": 1.0 - args.train_fts_ratio,
        "missing_mechanism": args.missing_mechanism,
        "mechanism_strength": args.mechanism_strength,
        "neighbor_batch_size": int(args.neighbor_batch_size),
        "neighbor_implementation": (
            "released_nodewise" if args.neighbor_batch_size == 1
            else "exact_batched_with_nodewise_tie_fallback"
        ),
        "ACC": 100.0 * float(acc),
        "NMI": 100.0 * float(nmi),
        "ARI": 100.0 * float(ari),
        "F1": 100.0 * float(f1),
    }
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n")
