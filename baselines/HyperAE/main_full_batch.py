import numpy as np
from tqdm import tqdm
import torch
import random
import os
import json
from pathlib import Path

from baselines.HyperAE.utils import (
    build_args,
    create_optimizer,
    evaluate_embeddings,
    load_missing_graph_dataset,
)

from baselines.HyperAE.utils import create_scheduler
from baselines.HyperAE.models import build_model

def generate_missing_mask(missing_index, num_nodes, mask_ratio=0.2):
    mask = torch.zeros(num_nodes, dtype=torch.bool)
    mask[missing_index] = True
    known_index = torch.where(~mask)[0]
    num_mask = int(len(known_index) * mask_ratio)
    if num_mask > 0:
        random_mask = torch.randperm(len(known_index))[:num_mask]
        mask[known_index[random_mask]] = True
    return mask


def evaluate_model(
    model,
    graph_adj,
    graph_hyper,
    x,
    labels,
    num_classes,
    args,
):
    model.eval()
    with torch.no_grad():
        z_adj = model.encoder_A(graph_adj, x)
        z_hyper = model.encoder_H(graph_hyper, x)

    representations = {
        "adj": z_adj,
        "hyper": z_hyper,
        "mean": (z_adj + z_hyper) / 2,
        "concat": torch.cat([z_adj, z_hyper], dim=1),
    }
    embedding_names = (
        tuple(representations)
        if args.cluster_embedding == "all"
        else (args.cluster_embedding,)
    )
    distances = (
        ("euclidean", "cosine")
        if args.cluster_distance == "both"
        else (args.cluster_distance,)
    )

    evaluations = []
    for embedding_name in embedding_names:
        for distance in distances:
            metrics, _ = evaluate_embeddings(
                representations[embedding_name],
                labels,
                num_classes,
                seed=args.seed,
                n_init=args.eval_n_init,
                l2_normalize=distance == "cosine",
            )
            evaluations.append(
                {
                    "embedding": embedding_name,
                    "distance": distance,
                    **metrics,
                }
            )
    return evaluations


def train(
    model,
    graph_adj,
    graph_hyper,
    feat,
    missing_index,
    optimizer,
    scheduler,
    max_epoch,
    device,
    num_classes,
    args,
):
    graph_adj = graph_adj.to(device)
    graph_hyper = graph_hyper.to(device)
    missing_mask= generate_missing_mask(missing_index, feat.shape[0], mask_ratio=0.20)
    x = feat.to(device)
    labels = graph_adj.ndata["label"].detach().cpu().numpy()
    epoch_iter = tqdm(range(max_epoch))
    history = []
    best_record = None
    final_records = None

    for epoch in epoch_iter:
        model.train()

        loss_APA, loss_DEG = model(graph_adj, graph_hyper, x, missing_mask, missing_index)
        loss = args.APA_para * loss_APA + args.DEG_para * loss_DEG

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
                         
        epoch_iter.set_description(f"# Epoch {epoch}: train_loss: {loss.item():.4f}")

        should_evaluate = (
            epoch % args.eval_every == 0 or epoch == max_epoch - 1
        )
        if should_evaluate:
            records = evaluate_model(
                model,
                graph_adj,
                graph_hyper,
                x,
                labels,
                num_classes,
                args,
            )
            for record in records:
                record["epoch"] = epoch + 1
                history.append(record)
                if best_record is None or record["ACC"] > best_record["ACC"]:
                    best_record = record.copy()
            if epoch == max_epoch - 1:
                final_records = records
            checkpoint_best = max(records, key=lambda item: item["ACC"])
            loss_log = {"loss_APA": args.APA_para * loss_APA, "loss_DEG": args.DEG_para * loss_DEG, "loss": loss}
            print(
                "EVAL "
                f"epoch={epoch + 1} "
                f"embedding={checkpoint_best['embedding']} "
                f"distance={checkpoint_best['distance']} "
                f"ACC={checkpoint_best['ACC']:.2f}",
                flush=True,
            )

    final_record = max(final_records, key=lambda item: item["ACC"]).copy()
    final_record["epoch"] = max_epoch
    selected = (
        best_record
        if args.checkpoint_selection == "best_acc"
        else final_record
    )
    metrics = {key: selected[key] for key in ("ACC", "NMI", "ARI", "F1")}
    print("Final Results:")
    print(metrics)
                                        
                                         
    return model, {
        **metrics,
        "checkpoint_selection": args.checkpoint_selection,
        "selected_epoch": selected["epoch"],
        "selected_embedding": selected["embedding"],
        "selected_distance": selected["distance"],
        "best_epoch": best_record["epoch"],
        "best_embedding": best_record["embedding"],
        "best_distance": best_record["distance"],
        "best_metrics": {
            key: best_record[key] for key in ("ACC", "NMI", "ARI", "F1")
        },
        "final_metrics": {
            key: final_record[key] for key in ("ACC", "NMI", "ARI", "F1")
        },
        "history": history,
    }


def main(args):
    device = f"{args.device}"

    dataset_name = args.dataset
    max_epoch = args.max_epoch
    
    optim_type = args.optimizer

    lr = args.lr
    weight_decay = args.weight_decay
    missing_rate = args.missing_rate

    graph_adj, graph_hyper, missing_index, (num_features, num_classes) = load_missing_graph_dataset(
        dataset_name,
        missing_rate,
        seed=args.seed,
        Hmask=args.hyperbuild,
        feature_norm=args.feature_norm,
    )

    args.num_features = num_features
    args.num_nodes = graph_adj.ndata["feat"].size(0)
    
    model = build_model(args)
    model.to(device)
    optimizer = create_optimizer(optim_type, model, lr, weight_decay)
    scheduler = create_scheduler(optimizer)

    x = graph_adj.ndata["feat"]
    labels = graph_adj.ndata["label"]

    _, result = train(
        model,
        graph_adj,
        graph_hyper,
        x,
        missing_index,
        optimizer,
        scheduler,
        max_epoch,
        device,
        num_classes,
        args,
    )

    with torch.no_grad():
        embeddings = model.embed(graph_adj.to(device), x.to(device))
        embeddings = embeddings.cpu().numpy()
    
    labels = graph_adj.ndata["label"].cpu().numpy()
    return result



if __name__ == "__main__":
    print(f"torch.cuda.is_available()->{torch.cuda.is_available()}")
    args = build_args()


    print(f'{args.missing_rate}  {args.dataset}  {args.hyperbuild}',end=':')

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False                                   
    torch.backends.cudnn.deterministic = True                                  

    metrics = main(args)
    result = {
        "method": "HyperAE",
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": args.missing_rate,
        "config": {
            key: value
            for key, value in vars(args).items()
            if key != "output"
        },
        **metrics,
    }
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n")
