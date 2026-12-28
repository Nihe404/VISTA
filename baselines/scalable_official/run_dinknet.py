                      
                                                                

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("DGL_SKIP_GRAPHBOLT", "1")

import dgl
import torch

from baselines.common.evaluation import clustering_metrics
from baselines.scalable_agc.configs import config_for_dataset
from baselines.scalable_official.adapter_common import (
    load_masked_graph,
    parse_adapter_args,
    set_seed,
    write_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DINKNET_ROOT = PROJECT_ROOT / "baselines/upstream/DinkNet"
PYAGC_ROOT = PROJECT_ROOT / "baselines/upstream/PyAGC"
sys.path.insert(0, str(DINKNET_ROOT))
sys.path.insert(0, str(PYAGC_ROOT))

from model import DinkNet_dgl              
from pyagc.clusters import KMeansClusterHead              


def make_loader(graph, layers, batch_size, shuffle):
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(layers)
    return dgl.dataloading.DataLoader(
        graph,
        torch.arange(graph.num_nodes()),
        sampler,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,
    )


def batch_embeddings(model, features, loader, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for _, _, blocks in loader:
            node_ids = blocks[0].srcdata[dgl.NID]
            batch_features = features[node_ids].to(device)
            blocks = [block.to(device) for block in blocks]
            output = model.embed(
                batch_features,
                blocks,
                power=10,
                batch_train=True,
            )
            outputs.append(output.detach().cpu().float())
    return torch.cat(outputs, dim=0)


def train_epoch(model, features, loader, optimizer, device, finetune):
    model.train()
    total = 0.0
    batches = 0
    for _, _, blocks in loader:
        node_ids = blocks[0].srcdata[dgl.NID]
        batch_features = features[node_ids].to(device)
        blocks = [block.to(device) for block in blocks]
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model.cal_loss(
            batch_features,
            blocks,
            batch_train=True,
            finetune=finetune,
        )
        loss.backward()
        optimizer.step()
        total += float(loss)
        batches += 1
    return total / max(1, batches)


def main():
    args = parse_adapter_args()
    started = time.time()
    set_seed(args.seed)
    config = config_for_dataset("dinknet", args.dataset)
    source, features, _ = load_masked_graph(
        args.dataset, args.missing_rate, args.seed
    )
    graph = dgl.graph(
        (source.edge_index[0], source.edge_index[1]),
        num_nodes=source.num_nodes,
    )
    graph = dgl.to_bidirected(graph, copy_ndata=False)
    graph = graph.remove_self_loop().add_self_loop()
    graph.create_formats_()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    layers = int(config["num_layers"])
    batch_size = int(config["batch_size"])
    if batch_size == -1:
        batch_size = source.num_nodes
    train_loader = make_loader(graph, layers, batch_size, shuffle=True)
    test_loader = make_loader(graph, layers, batch_size, shuffle=False)
    model = DinkNet_dgl(
        g_global=graph,
        n_in=source.num_features,
        n_h=int(config["hidden_channels"]),
        n_cluster=source.num_classes,
        tradeoff=float(config["tradeoff"]),
        encoder_layers=layers,
        activation=str(config["activation"]),
        projector_layers=int(config["projector_layers"]),
        dropout_rate=float(config["dropout"]),
    ).to(device)

    pretrain_epochs = int(args.smoke_epochs or config["pretrain_epochs"])
    pretrain_optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["pretrain_lr"])
    )
    for epoch in range(pretrain_epochs):
        loss = train_epoch(
            model,
            features,
            train_loader,
            pretrain_optimizer,
            device,
            finetune=False,
        )
        print(
            f"Dink-Net pretrain epoch={epoch + 1:04d} loss={loss:.6f}",
            flush=True,
        )

    embeddings = batch_embeddings(model, features, test_loader, device)
                                                                       
    backend = "sklearn"
    clusterer = KMeansClusterHead(
        n_clusters=source.num_classes,
        backend=backend,
        n_init=20,
        max_iter=300,
        random_state=args.seed,
    )
    clusterer.fit_predict(embeddings)
    model.cluster_center.data.copy_(clusterer.cluster_centers.to(device))
    del embeddings, clusterer

    finetune_epochs = int(args.smoke_epochs or config["finetune_epochs"])
    finetune_optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["finetune_lr"])
    )
    best_predictions = None
    best_metrics = None
    best_epoch = 0
    eval_interval = int(config["eval_interval"])
    for epoch in range(finetune_epochs):
        loss = train_epoch(
            model,
            features,
            train_loader,
            finetune_optimizer,
            device,
            finetune=True,
        )
        print(
            f"Dink-Net finetune epoch={epoch + 1:04d} loss={loss:.6f}",
            flush=True,
        )
        if (epoch + 1) % eval_interval != 0 and epoch + 1 != finetune_epochs:
            continue
        embeddings = batch_embeddings(model, features, test_loader, device)
        centers = model.cluster_center.detach().cpu()
        prediction_chunks = []
        for start in range(0, embeddings.shape[0], 65536):
            distances = torch.cdist(
                embeddings[start : start + 65536], centers
            ).square_()
            prediction_chunks.append(distances.argmin(dim=1))
        predictions = torch.cat(prediction_chunks).numpy()
        metrics = clustering_metrics(source.y, predictions)
        print(
            "Dink-Net eval "
            f"epoch={epoch + 1} ACC={metrics['ACC']:.2f} "
            f"NMI={metrics['NMI']:.2f} ARI={metrics['ARI']:.2f} "
            f"F1={metrics['F1']:.2f}",
            flush=True,
        )
        if best_metrics is None or metrics["ACC"] > best_metrics["ACC"]:
            best_metrics = metrics
            best_predictions = predictions.copy()
            best_epoch = epoch + 1

    if best_predictions is None:
        raise RuntimeError("Dink-Net produced no evaluation checkpoint")
    write_result(
        args=args,
        method="Dink-Net",
        method_key="dinknet",
        started=started,
        implementation=str(DINKNET_ROOT / "main.py"),
        predictions=best_predictions,
        labels=source.y,
        num_classes=source.num_classes,
        details={
            "adapter": "original DinkNet_dgl batch training path",
            "best_epoch": best_epoch,
            "pretrain_epochs": pretrain_epochs,
            "batch_size_note": config["batch_size_note"],
        },
    )


if __name__ == "__main__":
    main()
