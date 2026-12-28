import argparse
import copy
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import to_torch_sparse_tensor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.CGIR.model import (
    CGIR,
    discriminator_loss,
    estimate_distributions,
    generative_imputation,
    generator_adversarial_loss,
    soft_subcluster_assignment,
    subcluster_volume_loss,
)
from baselines.common import evaluate_embeddings, load_graph_data, mask_node_attributes


def parse_args():
    parser = argparse.ArgumentParser(description="CGIR reproduction")
    parser.add_argument("--dataset", default="UAT")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--missing_rate", type=float, default=0.6)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="The paper does not specify dropout; default to no extra regularizer.",
    )
    parser.add_argument("--subcluster_multiplier", type=int, default=4)
    parser.add_argument("--ean_layers", type=int, default=1)
    parser.add_argument(
        "--attention_scaling",
        choices=["paper", "unit_mean"],
        default="paper",
        help=(
            "Eq. (14) uses paper scaling. unit_mean is a numerical "
            "diagnostic equivalent to rescaling the value projection."
        ),
    )
    parser.add_argument(
        "--gcn_normalization",
        choices=["symmetric", "row", "none"],
        default="symmetric",
        help="Undisclosed Eq. (1) adjacency preprocessing.",
    )
    parser.add_argument("--svd_residual_steps", type=int, default=0)
    parser.add_argument("--svd_residual_weight", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--lambda_adversarial", type=float, default=10.0)
    parser.add_argument("--lambda_contrastive", type=float, default=10.0)
    parser.add_argument("--lambda_graph", type=float, default=10.0)
    parser.add_argument(
        "--graph_pos_weight",
        choices=["none", "balanced"],
        default="none",
        help="Paper Eq. (17) is unweighted; balanced is a stability diagnostic.",
    )
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--eval_n_init", type=int, default=100)
    parser.add_argument(
        "--cluster_distance",
        choices=["euclidean", "cosine"],
        default="euclidean",
    )
    parser.add_argument(
        "--checkpoint_selection",
        choices=["final", "best_acc"],
        default="final",
        help="Keep the paper's converged-F protocol or report the best scheduled checkpoint.",
    )
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def normalized_adjacency(edge_index, num_nodes, add_self_loops):
    edge_index, edge_weight = gcn_norm(
        edge_index,
        num_nodes=num_nodes,
        add_self_loops=add_self_loops,
    )
    return to_torch_sparse_tensor(
        edge_index,
        edge_attr=edge_weight,
        size=(num_nodes, num_nodes),
    ).coalesce()


def row_neighbor_adjacency(edge_index, num_nodes):
    source, target = edge_index
    values = torch.ones(source.numel(), device=edge_index.device)
    degree = torch.zeros(num_nodes, device=edge_index.device)
    degree.scatter_add_(0, source, values)
    values = values / degree[source].clamp_min(1.0)
    return torch.sparse_coo_tensor(
        torch.stack([source, target]),
        values,
        (num_nodes, num_nodes),
    ).coalesce()


def gcn_adjacency(edge_index, num_nodes, normalization):
    if normalization == "symmetric":
        return normalized_adjacency(
            edge_index, num_nodes, add_self_loops=True
        )
    if normalization == "row":
        return row_neighbor_adjacency(edge_index, num_nodes)
    values = torch.ones(
        edge_index.size(1),
        dtype=torch.float32,
        device=edge_index.device,
    )
    return torch.sparse_coo_tensor(
        edge_index,
        values,
        (num_nodes, num_nodes),
    ).coalesce()


@torch.no_grad()
def hierarchical_state(embedding, num_subclusters, num_classes):
    finite_embedding = torch.nan_to_num(
        embedding, nan=0.0, posinf=1e4, neginf=-1e4
    )
    numpy_embedding = finite_embedding.detach().cpu().numpy()
    sub_labels_numpy = AgglomerativeClustering(
        n_clusters=num_subclusters,
        linkage="ward",
    ).fit_predict(numpy_embedding)
    sub_labels = torch.as_tensor(
        sub_labels_numpy, device=embedding.device, dtype=torch.long
    )
    subcenters = []
    for cluster in range(num_subclusters):
        subcenters.append(
            finite_embedding[sub_labels.eq(cluster)].mean(dim=0)
        )
    subcenters = torch.stack(subcenters)

    merged_subcluster_labels = AgglomerativeClustering(
        n_clusters=num_classes,
        linkage="ward",
    ).fit_predict(subcenters.detach().cpu().numpy())
    merged_subcluster_labels = torch.as_tensor(
        merged_subcluster_labels,
        device=embedding.device,
        dtype=torch.long,
    )
    return subcenters, merged_subcluster_labels


def forward_state(
    model,
    masked_x,
    graph_adjacency,
    neighbor_adjacency,
    observed_mask,
    num_subclusters,
    num_classes,
    residual_embedding=None,
    residual_weight=0.0,
    sample=True,
):
    initial = model.encoder(masked_x, graph_adjacency)
    if residual_embedding is not None:
        initial = initial + float(residual_weight) * residual_embedding
    subcenters, merged_labels = hierarchical_state(
        initial, num_subclusters, num_classes
    )
    assignment = soft_subcluster_assignment(initial, subcenters)
    means, variance = estimate_distributions(initial, assignment)
    completed = generative_imputation(
        initial,
        assignment,
        means,
        variance,
        observed_mask,
        sample=sample,
    )
    node_subcluster = assignment.argmax(dim=1)
    pseudo_labels = merged_labels[node_subcluster]
    refined, contrastive = model.refine(
        completed, neighbor_adjacency, pseudo_labels
    )
    return (
        initial,
        assignment,
        means,
        variance,
        completed,
        refined,
        contrastive,
    )


def set_requires_grad(module, enabled):
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


@torch.no_grad()
def build_svd_residual(
    masked_x,
    graph_adjacency,
    steps,
    embedding_dim,
    seed,
):
    smoothed = masked_x
    for _ in range(int(steps)):
        smoothed = torch.sparse.mm(graph_adjacency, smoothed)
    reduced = TruncatedSVD(
        n_components=int(embedding_dim),
        n_iter=7,
        random_state=int(seed),
    ).fit_transform(smoothed.detach().cpu().numpy())
    residual = torch.as_tensor(
        reduced,
        dtype=masked_x.dtype,
        device=masked_x.device,
    )
    return F.normalize(residual, p=2, dim=1)


@torch.no_grad()
def evaluate_state(
    model,
    masked_x,
    graph_adjacency,
    neighbor_adjacency,
    observed_mask,
    num_subclusters,
    num_classes,
    labels,
    seed,
    n_init,
    cluster_distance,
    residual_embedding,
    residual_weight,
):
    model.eval()
    initial, _, _, _, completed, refined, _ = forward_state(
        model,
        masked_x,
        graph_adjacency,
        neighbor_adjacency,
        observed_mask,
        num_subclusters,
        num_classes,
        residual_embedding=residual_embedding,
        residual_weight=residual_weight,
        sample=False,
    )
    representation_metrics = {}
    for name, representation in (
        ("initial", initial),
        ("completed_F", completed),
        ("refined_U", refined),
    ):
        representation_metrics[name], _ = evaluate_embeddings(
            representation,
            labels,
            num_classes,
            seed=seed,
            n_init=n_init,
            l2_normalize=cluster_distance == "cosine",
        )
    if residual_embedding is not None:
        representation_metrics["svd_residual"], _ = evaluate_embeddings(
            residual_embedding,
            labels,
            num_classes,
            seed=seed,
            n_init=n_init,
            l2_normalize=cluster_distance == "cosine",
        )
    return representation_metrics


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_graph_data(args.dataset)
    masked_x, missing_mask, _ = mask_node_attributes(
        data.x, args.missing_rate, args.seed
    )
    masked_x = masked_x.to(device)
    observed_mask = (~missing_mask).to(device)
    edge_index = data.edge_index.to(device)
    graph_adjacency = gcn_adjacency(
        edge_index, data.num_nodes, args.gcn_normalization
    )
    neighbor_adjacency = row_neighbor_adjacency(
        edge_index, data.num_nodes
    )
    residual_embedding = None
    if args.svd_residual_steps > 0 and args.svd_residual_weight != 0:
        residual_embedding = build_svd_residual(
            masked_x,
            graph_adjacency,
            args.svd_residual_steps,
            args.embedding_dim,
            args.seed,
        )
    target_adjacency = torch.zeros(
        (data.num_nodes, data.num_nodes), device=device
    )
    target_adjacency[edge_index[0], edge_index[1]] = 1.0

    num_subclusters = data.num_classes * args.subcluster_multiplier
    model = CGIR(
        data.num_features,
        num_subclusters,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        ean_layers=args.ean_layers,
        temperature=args.temperature,
        attention_scaling=args.attention_scaling,
    ).to(device)
    discriminator_optimizer = torch.optim.Adam(
        model.discriminator.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    discriminator_parameters = list(model.discriminator.parameters())
    generator_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("discriminator.")
    ]
    generator_optimizer = torch.optim.Adam(
        generator_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    best_epoch = None
    best_metrics = None
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()

        set_requires_grad(model.discriminator, True)
        with torch.no_grad():
            (
                _,
                assignment,
                _,
                _,
                completed,
                _,
                _,
            ) = forward_state(
                model,
                masked_x,
                graph_adjacency,
                neighbor_adjacency,
                observed_mask,
                num_subclusters,
                data.num_classes,
                residual_embedding=residual_embedding,
                residual_weight=args.svd_residual_weight,
            )
        discriminator_logits = model.discriminator(completed.detach())
        adversarial_discriminator = discriminator_loss(
            discriminator_logits, assignment.detach(), observed_mask
        )
        discriminator_optimizer.zero_grad()
        if torch.isfinite(adversarial_discriminator):
            adversarial_discriminator.backward()
            discriminator_gradients_finite = all(
                parameter.grad is None
                or bool(torch.isfinite(parameter.grad).all())
                for parameter in discriminator_parameters
            )
            if discriminator_gradients_finite:
                discriminator_optimizer.step()
            else:
                discriminator_optimizer.zero_grad(set_to_none=True)
                print(
                    f"SKIP epoch={epoch} component=discriminator "
                    "reason=nonfinite_gradient",
                    flush=True,
                )

        set_requires_grad(model.discriminator, False)
        (
            _,
            assignment,
            _,
            variance,
            completed,
            refined,
            contrastive,
        ) = forward_state(
            model,
            masked_x,
            graph_adjacency,
            neighbor_adjacency,
            observed_mask,
            num_subclusters,
            data.num_classes,
            residual_embedding=residual_embedding,
            residual_weight=args.svd_residual_weight,
        )
        subcluster = subcluster_volume_loss(variance)
        adversarial_generator = generator_adversarial_loss(
            model.discriminator(completed), assignment
        )
        graph_logits = refined @ refined.T
        if args.graph_pos_weight == "balanced":
            positive = target_adjacency.sum()
            negative_count = target_adjacency.numel() - positive
            graph = F.binary_cross_entropy_with_logits(
                graph_logits,
                target_adjacency,
                pos_weight=negative_count / positive.clamp_min(1.0),
            )
        else:
            graph = F.binary_cross_entropy_with_logits(
                graph_logits,
                target_adjacency,
            )
        loss = (
            subcluster
            + args.lambda_adversarial * adversarial_generator
            + args.lambda_contrastive * contrastive
            + args.lambda_graph * graph
        )
        generator_optimizer.zero_grad()
        if torch.isfinite(loss):
            loss.backward()
            generator_gradients_finite = all(
                parameter.grad is None
                or bool(torch.isfinite(parameter.grad).all())
                for parameter in generator_parameters
            )
            if generator_gradients_finite:
                generator_optimizer.step()
            else:
                generator_optimizer.zero_grad(set_to_none=True)
                print(
                    f"SKIP epoch={epoch} component=generator "
                    "reason=nonfinite_gradient",
                    flush=True,
                )
        else:
            print(
                f"SKIP epoch={epoch} component=generator "
                "reason=nonfinite_loss",
                flush=True,
            )
        set_requires_grad(model.discriminator, True)

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            representation_metrics = evaluate_state(
                model,
                masked_x,
                graph_adjacency,
                neighbor_adjacency,
                observed_mask,
                num_subclusters,
                data.num_classes,
                data.y.numpy(),
                args.seed,
                args.eval_n_init,
                args.cluster_distance,
                residual_embedding,
                args.svd_residual_weight,
            )
            completed_metrics = representation_metrics["completed_F"]
            if (
                best_metrics is None
                or completed_metrics["ACC"] > best_metrics["ACC"]
            ):
                best_epoch = epoch
                best_metrics = completed_metrics
                best_state = copy.deepcopy(model.state_dict())
            print(
                f"epoch={epoch:03d} loss={loss.item():.6f} "
                f"sub={subcluster.item():.3e} "
                f"adv_g={adversarial_generator.item():.6f} "
                f"adv_d={adversarial_discriminator.item():.6f} "
                f"con={contrastive.item():.6f} graph={graph.item():.6f} "
                f"F_ACC={completed_metrics['ACC']:.2f} "
                f"U_ACC={representation_metrics['refined_U']['ACC']:.2f}",
                flush=True,
            )

    final_representation_metrics = evaluate_state(
        model,
        masked_x,
        graph_adjacency,
        neighbor_adjacency,
        observed_mask,
        num_subclusters,
        data.num_classes,
        data.y.numpy(),
        args.seed,
        args.eval_n_init,
        args.cluster_distance,
        residual_embedding,
        args.svd_residual_weight,
    )
    final_metrics = final_representation_metrics["completed_F"]
    selected_representation_metrics = final_representation_metrics
    if args.checkpoint_selection == "best_acc":
        model.load_state_dict(best_state)
        selected_representation_metrics = evaluate_state(
            model,
            masked_x,
            graph_adjacency,
            neighbor_adjacency,
            observed_mask,
            num_subclusters,
            data.num_classes,
            data.y.numpy(),
            args.seed,
            args.eval_n_init,
            args.cluster_distance,
            residual_embedding,
            args.svd_residual_weight,
        )
    metrics = selected_representation_metrics["completed_F"]
    result = {
        "method": "CGIR",
        "dataset": args.dataset,
        "seed": args.seed,
        "missing_rate": args.missing_rate,
        "graph_pos_weight": args.graph_pos_weight,
        "attention_scaling": args.attention_scaling,
        "cluster_distance": args.cluster_distance,
        "gcn_normalization": args.gcn_normalization,
        "svd_residual_steps": args.svd_residual_steps,
        "svd_residual_weight": args.svd_residual_weight,
        "checkpoint_selection": args.checkpoint_selection,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "final_metrics": final_metrics,
        "final_representation_metrics": final_representation_metrics,
        "selected_representation_metrics": selected_representation_metrics,
        **metrics,
    }
    print("VISTA_METRICS " + json.dumps(result, sort_keys=True))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main(parse_args())
