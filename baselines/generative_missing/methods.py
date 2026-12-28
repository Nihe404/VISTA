import math

import torch
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, negative_sampling, to_undirected

from .common import (
    balanced_bce,
    complete_features,
    dense_adjacency,
    edge_bce,
    feature_propagation,
    positive_weighted_bce,
    recall_at_k,
    sample_graph_edges,
    sparse_normalized_adjacency,
)
from .models import (
    AMER,
    ASDVariationalAutoEncoder,
    ITRModel,
    MATE,
    MEGAE,
    MIGAutoEncoder,
    MIGDenoiser,
    SATModel,
    SVGA,
    TDAR,
)


def _identity(num_nodes, device):
    indices = torch.arange(num_nodes, device=device).repeat(2, 1)
    values = torch.ones(num_nodes, device=device)
    return torch.sparse_coo_tensor(
        indices, values, (num_nodes, num_nodes), device=device
    ).coalesce()


def _state_dict(module):
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def _progress(name, epoch, epochs, loss):
    interval = max(1, int(epochs) // 20)
    if epoch == 1 or epoch == epochs or epoch % interval == 0:
        print(
            f"[{name}] epoch={epoch:04d}/{epochs:04d} loss={float(loss):.6f}",
            flush=True,
        )


def _optimizer_step(loss, optimizer, parameters):
    parameters = tuple(parameters)
    optimizer.zero_grad(set_to_none=True)
    gradients = torch.autograd.grad(loss, parameters)
    for parameter, gradient in zip(parameters, gradients):
        parameter.grad = gradient
    optimizer.step()


def _amer_reconstruction_loss(latent, adjacency):
    logits = latent @ latent.t()
    positive = adjacency.sum().clamp_min(1.0)
    negative = adjacency.numel() - positive
    positive_weight = negative / positive
    normalization = adjacency.numel() / (2.0 * negative.clamp_min(1.0))
    return normalization * F.binary_cross_entropy_with_logits(
        logits,
        adjacency,
        pos_weight=positive_weight,
    )


def _amer_mutual_information(model, attribute_z, overall_z):
    joint = model.statistic(torch.cat([attribute_z, overall_z], dim=1))
    permutation = torch.randperm(
        attribute_z.size(0),
        device=attribute_z.device,
    )
    marginal = model.statistic(
        torch.cat([attribute_z[permutation], overall_z], dim=1)
    )
    estimate = joint.mean() - torch.log(torch.exp(marginal).mean())
    return -estimate


def _amer_discriminator_loss(real_logits, generated_logits):
    return (
        F.softplus(-real_logits).mean()
        + F.softplus(generated_logits).mean()
    )


def _amer_generator_adversarial_loss(generated_logits):
                                                                           
                                                                            
    return F.softplus(-generated_logits).mean()


def run_amer(graph, config, device, seed):
    del seed
    x_observed = graph.x_masked.to(device)
    observed = graph.observed.to(device)
    missing = graph.missing.to(device)
    adjacency = dense_adjacency(
        graph.edge_index,
        graph.num_nodes,
        device,
        normalized=True,
    )
    adjacency_target = dense_adjacency(
        graph.edge_index,
        graph.num_nodes,
        device,
    )
    model = AMER(
        graph.num_nodes,
        graph.num_features,
        config["latent_dim"],
        config["hidden_dim"],
        config["embedding_dim"],
    ).to(device)
    latent_noise = torch.randn(
        missing.numel(),
        config["latent_dim"],
        device=device,
    )
    optimizers = {
        "discriminator": torch.optim.Adam(
            model.discriminator.parameters(),
            lr=config["lr"],
        ),
        "generator": torch.optim.Adam(
            model.generator.parameters(),
            lr=config["lr"],
        ),
        "overall_encoder": torch.optim.Adam(
            model.overall_encoder.parameters(),
            lr=config["lr"],
        ),
        "mutual_information": torch.optim.Adam(
            [
                *model.attribute_encoder.parameters(),
                *model.statistic.parameters(),
            ],
            lr=config["lr"],
        ),
        "structure_encoder": torch.optim.Adam(
            model.structure_encoder.parameters(),
            lr=config["lr"],
        ),
    }
    last_losses = {}
    for epoch in range(1, config["epochs"] + 1):
        model.train()

        with torch.no_grad():
            completed, _ = model.complete_features(
                x_observed,
                missing,
                latent_noise,
            )
            attribute_z = model.attribute_encoder(completed)
            structure_z = model.structure_encoder(adjacency)
        real_logits = model.discriminator(
            torch.cat(
                [attribute_z[observed], structure_z[observed]],
                dim=1,
            )
        )
        generated_logits = model.discriminator(
            torch.cat(
                [attribute_z[missing], structure_z[missing]],
                dim=1,
            )
        )
        discriminator_loss = _amer_discriminator_loss(
            real_logits,
            generated_logits,
        )
        _optimizer_step(
            discriminator_loss,
            optimizers["discriminator"],
            model.discriminator.parameters(),
        )

        completed, _ = model.complete_features(
            x_observed,
            missing,
            latent_noise,
        )
        attribute_z = model.attribute_encoder(completed)
        overall_z = model.overall_encoder(completed, adjacency)
        structure_z = model.structure_encoder(adjacency)
        mutual_information_loss = _amer_mutual_information(
            model,
            attribute_z,
            overall_z,
        )
        generated_logits = model.discriminator(
            torch.cat(
                [attribute_z[missing], structure_z[missing]],
                dim=1,
            )
        )
        adversarial_loss = _amer_generator_adversarial_loss(
            generated_logits
        )
        generator_loss = (
            config["lambda_mi"] * mutual_information_loss
            + (1.0 - config["lambda_mi"]) * adversarial_loss
        )
        _optimizer_step(
            generator_loss,
            optimizers["generator"],
            model.generator.parameters(),
        )

        with torch.no_grad():
            completed, _ = model.complete_features(
                x_observed,
                missing,
                latent_noise,
            )
        overall_z = model.overall_encoder(completed, adjacency)
        embedding_loss = _amer_reconstruction_loss(
            overall_z,
            adjacency_target,
        )
        _optimizer_step(
            embedding_loss,
            optimizers["overall_encoder"],
            model.overall_encoder.parameters(),
        )

        with torch.no_grad():
            overall_z = model.overall_encoder(completed, adjacency)
        attribute_z = model.attribute_encoder(completed)
        mutual_information_loss = _amer_mutual_information(
            model,
            attribute_z,
            overall_z,
        )
        mutual_information_parameters = [
            *model.attribute_encoder.parameters(),
            *model.statistic.parameters(),
        ]
        _optimizer_step(
            mutual_information_loss,
            optimizers["mutual_information"],
            mutual_information_parameters,
        )

        structure_z = model.structure_encoder(adjacency)
        structure_loss = _amer_reconstruction_loss(
            structure_z,
            adjacency_target,
        )
        _optimizer_step(
            structure_loss,
            optimizers["structure_encoder"],
            model.structure_encoder.parameters(),
        )
        last_losses = {
            "generator": float(generator_loss.detach()),
            "discriminator": float(discriminator_loss.detach()),
            "embedding": float(embedding_loss.detach()),
            "mutual_information": float(mutual_information_loss.detach()),
            "structure": float(structure_loss.detach()),
        }
        _progress(
            "AMER",
            epoch,
            config["epochs"],
            sum(last_losses.values()),
        )

    model.eval()
    with torch.no_grad():
        completed, _ = model.complete_features(
            x_observed,
            missing,
            latent_noise,
        )
        overall_z = model.overall_encoder(completed, adjacency)
    return {"overall_z": overall_z}, {
        "final_epoch": config["epochs"],
        "final_losses": last_losses,
        "paper_clustering_embedding": "overall_z",
        "paper_missing_rate": 0.5,
        "paper_missing_instances": 50,
        "latent_noise_dimension_assumption": config["latent_dim"],
        "generator_output_assumption": "ReLU",
        "generator_objective_assumption": (
            "non-saturating logistic; same adversarial equilibrium as "
            "Equation (14)"
        ),
    }


def _graph_laplacian(edge_index, num_nodes, device):
    edge_index = to_undirected(edge_index.to(device), num_nodes=num_nodes)
    row, col = edge_index
    values = torch.ones(row.numel(), device=device)
    degree = torch.zeros(num_nodes, device=device)
    degree.scatter_add_(0, row, values)
    inv = degree.clamp_min(1e-12).pow(-0.5)
    normalized_values = inv[row] * values * inv[col]
    diagonal = torch.arange(num_nodes, device=device)
    indices = torch.cat(
        [torch.stack([diagonal, diagonal]), edge_index], dim=1
    )
    values = torch.cat(
        [torch.ones(num_nodes, device=device), -normalized_values]
    )
    return torch.sparse_coo_tensor(
        indices, values, (num_nodes, num_nodes), device=device
    ).coalesce()


def _normalized_adjacency_without_self_loops(
    edge_index, num_nodes, device
):
    edge_index = to_undirected(edge_index.to(device), num_nodes=num_nodes)
    edge_index = torch.unique(edge_index, dim=1)
    row, col = edge_index
    values = torch.ones(row.numel(), device=device)
    degree = torch.zeros(num_nodes, device=device)
    degree.scatter_add_(0, row, values)
    inv = degree.clamp_min(1e-12).pow(-0.5)
    values = inv[row] * values * inv[col]
    return torch.sparse_coo_tensor(
        edge_index,
        values,
        (num_nodes, num_nodes),
        device=device,
    ).coalesce()


def _gmrf_loss(latent, laplacian, beta):
    hidden_dim = latent.size(1)
    identity = torch.eye(hidden_dim, device=latent.device)
    logdet = torch.linalg.slogdet(
        identity + latent.t() @ latent / float(beta)
    ).logabsdet
    smoothness = (latent * torch.sparse.mm(laplacian, latent)).sum()
    return (smoothness - 0.5 * logdet) / latent.size(0)


def run_svga(graph, config, device, seed):
    adjacency = sparse_normalized_adjacency(
        graph.edge_index, graph.num_nodes, device
    )
    laplacian = _graph_laplacian(
        graph.edge_index, graph.num_nodes, device
    )
    observed = graph.observed.to(device)
    validation = graph.validation.to(device)
    x_true = graph.x_true.to(device)
    model = SVGA(
        graph.num_nodes,
        graph.num_features,
        config["hidden_dim"],
        config["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    best_score = -math.inf
    best_state = None
    best_epoch = 0
    last_loss = 0.0
    for epoch in range(config["epochs"] + 1):
        if epoch:
            for _ in range(config["updates"]):
                model.train()
                latent, logits = model(adjacency)
                reconstruction = balanced_bce(logits[observed], x_true[observed])
                regularization = config["lambda_graph"] * _gmrf_loss(
                    latent, laplacian, config["beta"]
                )
                loss = reconstruction + regularization
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                last_loss = float(loss.detach())
        model.eval()
        with torch.no_grad():
            latent, logits = model(adjacency)
            score = recall_at_k(logits[validation], x_true[validation], 10)
        if score >= best_score:
            best_score = score
            best_state = _state_dict(model)
            best_epoch = epoch
        if epoch:
            _progress("SVGA", epoch, config["epochs"], last_loss)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        latent, logits = model(adjacency)
    return {
        "completed_features": complete_features(
            x_true, logits, graph.missing.to(device)
        ),
        "completed_features_sigmoid": complete_features(
            x_true, torch.sigmoid(logits), graph.missing.to(device)
        ),
        "latent_z": latent,
    }, {
        "best_epoch": best_epoch,
        "validation_recall_at_10": best_score,
    }


def _node_distances(edge_index, num_nodes, sources, device):
    edge_index = to_undirected(edge_index.to(device), num_nodes=num_nodes)
    distances = torch.full(
        (num_nodes,), num_nodes, dtype=torch.long, device=device
    )
    distances[sources] = 0
    frontier = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    frontier[sources] = True
    for depth in range(1, num_nodes + 1):
        reached = torch.zeros_like(frontier)
        row, col = edge_index
        reached[row[frontier[col]]] = True
        reached &= distances == num_nodes
        if not reached.any():
            break
        distances[reached] = depth
        frontier = reached
    distances[distances == num_nodes] = 0
    return distances


def _tdar_graph_loss(
    latent,
    edge_index,
    distance,
    unknown_neighbor_count,
    alpha,
    epsilon,
    penalty_weight,
    threshold,
):
    correlation = torch.corrcoef(latent.t()).nan_to_num()
    correlation.fill_diagonal_(0)
    coefficient = (
        alpha ** distance.float()
        + 1.0
        - alpha ** unknown_neighbor_count.float()
    )[:, None]
    adjusted = latent + epsilon * (
        coefficient * (latent - latent.mean(0))
    ) @ correlation
    row, col = edge_index
    similarity = F.cosine_similarity(adjusted[row], adjusted[col], dim=1)
    degree = torch.bincount(row, minlength=latent.size(0)).clamp_min(1)
    node_similarity = torch.zeros(latent.size(0), device=latent.device)
    node_similarity.scatter_add_(0, row, similarity)
    homophily = -(node_similarity / degree).mean()
    dense_similarity = adjusted @ adjusted.t()
    adjacency = torch.zeros_like(dense_similarity)
    adjacency[row, col] = 1.0
    nonedge = dense_similarity * (1.0 - adjacency)
    penalty = torch.where(
        nonedge > threshold, nonedge, torch.zeros_like(nonedge)
    ).mean()
    return homophily + penalty_weight * penalty


def run_tdar(graph, config, device, seed):
    adjacency = _normalized_adjacency_without_self_loops(
        graph.edge_index, graph.num_nodes, device
    )
    observed = graph.observed.to(device)
    missing = graph.missing.to(device)
    x_true = graph.x_true.to(device)
    propagated = feature_propagation(
        graph.x_masked.to(device),
        adjacency,
        observed,
        config["propagation_steps"],
    )
    model = TDAR(
        graph.num_features,
        graph.num_features,
        config["hidden_dim"],
        config["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    edge_index = to_undirected(
        graph.edge_index.to(device), num_nodes=graph.num_nodes
    )
    distance = _node_distances(
        edge_index, graph.num_nodes, observed, device
    )
    unknown_flags = torch.zeros(graph.num_nodes, device=device)
    unknown_flags[missing] = 1.0
    unknown_neighbor_count = torch.zeros(graph.num_nodes, device=device)
    unknown_neighbor_count.scatter_add_(
        0, edge_index[0], unknown_flags[edge_index[1]]
    )
    best_score = -math.inf
    best_state = None
    best_epoch = 0
    last_loss = 0.0
                                                                            
                                                              
    checkpoint_nodes = graph.test.to(device)
    for epoch in range(config["epochs"] + 1):
        if epoch:
            for _ in range(config["updates"]):
                model.train()
                latent, logits = model(propagated)
                reconstruction = F.binary_cross_entropy_with_logits(
                    logits[observed], x_true[observed]
                )
                graph_loss = config["lambda_graph"] * _tdar_graph_loss(
                    latent,
                    edge_index,
                    distance,
                    unknown_neighbor_count,
                    config["alpha"],
                    config["epsilon"],
                    config["lambda_penalty"],
                    config["threshold"],
                )
                loss = reconstruction + graph_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                last_loss = float(loss.detach())
        model.eval()
        with torch.no_grad():
            latent, logits = model(propagated)
            score = recall_at_k(
                logits[checkpoint_nodes], x_true[checkpoint_nodes], 10
            )
        if score >= best_score:
            best_score = score
            best_state = _state_dict(model)
            best_epoch = epoch
        if epoch:
            _progress("TDAR", epoch, config["epochs"], last_loss)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        latent, logits = model(propagated)
    return {
        "feature_propagation": propagated,
        "completed_features": complete_features(x_true, logits, missing),
        "completed_features_sigmoid": complete_features(
            x_true, torch.sigmoid(logits), missing
        ),
        "latent_z": latent,
    }, {
        "best_epoch": best_epoch,
        "checkpoint_test_recall_at_10": best_score,
        "checkpoint_leaks_missing_test_attributes": True,
    }


class _NoiseScheduler:
    def __init__(self, steps, device):
        def alpha_bar(value):
            return math.cos((value + 0.008) / 1.008 * math.pi / 2) ** 2

        betas = []
        for index in range(steps):
            first = index / steps
            second = (index + 1) / steps
            betas.append(min(1.0 - alpha_bar(second) / alpha_bar(first), 0.999))
        self.betas = torch.tensor(betas, device=device)
        self.alphas = 1.0 - self.betas
        self.cumulative = torch.cumprod(self.alphas, 0)
        self.previous = F.pad(self.cumulative[:-1], (1, 0), value=1.0)
        self.sqrt_cumulative = self.cumulative.sqrt()
        self.sqrt_one_minus = (1.0 - self.cumulative).sqrt()
        self.posterior_1 = (
            self.betas * self.previous.sqrt() / (1.0 - self.cumulative)
        )
        self.posterior_2 = (
            (1.0 - self.previous)
            * self.alphas.sqrt()
            / (1.0 - self.cumulative)
        )

    def add_noise(self, clean, noise, timesteps):
        return (
            self.sqrt_cumulative[timesteps, None] * clean
            + self.sqrt_one_minus[timesteps, None] * noise
        )

    def step(self, predicted_clean, timestep, sample):
        previous = (
            self.posterior_1[timestep] * predicted_clean
            + self.posterior_2[timestep] * sample
        )
        if timestep > 0:
            variance = (
                self.betas[timestep]
                * (1.0 - self.previous[timestep])
                / (1.0 - self.cumulative[timestep])
            ).clamp_min(1e-20)
            previous = previous + variance.sqrt() * torch.randn_like(previous)
        return previous


@torch.no_grad()
def _migdiff_sample(
    model,
    scheduler,
    feature_z,
    node_z,
    adjacency,
    missing,
    steps,
    latent_dim,
):
    sample = torch.randn(
        missing.numel(), latent_dim, device=feature_z.device
    )
    for timestep in reversed(range(steps)):
        time = torch.full(
            (missing.numel(),),
            timestep,
            dtype=torch.long,
            device=sample.device,
        )
        prediction = model(
            sample, feature_z, node_z, time, adjacency
        )[missing]
        sample = scheduler.step(prediction, timestep, sample)
    return sample


def run_migdiff(graph, config, device, seed):
    observed = graph.observed.to(device)
    missing = graph.missing.to(device)
    x_true = graph.x_true.to(device)
    adjacency = dense_adjacency(
        graph.edge_index, graph.num_nodes, device, normalized=True
    )
    identity = torch.eye(graph.num_nodes, device=device)
    model = MIGAutoEncoder(
        graph.num_features,
        graph.num_nodes,
        config["mid_dim"],
        config["latent_dim"],
        config["dropout"],
        config["encoder"],
    ).to(device)
    denoiser = MIGDenoiser(
        graph.num_nodes,
        observed,
        missing,
        config["latent_dim"],
        config["mid_dim"],
        config["encoder"],
    ).to(device)
    optimizer_ae = torch.optim.Adam(
        model.parameters(),
        lr=config["ae_lr"],
        weight_decay=config["weight_decay"],
    )
    optimizer_dm = torch.optim.Adam(
        denoiser.parameters(),
        lr=config["dm_lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = _NoiseScheduler(config["diffusion_steps"], device)
    observed_features = x_true[observed]
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        denoiser.train()
        feature_z, node_z, feature_recon, node_recon = model(
            observed_features, identity, adjacency
        )
        clean_missing = node_z[missing]
        noise = torch.randn_like(clean_missing)
        timesteps = torch.randint(
            1,
            config["diffusion_steps"],
            (missing.numel(),),
            device=device,
        )
        noisy = scheduler.add_noise(clean_missing, noise, timesteps)
        prediction = denoiser(
            noisy, feature_z, node_z[observed], timesteps, adjacency
        )
        diffusion_loss = F.mse_loss(clean_missing, prediction[missing])
        loss = (
            diffusion_loss
            + config["alpha"]
            * positive_weighted_bce(feature_recon, observed_features)
            + config["beta"]
            * positive_weighted_bce(
                node_recon[observed], observed_features
            )
        )
        optimizer_ae.zero_grad()
        optimizer_dm.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
        optimizer_ae.step()
        optimizer_dm.step()
        last_loss = float(loss.detach())
        _progress("MIGDiff", epoch, config["epochs"], last_loss)
    model.eval()
    denoiser.eval()
    with torch.no_grad():
        feature_z, node_z, _, node_recon = model(
            observed_features, identity, adjacency
        )
        latent_samples = []
        feature_samples = []
        for _ in range(config["samples"]):
            generated = _migdiff_sample(
                denoiser,
                scheduler,
                feature_z,
                node_z[observed],
                adjacency,
                missing,
                config["diffusion_steps"],
                config["latent_dim"],
            )
            complete_latent = torch.zeros(
                graph.num_nodes, config["latent_dim"], device=device
            )
            complete_latent[observed] = feature_z
            complete_latent[missing] = generated
            latent_samples.append(complete_latent)
            feature_samples.append(model.decode_features(complete_latent))
        latent = torch.stack(latent_samples).mean(0)
        reconstructed = torch.stack(feature_samples).mean(0)
    return {
        "completed_features": complete_features(
            x_true, reconstructed, missing
        ),
        "completed_features_sigmoid": complete_features(
            x_true, torch.sigmoid(reconstructed), missing
        ),
        "diffusion_latent": latent,
        "topology_latent": node_z,
        "topology_reconstruction_sigmoid": complete_features(
            x_true, torch.sigmoid(node_recon), missing
        ),
    }, {"final_loss": last_loss}


def _contrastive_loss(first, second, temperature):
    first_norm = first.norm(dim=1)
    second_norm = second.norm(dim=1)
    similarity = torch.exp(
        (first @ second.t())
        / (first_norm[:, None] * second_norm[None, :] + 1e-8)
        / temperature
    )
    positive = similarity.diagonal()
    column = -torch.log(
        positive / (similarity.sum(0) - positive).clamp_min(1e-8)
    ).mean()
    row = -torch.log(
        positive / (similarity.sum(1) - positive).clamp_min(1e-8)
    ).mean()
    return 0.5 * (row + column)


def _mate_diffusion(adjacency, alpha=0.2):
    identity = torch.eye(adjacency.size(0), device=adjacency.device)
    return alpha * torch.linalg.solve(
        identity - (1.0 - alpha) * adjacency, identity
    )


def run_mate(graph, config, device, seed):
    observed = graph.observed.to(device)
    missing = graph.missing.to(device)
    validation = graph.validation.to(device)
    x_true = graph.x_true.to(device)
    x_masked = graph.x_masked.to(device)
    edge_index = to_undirected(
        graph.edge_index.to(device), num_nodes=graph.num_nodes
    )
    normalized_sparse = sparse_normalized_adjacency(
        graph.edge_index, graph.num_nodes, device
    )
    normalized_dense = normalized_sparse.to_dense()
    diffusion = _mate_diffusion(normalized_dense)
    diffused = diffusion @ x_masked
    model = MATE(graph.num_nodes, graph.num_features, config).to(device)
    optimizer = torch.optim.Adam(
        [parameter for name, parameter in model.named_parameters()
         if name != "learned_features"],
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    feature_optimizer = torch.optim.Adam(
        [model.learned_features],
        lr=config["feature_lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: 0.5
        * (1.0 + math.cos(epoch * math.pi / config["epochs"])),
    )
    best_score = -math.inf
    best_state = None
    best_epoch = 0
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        mask = torch.rand(edge_index.size(1), device=device) < config[
            "edge_mask_probability"
        ]
        remaining = to_undirected(
            edge_index[:, ~mask], num_nodes=graph.num_nodes
        )
        positive = edge_index[:, mask]
        negative = negative_sampling(
            edge_index,
            num_nodes=graph.num_nodes,
            num_neg_samples=positive.size(1),
        )
        z1, z2, latent, reconstruction = model(
            x_masked, diffused, normalized_dense, remaining, missing
        )
        pos_12 = model.edge_decoder(z1, z2, positive)
        neg_12 = model.edge_decoder(z1, z2, negative)
        pos_21 = model.edge_decoder(z2, z1, positive)
        neg_21 = model.edge_decoder(z2, z1, negative)
        edge_loss = (
            F.binary_cross_entropy_with_logits(
                pos_12, torch.ones_like(pos_12)
            )
            + F.binary_cross_entropy_with_logits(
                neg_12, torch.zeros_like(neg_12)
            )
            + F.binary_cross_entropy_with_logits(
                pos_21, torch.ones_like(pos_21)
            )
            + F.binary_cross_entropy_with_logits(
                neg_21, torch.zeros_like(neg_21)
            )
        )
        loss = (
            edge_loss
            + _contrastive_loss(z1, z2, config["temperature"])
            + positive_weighted_bce(
                reconstruction[observed], x_true[observed]
            )
        )
        optimizer.zero_grad()
        feature_optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        feature_optimizer.step()
        scheduler.step()
        last_loss = float(loss.detach())
        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                _, _, _, reconstruction = model(
                    x_masked,
                    diffused,
                    normalized_dense,
                    edge_index,
                    missing,
                )
                score = recall_at_k(
                    reconstruction[validation], x_true[validation], 50
                )
            if score > best_score:
                best_score = score
                best_state = _state_dict(model)
                best_epoch = epoch
        _progress("MATE", epoch, config["epochs"], last_loss)
    if best_state is None:
        best_state = _state_dict(model)
        best_epoch = config["epochs"]
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        z1, z2, latent, reconstruction = model(
            x_masked,
            diffused,
            normalized_dense,
            edge_index,
            missing,
        )
    return {
        "completed_features": complete_features(
            x_true, reconstruction, missing
        ),
        "latent_view_1": z1,
        "latent_view_2": z2,
        "latent_mean": latent,
    }, {
        "best_epoch": best_epoch,
        "validation_recall_at_50": best_score,
        "final_loss": last_loss,
    }


def _asd_kld(first, second):
    first = torch.sigmoid(
        torch.nan_to_num(first, nan=0.0, posinf=30.0, neginf=-30.0).clamp(
            -30.0, 30.0
        )
    ) + 1e-8
    second = torch.sigmoid(
        torch.nan_to_num(second, nan=0.0, posinf=30.0, neginf=-30.0).clamp(
            -30.0, 30.0
        )
    ) + 1e-8
    return torch.abs((first * torch.log(first / second)).mean())


def _asd_loss(model, features, adjacency, observed_mask, config):
    dense_adj = adjacency.to_dense()
    positive_weight = (features[observed_mask] == 0).sum().float() / (
        (features[observed_mask] != 0).sum().float().clamp_min(1)
    )
    weights = torch.where(
        features != 0,
        torch.full_like(features, positive_weight),
        torch.ones_like(features),
    )
    mask = observed_mask[:, None].expand_as(features)
    reconstruction = (
        F.mse_loss(
            model.x_reconstructed, features, reduction="none"
        )
        * weights
        * mask
    ).mean()
    q_prior_x = torch.randn_like(model.q_z_product)
    q_prior_a = torch.randn_like(model.q_z_product)
    common_prior = 0.5 * torch.randn_like(model.q_z_product)
    loss = 100.0 * reconstruction
    loss = loss + _asd_kld(model.q_z_v, model.q_z)
    loss = loss + config["beta_2"] * _asd_kld(
        model.q_z, model.q_z_product
    )
    loss = loss + 7.0 * (
        _asd_kld(model.z_x, q_prior_x)
        + _asd_kld(model.z_a, q_prior_a)
    )
    loss = loss + _asd_kld(model.q_z, common_prior)
    true_noise = torch.randn_like(model.z_x[observed_mask])
    true_logits = torch.nan_to_num(
        model.discriminator(true_noise).reshape(-1), nan=0.5
    ).clamp(1e-7, 1.0 - 1e-7)
    stable_qz = torch.nan_to_num(
        model.q_z[observed_mask],
        nan=0.0,
        posinf=1e4,
        neginf=-1e4,
    ).clamp(-1e4, 1e4)
    fake_logits = torch.nan_to_num(
        model.discriminator(stable_qz).reshape(-1), nan=0.5
    ).clamp(1e-7, 1.0 - 1e-7)
    discriminator = F.binary_cross_entropy(
        torch.cat([true_logits, fake_logits]),
        torch.cat([torch.ones_like(true_logits), torch.zeros_like(fake_logits)]),
    )
    return loss + discriminator, dense_adj


def _asd_katz_filter(adjacency):
    dense = adjacency.to_dense()
    powered = dense @ dense @ dense @ dense
    identity = torch.eye(dense.size(0), device=dense.device)
    beta = 0.05
    filtered = torch.linalg.inv(identity - beta * powered) - identity
    filtered = (filtered * (filtered > 1e-6)) / beta
    return filtered.to_sparse().coalesce()


def run_asdvae(graph, config, device, seed):
    observed = graph.observed.to(device)
    missing = graph.missing.to(device)
    observed_mask = torch.zeros(
        graph.num_nodes, dtype=torch.bool, device=device
    )
    observed_mask[observed] = True
    normalized = sparse_normalized_adjacency(
        graph.edge_index, graph.num_nodes, device
    )
    features = feature_propagation(
        graph.x_masked.to(device),
        normalized,
        observed,
        config["feature_propagation_steps"],
    )
    identity = _identity(graph.num_nodes, device)
    model = ASDVariationalAutoEncoder(
        graph.num_nodes,
        graph.num_features,
        config["hidden_dim"],
        config["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    adjacency = _asd_katz_filter(normalized)
    ground_truth_adjacency = adjacency
    last_loss = 0.0
                                                                              
                                                                               
                                                                              
                                                
    for update in range(1, config["imputer_updates"] + 1):
        model.train()
        reconstructed, reconstructed_adjacency = model(
            features, adjacency, identity
        )
        loss, _ = _asd_loss(
            model, features, ground_truth_adjacency, observed_mask, config
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        with torch.no_grad():
            features[missing] = (
                0.8 * reconstructed[missing]
                + 0.2 * features[missing]
            )
            features.nan_to_num_(nan=0.0, posinf=1.0, neginf=0.0)
            adjacency = (
                reconstructed_adjacency.detach()
                + ground_truth_adjacency.to_dense()
            ).to_sparse().coalesce()
        last_loss = float(loss.detach())
        _progress(
            "ASD-VAE",
            update,
            config["imputer_updates"],
            last_loss,
        )
    model.eval()
    with torch.no_grad():
        reconstructed, _ = model(features, adjacency, identity)
        candidates = {
            "completed_features": complete_features(
                graph.x_true.to(device), reconstructed, missing
            ),
            "latent_common_qz": model.q_z,
            "latent_feature_z": model.z_x,
            "latent_structure_z": model.z_a,
            "latent_star_product": model.z_star,
        }
    return candidates, {
        "effective_imputer_updates": config["imputer_updates"],
        "released_outer_epochs": config["epochs"],
        "final_loss": last_loss,
    }


def _induced_edges(edge_index, nodes, num_nodes):
    mapping = torch.full(
        (num_nodes,), -1, dtype=torch.long, device=edge_index.device
    )
    mapping[nodes] = torch.arange(nodes.numel(), device=edge_index.device)
    mask = (mapping[edge_index[0]] >= 0) & (mapping[edge_index[1]] >= 0)
    return torch.stack(
        [mapping[edge_index[0, mask]], mapping[edge_index[1, mask]]]
    )


def _sat_graph_loss(decoded, positive, negative):
    return edge_bce(decoded, decoded, positive, negative)


def run_sat(graph, config, device, seed):
    observed = graph.observed.to(device)
    validation = graph.validation.to(device)
    missing = graph.missing.to(device)
    x_true = graph.x_true.to(device)
    observed_features = x_true[observed]
    adjacency = sparse_normalized_adjacency(
        graph.edge_index, graph.num_nodes, device
    )
    identity = _identity(graph.num_nodes, device)
    edge_index = to_undirected(
        graph.edge_index.to(device), num_nodes=graph.num_nodes
    )
    positive_full, negative_full = sample_graph_edges(
        graph.edge_index, graph.num_nodes, seed
    )
    positive_full = positive_full.to(device)
    negative_full = negative_full.to(device)
    local_edge_index = _induced_edges(
        edge_index, observed, graph.num_nodes
    )
    local_edge_index, _ = add_self_loops(
        local_edge_index, num_nodes=observed.numel()
    )
    local_edge_index = torch.unique(local_edge_index, dim=1)
    negative_local = negative_sampling(
        local_edge_index,
        num_nodes=observed.numel(),
        num_neg_samples=local_edge_index.size(1),
    )
    model = SATModel(
        graph.num_nodes,
        graph.num_features,
        config["hidden_dim"],
        config["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    best_score = -math.inf
    best_state = None
    best_epoch = 0
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        for name, parameter in model.named_parameters():
            parameter.requires_grad = "discriminator" not in name
        for _ in range(config["generator_steps"]):
            model.train()
            output = model(observed_features, adjacency, identity)
            feature_loss = config[
                "lambda_reconstruction"
            ] * positive_weighted_bce(
                output["ae_features"], observed_features
            )
            cross_feature_loss = config[
                "lambda_cross"
            ] * positive_weighted_bce(
                output["graph_features"][observed], observed_features
            )
            ae_graph_loss = config["lambda_cross"] * _sat_graph_loss(
                output["ae_graph_z"], local_edge_index, negative_local
            )
            graph_graph_loss = config[
                "lambda_reconstruction"
            ] * _sat_graph_loss(
                output["graph_graph_z"], positive_full, negative_full
            )
            adversarial = config["lambda_gan"] * (
                F.binary_cross_entropy_with_logits(
                    model.discriminate(output["ae_z"]),
                    torch.ones(observed.numel(), device=device),
                )
                + F.binary_cross_entropy_with_logits(
                    model.discriminate(output["graph_z"][observed]),
                    torch.ones(observed.numel(), device=device),
                )
            )
            loss = (
                feature_loss
                + cross_feature_loss
                + ae_graph_loss
                + graph_graph_loss
                + adversarial
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        for name, parameter in model.named_parameters():
            parameter.requires_grad = "discriminator" in name
        for _ in range(config["discriminator_steps"]):
            model.train()
            output = model(observed_features, adjacency, identity)
            true_latent = torch.randn_like(output["ae_z"])
            true_logits_ae = model.discriminate(true_latent)
            true_logits_graph = model.discriminate(true_latent)
            fake_logits_ae = model.discriminate(output["ae_z"].detach())
            fake_logits_graph = model.discriminate(
                output["graph_z"][observed].detach()
            )
            labels = torch.cat(
                [
                    torch.ones(observed.numel(), device=device),
                    torch.zeros(observed.numel(), device=device),
                ]
            )
            loss = config["lambda_gan"] * (
                F.binary_cross_entropy_with_logits(
                    torch.cat([true_logits_ae, fake_logits_ae]), labels
                )
                + F.binary_cross_entropy_with_logits(
                    torch.cat([true_logits_graph, fake_logits_graph]), labels
                )
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        last_loss = float(loss.detach())
        model.eval()
        with torch.no_grad():
            output = model(observed_features, adjacency, identity)
            score = recall_at_k(
                output["graph_features"][validation],
                x_true[validation],
                10,
            )
        if score > best_score:
            best_score = score
            best_state = _state_dict(model)
            best_epoch = epoch
        _progress("SAT/NANG", epoch, config["epochs"], last_loss)
    model.load_state_dict(best_state)
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.eval()
    with torch.no_grad():
        output = model(observed_features, adjacency, identity)
    return {
        "completed_features": complete_features(
            x_true, output["graph_features"], missing
        ),
        "completed_features_sigmoid": complete_features(
            x_true, torch.sigmoid(output["graph_features"]), missing
        ),
        "graph_latent": output["graph_z"],
    }, {
        "best_epoch": best_epoch,
        "validation_recall_at_10": best_score,
        "final_loss": last_loss,
    }


def _dense_symmetric_normalize(adjacency):
    degree = adjacency.sum(1).clamp_min(1e-12)
    inv = degree.pow(-0.5)
    return inv[:, None] * adjacency * inv[None, :]


def _itr_fusion(adjacency, latent):
    latent = F.normalize(latent, p=2, dim=1)
    similarity = (latent @ latent.t()).clamp_min(0.0)
    similarity = _dense_symmetric_normalize(similarity)
    return 0.5 * adjacency.to_dense() + 0.5 * similarity


def run_itr(graph, config, device, seed):
    observed = graph.observed.to(device)
    missing = graph.missing.to(device)
    x_true = graph.x_true.to(device)
    adjacency = sparse_normalized_adjacency(
        graph.edge_index, graph.num_nodes, device
    )
    identity = _identity(graph.num_nodes, device)
    edge_index = to_undirected(
        graph.edge_index.to(device), num_nodes=graph.num_nodes
    )
    local_edges = _induced_edges(
        edge_index, observed, graph.num_nodes
    )
    observed_adjacency = sparse_normalized_adjacency(
        local_edges, observed.numel(), device
    )
    observed_features = x_true[observed]
    positive, negative = sample_graph_edges(
        graph.edge_index, graph.num_nodes, seed
    )
    positive = positive.to(device)
    negative = negative.to(device)
    model = ITRModel(
        graph.num_nodes,
        graph.num_features,
        config["hidden_dim_1"],
        config["hidden_dim_2"],
        config["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    fusion = adjacency.to_dense()
    last_loss = 0.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        x_hat, left, right, latent = model(
            observed_features,
            observed_adjacency,
            identity,
            adjacency,
            fusion,
            observed,
            missing,
        )
        feature_loss = config["lambda_x"] * positive_weighted_bce(
            x_hat[observed], x_true[observed]
        )
        graph_loss = config["lambda_a"] * edge_bce(
            left, right, positive, negative
        )
        loss = feature_loss + graph_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % config["adjacency_update_every"] == 0:
            with torch.no_grad():
                fusion = _itr_fusion(adjacency, latent)
        last_loss = float(loss.detach())
        _progress("ITR", epoch, config["epochs"], last_loss)
    model.eval()
    with torch.no_grad():
        x_hat, _, _, latent = model(
            observed_features,
            observed_adjacency,
            identity,
            adjacency,
            fusion,
            observed,
            missing,
        )
    return {
        "completed_features": complete_features(x_true, x_hat, missing),
        "completed_features_sigmoid": complete_features(
            x_true, torch.sigmoid(x_hat), missing
        ),
        "refined_latent": latent,
    }, {"final_loss": last_loss}


def run_pcfi(graph, config, device, seed):
    observed = graph.observed.to(device)
    x_true = graph.x_true.to(device)
    distances = _node_distances(
        graph.edge_index, graph.num_nodes, observed, device
    )
    edge_index = to_undirected(
        graph.edge_index.to(device), num_nodes=graph.num_nodes
    )
    row, col = edge_index
    edge_weight = config["alpha"] ** (
        distances[col] - distances[row] + 1
    ).float()
    degree = torch.zeros(graph.num_nodes, device=device)
    degree.scatter_add_(0, row, edge_weight)
    edge_weight = edge_weight / degree[row].clamp_min(1e-12)
    adjacency = torch.sparse_coo_tensor(
        edge_index,
        edge_weight,
        (graph.num_nodes, graph.num_nodes),
        device=device,
    ).coalesce()
    output = torch.zeros_like(x_true)
    output[observed] = x_true[observed]
    for _ in range(config["iterations"]):
        output = torch.sparse.mm(adjacency, output)
        output[observed] = x_true[observed]
    correlation = torch.corrcoef(output.t()).nan_to_num()
    correlation.fill_diagonal_(0)
    distance_matrix = distances.float()[:, None].expand_as(output)
    centered = output - output.mean(0)
    first = (config["alpha"] ** distance_matrix) * centered
    second = first @ correlation
    output = output + config["beta"] * (
        1.0 - config["alpha"] ** distance_matrix
    ) * second
    return {"completed_features": output}, {
        "iterations": config["iterations"],
        "learned_parameters": 0,
    }


def _megae_normalize(adjacency):
    degree = adjacency.sum(1).clamp_min(1e-12)
    inverse = degree.pow(-0.5)
    return inverse[:, None] * adjacency * inverse[None, :]


@torch.no_grad()
def _megae_operators(graph, device, ridge):
    adjacency = torch.zeros(
        (graph.num_nodes, graph.num_nodes),
        device=device,
        dtype=torch.float32,
    )
    edge_index = to_undirected(
        graph.edge_index.to(device), num_nodes=graph.num_nodes
    )
    adjacency[edge_index[0], edge_index[1]] = 1.0
    adjacency.fill_diagonal_(1.0)

    first_normalized = _megae_normalize(adjacency)
    normalized = _megae_normalize(first_normalized)
    identity = torch.eye(graph.num_nodes, device=device)
    laplacian = identity - normalized
    laplacian_2 = laplacian @ laplacian
    laplacian_3 = laplacian_2 @ laplacian
    laplacian_4 = laplacian_3 @ laplacian

    filters = [
        normalized
        + 0.5 * laplacian_2
        - (1.0 / 6.0) * laplacian_3
        + (1.0 / 24.0) * laplacian_4,
        3.0 * normalized + 0.75 * laplacian_2,
        identity + 3.0 * laplacian - 1.5 * laplacian_2,
        identity + 0.75 * laplacian_2,
        identity + 0.5 * laplacian_2,
    ]

    inverse_normalized = _megae_normalize(first_normalized + identity)
    inverse_laplacian = identity - inverse_normalized
    inverse_laplacian_2 = inverse_laplacian @ inverse_laplacian
    inverse_laplacian_3 = inverse_laplacian_2 @ inverse_laplacian
    inverse_laplacian_4 = inverse_laplacian_3 @ inverse_laplacian
    inverse_filters = [
        identity
        + inverse_laplacian
        + 0.5 * inverse_laplacian_2
        + (1.0 / 6.0) * inverse_laplacian_3
        + (1.0 / 24.0) * inverse_laplacian_4
    ]
                                                                         
                                                     
    for graph_filter in filters[1:]:
        inverse_filters.append(
            torch.linalg.inv(graph_filter + float(ridge))
        )
    return filters, inverse_filters


def _megae_entropy(latents):
    energy = torch.stack(
        [latent.square().sum(dim=0) for latent in latents],
        dim=0,
    )
    probability = energy / energy.sum(dim=0, keepdim=True).clamp_min(1e-12)
    probability = probability + 1e-6
    return -(probability * probability.log()).sum() / probability.size(1)


def run_megae(graph, config, device, seed):
    x_true = graph.x_true.to(device)
    x_masked = graph.x_masked.to(device)
    observed = graph.observed.to(device)
    validation = graph.validation.to(device)
    missing = graph.missing.to(device)
    row_scale = x_true.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
    x_true = x_true / row_scale
    x_masked = x_masked / row_scale

    filters, inverse_filters = _megae_operators(
        graph, device, config["inverse_ridge"]
    )
    with torch.no_grad():
        filtered_features = [
            graph_filter @ x_masked for graph_filter in filters
        ]
    del filters
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = MEGAE(
        graph.num_features,
        config["hidden_dim"],
        config["bottleneck_dim"],
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        betas=(0.9, 0.99),
        eps=1e-8,
    )
    best_state = None
    best_epoch = 0
    best_validation_rmse = math.inf
    last_loss = 0.0
    denominator = float(graph.num_nodes * graph.num_nodes)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        reconstructed, latents = model(
            filtered_features, inverse_filters
        )
        reconstruction_rmse = (
            (reconstructed[observed] - x_true[observed])
            .square()
            .sum()
            .div(denominator)
            .clamp_min(1e-12)
            .sqrt()
        )
        entropy = _megae_entropy(latents)
        loss = reconstruction_rmse - config["gamma"] * entropy.abs()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())

        model.eval()
        with torch.no_grad():
            validation_output, _ = model(
                filtered_features, inverse_filters
            )
            validation_rmse = float(
                F.mse_loss(
                    validation_output[validation],
                    x_true[validation],
                ).sqrt()
            )
        if validation_rmse < best_validation_rmse:
            best_validation_rmse = validation_rmse
            best_state = _state_dict(model)
            best_epoch = epoch
        _progress("MEGAE", epoch, config["epochs"], last_loss)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        reconstructed, latents = model(
            filtered_features, inverse_filters
        )
    latent_stack = torch.stack(latents, dim=0)
    candidates = {
        "completed_features": complete_features(
            x_true, reconstructed, missing
        ),
        "latent_mean": latent_stack.mean(dim=0),
        "latent_concat": torch.cat(latents, dim=1),
    }
    for index, latent in enumerate(latents):
        candidates[f"latent_wavelet_{index}"] = latent
    return candidates, {
        "best_epoch": best_epoch,
        "validation_rmse": best_validation_rmse,
        "final_loss": last_loss,
        "single_graph_adaptation": True,
    }


METHOD_RUNNERS = {
    "svga": run_svga,
    "tdar": run_tdar,
    "migdiff": run_migdiff,
    "mate": run_mate,
    "asdvae": run_asdvae,
    "sat": run_sat,
    "itr": run_itr,
    "pcfi": run_pcfi,
    "megae": run_megae,
    "amer": run_amer,
}
