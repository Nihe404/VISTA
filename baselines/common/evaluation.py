import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.metrics.cluster import normalized_mutual_info_score


def clustering_metrics(y_true, y_pred):
                                                                       
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.size != y_pred.size:
        raise ValueError("Prediction and label sizes differ")

    num_classes = max(int(y_pred.max()), int(y_true.max())) + 1
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (y_pred, y_true), 1)
    row_ind, col_ind = linear_sum_assignment(confusion.max() - confusion)

    accuracy = sum(confusion[i, j] for i, j in zip(row_ind, col_ind)) / y_true.size
    assignment = dict(zip(row_ind.tolist(), col_ind.tolist()))
    aligned = np.array([assignment.get(int(label), -1) for label in y_pred])

    return {
        "ACC": 100.0 * float(accuracy),
        "NMI": 100.0 * float(
            normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic")
        ),
        "ARI": 100.0 * float(adjusted_rand_score(y_true, y_pred)),
        "F1": 100.0 * float(f1_score(y_true, aligned, average="macro")),
    }


def evaluate_embeddings(
    embeddings,
    labels,
    num_classes,
    seed=0,
    n_init=20,
    l2_normalize=False,
    backend="sklearn",
    max_iter=300,
):
    if backend not in {"sklearn", "torch", "triton"}:
        raise ValueError(f"Unsupported KMeans backend: {backend}")

    if backend in {"torch", "triton"}:
        if not torch.cuda.is_available():
            raise RuntimeError(f"{backend} KMeans requires an available CUDA device")
        from pyagc.clusters import KMeansClusterHead

        if isinstance(embeddings, torch.Tensor):
            tensor = embeddings.detach()
        else:
            tensor = torch.as_tensor(np.asarray(embeddings))
        tensor = tensor.to(device="cuda", dtype=torch.float32)
        if l2_normalize:
            tensor = torch.nn.functional.normalize(tensor, p=2, dim=1)
        clusterer = KMeansClusterHead(
            n_clusters=int(num_classes),
            backend=backend,
            n_init=int(n_init),
            max_iter=int(max_iter),
            random_state=int(seed),
        )
        predictions = clusterer.fit_predict(tensor).cpu().numpy()
        return clustering_metrics(labels, predictions), predictions

    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu()
        if l2_normalize:
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        embeddings = embeddings.numpy()
    else:
        embeddings = np.asarray(embeddings)
        if l2_normalize:
            norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norm, 1e-12)

    predictions = KMeans(
        n_clusters=int(num_classes),
        n_init=int(n_init),
        max_iter=int(max_iter),
        random_state=int(seed),
    ).fit_predict(embeddings)
    return clustering_metrics(labels, predictions), predictions
