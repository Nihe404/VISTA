import numpy as np
import torch
from sklearn.cluster import KMeans


def cluster(embedding, num_clusters, seed, n_init):
    if isinstance(embedding, torch.Tensor):
        embedding = embedding.detach().cpu().numpy()
    return KMeans(
        n_clusters=int(num_clusters),
        n_init=int(n_init),
        random_state=int(seed),
    ).fit_predict(np.asarray(embedding))
