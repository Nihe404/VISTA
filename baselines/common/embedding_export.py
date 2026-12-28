                                                                              

from contextlib import contextmanager
import hashlib
from pathlib import Path

import numpy as np
import torch


def save_embedding(path, embedding, labels, missing_mask, **metadata):
    points = torch.as_tensor(embedding).detach().cpu().clone()
    labels = torch.as_tensor(labels).detach().cpu().long().clone()
    missing_mask = torch.as_tensor(missing_mask).detach().cpu().bool().clone()
    if points.ndim != 2 or points.shape[0] != labels.numel():
        raise ValueError("Embedding rows must match labels")
    if missing_mask.shape != labels.shape or not torch.isfinite(points).all():
        raise ValueError("Invalid mask shape or non-finite embedding")
    payload = dict(
        **metadata,
        embedding=points,
        labels=labels,
        missing_mask=missing_mask,
        node_ids=torch.arange(labels.numel()),
        mask_sha256=hashlib.sha256(missing_mask.numpy().tobytes()).hexdigest(),
        schema_version=1,
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp.pt')
    torch.save(payload, temporary)
    temporary.replace(target)


@contextmanager
def capture_spectral_kmeans():
                                                                            

                                                                           
                                                                               
       
    from sklearn.cluster import _spectral

    original = _spectral.k_means
    captured = {}

    def recording_kmeans(x, *args, **kwargs):
        captured['embedding'] = np.array(x, copy=True)
        return original(x, *args, **kwargs)

    _spectral.k_means = recording_kmeans
    try:
        yield captured
    finally:
        _spectral.k_means = original
