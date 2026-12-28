import numpy as np
import torch
import torch.nn.functional as F


def initialize(X, num_clusters):
    num_samples = len(X)
    indices = np.random.choice(num_samples, num_clusters, replace=False)
    initial_state = X[indices]
    return initial_state


def cluster(
        X,
        num_clusters,
        distance='euclidean',
        tol=1e-4,
        n_init=20
):
    if distance == 'euclidean':
        pairwise_distance_function = pairwise_distance
    elif distance == 'cosine':
        pairwise_distance_function = pairwise_cosine
    else:
        raise NotImplementedError

    device = X.device

    X = X.float()

    dis_min = float('inf')
    initial_state_best = None
    for _ in range(n_init):
        initial_state = initialize(X, num_clusters)
        dis = pairwise_distance_function(X, initial_state).sum()
        if torch.isnan(dis):
            continue
        if dis < dis_min:
            dis_min = dis
            initial_state_best = initial_state

    if initial_state_best is None:
        initial_state_best = initialize(X, num_clusters)
    initial_state = initial_state_best
    iteration = 0
    while True:
        dis = pairwise_distance_function(X, initial_state)

        choice_cluster = torch.argmin(dis, dim=1)

        initial_state_pre = initial_state.clone()
        min_dis = torch.min(dis, dim=1).values

        for index in range(num_clusters):
            selected = torch.nonzero(choice_cluster == index, as_tuple=False).view(-1).to(device)
            if selected.numel() == 0:
                farthest = torch.argmax(min_dis).view(1)
                initial_state[index] = torch.index_select(X, 0, farthest).squeeze(0)
                min_dis[farthest] = -1
                continue

            selected_x = torch.index_select(X, 0, selected)
            initial_state[index] = selected_x.mean(dim=0)

        center_shift = torch.sum(
            torch.sqrt(
                torch.sum((initial_state - initial_state_pre) ** 2, dim=1)
            ))

        iteration = iteration + 1

        if iteration > 500:
            break
        if center_shift ** 2 < tol:
            break

    return choice_cluster.cpu().numpy()


def pairwise_distance(data1, data2):
    data2 = data2.to(data1.device)

    A = data1.unsqueeze(dim=1)
    B = data2.unsqueeze(dim=0)

    dis = (A - B) ** 2.0
    dis = dis.sum(dim=-1).squeeze()
    return dis


def pairwise_cosine(data1, data2):
    data2 = data2.to(data1.device)

    data1 = F.normalize(data1, dim=-1, p=2, eps=1e-12)
    data2 = F.normalize(data2, dim=-1, p=2, eps=1e-12)
    cosine_dis = 1 - torch.mm(data1, data2.t())
    return cosine_dis
