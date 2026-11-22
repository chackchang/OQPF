"""Pure-torch stand-ins for the pointnet2_ops kernels used by the backbone.

Only meant for CPU dry runs; the real training environment should use the
compiled pointnet2_ops package.
"""

import torch


def furthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """xyz [B,N,3] -> sampled indices [B,npoint]."""
    b, n, _ = xyz.shape
    device = xyz.device
    centroids = torch.zeros(b, npoint, dtype=torch.long, device=device)
    distance = torch.full((b, n), 1e10, dtype=xyz.dtype, device=device)
    farthest = torch.zeros(b, dtype=torch.long, device=device)
    batch = torch.arange(b, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch, farthest].view(b, 1, 3)
        dist = ((xyz - centroid) ** 2).sum(-1)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(-1)
    return centroids


def gather_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """features [B,C,N], idx [B,M] -> [B,C,M]."""
    return torch.gather(
        features, 2, idx.unsqueeze(1).expand(-1, features.shape[1], -1)
    )
