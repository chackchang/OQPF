"""CPU-only stand-in for knn_cuda (dry runs only)."""

import torch


class KNN:
    def __init__(self, k: int, transpose_mode: bool = True):
        self.k = k
        self.transpose_mode = transpose_mode

    def __call__(self, ref: torch.Tensor, query: torch.Tensor):
        """ref [B,N,3], query [B,M,3] -> (dist [B,M,k], idx [B,M,k])."""
        dist = torch.cdist(query, ref)
        values, indices = torch.topk(dist, self.k, dim=-1, largest=False)
        return values, indices
