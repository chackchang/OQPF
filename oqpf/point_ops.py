"""Shared point-cloud operations used by the native fusion head."""

from __future__ import annotations

import torch
import torch.nn as nn


def mlp(cin: int, cout: int, hidden: int | None = None) -> nn.Sequential:
    hidden = hidden or cout
    return nn.Sequential(
        nn.Linear(cin, hidden),
        nn.GELU(),
        nn.Linear(hidden, cout),
    )


try:  # optional CUDA kNN; already a backbone dependency
    from knn_cuda import KNN as _KNN_CUDA
except ImportError:  # pragma: no cover - CPU-only test environments
    _KNN_CUDA = None

_KNN_CACHE: dict[int, object] = {}


def _knn_indices(
    xyz: torch.Tensor, query: torch.Tensor, k: int
) -> torch.Tensor:
    """k nearest neighbours of ``query`` among ``xyz``.

    ``xyz``: [B,N,3], ``query``: [B,M,3] -> [B,M,k] long indices.
    """
    k = min(k, xyz.shape[1])
    if _KNN_CUDA is not None and xyz.is_cuda:
        knn = _KNN_CACHE.get(k)
        if knn is None:
            knn = _KNN_CUDA(k=k, transpose_mode=True)
            _KNN_CACHE[k] = knn
        _, idx = knn(xyz.contiguous(), query.contiguous())
        return idx
    # Pure-torch fallback, chunked over the query set so a dense [B,M,N]
    # distance matrix never materialises for large clouds.
    chunk = 512
    if query.shape[1] <= chunk:
        dist = torch.cdist(query, xyz)
        return dist.topk(k, dim=-1, largest=False).indices
    out = []
    for start in range(0, query.shape[1], chunk):
        stop = min(start + chunk, query.shape[1])
        dist = torch.cdist(query[:, start:stop], xyz)
        out.append(dist.topk(k, dim=-1, largest=False).indices)
    return torch.cat(out, dim=1)


class PointFeaturePropagation(nn.Module):
    """kNN inverse-distance aggregation for per-point features.

    Chunked over query points so a dense cloud does not materialise an
    ``[N, k, C]`` tensor at once.
    """

    def __init__(
        self,
        channels: int,
        k: int = 8,
        hidden: int | None = None,
        chunk: int = 2048,
    ):
        super().__init__()
        self.k = k
        self.chunk = chunk
        hidden = hidden or channels
        self.mlp = nn.Sequential(
            nn.Linear(2 * channels, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, c = feat.shape
        k = min(self.k, n)
        if k <= 0:
            return feat

        if valid is not None:
            valid = valid.reshape(b, n).bool()

        outs = []
        for start in range(0, n, self.chunk):
            stop = min(start + self.chunk, n)
            q = xyz[:, start:stop]
            m = q.shape[1]
            idx = _knn_indices(xyz, q, k)  # [B,m,k]

            idx_feat = idx.unsqueeze(-1).expand(-1, -1, -1, c)
            neigh = feat.gather(
                1, idx_feat.reshape(b, m * k, c)
            ).reshape(b, m, k, c)

            idx_xyz = idx.unsqueeze(-1).expand(-1, -1, -1, 3)
            neigh_xyz = xyz.gather(
                1, idx_xyz.reshape(b, m * k, 3)
            ).reshape(b, m, k, 3)

            d2 = (neigh_xyz - q.unsqueeze(2)).pow(2).sum(-1).clamp_min(0.0)
            w = 1.0 / (d2.sqrt() + 1e-6)
            if valid is not None:
                # Invalid points may not act as neighbours of a valid point.
                idx_valid = valid.gather(1, idx.reshape(b, m * k)).reshape(
                    b, m, k
                )
                w = w * idx_valid.to(w.dtype)
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
            agg = (neigh * w.unsqueeze(-1)).sum(2)

            outs.append(self.mlp(torch.cat([feat[:, start:stop], agg], dim=-1)))
        return torch.cat(outs, dim=1)
