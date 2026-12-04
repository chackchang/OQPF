"""Shared-feature VAE for OQ-PF.

The structure follows the shared/private multimodal VAE of Martens & Yau
(https://github.com/kasparmartens/shared-private-multimodalVAE):

* each modality owns its own encoder and decoder;
* the encoder produces a Gaussian posterior;
* the decoder reconstructs that modality's feature from the posterior mean.

In OQ-PF the VAE acts on the *shared* feature only. Private features stay
deterministic in `native_fusion.py` and are never passed through a VAE, matching the
method's shared/private split.

The image posterior predicts a diagonal variance, following the reference
parameterization ``Normal(mu, softplus(log_sigma))``. The point posterior
predicts the mean only; its scalar variance is set by the quality predicted
from the projected point feature, ``softplus(a*s_hat+b)``.

Encoder and decoder follow the reference's two-layer MLP:

    encoder: Linear(d, hidden) -> LeakyReLU -> Linear(hidden, 2*latent)
    decoder: Linear(latent, hidden) -> LeakyReLU -> Linear(hidden, d)

with ``hidden=128`` by default. The point posterior encoder outputs ``latent``
instead of ``2*latent`` because its variance comes from quality.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(cin: int, cout: int, hidden: int = 128) -> nn.Sequential:
    """Two-layer MLP with LeakyReLU, matching the reference VAE builders."""
    return nn.Sequential(
        nn.Linear(cin, hidden),
        nn.LeakyReLU(),
        nn.Linear(hidden, cout),
    )


class SharedVAE(nn.Module):
    """Encoder + decoder for one modality's shared feature.

    Parameters
    ----------
    dim : int
        Shared-feature width ``d``.
    latent : int
        Latent width ``m``.
    variance : {"free", "quality"}
        ``"free"`` predicts a diagonal variance like the reference VAE.
        ``"quality"`` predicts the mean only and takes the scalar variance from
        the predicted quality score.
    hidden : int
        Width of the two-layer encoder/decoder MLPs (reference default: 128).
    """

    def __init__(
        self, dim: int, latent: int, variance: str = "free", hidden: int = 128
    ):
        super().__init__()
        if variance not in ("free", "quality"):
            raise ValueError(f"variance must be 'free' or 'quality', got {variance}")
        self.variance = variance
        self.latent = latent
        self.hidden = hidden
        # Analysis tools may evaluate an archived checkpoint with the exact
        # variance formula it was trained with (softplus(a*s+b), no slope
        # floor).  Training and normal inference keep the new formula.
        self.legacy_variance = False

        if variance == "free":
            # Encoder output split into mu and log_sigma, as in the reference.
            self.encoder = mlp(dim, 2 * latent, hidden)
        else:
            # Mean-only encoder; variance is quality-derived.
            self.encoder = mlp(dim, latent, hidden)
            self.quality_head = mlp(dim, 1, hidden)
            # Explicit point-presence indicator.  Without it a token with no
            # own points has x_pt == 0 and collapses to a constant s_hat.
            # The last layer is zero-initialised so archived checkpoints that
            # predate this branch load and behave exactly as before.
            self.presence_head = nn.Sequential(
                nn.Linear(2, hidden),
                nn.LeakyReLU(),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(self.presence_head[-1].weight)
            nn.init.zeros_(self.presence_head[-1].bias)
            # Slope lower bound: softplus(var_scale) + 2 >= 2, so the quality
            # score cannot flatten the variance curve by shrinking the slope.
            self.var_scale = nn.Parameter(torch.tensor(-2.0))
            self.var_bias = nn.Parameter(torch.tensor(-1.5))

        self.rec_head = mlp(latent, dim, hidden)

    def encode(
        self,
        shared: torch.Tensor,
        quality_feature: torch.Tensor | None = None,
        quality_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return ``(mu, sigma, s_hat)``.

        ``s_hat`` is None for the free-variance modality.  ``quality_bias``
        is an additive presence/statistics term mixed into the quality score.
        """
        if self.variance == "free":
            out = self.encoder(shared)
            mu, log_sigma = torch.split(out, self.latent, dim=-1)
            return mu, F.softplus(log_sigma), None

        if quality_feature is None:
            raise ValueError("quality-feature modality needs `quality_feature`")
        mu = self.encoder(shared)
        s_hat = self.quality_head(quality_feature)
        if quality_bias is not None:
            s_hat = s_hat + quality_bias
        if self.legacy_variance:
            sigma = F.softplus(self.var_scale * s_hat + self.var_bias)
        else:
            # slope >= 2.0: the quality score can widen the variance but never
            # collapse the curve to a constant.
            scale = F.softplus(self.var_scale) + 2.0
            sigma = F.softplus(scale * s_hat + self.var_bias)
        return mu, sigma, s_hat

    def reconstruct(self, mu: torch.Tensor) -> torch.Tensor:
        return self.rec_head(mu)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor, sigma: torch.Tensor, sample: bool = True
    ) -> torch.Tensor:
        if not sample:
            return mu
        return mu + sigma.sqrt() * torch.randn_like(sigma)

    @staticmethod
    def kl(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """KL to the standard normal prior, averaged over the batch."""
        return 0.5 * (sigma + mu.pow(2) - sigma.log() - 1.0).sum(-1).mean()


class SharedPrivateVAE(nn.Module):
    """Two per-modality shared-feature VAEs.

    The private stream is deliberately not part of this module: it is
    deterministic and lives in `native_fusion.py`.
    """

    def __init__(
        self, dim: int, latent: int, hidden: int = 128,
        num_classes: int = 4,
    ):
        super().__init__()
        self.latent = int(latent)
        self.num_classes = int(num_classes)
        self.image = SharedVAE(dim, latent, variance="free", hidden=hidden)
        self.point = SharedVAE(dim, latent, variance="quality", hidden=hidden)
        self.proto_mu = nn.Parameter(
            torch.empty(self.num_classes, self.latent)
        )
        nn.init.orthogonal_(self.proto_mu, gain=2.0)
        self.proto_logvar = nn.Parameter(
            torch.zeros(self.num_classes, self.latent)
        )

    def proto_var(self) -> torch.Tensor:
        return self.proto_logvar.clamp(-4.0, 2.0).exp()

    def query_prototypes(
        self, mu: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        """Soft class-prototype assignment for each token distribution."""
        if sigma.shape[-1] == 1:
            sigma = sigma.expand_as(mu)
        var = self.proto_var().to(device=mu.device, dtype=mu.dtype)
        proto = self.proto_mu.to(mu.dtype)
        for _ in range(mu.dim() - 1):
            proto = proto.unsqueeze(0)
            var = var.unsqueeze(0)
        diff = mu.unsqueeze(mu.dim() - 1) - proto
        score = -0.5 * (
            (diff.pow(2) + sigma.unsqueeze(sigma.dim() - 1))
            / var
        ).sum(-1)
        return F.softmax(score / (self.latent ** 0.5), dim=-1)

    def forward(
        self,
        S_I: torch.Tensor,
        S_P: torch.Tensor,
        x_pt: torch.Tensor,
        has_point: torch.Tensor | None = None,
        has_point_ctx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode both shared features and reconstruct them from their means.

        ``x_pt`` is the projected point feature used to predict the quality
        score; the point variance is derived from it.  ``has_point`` and
        ``has_point_ctx`` give the quality head an explicit signal for empty
        or context-only tokens (where ``x_pt`` is zero).
        """
        quality_bias = None
        if has_point is not None and has_point_ctx is not None:
            presence = torch.stack(
                [has_point.float(), has_point_ctx.float()], dim=-1
            )
            quality_bias = self.point.presence_head(presence)
        mu_I, Sigma_I, _ = self.image.encode(S_I)
        mu_P, varsigma_P, s_hat = self.point.encode(
            S_P, quality_feature=x_pt, quality_bias=quality_bias
        )
        return {
            "mu_I": mu_I,
            "Sigma_I": Sigma_I,
            "mu_P": mu_P,
            "varsigma_P": varsigma_P,
            "s_hat": s_hat,
            "rec_I": self.image.reconstruct(mu_I),
            "rec_P": self.point.reconstruct(mu_P),
            "proto_mu": self.proto_mu,
            "proto_var": self.proto_var(),
        }
