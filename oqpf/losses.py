"""OQ-PF losses for the M3DM-aligned patch features.

L_seg, L_cal, L_KL, L_quality, L_priv, L_align.

``L_cal`` is the shared-feature reconstruction term, computed separately for the
two modality-specific mapping heads. Each head decodes its own VAE posterior
mean back to its input shared feature:
``||S_I - Dec_I(mu_I)||^2`` and ``||S_P - Dec_P(mu_P)||^2``. This checks that
each VAE projection still maps back to a valid shared feature. There is no
separate ``L_RE`` term (the two would be identical).

The observed quality ``s_P`` only supervises the predicted ``s_hat`` through
``L_quality``. The point variance is derived from ``s_hat``, so no loss uses the
observation to constrain the variance directly.

Label filtering
---------------
The training spec keeps only the annotated foreground region (``label >= 1``;
the class ids themselves come from ``configs/classes.yaml``).  ``valid_img`` /
``valid_pt`` mask the segmentation losses, and
``valid_patch`` weights every per-patch auxiliary loss.  A fully ignored patch
therefore contributes nothing to any term.  When the masks are ``None`` the
original behaviour is preserved (background is supervised as class ``0``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int | None = None,
) -> torch.Tensor:
    """Dice for logits [B, C, ...] and target [B, ...].

    When ``ignore_index`` is given, positions with that label are removed from
    both the numerator and the denominator.
    """
    c = logits.shape[1]
    probs = logits.softmax(1)

    if ignore_index is None:
        probs = probs.flatten(2)
        tgt = F.one_hot(target.flatten(1), c).permute(0, 2, 1).float()
        inter = (probs * tgt).sum(-1)
        union = probs.sum(-1) + tgt.sum(-1)
        return (1.0 - (2.0 * inter + 1.0) / (union + 1.0)).mean()

    if probs.dim() == 4:
        probs = probs.permute(0, 2, 3, 1)          # [B,H,W,C]
    else:
        probs = probs.permute(0, 2, 1)             # [B,N,C]
    losses = []
    for b in range(logits.shape[0]):
        valid = target[b].reshape(-1) != ignore_index
        if not bool(valid.any()):
            continue
        p = probs[b].reshape(-1, c)[valid]
        t = target[b].reshape(-1)[valid]
        onehot = F.one_hot(t, c).float()
        inter = (p * onehot).sum(0)
        union = p.sum(0) + onehot.sum(0)
        losses.append((1.0 - (2.0 * inter + 1.0) / (union + 1.0)).mean())
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def _patch_weights(valid_patch: torch.Tensor | None) -> torch.Tensor | None:
    if valid_patch is None:
        return None
    if valid_patch.dim() == 4:
        valid_patch = valid_patch.flatten(1)
    w = valid_patch.float()
    return w / w.sum(dim=1, keepdim=True).clamp_min(1.0)


def _reduce_patches(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    """Reduce ``[B,N,...]`` to a scalar, optionally weighting patches."""
    while x.dim() > 2:
        x = x.mean(-1)
    if w is None:
        return x.mean()
    return (x * w).sum() / x.shape[0]


def _select_valid(t: torch.Tensor, valid_patch: torch.Tensor | None) -> torch.Tensor:
    """Flatten ``[B,N,...]`` and keep patches with a non-zero weight."""
    if valid_patch is None:
        return t
    keep = valid_patch.flatten(1) if valid_patch.dim() == 4 else valid_patch
    keep = keep.bool().reshape(-1)
    return t.reshape(-1, *t.shape[2:])[keep]


class OQPFLoss(nn.Module):
    def __init__(
        self,
        w_seg: float = 1.0,
        w_cal: float = 1.0,
        w_kl: float = 0.01,
        w_quality: float = 1.0,
        w_priv: float = 1e-3,
        w_align: float = 0.02,
    ):
        super().__init__()
        self.w_seg = w_seg
        self.w_cal = w_cal
        self.w_kl = w_kl
        self.w_quality = w_quality
        self.w_priv = w_priv
        self.w_align = w_align

    def forward(
        self,
        out: dict[str, torch.Tensor],
        img_labels: torch.Tensor,
        pt_labels: torch.Tensor,
        valid_img: torch.Tensor | None = None,
        valid_pt: torch.Tensor | None = None,
        valid_patch: torch.Tensor | None = None,
        ignore_index: int = 255,
    ) -> dict[str, torch.Tensor]:
        # ------------------------------------------------------------------ #
        # segmentation (annotated region only)
        # ------------------------------------------------------------------ #
        if valid_img is not None:
            if valid_img.dim() == 4:
                valid_img = valid_img.squeeze(1)
            img_target = img_labels.clone()
            img_target[~valid_img.bool()] = ignore_index
        else:
            img_target = img_labels

        if valid_pt is not None:
            if valid_pt.dim() == 3:
                valid_pt = valid_pt.squeeze(1)
            pt_target = pt_labels.clone()
            pt_target[~valid_pt.bool()] = ignore_index
        else:
            pt_target = pt_labels

        def _safe_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            # A sample with no annotated pixel/point would make CE return NaN.
            if not bool((target != ignore_index).any()):
                return logits.sum() * 0.0
            return F.cross_entropy(
                logits, target, ignore_index=ignore_index
            )

        loss_img_ce = _safe_ce(out["img_logits"], img_target)
        loss_pt_ce = _safe_ce(out["pt_logits"].transpose(1, 2), pt_target)
        loss_img_dice = dice_loss(
            out["img_logits"], img_target, ignore_index=ignore_index
        )
        loss_pt_dice = dice_loss(
            out["pt_logits"].transpose(1, 2), pt_target, ignore_index=ignore_index
        )
        loss_seg = 0.5 * (loss_img_ce + loss_pt_ce) + 0.5 * (
            loss_img_dice + loss_pt_dice
        )

        w = _patch_weights(valid_patch)

        # Shared-feature reconstruction after the VAE projection.
        cal_img = (out["rec_I"] - out["S_I"].detach()).pow(2).mean(-1)
        cal_pt = (out["rec_P"] - out["S_P"].detach()).pow(2).mean(-1)
        loss_cal = _reduce_patches(cal_img, w) + _reduce_patches(cal_pt, w)

        # KL to the common prior.
        kl_I = 0.5 * (
            out["Sigma_I"] + out["mu_I"].pow(2) - out["Sigma_I"].log() - 1.0
        ).sum(-1)
        kl_P = 0.5 * (
            out["varsigma_P"]
            + out["mu_P"].pow(2)
            - out["varsigma_P"].log()
            - 1.0
        ).sum(-1)
        loss_kl = _reduce_patches(kl_I, w) + _reduce_patches(kl_P, w)

        # quality prediction (per patch)
        loss_quality = _reduce_patches(
            (out["s_hat"] - out["s_P"]).pow(2).squeeze(-1), w
        )

        # private decorrelation / alignment: only over kept patches
        def _flatten_patches(t: torch.Tensor) -> torch.Tensor:
            # [B,N,d] -> [B*N,d]; [K,d] stays [K,d]
            return t.reshape(-1, t.shape[-1]) if t.dim() == 3 else t

        S_I = _flatten_patches(_select_valid(out["S_I"], valid_patch))
        P_I = _flatten_patches(_select_valid(out["P_I"], valid_patch))
        S_P = _flatten_patches(_select_valid(out["S_P"], valid_patch))
        P_P = _flatten_patches(_select_valid(out["P_P"], valid_patch))

        if S_I.shape[0] > 1:
            def decor(s_feat: torch.Tensor, p_feat: torch.Tensor) -> torch.Tensor:
                s_c = s_feat - s_feat.mean(0, keepdim=True)
                p_c = p_feat - p_feat.mean(0, keepdim=True)
                cov = s_c.transpose(0, 1) @ p_c / (s_feat.shape[0] - 1)
                return cov.pow(2).sum()

            loss_priv = decor(S_I, P_I) + decor(S_P, P_P)

            mu_I = _flatten_patches(_select_valid(out["mu_I"], valid_patch))
            mu_P = _flatten_patches(_select_valid(out["mu_P"], valid_patch))
            sig_I = _flatten_patches(_select_valid(out["Sigma_I"], valid_patch))
            sig_P = _flatten_patches(_select_valid(out["varsigma_P"], valid_patch))
            kl_ip = 0.5 * (
                torch.log(sig_P / sig_I)
                + (sig_I + (mu_I - mu_P).pow(2)) / sig_P
                - 1.0
            ).sum(-1).mean()
            kl_pi = 0.5 * (
                torch.log(sig_I / sig_P)
                + (sig_P + (mu_I - mu_P).pow(2)) / sig_I
                - 1.0
            ).sum(-1).mean()
            loss_align = kl_ip + kl_pi
        else:
            loss_priv = out["S_I"].sum() * 0.0
            loss_align = out["S_I"].sum() * 0.0

        total = (
            self.w_seg * loss_seg
            + self.w_cal * loss_cal
            + self.w_kl * loss_kl
            + self.w_quality * loss_quality
            + self.w_priv * loss_priv
            + self.w_align * loss_align
        )

        return {
            "total": total,
            "seg": loss_seg,
            "cal": loss_cal,
            "cal_img": cal_img.mean(),
            "cal_pt": cal_pt.mean(),
            "kl": loss_kl,
            "quality": loss_quality,
            "priv": loss_priv,
            "align": loss_align,
        }
