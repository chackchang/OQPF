"""Losses for the native token-level OQ-PF pipeline.

The segmentation terms are computed only on valid RoI tokens/points:

* image: ``token_mask & img_token_valid`` -> per-token 8x8 pixels
* point: per-point ``point_valid`` (label > 0)
* point auxiliary terms: ``has_point_ctx`` (own point or local neighbour)

Padding tokens and tokens without point evidence never contribute.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _weighted_class_mean(loss: torch.Tensor, weights: torch.Tensor | None):
    if weights is None:
        return loss.mean()
    w = weights.to(loss.device, dtype=loss.dtype)
    return (loss * w).sum() / w.sum().clamp_min(1e-6)


def _dice_tokens(
    logits: torch.Tensor, target: torch.Tensor, num_classes: int,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dice for ``[M,C,H,W]`` logits and ``[M,H,W]`` targets."""
    probs = logits.softmax(1)
    onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    union = probs.sum(dims) + onehot.sum(dims)
    return _weighted_class_mean(
        1.0 - (2.0 * inter + 1.0) / (union + 1.0), weights
    )


def _dice_points(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
    num_classes: int, weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dice for ``[N,C]`` logits, ``[N]`` targets, ``[N]`` mask."""
    p = logits[mask].softmax(-1)
    t = F.one_hot(target[mask], num_classes).float()
    inter = (p * t).sum(0)
    union = p.sum(0) + t.sum(0)
    return _weighted_class_mean(
        1.0 - (2.0 * inter + 1.0) / (union + 1.0), weights
    )


def _dice_dense(
    logits: torch.Tensor, target: torch.Tensor, num_classes: int,
    weights: torch.Tensor | None = None, ignore_index: int = 255,
) -> torch.Tensor:
    """Dice for dense ``[B,C,H,W]`` logits and ``[B,H,W]`` targets."""
    losses = []
    for b in range(logits.shape[0]):
        valid = target[b] != ignore_index
        if not bool(valid.any()):
            continue
        p = logits[b].softmax(0)[:, valid]          # [C,M]
        t = F.one_hot(target[b][valid], num_classes).float().T  # [C,M]
        inter = (p * t).sum(1)
        union = p.sum(1) + t.sum(1)
        losses.append(_weighted_class_mean(
            1.0 - (2.0 * inter + 1.0) / (union + 1.0), weights
        ))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def _weighted_mean(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    w = weight.float()
    if x.dim() == 3 and x.shape[-1] == 1:
        x = x.squeeze(-1)
    w = w / w.sum().clamp_min(1.0)
    return (x * w).sum()


def _select(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    keep = mask.reshape(-1).bool()
    flat = x.reshape(-1, x.shape[-1])
    return flat[keep]


def _token_labels_from_patches(
    img_labels: torch.Tensor, token_mask: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """Majority-vote patch labels to a token label; ignore 255/padding."""
    b, n = img_labels.shape[:2]
    flat = img_labels.reshape(b, n, -1)
    valid = flat != 255
    onehot = F.one_hot(
        flat.clamp(0, num_classes - 1), num_classes
    ).to(torch.float32)
    counts = (onehot * valid.unsqueeze(-1)).sum(dim=-1)
    has_label = valid.any(dim=-1)
    labels = counts.argmax(dim=-1)
    return labels.masked_fill(~has_label | ~token_mask.bool(), -1)


def _supcon_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    class_weights: torch.Tensor | None,
    temperature: float,
    min_tokens: int,
) -> torch.Tensor:
    keep = mask.reshape(-1).bool()
    z = features.reshape(-1, features.shape[-1])[keep]
    y = labels.reshape(-1)[keep]
    n = z.shape[0]
    if n < max(2, int(min_tokens)):
        return features.sum() * 0.0
    z = F.normalize(z, dim=-1)
    logits = z @ z.t() / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    exp = logits.exp()
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    positive = (y[:, None] == y[None, :]) & ~eye
    positive_count = positive.sum(dim=1)
    valid = positive_count > 0
    if not bool(valid.any()):
        return features.sum() * 0.0
    log_prob = logits - exp.sum(dim=1, keepdim=True).log()
    per_anchor = -(log_prob * positive).sum(dim=1) / positive_count.clamp_min(1)
    if class_weights is not None:
        w = class_weights.to(y.device, dtype=per_anchor.dtype)[y]
    else:
        _, inverse = torch.unique(y, return_inverse=True)
        counts = torch.bincount(inverse).to(per_anchor.dtype)
        w = (counts.sum() / counts.clamp_min(1.0))[inverse]
    return (
        (per_anchor[valid] * w[valid]).sum()
        / w[valid].sum().clamp_min(1e-6)
    )


def _decor(s: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    if s.shape[0] <= 1:
        return s.sum() * 0.0
    sc = s - s.mean(0, keepdim=True)
    pc = p - p.mean(0, keepdim=True)
    cov = sc.transpose(0, 1) @ pc / (s.shape[0] - 1)
    return cov.pow(2).sum()


class TokenOQPFLoss(nn.Module):
    def __init__(
        self,
        w_seg: float = 1.0,
        w_seg_shared: float = 1.0,
        w_cal: float = 1.0,
        w_kl: float = 0.0001,
        w_quality: float = 2.0,
        w_priv: float = 1.3e-3,
        w_align: float = 0.05,
        w_quality_img: float = 0.5,
        w_supcon_img: float = 0.1,
        w_distill_img: float = 0.1,
        supcon_temp: float = 0.1,
        distill_s_p_thresh: float = 0.2,
        supcon_min_tokens: int = 8,
        img_class_weights: list[float] | None = None,
        pt_class_weights: list[float] | None = None,
        pt_balance_ratio: float = 0.0,
        pt_rare_classes: list[int] | None = None,
    ):
        super().__init__()
        self.w_seg = w_seg
        self.w_seg_shared = w_seg_shared
        self.w_cal = w_cal
        self.w_kl = w_kl
        self.w_quality = w_quality
        self.w_priv = w_priv
        self.w_align = w_align
        self.w_quality_img = w_quality_img
        self.w_supcon_img = w_supcon_img
        self.w_distill_img = w_distill_img
        self.supcon_temp = float(supcon_temp)
        self.distill_s_p_thresh = float(distill_s_p_thresh)
        self.supcon_min_tokens = int(supcon_min_tokens)
        self.img_class_weights = img_class_weights
        self.pt_class_weights = pt_class_weights
        self.pt_balance_ratio = float(pt_balance_ratio)
        self.pt_rare_classes = list(
            pt_rare_classes if pt_rare_classes is not None else [2]
        )

    def _balanced_point_mask(
        self, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Keep all rare points and sample a comparable number of common ones.

        ``pt_balance_ratio`` is ``common / rare``: 1.0 -> 1:1, 2.0 -> 2:1.
        """
        if self.pt_balance_ratio <= 0 or not bool(mask.any()):
            return mask
        rare = mask & torch.isin(
            target,
            torch.tensor(
                self.pt_rare_classes, device=target.device, dtype=target.dtype
            ),
        )
        n_rare = int(rare.sum().item())
        if n_rare == 0:
            return mask
        other = mask & (~rare)
        n_take = min(int(other.sum().item()),
                     int(round(n_rare * self.pt_balance_ratio)))
        if n_take >= int(other.sum().item()):
            return mask
        idx = other.nonzero(as_tuple=False).squeeze(1)
        idx = idx[torch.randperm(idx.numel(), device=idx.device)[:n_take]]
        keep = rare.clone()
        keep[idx] = True
        return keep

    @staticmethod
    def _class_weights(value, device, dtype, num_classes):
        if value is None:
            return None
        weights = torch.as_tensor(value, dtype=dtype, device=device)
        if weights.numel() != num_classes:
            raise ValueError(
                f"class weights length {weights.numel()} != num_classes "
                f"{num_classes}"
            )
        return weights

    def forward(
        self,
        out: dict,
        img_labels: torch.Tensor,          # [B,N,8,8]
        point_labels: list[torch.Tensor],
        token_mask: torch.Tensor,          # [B,N]
        img_token_valid: torch.Tensor | None = None,
        point_valid: list[torch.Tensor] | None = None,
        has_point_ctx: torch.Tensor | None = None,
        roi_labels: torch.Tensor | None = None,   # [B,H,W], 255 = padding
        roi_boxes: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        zero = out["S_I"].sum() * 0.0
        c = out["img_logits"].shape[1]
        w_img_cls = self._class_weights(
            self.img_class_weights, out["img_logits"].device,
            out["img_logits"].dtype, c,
        )
        w_pt_cls = self._class_weights(
            self.pt_class_weights, out["S_I"].device, out["S_I"].dtype, c,
        )

        if point_valid is None:
            point_valid = [
                torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
                for x in point_labels
            ]

        def image_seg_terms(img_logits):
            if roi_labels is not None:
                # Dense ROI bbox: foreground and true background both
                # participate; only padding / outside-ROI pixels are ignored.
                target = roi_labels.to(img_logits.device)
                ce = F.cross_entropy(
                    img_logits, target, weight=w_img_cls, ignore_index=255
                )
                dice = _dice_dense(
                    img_logits, target, c, w_img_cls, ignore_index=255
                )
                return ce, dice
            valid_img = token_mask.bool()
            if img_token_valid is not None:
                valid_img = valid_img & img_token_valid.bool()
            if not bool(valid_img.any()):
                return zero, zero
            logits = img_logits[valid_img]                  # [M,C,8,8]
            target = img_labels[valid_img]                  # [M,8,8]
            return (
                F.cross_entropy(logits, target, weight=w_img_cls),
                _dice_tokens(logits, target, c, w_img_cls),
            )

        def point_seg_terms(pt_logits):
            ce_terms, dice_terms = [], []
            for logits, target, mask in zip(
                pt_logits, point_labels, point_valid
            ):
                if logits.shape[1] == 0:
                    continue
                mask = mask.bool()
                if bool(mask.any()):
                    mask = self._balanced_point_mask(target, mask)
                    ce_terms.append(F.cross_entropy(
                        logits[0][mask], target[mask], weight=w_pt_cls
                    ))
                    # CE already applies pt_class_weights; weighting Dice
                    # again double-counts the rare classes and destabilises
                    # its precision/recall balance.
                    dice_terms.append(
                        _dice_points(logits[0], target, mask, c, weights=None)
                    )
            ce = torch.stack(ce_terms).mean() if ce_terms else zero
            dice = torch.stack(dice_terms).mean() if dice_terms else zero
            return ce, dice

        img_ce, img_dice = image_seg_terms(out["img_logits"])
        pt_ce, pt_dice = point_seg_terms(out["pt_logits"])
        loss_seg = 0.5 * (img_ce + pt_ce) + 0.5 * (img_dice + pt_dice)

        # Auxiliary loss on the shared decoder alone (training only).
        loss_seg_shared = zero
        if self.w_seg_shared > 0 and out.get("shared_img_logits") is not None:
            s_img_ce, s_img_dice = image_seg_terms(out["shared_img_logits"])
            s_pt_ce, s_pt_dice = point_seg_terms(
                out.get("shared_pt_logits") or []
            )
            loss_seg_shared = (
                0.5 * (s_img_ce + s_pt_ce)
                + 0.5 * (s_img_dice + s_pt_dice)
            )

        w_img = token_mask.float()
        if has_point_ctx is None:
            has_point_ctx = out.get("has_point_ctx", token_mask)
        w_pt = has_point_ctx.float()
        has_point = out.get("has_point", has_point_ctx)
        w_pt_own = has_point.float()

        cal_img = (out["rec_I"] - out["S_I"].detach()).pow(2).mean(-1)
        cal_pt = (out["rec_P"] - out["S_P"].detach()).pow(2).mean(-1)
        loss_cal = _weighted_mean(cal_img, w_img) + _weighted_mean(cal_pt, w_pt)

        kl_I = 0.5 * (
            out["Sigma_I"] + out["mu_I"].pow(2) - out["Sigma_I"].log() - 1.0
        ).sum(-1)
        kl_P = 0.5 * (
            out["varsigma_P"]
            + out["mu_P"].pow(2)
            - out["varsigma_P"].log()
            - 1.0
        ).sum(-1)
        loss_kl = _weighted_mean(kl_I, w_img) + _weighted_mean(kl_P, w_pt)

        # Own-point tokens supervise s_hat against the observed s_P.  A token that
        # has lost its own points but still has a point-cloud context is
        # weakly supervised toward a high degradation target (1.2, weight 0.3)
        # so the presence head learns to lower w_P at point-cloud hole edges.
        has_own = w_pt_own.bool()
        ctx_only = has_point_ctx.bool() & ~has_own
        quality_target = torch.where(
            ctx_only.unsqueeze(-1),
            torch.full_like(out["s_P"], 1.2),
            out["s_P"],
        )
        quality_weight = w_pt_own + 0.3 * ctx_only.float()
        loss_quality = _weighted_mean(
            (out["s_hat"] - quality_target).pow(2).squeeze(-1),
            quality_weight,
        )

        S_I = _select(out["S_I"], token_mask)
        P_I = _select(out["P_I"], token_mask)
        loss_priv = _decor(S_I, P_I)

        token_labels = _token_labels_from_patches(
            img_labels, token_mask, c
        )
        if out.get("s_I") is not None and out.get("s_I_hat") is not None:
            loss_quality_img = _weighted_mean(
                (out["s_I_hat"] - out["s_I"].detach()).pow(2).squeeze(-1),
                w_img,
            )
        else:
            loss_quality_img = zero

        supcon_mask = token_mask.bool() & (token_labels >= 0)
        loss_supcon_img = _supcon_loss(
            out["mu_I"], token_labels, supcon_mask, w_img_cls,
            self.supcon_temp, self.supcon_min_tokens,
        )

        distill_mask = token_mask.bool() & has_point.bool()
        if out.get("s_P") is not None:
            distill_mask = distill_mask & (
                out["s_P"].squeeze(-1) < self.distill_s_p_thresh
            )
        distilled_I = _select(out["mu_I"], distill_mask)
        distilled_P = _select(out["mu_P"], distill_mask)
        if distilled_I.shape[0] > 1:
            loss_distill_img = (
                1.0
                - F.cosine_similarity(
                    F.normalize(distilled_I, dim=-1),
                    F.normalize(distilled_P.detach(), dim=-1),
                    dim=-1,
                )
            ).mean()
        else:
            loss_distill_img = zero

        total = (
            self.w_seg * loss_seg
            + self.w_seg_shared * loss_seg_shared
            + self.w_cal * loss_cal
            + self.w_kl * loss_kl
            + self.w_quality * loss_quality
            + self.w_quality_img * loss_quality_img
            + self.w_supcon_img * loss_supcon_img
            + self.w_distill_img * loss_distill_img
            + self.w_priv * loss_priv
        )
        return {
            "total": total,
            "seg": loss_seg,
            "seg_shared": loss_seg_shared,
            "cal": loss_cal,
            "cal_img": cal_img.mean(),
            "cal_pt": cal_pt.mean(),
            "kl": loss_kl,
            "quality": loss_quality,
            "quality_img": loss_quality_img,
            "supcon_img": loss_supcon_img,
            "distill_img": loss_distill_img,
            "priv": loss_priv,
        }
