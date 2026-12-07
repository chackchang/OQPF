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


def _active_class_mask(
    tp: torch.Tensor, fn: torch.Tensor, fp: torch.Tensor, num_classes: int,
) -> torch.Tensor:
    """Background/bead always count; rare defect classes only when present or
    when they have a clear false-positive mass."""
    active = torch.ones(num_classes, dtype=torch.bool, device=tp.device)
    if num_classes > 2:
        present = (tp[2:] + fn[2:]) > 0.0
        false_positive = fp[2:] > 15.0
        active[2:] = present | false_positive
    return active


def _masked_class_weights(
    weights: torch.Tensor | None, active: torch.Tensor, ref: torch.Tensor,
) -> torch.Tensor:
    if weights is None:
        w = torch.ones(
            active.shape[0], dtype=ref.dtype, device=ref.device
        )
    else:
        w = weights.to(device=ref.device, dtype=ref.dtype)
    return w * active.to(w.dtype)


def _focal_cross_entropy(
    logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None,
    gamma: float = 1.5, ignore_index: int = 255,
) -> torch.Tensor:
    """Cross-entropy with ``(1 - pt) ** gamma`` hard-example modulation."""
    log_probs = F.log_softmax(logits, dim=1)
    safe_target = target.clamp_min(0)
    log_pt = log_probs.gather(1, safe_target.unsqueeze(1)).squeeze(1)
    pt = log_pt.exp()
    loss = -(1.0 - pt).pow(float(gamma)) * log_pt
    valid = target != ignore_index
    if not bool(valid.any()):
        return logits.sum() * 0.0
    if weight is None:
        return loss[valid].mean()
    w = weight.to(device=logits.device, dtype=logits.dtype)
    pix_w = w.gather(0, safe_target.reshape(-1)).reshape(target.shape)
    loss = loss * pix_w
    denom = pix_w[valid].sum().clamp_min(1e-6)
    return loss[valid].sum() / denom


def _tversky_params(logits: torch.Tensor, num_classes: int):
    alpha = logits.new_tensor([0.5] + [0.35] * (num_classes - 1))
    beta = logits.new_tensor([0.5] + [0.65] * (num_classes - 1))
    return alpha, beta


def _tversky_tokens(
    logits: torch.Tensor, target: torch.Tensor, num_classes: int,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recall-oriented Tversky loss for ``[M,C,H,W]`` logits."""
    probs = logits.softmax(1)
    onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    tp = (probs * onehot).sum(dims)
    fp = (probs * (1.0 - onehot)).sum(dims)
    fn = ((1.0 - probs) * onehot).sum(dims)
    alpha, beta = _tversky_params(logits, num_classes)
    index = (tp + 1.0) / (tp + alpha * fp + beta * fn + 1.0)
    active = _active_class_mask(tp, fn, fp, num_classes)
    weights = _masked_class_weights(weights, active, tp)
    return _weighted_class_mean(1.0 - index, weights)


def _tversky_points(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
    num_classes: int, weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recall-oriented Tversky loss for ``[N,C]`` point logits."""
    p = logits[mask].softmax(-1)
    t = F.one_hot(target[mask], num_classes).float()
    tp = (p * t).sum(0)
    fp = (p * (1.0 - t)).sum(0)
    fn = ((1.0 - p) * t).sum(0)
    alpha, beta = _tversky_params(logits, num_classes)
    index = (tp + 1.0) / (tp + alpha * fp + beta * fn + 1.0)
    active = _active_class_mask(tp, fn, fp, num_classes)
    weights = _masked_class_weights(weights, active, tp)
    return _weighted_class_mean(1.0 - index, weights)


def _tversky_dense(
    logits: torch.Tensor, target: torch.Tensor, num_classes: int,
    weights: torch.Tensor | None = None, ignore_index: int = 255,
) -> torch.Tensor:
    """Recall-oriented Tversky loss for dense logits."""
    losses = []
    for b in range(logits.shape[0]):
        valid = target[b] != ignore_index
        if not bool(valid.any()):
            continue
        p = logits[b].softmax(0)[:, valid]
        t = F.one_hot(target[b][valid], num_classes).float().T
        tp = (p * t).sum(1)
        fp = (p * (1.0 - t)).sum(1)
        fn = ((1.0 - p) * t).sum(1)
        alpha, beta = _tversky_params(logits, num_classes)
        index = (tp + 1.0) / (tp + alpha * fp + beta * fn + 1.0)
        active = _active_class_mask(tp, fn, fp, num_classes)
        masked = _masked_class_weights(weights, active, tp)
        losses.append(_weighted_class_mean(1.0 - index, masked))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def _weighted_mean(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    w = weight.float()
    if x.dim() == 3 and x.shape[-1] == 1:
        x = x.squeeze(-1)
    w = w / w.sum().clamp_min(1.0)
    return (x * w).sum()




class PureDualUNetLoss(nn.Module):
    """Minimal loss for the quality-guided dual-stream U-Net ablation."""

    def __init__(
        self,
        w_seg: float = 2.0,
        w_quality: float = 2.0,
        w_kl_style: float = 0.005,
        pt_balance_ratio: float = 0.0,
        pt_rare_classes: list[int] | None = None,
        img_class_weights: list[float] | None = None,
        pt_class_weights: list[float] | None = None,
        num_classes: int = 5,
    ):
        super().__init__()
        self.w_seg = float(w_seg)
        self.w_quality = float(w_quality)
        self.w_kl_style = float(w_kl_style)
        self.pt_balance_ratio = float(pt_balance_ratio)
        self.pt_rare_classes = list(
            pt_rare_classes if pt_rare_classes is not None else [2]
        )
        default_weights = ([0.5, 1.5, 3.5, 8.0, 3.5] + [3.0] * max(int(num_classes) - 5, 0))
        self.img_class_weights = (
            default_weights if img_class_weights is None else img_class_weights
        )
        self.pt_class_weights = (
            default_weights if pt_class_weights is None else pt_class_weights
        )

    def _balanced_point_mask(
        self, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Keep all rare points and sample a comparable number of common ones."""
        if self.pt_balance_ratio <= 0 or not bool(mask.any()):
            return mask
        rare = mask & torch.isin(
            target,
            torch.tensor(
                self.pt_rare_classes, device=target.device,
                dtype=target.dtype,
            ),
        )
        n_rare = int(rare.sum().item())
        if n_rare == 0:
            return mask
        other = mask & (~rare)
        n_take = min(
            int(other.sum().item()),
            int(round(n_rare * self.pt_balance_ratio)),
        )
        if n_take >= int(other.sum().item()):
            return mask
        idx = other.nonzero(as_tuple=False).squeeze(1)
        idx = idx[torch.randperm(idx.numel(), device=idx.device)[:n_take]]
        keep = rare.clone()
        keep[idx] = True
        return keep

    def forward(
        self,
        out: dict,
        img_labels: torch.Tensor,
        point_labels: list[torch.Tensor],
        token_mask: torch.Tensor,
        img_token_valid: torch.Tensor | None = None,
        point_valid: list[torch.Tensor] | None = None,
        has_point_ctx: torch.Tensor | None = None,
        roi_labels: torch.Tensor | None = None,
        roi_boxes: torch.Tensor | None = None,
        style_kl_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        zero = out["img_logits"].sum() * 0.0
        c = out["img_logits"].shape[1]
        w_img_cls = self._class_weights(
            self.img_class_weights, out["img_logits"], c
        )
        w_pt_cls = self._class_weights(
            self.pt_class_weights, out["img_logits"], c
        )

        if roi_labels is not None:
            target = roi_labels.to(out["img_logits"].device)
            img_ce = _focal_cross_entropy(
                out["img_logits"], target, weight=w_img_cls,
                ignore_index=255,
            )
            img_dice = _tversky_dense(
                out["img_logits"], target, c, w_img_cls, ignore_index=255
            )
        else:
            valid = token_mask.bool()
            if img_token_valid is not None:
                valid = valid & img_token_valid.bool()
            if bool(valid.any()):
                logits = out["img_logits"][valid]
                target = img_labels[valid]
                img_ce = _focal_cross_entropy(
                    logits, target, weight=w_img_cls
                )
                img_dice = _tversky_tokens(logits, target, c, w_img_cls)
            else:
                img_ce = img_dice = zero

        if point_valid is None:
            point_valid = [
                torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
                for x in point_labels
            ]
        pt_ce, pt_dice = [], []
        for logits, target, mask in zip(
            out.get("pt_logits", []), point_labels, point_valid
        ):
            mask = mask.bool()
            if logits.shape[1] == 0 or not bool(mask.any()):
                continue
            mask = self._balanced_point_mask(target, mask)
            pt_ce.append(_focal_cross_entropy(
                logits[0][mask], target[mask], weight=w_pt_cls
            ))
            pt_dice.append(_tversky_points(
                logits[0], target, mask, c, weights=w_pt_cls
            ))
        pt_ce = torch.stack(pt_ce).mean() if pt_ce else zero
        pt_dice = torch.stack(pt_dice).mean() if pt_dice else zero
        loss_seg = 0.5 * (img_ce + pt_ce) + 0.5 * (img_dice + pt_dice)

        if out.get("s_hat") is not None and out.get("s_P") is not None:
            loss_quality = _weighted_mean(
                (out["s_hat"] - out["s_P"]).pow(2).squeeze(-1),
                token_mask.float(),
            )
        else:
            loss_quality = zero

        loss_kl_style = zero
        if (
            out.get("mu_style_post") is not None
            and out.get("mu_style_prior") is not None
        ):
            mu_p = out["mu_style_prior"]
            lv_p = out["logvar_style_prior"]
            mu_q = out["mu_style_post"]
            lv_q = out["logvar_style_post"]
            loss_kl_style = 0.5 * (
                lv_p - lv_q
                + (lv_q.exp() + (mu_q - mu_p).pow(2))
                / lv_p.exp().clamp_min(1e-8)
                - 1.0
            ).sum(-1).mean()

        total = (
            self.w_seg * loss_seg
            + self.w_quality * loss_quality
            + self.w_kl_style * float(style_kl_scale) * loss_kl_style
        )
        return {
            "total": total,
            "seg": loss_seg,
            "quality": loss_quality,
            "kl_style": loss_kl_style,
        }

    @staticmethod
    def _class_weights(value, ref: torch.Tensor, num_classes: int):
        if value is None:
            return None
        weights = torch.as_tensor(
            value, dtype=ref.dtype, device=ref.device
        )
        if weights.numel() != num_classes:
            raise ValueError("class weight length does not match num_classes")
        return weights
