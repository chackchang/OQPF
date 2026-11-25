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
        w_seg_shared: float = 0.5,
        w_cal: float = 1.0,
        w_kl: float = 0.006,
        w_quality: float = 1.0,
        w_priv: float = 1.3e-3,
        w_align: float = 0.02,
        img_class_weights: list[float] | None = None,
        pt_class_weights: list[float] | None = None,
        class_weights: list[float] | None = None,
        defect_weight: float | None = None,
        dice_weight: float = 1.0,
        pt_dice_weight: float = 1.0,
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
        self.img_class_weights = img_class_weights
        self.pt_class_weights = pt_class_weights
        # ``class_weights`` (per class id) overrides the per-modality lists;
        # the scalar ``defect_weight`` is the legacy shorthand and applies to
        # every defect id (2..C-1), leaving bg/bead at 1.0.
        self.class_weights = class_weights
        self.defect_weight = defect_weight
        self.dice_weight = float(dice_weight)
        self.pt_dice_weight = float(pt_dice_weight)
        if class_weights is not None:
            print(f"[loss] class_weights={list(class_weights)} "
                  f"(class ids 0..{len(class_weights) - 1}), "
                  f"dice_weight={self.dice_weight}", flush=True)
        elif defect_weight is not None:
            print(f"[loss] defect_weight={defect_weight} applied to ids >= 2, "
                  f"dice_weight={self.dice_weight}", flush=True)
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
        if self.class_weights is not None:
            w_img_cls = self._class_weights(
                self.class_weights, out["img_logits"].device,
                out["img_logits"].dtype, c,
            )
            w_pt_cls = self._class_weights(
                self.class_weights, out["S_I"].device, out["S_I"].dtype, c,
            )
        elif self.defect_weight is not None:
            w_img_cls = torch.ones(
                c, device=out["img_logits"].device,
                dtype=out["img_logits"].dtype,
            )
            w_img_cls[2:] = float(self.defect_weight)
            w_pt_cls = w_img_cls.to(out["S_I"].device, out["S_I"].dtype)
        else:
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
        # C2-a: keep the CE term at its original scale and only amplify Dice,
        # so changing dice_weight does not shrink the total segmentation
        # gradient (the /(1+w) form did).
        loss_seg = (
            0.5 * (img_ce + pt_ce)
            + 0.5 * (self.dice_weight * img_dice
                     + self.pt_dice_weight * pt_dice)
        )

        # Auxiliary loss on the shared decoder alone (training only).
        loss_seg_shared = zero
        if self.w_seg_shared > 0 and out.get("shared_img_logits") is not None:
            s_img_ce, s_img_dice = image_seg_terms(out["shared_img_logits"])
            s_pt_ce, s_pt_dice = point_seg_terms(
                out.get("shared_pt_logits") or []
            )
            loss_seg_shared = (
                0.5 * (s_img_ce + s_pt_ce)
                + 0.5 * (self.dice_weight * s_img_dice
                         + self.pt_dice_weight * s_pt_dice)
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

        # The observed s_P is only defined where the token has its own points;
        # locally mixed context is fine for cal/KL/priv but not for quality.
        loss_quality = _weighted_mean(
            (out["s_hat"] - out["s_P"]).pow(2).squeeze(-1), w_pt_own
        )

        S_I = _select(out["S_I"], token_mask)
        P_I = _select(out["P_I"], token_mask)
        S_P = _select(out["S_P"], has_point_ctx)
        P_P = _select(out["P_P"], has_point_ctx)
        loss_priv = _decor(S_I, P_I) + _decor(S_P, P_P)

        mu_I = _select(out["mu_I"], has_point_ctx)
        mu_P = _select(out["mu_P"], has_point_ctx)
        sig_I = _select(out["Sigma_I"], has_point_ctx)
        sig_P = _select(out["varsigma_P"], has_point_ctx)
        if mu_I.shape[0] > 1:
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
            loss_align = zero

        total = (
            self.w_seg * loss_seg
            + self.w_seg_shared * loss_seg_shared
            + self.w_cal * loss_cal
            + self.w_kl * loss_kl
            + self.w_quality * loss_quality
            + self.w_priv * loss_priv
            + self.w_align * loss_align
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
            "priv": loss_priv,
            "align": loss_align,
        }
