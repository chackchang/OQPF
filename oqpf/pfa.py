"""Point Feature Alignment (PFA) for the OQ-PF pipeline.

The M3DM dual backbone produces

    rgb_feature_maps: [B, 768, 28, 28]
    xyz_feature_maps: [B, 1152, G]      (G point groups from FPS + kNN)
    center:           [B, G, 3]

PFA interpolates the group features back to every point and lets the caller
project them onto the image plane, giving per-pixel point features aligned with
the RGB grid (see `oqpf.native_adapter.NativeAdapter`).

This is the only feature extractor in the repository; M3DM's memory-bank
bookkeeping (coreset, anomaly score maps, DLF hooks) is not included.

Fine-tuning
-----------
The RGB backbone is frozen except its last `finetune_rgb_blocks`
transformer blocks (and the final LayerNorm); set it to 0 for M3DM's fully
frozen feature extraction. The point backbone is frozen except its last
`finetune_point_blocks` transformer blocks (and the final LayerNorm), so that
`L_quality` / `L_seg` can shape the point features that predict local
observation quality. Set `finetune_point_blocks=0` to reproduce M3DM's fully
frozen feature extraction.

When any point block is trainable, feature maps stay on the input device so the
graph stays connected. With a fully frozen point backbone they are moved to CPU
(the original M3DM behaviour, which saves GPU memory).
"""

from __future__ import annotations

from pathlib import Path

import torch

from oqpf.backbones import Model
from oqpf.pointnet2_utils import interpolating_points


class PatchFeatureExtractor(torch.nn.Module):
    """Dual backbone (ViT-B/8 + Point-MAE/BERT) followed by PFA.

    Returns a dict rather than the positional tuple of the original
    `Features.__call__`; the keys match the views consumed by
    `oqpf.native_adapter.NativeAdapter`.
    """

    def __init__(
        self,
        device: str | torch.device = "cuda",
        rgb_backbone_name: str = "vit_base_patch8_224_dino",
        rgb_ckpt_path: str = "",
        rgb_pretrained: bool = True,
        xyz_backbone_name: str = "Point_MAE",
        group_size: int = 128,
        num_group: int = 1024,
        point_ckpt_path: str = "checkpoints/pointmae_pretrain.pth",
        point_pretrained: bool = True,
        finetune_point_blocks: int = 2,
        finetune_point_stem: bool = False,
        finetune_rgb_blocks: int = 2,
    ):
        super().__init__()
        self.device = device
        if point_pretrained and not Path(point_ckpt_path).exists():
            raise FileNotFoundError(
                f"point checkpoint not found: {point_ckpt_path}. "
                f"Download the Point-MAE weights, or pass point_pretrained=False "
                f"to train the point backbone from scratch."
            )

        self.backbone = Model(
            device=device,
            rgb_backbone_name=rgb_backbone_name,
            checkpoint_path=rgb_ckpt_path,
            rgb_pretrained=rgb_pretrained,
            xyz_backbone_name=xyz_backbone_name,
            group_size=group_size,
            num_group=num_group,
            point_ckpt_path=point_ckpt_path if point_pretrained else None,
        )
        self.finetune_point_blocks = 0
        self.finetune_point_stem = False
        self.set_point_finetune(finetune_point_blocks, finetune_point_stem)
        self.finetune_rgb_blocks = 0
        self.set_rgb_finetune(finetune_rgb_blocks)

        if not point_pretrained:
            n_blocks = len(self.backbone.xyz_backbone.blocks.blocks)
            if self.finetune_point_blocks < n_blocks or not self.finetune_point_stem:
                print(
                    "[warn] point backbone is randomly initialized, but only "
                    f"{self.finetune_point_blocks}/{n_blocks} blocks are trainable "
                    f"(stem trainable: {self.finetune_point_stem}). For from-scratch "
                    "training set finetune_point_blocks=12 and finetune_point_stem=True."
                )

    def set_point_finetune(
        self, n_blocks: int, include_stem: bool = False
    ) -> None:
        """Freeze the point backbone except its last `n_blocks` blocks.

        With ``include_stem=True`` the mini-PointNet encoder, the positional
        embedding and (for Point-BERT) the cls/reduce modules are also
        trainable. ``n_blocks=0`` freezes everything.
        """
        point = self.backbone.xyz_backbone
        for param in point.parameters():
            param.requires_grad_(False)

        n_blocks = max(0, int(n_blocks))
        if n_blocks == 0:
            self.finetune_point_blocks = 0
            self.finetune_point_stem = False
            return

        blocks = point.blocks.blocks
        n_blocks = min(n_blocks, len(blocks))
        for block in blocks[-n_blocks:]:
            for param in block.parameters():
                param.requires_grad_(True)
        for param in point.norm.parameters():
            param.requires_grad_(True)

        self.finetune_point_stem = bool(include_stem)
        if include_stem:
            for name in ("encoder", "pos_embed", "reduce_dim"):
                module = getattr(point, name, None)
                if isinstance(module, torch.nn.Module):
                    for param in module.parameters():
                        param.requires_grad_(True)
            for name in ("cls_token", "cls_pos"):
                param = getattr(point, name, None)
                if isinstance(param, torch.nn.Parameter):
                    param.requires_grad_(True)
        self.finetune_point_blocks = n_blocks

    def set_rgb_finetune(self, n_blocks: int) -> None:
        """Freeze the RGB backbone except its last ``n_blocks`` blocks.

        The final LayerNorm is kept trainable together with the selected
        transformer blocks; patch embedding and positional encoding stay
        frozen. ``n_blocks=0`` restores the fully frozen backbone.
        """
        rgb = self.backbone.rgb_backbone
        for param in rgb.parameters():
            param.requires_grad_(False)

        n_blocks = max(0, int(n_blocks))
        blocks = getattr(rgb, "blocks", None)
        if n_blocks == 0 or blocks is None:
            self.finetune_rgb_blocks = 0
            return

        n_blocks = min(n_blocks, len(blocks))
        for block in blocks[-n_blocks:]:
            for param in block.parameters():
                param.requires_grad_(True)
        norm = getattr(rgb, "norm", None)
        if isinstance(norm, torch.nn.Module):
            for param in norm.parameters():
                param.requires_grad_(True)
        self.finetune_rgb_blocks = n_blocks

    def train(self, mode: bool = True) -> "PatchFeatureExtractor":
        super().train(mode)
        # Frozen parts keep eval semantics: BatchNorm statistics must not drift
        # and DropPath must not randomise frozen features.
        rgb = self.backbone.rgb_backbone
        if self.finetune_rgb_blocks == 0:
            rgb.eval()
        else:
            rgb.eval()
            for block in rgb.blocks[-self.finetune_rgb_blocks:]:
                block.train(mode)
            rgb.norm.train(mode)
        point = self.backbone.xyz_backbone
        if not self.finetune_point_stem:
            point.encoder.eval()
        if self.finetune_point_blocks == 0:
            point.eval()
        else:
            for block in point.blocks.blocks[: -self.finetune_point_blocks]:
                block.eval()
        return self

    def forward(
        self,
        rgb: torch.Tensor,
        xyz: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # rgb: [1, 3, H, W]; xyz: [1, 3, N] (unorganized points)
        rgb = rgb.to(self.device)
        xyz = xyz.to(self.device)
        train_point = self.finetune_point_blocks > 0
        train_rgb = self.finetune_rgb_blocks > 0

        if train_rgb:
            rgb_feature_maps = self.backbone.forward_rgb_features(
                rgb, keep_mask=keep_mask
            )
        else:
            with torch.no_grad():
                rgb_feature_maps = self.backbone.forward_rgb_features(
                    rgb, keep_mask=keep_mask
                )

        if train_point:
            xyz_feature_maps, center, ori_idx, center_idx = self.backbone.xyz_backbone(xyz)
            interpolated_pc = interpolating_points(
                xyz, center.permute(0, 2, 1), xyz_feature_maps
            )
        else:
            with torch.no_grad():
                xyz_feature_maps, center, ori_idx, center_idx = self.backbone.xyz_backbone(
                    xyz
                )
                interpolated_pc = interpolating_points(
                    xyz, center.permute(0, 2, 1), xyz_feature_maps
                )

        if not train_point and not train_rgb:
            rgb_feature_maps = rgb_feature_maps.cpu()
            xyz_feature_maps = xyz_feature_maps.cpu()
            interpolated_pc = interpolated_pc.cpu()

        return {
            "rgb_feature_maps": rgb_feature_maps,
            "xyz_feature_maps": xyz_feature_maps,
            "interpolated_pc": interpolated_pc,
            "center": center,
            "neighbor_idx": ori_idx,
            "center_idx": center_idx,
        }
