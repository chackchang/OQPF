"""Visualise the point-cloud segmentation head on one native sample.

The point head outputs one class per 3D point.  This script writes:

    pt_pred_raw.png      one pixel per point
    pt_pred.png          radius-disc rendering for readability
    pt_pred_preview.png  RGB | GT pt_label | prediction | overlay
    pt_pred.ply          coloured 3D point cloud (CloudCompare/Open3D)
    pt_pred.npz          xyz, uv, predicted class, confidence

Example::

    venv\\Scripts\\python.exe utils/visualize_point_pred.py \
        --checkpoint checkpoints/oqpf_v6/best.pt \
        --sample-dir datasets/waam_official/test/test2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes
from dataset.native_dataset import NativePatchDataset, collate_native
import infer as infer_mod
import train as train_mod


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Visualise point-head predictions")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sample-dir", required=True)
    p.add_argument("--out-dir", default="")
    p.add_argument("--classes", default=str(CLASSES_PATH))
    p.add_argument("--device", default="cuda")
    p.add_argument("--radius", default=2, type=int,
                   help="display disc radius; raw image is always 1 px/point")
    p.add_argument("--no-ply", action="store_true")
    p.add_argument("--display-width", default=900, type=int)
    return p


def _down(array: np.ndarray, width: int):
    if width <= 0 or array.shape[1] <= width:
        return array
    h = max(1, int(round(array.shape[0] * width / array.shape[1])))
    mode = Image.BILINEAR if array.ndim == 3 else Image.NEAREST
    return np.asarray(Image.fromarray(array).resize((width, h), mode))


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_classes(args.classes)
    sample_dir = Path(args.sample_dir).resolve()
    if not (sample_dir / "rgb.png").is_file():
        raise FileNotFoundError(f"not a native sample dir: {sample_dir}")
    out_dir = Path(args.out_dir) if args.out_dir else sample_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    split_dir = sample_dir.parent
    root = split_dir.parent
    frame = sample_dir.name
    meta = json.loads((sample_dir / "meta.json").read_text(encoding="utf-8"))
    h, w = int(meta["height"]), int(meta["width"])

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA unavailable; using CPU")
        device = torch.device("cpu")

    try:  # torch >= 2.0
        ckpt = torch.load(args.checkpoint, map_location="cpu",
                          weights_only=False)
    except TypeError:  # torch 1.13 (no weights_only argument)
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    model_args = infer_mod._fill_missing_args(
        argparse.Namespace(**ckpt.get("args", {})), cfg.num_classes
    )
    model_args.device = str(device)
    extractor, adapter, fusion, _ = train_mod.build_components_native(
        model_args, device, meta
    )
    train_mod.load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    fusion.eval()

    ds = NativePatchDataset(
        root, split_dir.name,
        patch_size=int(model_args.patch_size),
        roi_dilate=int(model_args.roi_dilate),
        max_tokens=int(model_args.max_tokens),
        max_points=int(model_args.max_points),
        roi_mode=getattr(model_args, "roi_mode", "per_instance"),
        roi_class=getattr(model_args, "roi_class", 1),
        point_include_background=getattr(
            model_args, "point_include_background", False
        ),
    )
    frame_items = [
        i for i, (path, _) in enumerate(ds.items) if path.name == frame
    ]
    if not frame_items:
        raise FileNotFoundError(f"frame {frame} not found in {ds.split_dir}")

    all_xyz, all_uv, all_pred, all_conf, all_roi = [], [], [], [], []
    for idx in frame_items:
        batch = train_mod.move_native(
            collate_native([ds[idx]]), device
        )
        with torch.no_grad():
            out, _ = train_mod.run_forward_native(
                batch, extractor, adapter, fusion, device, model_args,
                sample=False,
            )
        logits = out["pt_logits"][0][0].float()
        probs = torch.softmax(logits, dim=-1)
        all_xyz.append(batch["points"][0].cpu().numpy())
        all_uv.append(batch["point_uv"][0].cpu().numpy())
        all_pred.append(probs.argmax(-1).cpu().numpy().astype(np.uint8))
        all_conf.append(probs.max(-1).values.cpu().numpy())
        all_roi.append(np.full(
            len(batch["points"][0]), int(batch["roi_ids"][0]), dtype=np.int64
        ))

    xyz = np.concatenate(all_xyz, axis=0)
    uv = np.concatenate(all_uv, axis=0)
    pred = np.concatenate(all_pred, axis=0)
    conf = np.concatenate(all_conf, axis=0)
    roi = np.concatenate(all_roi, axis=0)

    u = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, w - 1)
    v = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, h - 1)
    raw = np.zeros((h, w), dtype=np.uint8)
    raw[v, u] = pred
    disp = raw.copy()
    r = max(0, int(args.radius))
    if r > 0:
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                yy = np.clip(v + dy, 0, h - 1)
                xx = np.clip(u + dx, 0, w - 1)
                disp[yy, xx] = pred

    lut = cfg.color_lut()
    Image.fromarray(raw, mode="L").save(out_dir / "pt_pred_raw.png")
    Image.fromarray(disp, mode="L").save(out_dir / "pt_pred.png")

    rgb = np.asarray(Image.open(sample_dir / "rgb.png").convert("RGB"))
    gt_path = sample_dir / "pt_label.png"
    if not gt_path.is_file():
        gt_path = sample_dir / "label.png"
    gt = (
        np.asarray(Image.open(gt_path).convert("L"))
        if gt_path.is_file() else np.zeros((h, w), dtype=np.uint8)
    )
    overlay = (rgb * 0.5 + lut[disp] * 0.5).clip(0, 255).astype(np.uint8)
    panels = [
        _down(rgb, args.display_width),
        _down(lut[gt], args.display_width),
        _down(lut[disp], args.display_width),
        _down(overlay, args.display_width),
    ]
    sep = np.full((panels[0].shape[0], 8, 3), 255, dtype=np.uint8)
    canvas = []
    for i, panel in enumerate(panels):
        if i:
            canvas.append(sep)
        canvas.append(panel)
    Image.fromarray(np.concatenate(canvas, axis=1)).save(
        out_dir / "pt_pred_preview.png"
    )

    np.savez_compressed(
        out_dir / "pt_pred.npz",
        xyz=xyz, uv=uv, pred=pred, confidence=conf, roi_id=roi,
        class_names=np.array([cfg.name_of(i) for i in range(cfg.num_classes)]),
    )

    if not args.no_ply:
        try:
            import open3d as o3d

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
            pcd.colors = o3d.utility.Vector3dVector(
                lut[pred].astype(np.float64) / 255.0
            )
            o3d.io.write_point_cloud(str(out_dir / "pt_pred.ply"), pcd)
        except ImportError:
            print("[warn] open3d unavailable; skip .ply")

    vals, counts = np.unique(pred, return_counts=True)
    print("[pt-pred]", dict(zip(vals.tolist(), counts.tolist())),
          "points", len(pred))
    print("[pt-pred] saved", out_dir)
    for name in ("pt_pred.png", "pt_pred_preview.png", "pt_pred.npz"):
        print("  ", out_dir / name)
    if not args.no_ply:
        print("  ", out_dir / "pt_pred.ply")


if __name__ == "__main__":
    main()
