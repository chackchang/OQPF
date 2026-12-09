"""Export per-point predictions for one validation frame as PLY files.

The script runs every bead RoI of the selected frame through the native
PureDualUNet pipeline, extracts ``pt_logits``, and merges points by their
native UV coordinate.  Two PLY files are written: prediction-coloured and
GT-coloured.  Both carry ``pred`` and ``gt`` scalar fields plus a confidence
field, so they can be inspected in CloudCompare.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dataset.native_dataset import build_native_dataset, collate_native
from train import (
    build_components_native, load_checkpoint, move_native, run_forward_native,
)

COLORS = np.asarray([
    (80, 80, 80),      # 0 background
    (180, 180, 180),   # 1 bead
    (255, 0, 0),       # 2 depression
    (0, 100, 255),     # 3 spatter
    (255, 220, 0),     # 4 lack of fusion
], dtype=np.uint8)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",
                   default="checkpoints/oqpf_v4_focal_tversky/best_defect.pt")
    p.add_argument("--args-json",
                   default="checkpoints/oqpf_v4_focal_tversky/args.json")
    p.add_argument("--data-root", default="datasets/waam_r8")
    p.add_argument("--split", default="val")
    p.add_argument("--frame", default="frame_0019")
    p.add_argument("--out-dir", default="reports/point_ply")
    p.add_argument("--device", default="cuda")
    p.add_argument("--use-pt-feat", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="override checkpoint pt_feat skip setting")
    p.add_argument("--use-style", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="override checkpoint Style-CVAE setting")
    return p


def write_ply(path: Path, xyz: np.ndarray, pred: np.ndarray,
              gt: np.ndarray, conf: np.ndarray) -> None:
    colors = COLORS[np.clip(pred, 0, len(COLORS) - 1)]
    with path.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        for name in ("x", "y", "z"):
            f.write(f"property float {name}\n")
        for name in ("red", "green", "blue"):
            f.write(f"property uchar {name}\n")
        f.write("property uchar pred\n")
        f.write("property uchar gt\n")
        f.write("property float confidence\n")
        f.write("end_header\n")
        for (x, y, z), rgb, p, g, c in zip(
            xyz, colors, pred, gt, conf,
        ):
            f.write(
                f"{x:.6f} {y:.6f} {z:.6f} "
                f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])} "
                f"{int(p)} {int(g)} {float(c):.6f}\n"
            )


def main() -> None:
    args = build_parser().parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, using CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    torch.manual_seed(0)

    base = json.loads(Path(args.args_json).read_text(encoding="utf-8"))
    base.update({
        "data_root": args.data_root,
        "val_split": args.split,
        "augment": False,
        "batch_size": 1,
        "num_workers": 0,
        "device": str(device),
    })
    if args.use_pt_feat is not None:
        base["use_pt_feat"] = bool(args.use_pt_feat)
    if args.use_style is not None:
        base["use_style"] = bool(args.use_style)
    model_args = SimpleNamespace(**base)

    dataset = build_native_dataset(
        model_args.data_root, model_args.val_split,
        patch_size=model_args.patch_size,
        roi_dilate=model_args.roi_dilate,
        max_tokens=model_args.max_tokens,
        max_points=model_args.max_points,
        require_label=True,
        seed=model_args.seed,
        roi_mode=model_args.roi_mode,
        roi_class=model_args.roi_class,
        point_include_background=model_args.point_include_background,
        augment=False,
    )
    item_ids = [
        i for i, (sample, _rid) in enumerate(dataset.items)
        if sample.name == args.frame
    ]
    if not item_ids:
        raise SystemExit(f"frame {args.frame!r} not found in {dataset.split_dir}")

    meta = dataset._read_meta(dataset.samples[0])
    extractor, adapter, fusion, _ = build_components_native(
        model_args, device, meta,
    )
    load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    adapter.eval()
    fusion.eval()

    merged: dict[tuple[int, int], dict] = {}
    with torch.inference_mode():
        for idx in item_ids:
            batch = move_native(collate_native([dataset[idx]]), device)
            out, _ = run_forward_native(
                batch, extractor, adapter, fusion, device, model_args,
                num_samples=1,
            )
            pl = out["pt_logits"][0]
            if pl.dim() == 3:
                pl = pl[0]
            logits = pl.float().cpu().numpy()
            xyz = batch["points"][0].cpu().numpy()
            uv = batch["point_uv"][0].cpu().numpy()
            gt = batch["point_labels"][0].cpu().numpy()
            uid = int(batch["roi_ids"][0])
            for p, u, g, lg in zip(xyz, uv, gt, logits):
                key = (int(round(float(u[0]))), int(round(float(u[1]))))
                slot = merged.get(key)
                if slot is None:
                    merged[key] = {
                        "xyz": p.astype(np.float64),
                        "logits": lg.astype(np.float64),
                        "count": 1,
                        "gt": int(g),
                        "roi": int(uid),
                    }
                else:
                    slot["logits"] += lg
                    slot["count"] += 1
            print(
                f"[roi {len(merged):6d}] {args.frame}:roi{int(uid)} "
                f"points={len(xyz)}",
                flush=True,
            )

    keys = sorted(merged)
    xyz = np.stack([merged[k]["xyz"] for k in keys])
    logits = np.stack([merged[k]["logits"] / merged[k]["count"] for k in keys])
    gt = np.asarray([merged[k]["gt"] for k in keys], dtype=np.uint8)
    prob = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    pred = prob.argmax(1).astype(np.uint8)
    conf = prob.max(1).astype(np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"{args.frame}_pt_pred.ply"
    gt_path = out_dir / f"{args.frame}_pt_gt.ply"
    write_ply(pred_path, xyz, pred, gt, conf)
    write_ply(gt_path, xyz, gt, gt, conf)

    stats = {
        "frame": args.frame,
        "rois": len(item_ids),
        "points": int(len(xyz)),
        "pred_counts": {
            str(c): int((pred == c).sum()) for c in range(len(COLORS))
        },
        "gt_counts": {
            str(c): int((gt == c).sum()) for c in range(len(COLORS))
        },
        "pred_ply": str(pred_path),
        "gt_ply": str(gt_path),
    }
    (out_dir / f"{args.frame}_pt_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()