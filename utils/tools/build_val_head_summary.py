"""Build README qualitative summaries for the RGB and point heads.

Runs the no-style checkpoint over the validation frames and writes:
  * reports/readme_val_summary/pthead_summary.jpg
  * reports/readme_val_summary/rgbhead_summary.jpg
  * reports/readme_val_summary/summary_all.jpg
Each frame row shows RGB, GT, and the selected head prediction overlaid on RGB.
Point-head predictions are projected at their native UV coordinates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import torch
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dataset.native_dataset import build_native_dataset, collate_native
from train import (
    build_components_native, load_checkpoint, move_native, run_forward_native,
)

COLORS = np.asarray([
    (0, 0, 0),
    (180, 180, 180),
    (255, 0, 0),
    (0, 100, 255),
    (255, 220, 0),
], dtype=np.uint8)
CLASS_NAMES = ["background", "bead", "depression", "spatter", "LOF"]
LEGEND = ["bead", "depression", "spatter", "LOF"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",
                   default="checkpoints/no-ptfeat_and_no-style/best_defect.pt")
    p.add_argument("--args-json",
                   default="checkpoints/no-ptfeat_and_no-style/args.json")
    p.add_argument("--data-root", default="datasets/waam_r8")
    p.add_argument("--split", default="val")
    p.add_argument("--skip-frames", nargs="*", default=["frame_0019"])
    p.add_argument("--frames", nargs="*", default=None,
                   help="explicit frame list; overrides --skip-frames")
    p.add_argument("--out-dir", default="reports/readme_val_summary")
    p.add_argument("--panel", default=360, type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--use-pt-feat", action=argparse.BooleanOptionalAction,
                   default=False)
    p.add_argument("--use-style", action=argparse.BooleanOptionalAction,
                   default=False)
    return p


def colorize(mask: np.ndarray) -> np.ndarray:
    return COLORS[np.clip(mask.astype(np.int64), 0, len(COLORS) - 1)]


def overlay_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    color = colorize(mask)
    fg = mask > 0
    alpha = np.where(mask >= 2, 0.65, 0.30).astype(np.float32)
    out = rgb.astype(np.float32).copy()
    out[fg] = (
        (1.0 - alpha[fg, None]) * out[fg]
        + alpha[fg, None] * color[fg].astype(np.float32)
    )
    return np.clip(out, 0, 255).astype(np.uint8)


def crop_box(mask: np.ndarray, margin: int = 50):
    ys, xs = np.nonzero(mask > 0)
    if len(ys) == 0:
        return 0, mask.shape[0], 0, mask.shape[1]
    return (
        max(0, int(ys.min()) - margin),
        min(mask.shape[0], int(ys.max()) + 1 + margin),
        max(0, int(xs.min()) - margin),
        min(mask.shape[1], int(xs.max()) + 1 + margin),
    )


def to_panel(img: np.ndarray, size: int) -> np.ndarray:
    pil = Image.fromarray(img)
    pil = ImageOps.pad(
        pil, (size, size), color=(255, 255, 255),
        method=Image.Resampling.LANCZOS,
    )
    return np.asarray(pil)


def merge_point_predictions(out, batch, merged):
    pl = out["pt_logits"][0]
    if pl.dim() == 3:
        pl = pl[0]
    logits = pl.float().cpu().numpy()
    uv = batch["point_uv"][0].cpu().numpy()
    for lg, u in zip(logits, uv):
        key = (int(round(float(u[0]))), int(round(float(u[1]))))
        slot = merged.get(key)
        if slot is None:
            merged[key] = [lg.astype(np.float64), 1]
        else:
            slot[0] += lg
            slot[1] += 1


def densify_point_mask(mask: np.ndarray, max_dist: float = 10.0) -> np.ndarray:
    """Fill small gaps between projected points with the nearest point label."""
    fg = mask > 0
    if not fg.any():
        return mask
    dist, (iy, ix) = distance_transform_edt(~fg, return_indices=True)
    out = np.zeros_like(mask)
    fill = dist <= max_dist
    out[fill] = mask[iy[fill], ix[fill]]
    return out


def build_frame_data(frame_dir: Path, item_ids, dataset, extractor, adapter,
                     fusion, model_args, device, patch: int):
    rgb = np.asarray(Image.open(frame_dir / "rgb.png").convert("RGB"))
    gt = np.asarray(Image.open(frame_dir / "label.png").convert("L"))
    h, w = gt.shape
    img_pred = np.zeros((h, w), dtype=np.uint8)
    merged = {}

    with torch.inference_mode():
        for item_id in item_ids:
            batch = move_native(collate_native([dataset[item_id]]), device)
            out, _ = run_forward_native(
                batch, extractor, adapter, fusion, device, model_args,
                num_samples=1,
            )
            pred = out["img_logits"][0].argmax(0).cpu().numpy()
            box = out["roi_boxes"][0].cpu().numpy()
            target = batch["roi_label"][0].cpu().numpy()
            valid = target != 255
            y0, x0, bh, bw = [int(v) for v in box]
            rh, rw = bh * patch, bw * patch
            rh, rw = min(rh, pred.shape[0]), min(rw, pred.shape[1])
            region = img_pred[
                y0 * patch:y0 * patch + rh, x0 * patch:x0 * patch + rw
            ]
            v = valid[:rh, :rw]
            region[v] = pred[:rh, :rw][v]
            merge_point_predictions(out, batch, merged)

    pt_pred = np.zeros((h, w), dtype=np.uint8)
    for (u, v), (logits, count) in merged.items():
        if 0 <= u < w and 0 <= v < h:
            pt_pred[v, u] = int(np.argmax(logits / count))
    pt_pred = densify_point_mask(pt_pred, max_dist=10.0)
    return rgb, gt, img_pred, pt_pred


def add_legend(fig):
    handles = [Patch(facecolor=np.asarray(COLORS[i]) / 255.0,
                     edgecolor="none", label=name)
               for i, name in enumerate(LEGEND, start=1)]
    fig.legend(
        handles=handles, loc="lower center", ncol=4, frameon=False,
        fontsize=10,
    )


def save_head_figure(frames, panels, head: str, out: Path, panel: int):
    rows = len(frames)
    fig, axes = plt.subplots(
        rows, 4, figsize=(14.8, 2.35 * rows), dpi=150,
        squeeze=False,
    )
    titles = ["RGB", "GT Mask", "Pred Mask", f"{head}-Head"]
    for r, frame in enumerate(frames):
        views = (
            panels[frame]["rgb"],
            panels[frame]["gt"],
            panels[frame]["rgbmask" if head == "RGB" else "ptmask"],
            panels[frame]["rgbhead" if head == "RGB" else "pthead"],
        )
        for c, view in enumerate(views):
            ax = axes[r, c]
            ax.imshow(to_panel(view, panel))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=13, weight="bold")
        axes[r, 0].set_ylabel(
            frame.replace("frame_", ""), fontsize=10,
            rotation=0, labelpad=24, va="center",
        )
    fig.suptitle(
        f"{head}-Head validation predictions", fontsize=15, weight="bold",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    add_legend(fig)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out}")


def save_combined(frames, panels, out: Path, panel: int):
    rows = 2 * len(frames)
    fig, axes = plt.subplots(
        rows, 4, figsize=(14.8, 2.25 * rows), dpi=150,
        squeeze=False,
    )
    for block, head in enumerate(("PT", "RGB")):
        titles = ["RGB", "GT Mask", "Pred Mask", f"{head}-Head"]
        start = block * len(frames)
        for r, frame in enumerate(frames):
            views = (
                panels[frame]["rgb"],
                panels[frame]["gt"],
                panels[frame]["ptmask" if head == "PT" else "rgbmask"],
                panels[frame]["pthead" if head == "PT" else "rgbhead"],
            )
            for c, view in enumerate(views):
                ax = axes[start + r, c]
                ax.imshow(to_panel(view, panel))
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(titles[c], fontsize=12, weight="bold")
            axes[start + r, 0].set_ylabel(
                frame.replace("frame_", ""), fontsize=9,
                rotation=0, labelpad=24, va="center",
            )
        axes[start, 0].text(
            -0.35, 1.35, f"{head}-Head", transform=axes[start, 0].transAxes,
            fontsize=15, weight="bold", ha="left", va="bottom",
        )
    fig.tight_layout(rect=(0, 0.025, 1, 0.99))
    add_legend(fig)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out}")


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
        "use_pt_feat": bool(args.use_pt_feat),
        "use_style": bool(args.use_style),
    })
    model_args = SimpleNamespace(**base)
    patch = int(model_args.patch_size)

    dataset = build_native_dataset(
        model_args.data_root, model_args.val_split,
        patch_size=patch,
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
    meta = dataset._read_meta(dataset.samples[0])
    extractor, adapter, fusion, _ = build_components_native(
        model_args, device, meta,
    )
    load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    adapter.eval()
    fusion.eval()

    by_frame = {}
    for idx, (sample, _rid) in enumerate(dataset.items):
        by_frame.setdefault(sample.name, []).append(idx)

    if args.frames:
        wanted = set(args.frames)
        frames = [p.name for p in dataset.samples if p.name in wanted and p.name in by_frame]
    else:
        frames = [
            p.name for p in dataset.samples
            if p.name not in set(args.skip_frames) and p.name in by_frame
        ]
    if not frames:
        raise SystemExit("no validation frames selected")

    panels = {}
    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for name in frames:
        frame_dir = dataset.split_dir / name
        rgb, gt, img_pred, pt_pred = build_frame_data(
            frame_dir, by_frame[name], dataset, extractor, adapter, fusion,
            model_args, device, patch,
        )
        gt_color = colorize(gt)
        rgb_head = overlay_mask(rgb, img_pred)
        pt_head = overlay_mask(rgb, pt_pred)
        y0, y1, x0, x1 = crop_box(gt | pt_pred)
        panels[name] = {
            "rgb": rgb[y0:y1, x0:x1],
            "gt": gt_color[y0:y1, x0:x1],
            "rgbmask": colorize(img_pred)[y0:y1, x0:x1],
            "ptmask": colorize(pt_pred)[y0:y1, x0:x1],
            "rgbhead": rgb_head[y0:y1, x0:x1],
            "pthead": pt_head[y0:y1, x0:x1],
        }
        for key, arr in panels[name].items():
            Image.fromarray(arr).save(frames_dir / f"{name}_{key}.jpg",
                                      quality=92)
        print(f"[frame] {name} rois={len(by_frame[name])}", flush=True)

    save_head_figure(
        frames, panels, "PT", out_dir / "pthead_summary.jpg", args.panel,
    )
    save_head_figure(
        frames, panels, "RGB", out_dir / "rgbhead_summary.jpg", args.panel,
    )
    save_combined(
        frames, panels, out_dir / "summary_all.jpg", args.panel,
    )


if __name__ == "__main__":
    main()