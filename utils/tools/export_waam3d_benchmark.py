"""Export WAAM beads to a MVTec 3D-AD compatible benchmark.

Directory layout::

    data/3D-AD/waam_bead/
      train/good/{rgb,xyz,gt}
      test/good/{rgb,xyz,gt}
      test/defect/{rgb,xyz,gt}
      dataset_stats.json
      samples.jsonl

Splitting is board-level.  By default the manifest ``split`` field is used:
``train`` frames come from the second/third/fourth boards and ``val`` frames
from the fifth board.  Every bead is exported as an independent RoI cropped
from the board image with a 16 px RGB buffer.  XYZ is stored as an organized
``[H, W, 3] float32`` array, background zero, only bead-mask points kept,
centred on the bead centroid and converted from millimetres to metres.

If a board contains no pure normal bead (the current WAAM capture has none),
the normal splits are created empty and ``normal_data_missing`` is set in the
stats.  The script still exports all valid defect beads, so it can be rerun
unchanged after normal data is added.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import label as connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DEFECT_NAMES = {
    2: ("depression", "depression"),
    3: ("spatter", "spatter"),
    4: ("lof", "lack_of_fusion"),
}
GT_MAPPING = {2: 1, 3: 2, 4: 3}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", default="datasets/waam_r8")
    p.add_argument("--manifest", default="datasets/waam_r8/split_manifest.json")
    p.add_argument("--out-root", default="data/3D-AD")
    p.add_argument("--class-name", default="waam_bead")
    p.add_argument("--min-defect-area", type=int, default=80,
                   help="minimum total defect pixels for test/defect")
    p.add_argument("--bead-buffer", type=int, default=16,
                   help="pixel buffer around the bead bbox in the RGB crop")
    p.add_argument("--overwrite", action="store_true",
                   help="remove an existing class directory before writing")
    return p


def empty_split(root: Path, subset: str) -> None:
    base = root / subset
    for sub in ("rgb", "xyz", "gt"):
        (base / sub).mkdir(parents=True, exist_ok=True)


def load_frame(frame_dir: Path):
    rgb = np.asarray(Image.open(frame_dir / "rgb.png").convert("RGB"))
    lab = np.asarray(Image.open(frame_dir / "label.png").convert("L"))
    rois = np.load(frame_dir / "rois.npz")
    points = np.load(frame_dir / "points.npz")
    return rgb, lab, rois, points


def bead_masks(lab: np.ndarray, rois) -> list[tuple[int, np.ndarray]]:
    """Return one connected bead mask per ROI token instance."""
    h, w = lab.shape
    coords = np.asarray(rois["coords"], dtype=np.int64)
    token_roi = np.asarray(rois["token_roi"], dtype=np.int64)
    gy, gx = (int(x) for x in np.asarray(rois["grid"]))
    patch = int(np.asarray(rois["patch_size"]))
    cc, n = connected_components(lab > 0)
    sizes = np.bincount(cc.ravel())
    sizes[0] = 0
    out = []
    for rid in np.unique(token_roi).tolist():
        tok = coords[token_roi == rid]
        tm = np.zeros((gy, gx), dtype=bool)
        tm[tok[:, 0], tok[:, 1]] = True
        pm = tm.repeat(patch, 0).repeat(patch, 1)[:h, :w]
        overlap = np.bincount(cc[pm].ravel(), minlength=n + 1)
        overlap[0] = 0
        best = int(overlap.argmax()) if len(overlap) > 1 else 0
        if best and overlap[best] >= 0.5 * sizes[best]:
            bead = cc == best
        else:
            bead = (lab > 0) & pm
        if bead.any():
            out.append((int(rid), bead))
    return out


def crop_bbox(mask: np.ndarray, buffer: int, shape: tuple[int, int]):
    ys, xs = np.nonzero(mask)
    y0 = max(0, int(ys.min()) - buffer)
    y1 = min(shape[0], int(ys.max()) + 1 + buffer)
    x0 = max(0, int(xs.min()) - buffer)
    x1 = min(shape[1], int(xs.max()) + 1 + buffer)
    return y0, y1, x0, x1


def xyz_crop(points, bead: np.ndarray, y0: int, y1: int, x0: int, x1: int):
    """Average points per pixel inside the bead and centre on their centroid."""
    xyz = np.asarray(points["xyz"], dtype=np.float32)
    uv = np.asarray(points["uv"], dtype=np.float32)
    sel = (
        (uv[:, 0] >= x0) & (uv[:, 0] < x1)
        & (uv[:, 1] >= y0) & (uv[:, 1] < y1)
    )
    if not sel.any():
        return None
    u = np.floor(uv[sel, 0]).astype(np.int64)
    v = np.floor(uv[sel, 1]).astype(np.int64)
    inside = bead[v, u]
    if not inside.any():
        return None
    u = u[inside] - x0
    v = v[inside] - y0
    vals = xyz[sel][inside]
    h, w = y1 - y0, x1 - x0
    sums = np.zeros((h, w, 3), dtype=np.float64)
    counts = np.zeros((h, w), dtype=np.float64)
    np.add.at(sums, (v, u), vals)
    np.add.at(counts, (v, u), 1.0)
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    valid = counts > 0
    canvas[valid] = (sums[valid] / counts[valid, None]).astype(np.float32)
    centroid = canvas[valid].mean(axis=0)
    canvas[valid] = (canvas[valid] - centroid) / 1000.0
    return canvas, int(valid.sum())


def write_sample(root: Path, subset: str, stem: str, rgb: np.ndarray,
                 xyz: np.ndarray, gt: np.ndarray) -> None:
    base = root / subset
    Image.fromarray(rgb).save(base / "rgb" / f"{stem}.png")
    tifffile.imwrite(base / "xyz" / f"{stem}.tiff", xyz.astype(np.float32))
    Image.fromarray(gt.astype(np.uint8)).save(base / "gt" / f"{stem}.png")


def main() -> None:
    args = build_parser().parse_args()
    source = Path(args.source_root)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    train_boards = sorted({str(e.get("board", "unknown")) for e in manifest
                           if e.get("split") == "train"})
    test_boards = sorted({str(e.get("board", "unknown")) for e in manifest
                          if e.get("split") == "val"})
    print(f"[boards] train={train_boards} test={test_boards}")

    class_root = Path(args.out_root) / args.class_name
    if class_root.exists():
        if not args.overwrite:
            raise SystemExit(
                f"{class_root} already exists; pass --overwrite to replace it"
            )
        shutil.rmtree(class_root)
    class_root.mkdir(parents=True, exist_ok=True)
    for subset in ("train/good", "test/good", "test/defect"):
        empty_split(class_root, subset)

    rows = []
    skipped = {"train_defect": 0, "train_borderline": 0,
               "test_below_min": 0, "no_points": 0}
    max_h = max_w = 0

    for entry in manifest:
        src_split = str(entry.get("split"))
        frame_id = str(entry.get("id"))
        board = str(entry.get("board", "unknown"))
        frame_dir = source / src_split / frame_id
        if not (frame_dir / "label.png").is_file():
            print(f"[warn] missing frame {frame_dir}")
            continue
        rgb, lab, rois, points = load_frame(frame_dir)
        for rid, bead in bead_masks(lab, rois):
            defect = np.isin(lab, [2, 3, 4]) & bead
            n_defect = int(defect.sum())
            counts = {c: int(((lab == c) & bead).sum()) for c in (1, 2, 3, 4)}
            if src_split == "train":
                if n_defect == 0:
                    subset = "train/good"
                elif n_defect < args.min_defect_area:
                    skipped["train_borderline"] += 1
                    continue
                else:
                    skipped["train_defect"] += 1
                    continue
            else:
                if n_defect == 0:
                    subset = "test/good"
                elif n_defect >= args.min_defect_area:
                    subset = "test/defect"
                else:
                    skipped["test_below_min"] += 1
                    continue

            y0, y1, x0, x1 = crop_bbox(bead, args.bead_buffer, lab.shape)
            made = xyz_crop(points, bead, y0, y1, x0, x1)
            if made is None:
                skipped["no_points"] += 1
                continue
            xyz, n_points = made
            rgb_c = rgb[y0:y1, x0:x1]
            gt_map = np.zeros_like(lab, dtype=np.uint8)
            for src, dst in GT_MAPPING.items():
                gt_map[lab == src] = dst
            gt_c = gt_map[y0:y1, x0:x1] * bead[y0:y1, x0:x1].astype(np.uint8)
            if subset.endswith("/good"):
                gt_c = np.zeros_like(gt_c)

            stem = f"{frame_id}_roi{rid:02d}"
            write_sample(class_root, subset, stem, rgb_c, xyz, gt_c)
            h, w = y1 - y0, x1 - x0
            max_h, max_w = max(max_h, h), max(max_w, w)
            row = {
                "sample_id": stem, "subset": subset, "source_split": src_split,
                "board": board, "frame": frame_id, "roi_id": rid,
                "crop_h": h, "crop_w": w, "crop_pixels": h * w,
                "bead_pixels": int(bead.sum()), "normal_pixels": counts[1],
                "depression_pixels": counts[2], "spatter_pixels": counts[3],
                "lof_pixels": counts[4], "defect_pixels": n_defect,
                "defect_ratio": n_defect / max(int(bead.sum()), 1),
                "valid_xyz_pixels": n_points,
            }
            rows.append(row)
            print(f"[{subset}] {stem} crop={h}x{w} defect={n_defect}")

    def count(subset: str) -> int:
        return sum(r["subset"] == subset for r in rows)

    stats = {
        "class_name": args.class_name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_root": str(source),
        "manifest": str(args.manifest),
        "board_split": {
            "train_boards": train_boards,
            "test_boards": test_boards,
        },
        "splits": {
            "train/good": count("train/good"),
            "test/good": count("test/good"),
            "test/defect": count("test/defect"),
        },
        "normal_data_missing": count("train/good") == 0 or count("test/good") == 0,
        "defect_class_counts": {
            name: {
                "beads": sum(
                    r[f"{key}_pixels"] > 0 for r in rows
                    if r["subset"] == "test/defect"
                ),
                "pixels": sum(
                    r[f"{key}_pixels"] for r in rows
                    if r["subset"] == "test/defect"
                ),
            }
            for key, name in DEFECT_NAMES.values()
        },
        "filters": {
            "min_defect_area": args.min_defect_area,
            "bead_buffer": args.bead_buffer,
            "skipped_train_defect_beads": skipped["train_defect"],
            "skipped_train_borderline_beads": skipped["train_borderline"],
            "skipped_test_below_min": skipped["test_below_min"],
            "skipped_no_points": skipped["no_points"],
        },
        "already_object_centered": True,
        "xyz_unit": "meter",
        "gt_mapping": {
            "0": "normal/background",
            "1": "depression (original class 2)",
            "2": "spatter (original class 3)",
            "3": "lack_of_fusion (original class 4)",
        },
        "max_crop_hw": [int(max_h), int(max_w)],
        "beads_total": len(rows),
    }
    (class_root / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (class_root / "samples.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()