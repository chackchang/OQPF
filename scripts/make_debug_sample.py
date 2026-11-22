"""Build a DEBUG-ONLY aligned sample from a real RGB frame + labelme JSON.

WARNING
-------
The ``xyz.npy`` produced here is **synthetic** (a plane with a bump over the
annotated bead).  It is intentionally *not* the real point cloud because the
SDK alignment is not available yet.  Use this only to check that the training
code path runs end to end; do not use it for accuracy numbers.

Layout written::

    <out-root>/<split>/<sample-id>/
        rgb.png        (resized to --image-size)
        xyz.npy        [S,S,3] synthetic plane + bead bump
        label.png      [S,S]   class ids from configs/classes.yaml
        img_label.png  copy of label.png (image-side mask)
        pt_label.png   copy of label.png (point-side mask)

Example::

    python scripts/make_debug_sample.py \
        --frame-dir "data/第二块板，1" \
        --out-root datasets/waam_debug --sample-id frame_0001
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from dataset.classes import DEFAULT_PATH, load_classes
from dataset.labelme import render_labelme


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DEBUG-ONLY pseudo-aligned sample")
    p.add_argument("--frame-dir", required=True)
    p.add_argument("--out-root", default="datasets/waam_debug")
    p.add_argument("--split", default="train")
    p.add_argument("--sample-id", default="frame_0001")
    p.add_argument("--image-size", default=224, type=int)
    p.add_argument("--classes", default=str(DEFAULT_PATH),
                   help="class definition YAML")
    return p


def find_one(directory: Path, suffix: str) -> Path:
    matches = sorted(directory.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"no *{suffix} in {directory}")
    return matches[0]


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_classes(args.classes)
    frame = Path(args.frame_dir)
    rgb_path = find_one(frame, "SaveImage.png")
    json_path = find_one(frame, "SaveImage.json")

    out = Path(args.out_root) / args.split / args.sample_id
    out.mkdir(parents=True, exist_ok=True)

    size = args.image_size
    rgb = Image.open(rgb_path).convert("RGB")
    rgb.resize((size, size), Image.BICUBIC).save(out / "rgb.png")

    label = render_labelme(json_path, rgb.width, rgb.height, size, cfg)
    Image.fromarray(label, mode="L").save(out / "label.png")
    Image.fromarray(label, mode="L").save(out / "img_label.png")
    Image.fromarray(label, mode="L").save(out / "pt_label.png")

    # Synthetic organized cloud: a plate with a raised region over the bead.
    # Offsets keep every cell non-zero so the adapter's "all-zero = empty"
    # convention does not treat the plate as missing.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x = (xx - size / 2.0) * 0.5 + 1.0
    y = (yy - size / 2.0) * 0.5 + 1.0
    z = np.zeros((size, size), dtype=np.float32)
    z[label >= 1] = 5.0
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
    np.save(out / "xyz.npy", xyz)

    stats = ", ".join(
        f"{cdef.name}={int((label == cdef.id).sum())}"
        for cdef in cfg.sorted_by_priority()
    )
    print(f"[debug-sample] {out}")
    print(f"  label: {stats}")
    print("  WARNING: xyz.npy is SYNTHETIC (plane + bump), not the real cloud.")
    print("           Use build_aligned_sample.py + the SDK for real training.")


if __name__ == "__main__":
    main()
