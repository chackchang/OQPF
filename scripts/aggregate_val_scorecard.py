"""Aggregate per-frame image/point metrics into a final scorecard.

Image JSON files come from ``scripts/visualize_infer_output.py`` (the ``raw``
block is the argmax prediction).  Point JSON files come from
``scripts/eval_point_detail.py``.

Example::

    python scripts/aggregate_val_scorecard.py \
        --image-json checkpoints/oqpf_v8_final/vis_frame_0006/metrics.json \
                     checkpoints/oqpf_v8_final/vis_frame_0007/metrics.json \
                     checkpoints/oqpf_v8_final/vis_frame_0019/metrics.json \
        --point-json checkpoints/oqpf_v8_final/point_frame_0006.json \
                     checkpoints/oqpf_v8_final/point_frame_0007.json \
                     checkpoints/oqpf_v8_final/point_frame_0019.json \
        --out-dir checkpoints/oqpf_v8_final
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Aggregate validation scorecard")
    p.add_argument("--image-json", nargs="+", default=[])
    p.add_argument("--point-json", nargs="+", default=[])
    p.add_argument("--classes", default=str(CLASSES_PATH))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--image-key", default="raw",
                   choices=("raw", "all_pixel"),
                   help="image metrics block: raw argmax or postprocessed")
    return p


def _mean(values):
    return float(np.mean(values)) if values else None


def summarize(records: list[dict], n_cls: int, key: str) -> dict:
    """Per-class and macro means over frames where the class has support."""
    classes = []
    for c in range(n_cls):
        rows = []
        for rec in records:
            block = rec[key]
            if key in ("all_pixel", "raw", "all_point"):
                pc = block["per_class"][c]
            else:
                pc = block
            if int(pc.get("support", 0)) > 0:
                rows.append(pc)
        classes.append({
            "class": c,
            "frames": len(rows),
            "support": int(sum(int(r["support"]) for r in rows)),
            "precision": _mean([float(r["precision"]) for r in rows]),
            "recall": _mean([float(r["recall"]) for r in rows]),
            "iou": _mean([float(r["iou"]) for r in rows]),
            "f1": _mean([float(r["f1"]) for r in rows]),
        })
    present = [c for c in classes if c["frames"] > 0]
    fg = [c for c in present if c["class"] != 0]
    macro = {}
    for name, subset in (("all", present), ("foreground", fg)):
        macro[name] = {
            "precision": _mean([c["precision"] for c in subset]),
            "recall": _mean([c["recall"] for c in subset]),
            "iou": _mean([c["iou"] for c in subset]),
            "f1": _mean([c["f1"] for c in subset]),
        }
    return {"per_class": classes, "macro": macro}


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_classes(args.classes)
    n_cls = cfg.num_classes
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    image_records = [
        json.loads(Path(p).read_text(encoding="utf-8"))
        for p in args.image_json
    ]
    point_records = [
        json.loads(Path(p).read_text(encoding="utf-8"))
        for p in args.point_json
    ]
    image = summarize(image_records, n_cls, args.image_key) if image_records else None
    point = summarize(point_records, n_cls, "all_point") if point_records else None

    # Per-frame image macro IU for the contact sheet / scorecard.
    frame_rows = []
    for rec in image_records:
        block = rec[args.image_key]
        frame_rows.append({
            "frame": rec["frame"],
            "macro_precision": block["macro_precision"],
            "macro_recall": block["macro_recall"],
            "macro_iou": block["macro_iou"],
            "macro_f1": block["macro_f1"],
        })

    result = {
        "frames": [r["frame"] for r in image_records],
        "image": image,
        "point": point,
        "image_per_frame": frame_rows,
        "image_block": args.image_key,
    }
    (out / "final_scorecard.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def fmt(v):
        return "N/A" if v is None else f"{v:.4f}"

    lines = ["# Final validation scorecard", ""]
    if image:
        lines += [
            f"Image head ({args.image_key}), {len(image_records)} frames",
            "",
            "| class | frames | support | P | R | IoU |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for c in image["per_class"]:
            lines.append(
                f"| {c['class']} {cfg.name_of(c['class'])} | {c['frames']} | "
                f"{c['support']} | {fmt(c['precision'])} | "
                f"{fmt(c['recall'])} | {fmt(c['iou'])} |"
            )
        lines += [
            "",
            f"Image macro all: P={fmt(image['macro']['all']['precision'])} "
            f"R={fmt(image['macro']['all']['recall'])} "
            f"IoU={fmt(image['macro']['all']['iou'])}",
            f"Image macro foreground: P={fmt(image['macro']['foreground']['precision'])} "
            f"R={fmt(image['macro']['foreground']['recall'])} "
            f"IoU={fmt(image['macro']['foreground']['iou'])}",
            "",
        ]
    if point:
        lines += [
            f"Point head, {len(point_records)} frames",
            "",
            "| class | frames | support | P | R | IoU |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for c in point["per_class"]:
            lines.append(
                f"| {c['class']} {cfg.name_of(c['class'])} | {c['frames']} | "
                f"{c['support']} | {fmt(c['precision'])} | "
                f"{fmt(c['recall'])} | {fmt(c['iou'])} |"
            )
        lines += [
            "",
            f"Point macro all: P={fmt(point['macro']['all']['precision'])} "
            f"R={fmt(point['macro']['all']['recall'])} "
            f"IoU={fmt(point['macro']['all']['iou'])}",
            f"Point macro foreground: P={fmt(point['macro']['foreground']['precision'])} "
            f"R={fmt(point['macro']['foreground']['recall'])} "
            f"IoU={fmt(point['macro']['foreground']['iou'])}",
            "",
        ]
    (out / "final_scorecard.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("\n".join(lines))
    print("[saved]", out / "final_scorecard.json")
    print("[saved]", out / "final_scorecard.md")


if __name__ == "__main__":
    main()
