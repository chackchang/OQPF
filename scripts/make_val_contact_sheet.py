"""Stack the per-frame ROI previews into ``vis_val_contact_sheet.png``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build validation contact sheet")
    p.add_argument("--root", required=True,
                   help="directory containing vis_frame_XXXX subdirectories")
    p.add_argument("--frames", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--zoom-name", default="pred_v8_final_roi_zoom.png")
    p.add_argument("--width", default=1800, type=int)
    p.add_argument("--label-height", default=38, type=int)
    return p


def main() -> None:
    args = build_parser().parse_args()
    root = Path(args.root)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # Pillow < 10
        font = ImageFont.load_default()

    rows = []
    for frame in args.frames:
        d = root / f"vis_{frame}"
        img = Image.open(d / args.zoom_name).convert("RGB")
        scale = args.width / img.width
        img = img.resize(
            (args.width, max(1, round(img.height * scale))), Image.BICUBIC
        )
        try:
            metrics = json.loads(
                (d / "metrics.json").read_text(encoding="utf-8")
            )
            block = metrics.get("raw", metrics.get("all_pixel"))
            text = (
                f"{frame}   image raw macro IoU={block['macro_iou']:.4f}   "
                f"P={block['macro_precision']:.4f}  R={block['macro_recall']:.4f}"
            )
        except (FileNotFoundError, KeyError):
            text = frame
        label = Image.new(
            "RGB", (args.width, args.label_height), "white"
        )
        ImageDraw.Draw(label).text(
            (10, 7), text, fill="black", font=font
        )
        rows.append((label, img))

    total_h = sum(lab.height + img.height for lab, img in rows)
    sheet = Image.new("RGB", (args.width, total_h), "white")
    y = 0
    for label, img in rows:
        sheet.paste(label, (0, y))
        y += label.height
        sheet.paste(img, (0, y))
        y += img.height
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"[contact-sheet] {out} {sheet.size}")


if __name__ == "__main__":
    main()
