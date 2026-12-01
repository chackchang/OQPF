"""Run the exported bead-seg ONNX model on one frame and draw instances.

Outputs (``vis_yolo_test/``):
    yolo_bead_seg_test.png            RGB + coloured instances + conf boxes
    yolo_bead_seg_test_instances.png  filled instance mask with IDs
    yolo_bead_seg_test_preview.png    downscaled overlay
    yolo_bead_seg_test_compare.png    RGB | GT | prediction
    yolo_metrics.json                 confidences, areas, GT mask IoU
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PALETTE = np.array([
    [230, 57, 70], [29, 185, 84], [0, 119, 255], [255, 165, 0],
    [155, 89, 182], [0, 206, 209], [255, 20, 147], [154, 205, 50],
    [255, 99, 71], [64, 224, 208], [238, 130, 238], [210, 180, 140],
], dtype=np.uint8)


def gt_bead_mask(gt_json: Path, h: int, w: int):
    data = json.loads(gt_json.read_text(encoding="utf-8"))
    mask = np.zeros((h, w), dtype=np.uint8)
    polygons = []
    for shape in data.get("shapes", []):
        if str(shape.get("label")) != "1":
            continue
        if shape.get("shape_type", "polygon") != "polygon":
            continue
        pts = np.asarray(shape.get("points") or [], dtype=np.float32)
        if len(pts) < 3:
            continue
        polygons.append(pts)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask, polygons


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO-seg bead acceptance visual")
    ap.add_argument("--onnx", default=str(ROOT / "checkpoints" / "yolo_bead_seg.onnx"))
    ap.add_argument(
        "--image",
        default=str(ROOT / "data" / "第二块" / "20" /
                    "2026-11-13-13-50-13_SaveImage.png"),
    )
    ap.add_argument(
        "--gt-json",
        default=str(ROOT / "data" / "第二块" / "20" /
                    "A_anisotropic_overlay_3120x4096.json"),
    )
    ap.add_argument("--out-dir", default=str(ROOT / "vis_yolo_test"))
    ap.add_argument("--imgsz", default=1024, type=int)
    ap.add_argument("--conf", default=0.25, type=float)
    ap.add_argument("--iou", default=0.45, type=float)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from ultralytics import YOLO

    image_path = Path(args.image)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pil = Image.open(image_path).convert("RGB")
    bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    # Ultralytics/OpenCV handle non-ASCII Windows paths poorly; predict on an
    # ASCII copy inside the output directory.
    input_copy = out_dir / "_input_for_yolo.png"
    pil.save(input_copy)
    model = YOLO(str(args.onnx), task="segment")
    result = model.predict(
        source=str(input_copy), imgsz=args.imgsz, conf=args.conf,
        iou=args.iou, device=args.device, verbose=False,
    )[0]
    input_copy.unlink(missing_ok=True)

    masks_xy = [] if result.masks is None else list(result.masks.xy)
    boxes = (result.boxes.xyxy.cpu().numpy()
             if result.boxes is not None else np.zeros((0, 4)))
    confs = (result.boxes.conf.cpu().numpy()
             if result.boxes is not None else np.zeros((0,)))

    overlay = bgr.copy()
    instance_mask = np.zeros((h, w, 3), dtype=np.uint8)
    pred_mask = np.zeros((h, w), dtype=np.uint8)
    areas = []
    for i, xy in enumerate(masks_xy):
        pts = np.round(np.asarray(xy, dtype=np.float32)).astype(np.int32)
        if len(pts) < 3:
            continue
        color = PALETTE[i % len(PALETTE)]
        layer = bgr.copy()
        cv2.fillPoly(layer, [pts], color.tolist())
        overlay = cv2.addWeighted(layer, 0.45, overlay, 0.55, 0)
        cv2.polylines(overlay, [pts], True, color.tolist(), 4)
        cv2.fillPoly(instance_mask, [pts], color.tolist())
        cv2.fillPoly(pred_mask, [pts], 1)
        areas.append(int(round(cv2.contourArea(pts))))
        if i < len(boxes):
            x1, y1, x2, y2 = boxes[i].astype(int)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color.tolist(), 4)
            label = f"id={i} conf={float(confs[i]):.3f}"
            cv2.putText(
                overlay, label, (x1 + 4, max(28, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, color.tolist(), 4,
                cv2.LINE_AA,
            )
        cx, cy = pts[:, 0].mean().astype(int), pts[:, 1].mean().astype(int)
        cv2.putText(
            instance_mask, f"{i}", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX,
            2.0, (255, 255, 255), 4, cv2.LINE_AA,
        )

    gt_mask, gt_polygons = gt_bead_mask(Path(args.gt_json), h, w)
    inter = int(((pred_mask > 0) & (gt_mask > 0)).sum())
    union = int(((pred_mask > 0) | (gt_mask > 0)).sum())
    mask_iou = float(inter / union) if union else 0.0

    cv2.imwrite(str(out_dir / "yolo_bead_seg_test.png"), overlay)
    cv2.imwrite(str(out_dir / "yolo_bead_seg_test_instances.png"), instance_mask)

    preview = cv2.resize(
        overlay, (1400, max(1, round(h * 1400 / w))),
        interpolation=cv2.INTER_AREA,
    )
    cv2.imwrite(str(out_dir / "yolo_bead_seg_test_preview.png"), preview)

    gt_color = np.zeros_like(bgr)
    gt_color[gt_mask > 0] = (0, 255, 0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gt_rgb = cv2.cvtColor(gt_color, cv2.COLOR_BGR2RGB)
    pred_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    panels = []
    for panel in (rgb, gt_rgb, pred_rgb):
        panels.append(cv2.resize(panel, (1200, max(1, round(h * 1200 / w))),
                                 interpolation=cv2.INTER_AREA))
    sep = np.full((panels[0].shape[0], 8, 3), 255, dtype=np.uint8)
    compare = np.concatenate(
        [panels[0], sep, panels[1], sep, panels[2]], axis=1
    )
    Image.fromarray(compare).save(out_dir / "yolo_bead_seg_test_compare.png")

    # High-resolution ROI crop around the bead plate for acceptance.
    ys, xs = np.nonzero((pred_mask > 0) | (gt_mask > 0))
    roi_bbox = None
    if len(ys):
        margin = 110
        y0 = max(0, int(ys.min()) - margin)
        y1 = min(h, int(ys.max()) + 1 + margin)
        x0 = max(0, int(xs.min()) - margin)
        x1 = min(w, int(xs.max()) + 1 + margin)
        roi_bbox = [int(y0), int(x0), int(y1), int(x1)]
        roi = (slice(y0, y1), slice(x0, x1))
        cv2.imwrite(str(out_dir / "yolo_bead_seg_test_roi.png"),
                    overlay[roi])
        roi_prev = cv2.resize(
            overlay[roi], (1400, max(1, round((y1 - y0) * 1400 / (x1 - x0)))),
            interpolation=cv2.INTER_AREA,
        )
        cv2.imwrite(str(out_dir / "yolo_bead_seg_test_roi_preview.png"),
                    roi_prev)
        roi_panels = [rgb[roi], gt_rgb[roi], pred_rgb[roi]]
        roi_sep = np.full((roi_panels[0].shape[0], 8, 3), 255,
                          dtype=np.uint8)
        Image.fromarray(np.concatenate(
            [roi_panels[0], roi_sep, roi_panels[1], roi_sep, roi_panels[2]],
            axis=1,
        )).save(out_dir / "yolo_bead_seg_test_compare_roi.png")

    metrics = {
        "image": str(image_path),
        "onnx": str(args.onnx),
        "imgsz": args.imgsz,
        "conf_thresh": args.conf,
        "iou_thresh": args.iou,
        "n_pred": int(len(masks_xy)),
        "confidences": [float(c) for c in confs],
        "instance_areas_px": areas,
        "gt_bead_polygons": int(len(gt_polygons)),
        "pred_mask_px": int((pred_mask > 0).sum()),
        "gt_mask_px": int((gt_mask > 0).sum()),
        "mask_iou": mask_iou,
        "roi_bbox_yxyx": roi_bbox,
    }
    (out_dir / "yolo_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()