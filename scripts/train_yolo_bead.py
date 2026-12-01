"""Convert LabelMe bead polygons to YOLO-seg and train/export a bead model.

The five ``data/yolo_train_data/<group>/`` folders each contain one native
image and one LabelMe JSON; every ``"label": "1"`` polygon is a bead instance.
The converter writes normalized YOLO-seg ``.txt`` labels (class 0 = bead),
copies the images into ``datasets/yolo_bead_seg`` and writes ``data.yaml``.

Examples
--------
    python scripts/train_yolo_bead.py --convert-only
    python scripts/train_yolo_bead.py \
        --val-image-stem 2026-11-13-13-50-13_SaveImage
    python scripts/train_yolo_bead.py --export-only \
        --weights runs/yolo_bead_seg/train/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "data" / "yolo_train_data"
DEFAULT_DST = ROOT / "datasets" / "yolo_bead_seg"
DEFAULT_ONNX = ROOT / "checkpoints" / "yolo_bead_seg.onnx"
DEPLOY_ONNX = (
    ROOT / "deploy" / "dist" / "OQPF_Server" / "checkpoints"
    / "yolo_bead_seg.onnx"
)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _find_image(group: Path, image_name: str, search_root: Path) -> Path | None:
    direct = group / image_name
    if direct.is_file():
        return direct
    stem = Path(image_name).stem
    for ext in IMAGE_EXTS:
        candidate = group / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    if not search_root.is_dir():
        return None
    matches = [
        p for p in search_root.rglob(Path(image_name).name)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    # Prefer non-test copies when a frame exists in several export folders.
    matches = [p for p in matches
               if "test" not in [part.lower() for part in p.parts]]
    if not matches:
        matches = [
            p for p in search_root.rglob(f"{stem}.*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
    return sorted(matches)[0] if matches else None


def convert(
    src: Path,
    dst: Path,
    search_root: Path,
    val_group: str,
    val_image_stem: str,
    val_index: int | None,
) -> tuple[Path, dict]:
    groups = sorted(d for d in src.iterdir() if d.is_dir())
    records = []
    for group in groups:
        jsons = sorted(group.glob("*.json"))
        if not jsons:
            print(f"[skip] {group.name}: no JSON")
            continue
        data = json.loads(jsons[0].read_text(encoding="utf-8"))
        image_name = str(data.get("imagePath") or "")
        image = _find_image(group, image_name, search_root)
        if image is None:
            print(f"[skip] {group.name}: image not found ({image_name})")
            continue
        width = float(data.get("imageWidth") or 3120)
        height = float(data.get("imageHeight") or 4096)
        polygons = []
        for shape in data.get("shapes", []):
            if str(shape.get("label")) != "1":
                continue
            if shape.get("shape_type", "polygon") != "polygon":
                continue
            points = shape.get("points") or []
            if len(points) < 3:
                continue
            polygons.append([
                (float(x) / width, float(y) / height) for x, y in points
            ])
        if not polygons:
            print(f"[skip] {group.name}: no bead polygons")
            continue
        records.append({
            "group": group.name,
            "image": image,
            "json": jsons[0],
            "polygons": polygons,
        })

    if len(records) < 2:
        raise SystemExit(f"need at least 2 usable groups, got {len(records)}")

    val = None
    if val_group:
        val = next((r for r in records if r["group"] == val_group), None)
    if val is None and val_image_stem:
        val = next(
            (r for r in records if r["image"].stem == val_image_stem), None
        )
    if val is None and val_index is not None:
        val = records[int(val_index) % len(records)]
    if val is None:
        val = records[-1]
    train = [r for r in records if r is not val]

    print("[split]")
    for record in records:
        role = "val  " if record is val else "train"
        print(f"  {role} {record['group']}: {record['image']} "
              f"({len(record['polygons'])} polygons)")

    for split in ("train", "val"):
        for sub in ("images", "labels"):
            directory = dst / sub / split
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)

    for split, selected in (("train", train), ("val", [val])):
        for record in selected:
            image = record["image"]
            stem = image.stem
            shutil.copy2(
                image, dst / "images" / split / f"{stem}{image.suffix.lower()}"
            )
            lines = []
            for polygon in record["polygons"]:
                coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in polygon)
                lines.append(f"0 {coords}")
            (dst / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )

    data_yaml = dst / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dst.resolve()).replace("\\", "/"),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "bead"},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(f"[data] {data_yaml}")
    return data_yaml, val


def train(args, data_yaml: Path) -> Path:
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        amp=False,
        workers=args.workers,
        flipud=0.5,
        fliplr=0.5,
        degrees=15.0,
        patience=args.patience,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=0,
        cache=False,
        plots=True,
        verbose=True,
    )
    best = Path(model.trainer.best)
    print(f"[train] best={best}")

    metrics = {}
    try:
        val = YOLO(str(best)).val(
            data=str(data_yaml), imgsz=args.imgsz, batch=args.batch,
            device=args.device, plots=False, verbose=False,
        )
        metrics = {
            "box_map50": float(val.box.map50),
            "box_map": float(val.box.map),
            "seg_map50": float(val.seg.map50),
            "seg_map": float(val.seg.map),
        }
        print("[val] " + json.dumps(metrics))
    except Exception as exc:  # pragma: no cover - best-effort reporting
        print(f"[warn] validation summary failed: {exc}")
    summary = {
        "best": str(best),
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "metrics": metrics,
    }
    summary_path = best.parent.parent / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train] summary={summary_path}")
    return best


def export_onnx(weights: Path, args) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    exported = Path(model.export(
        format="onnx", imgsz=args.imgsz, opset=12, simplify=True
    ))
    print(f"[export] {exported}")
    for target in (Path(args.onnx_out), Path(args.deploy_onnx_out)):
        if target.parent.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(exported, target)
            print(f"[export] copied -> {target}")
        else:
            print(f"[export] skip (missing dir): {target}")
    return exported


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LabelMe bead -> YOLO-seg")
    p.add_argument("--src", default=str(DEFAULT_SRC))
    p.add_argument("--dst", default=str(DEFAULT_DST))
    p.add_argument("--search-root", default=str(ROOT / "data"))
    p.add_argument("--val-group", default="")
    p.add_argument("--val-image-stem", default="")
    p.add_argument("--val-index", type=int, default=None)
    p.add_argument("--model", default="yolov8n-seg.pt")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--patience", type=int, default=200)
    p.add_argument("--project", default="runs/yolo_bead_seg")
    p.add_argument("--name", default="train")
    p.add_argument("--convert-only", action="store_true")
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--weights", default="")
    p.add_argument("--onnx-out", default=str(DEFAULT_ONNX))
    p.add_argument("--deploy-onnx-out", default=str(DEPLOY_ONNX))
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.export_only:
        if not args.weights:
            raise SystemExit("--export-only requires --weights")
        export_onnx(Path(args.weights), args)
        return

    data_yaml, _ = convert(
        Path(args.src),
        Path(args.dst),
        Path(args.search_root),
        args.val_group,
        args.val_image_stem,
        args.val_index,
    )
    if args.convert_only:
        return

    best = train(args, data_yaml)
    if not args.skip_export:
        export_onnx(best, args)


if __name__ == "__main__":
    main()