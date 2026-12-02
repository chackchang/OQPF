"""Convert LabelMe bead polygons to YOLO-seg and train/export a bead model.

The source tree is scanned recursively. Every directory containing a LabelMe
JSON and its matching image becomes one record; duplicate images (for example
a frame repeated in a block-level 标注 folder) are deduplicated by content,
preferring the denser block-level annotation. Every ``"label": "1"`` polygon
is a bead instance. The converter writes normalized YOLO-seg ``.txt`` labels
(class 0 = bead), copies the images into the destination and writes
``data.yaml`` plus a ``pairs.json`` manifest.

Examples
--------
    python scripts/train_yolo_bead.py --convert-only
    python scripts/train_yolo_bead.py --src data/yolo_train_data_2 \
        --dst datasets/yolo_bead_seg_v2 --val-fraction 0.2 \
        --model runs/segment/runs/yolo_bead_seg/train/weights/best.pt \
        --project runs/yolo_bead_seg_v2
    python scripts/train_yolo_bead.py --export-only \
        --weights runs/yolo_bead_seg_v2/train/weights/best.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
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


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_annotation(record: dict) -> bool:
    return "标注" in record["group"] or "標注" in record["group"]


def _record_priority(record: dict) -> tuple:
    return (
        not _is_annotation(record),
        -len(record["polygons"]),
        -sum(len(points) for points in record["polygons"]),
        len(record["group"]),
        record["group"],
    )


def convert(
    src: Path,
    dst: Path,
    search_root: Path,
    val_group: str,
    val_image_stem: str,
    val_index: int | None,
    val_fraction: float,
    val_seed: int,
    val_blocks: str,
) -> tuple[Path, list[dict]]:
    records = []
    for json_path in sorted(src.rglob("*.json")):
        group = json_path.parent
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[skip] {json_path}: {exc}")
            continue
        if not isinstance(data.get("shapes"), list):
            print(f"[skip] {json_path}: not a LabelMe JSON")
            continue
        image_name = str(data.get("imagePath") or "")
        image = _find_image(group, image_name, search_root)
        if image is None:
            print(f"[skip] {json_path}: image not found ({image_name})")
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
            print(f"[skip] {json_path}: no bead polygons")
            continue

        records.append({
            "group": group.relative_to(src).as_posix(),
            "image": image,
            "json": json_path,
            "polygons": polygons,
        })

    by_digest: dict[str, list[dict]] = {}
    for record in records:
        by_digest.setdefault(_md5(record["image"]), []).append(record)
    deduped = []
    for group in by_digest.values():
        chosen = sorted(group, key=_record_priority)[0]
        deduped.append(chosen)
        if len(group) > 1:
            dropped = ", ".join(
                r["group"] for r in group if r is not chosen
            )
            print(f"[dedupe] keep {chosen['group']} drop {dropped}")
    records = sorted(deduped, key=lambda record: record["group"])

    if len(records) < 2:
        raise SystemExit(f"need at least 2 usable pairs, got {len(records)}")

    if val_group:
        val = next((r for r in records if r["group"] == val_group), None)
        if val is None:
            val = next(
                (r for r in records if Path(r["group"]).name == val_group),
                None,
            )
        if val is None:
            raise SystemExit(f"--val-group matched no pair: {val_group}")
        val_records = [val]
    elif val_image_stem:
        val = next(
            (r for r in records if r["image"].stem == val_image_stem), None
        )
        if val is None:
            raise SystemExit(
                f"--val-image-stem matched no pair: {val_image_stem}"
            )
        val_records = [val]
    elif val_index is not None:
        val_records = [records[int(val_index) % len(records)]]
    elif val_blocks:
        wanted = {
            block.strip() for block in val_blocks.split(",") if block.strip()
        }
        val_records = [
            r for r in records if r["group"].split("/", 1)[0] in wanted
        ]
        if not val_records:
            raise SystemExit(f"--val-blocks matched no pair: {val_blocks}")
        if len(val_records) == len(records):
            raise SystemExit("--val-blocks selected every pair")
    elif val_fraction > 0:
        pool = records[:]
        random.Random(val_seed).shuffle(pool)
        n_val = max(1, min(len(records) - 1, round(len(records) * val_fraction)))
        val_records = pool[:n_val]
    else:
        val_records = [records[-1]]

    val_ids = {id(record) for record in val_records}
    train = [record for record in records if id(record) not in val_ids]
    if not train:
        raise SystemExit("no training pairs left after split")
    for index, record in enumerate(records):
        record["out_stem"] = f"{index:03d}_{record['image'].stem}"

    print("[split]")
    for record in records:
        role = "val  " if id(record) in val_ids else "train"
        print(f"  {role} {record['group']}: {record['image']} "
              f"({len(record['polygons'])} polygons)")

    for split in ("train", "val"):
        for sub in ("images", "labels"):
            directory = dst / sub / split
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)
    for cache in (dst / "labels").glob("*.cache*"):
        cache.unlink()

    manifest = []
    for split, selected in (("train", train), ("val", val_records)):
        for record in selected:
            image = record["image"]
            out_stem = record["out_stem"]
            shutil.copy2(
                image,
                dst / "images" / split / f"{out_stem}{image.suffix.lower()}",
            )
            lines = []
            for polygon in record["polygons"]:
                coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in polygon)
                lines.append(f"0 {coords}")
            (dst / "labels" / split / f"{out_stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            manifest.append({
                "split": split,
                "group": record["group"],
                "image": str(record["image"].resolve()),
                "json": str(record["json"].resolve()),
                "out_stem": out_stem,
                "polygons": len(record["polygons"]),
            })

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
    (dst / "pairs.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[data] {data_yaml} train={len(train)} val={len(val_records)}")
    return data_yaml, val_records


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
    p.add_argument("--val-fraction", type=float, default=0.0)
    p.add_argument("--val-seed", type=int, default=0)
    p.add_argument("--val-blocks", default="")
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
        args.val_fraction,
        args.val_seed,
        args.val_blocks,
    )
    if args.convert_only:
        return

    best = train(args, data_yaml)
    if not args.skip_export:
        export_onnx(best, args)


if __name__ == "__main__":
    main()