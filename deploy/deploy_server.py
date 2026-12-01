"""Standalone OQ-PF inference service for Windows production PCs.

No dependency on ``scripts/train.py``: the inference builder and checkpoint
loader are self-contained here, so a PyInstaller build never pulls the
training stack (losses, optimizers, dataloaders).

Two modes
---------
Server (double click / no arguments)::

    deploy_server.exe

Single-frame check::

    deploy_server.exe --sample-dir datasets/waam_official/val/frame_0020

The server reads ``deploy_config.json`` next to the executable (or this file
when run from source), serves ``GET /health`` and ``POST /predict`` on
``127.0.0.1:8000`` via Flask + waitress, and serialises inference with a lock.

A ``sample_dir`` may contain either ``rgb.png + points.npz`` (optionally
``label``/``rois.npz``) or a production layout ``rgb.png + points.pcd/.ply/
.txt/.npy`` plus ``calib.npz + calib_map.npy`` (or the same paths in the
config).  Bead RoIs come from a YOLOv8/v11-seg ONNX model
(``yolo_onnx_path``, CPUExecutionProvider) or a debug mask.  ``roi_mode`` is
``per_instance`` (default: one OQ-PF pass per detected bead, fragments below
``min_roi_tokens`` dropped) or ``union`` (all beads merged into one pass).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Repository location only used when running from source; in a PyInstaller
# build the project modules are bundled and the app dir is the exe folder.
SOURCE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_ROOT))
sys.path.insert(0, str(SOURCE_ROOT / "utils"))

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes
from dataset.native_roi import build_roi, points_to_tokens
from oqpf.native_adapter import NativeAdapter
from oqpf.native_fusion import TokenOQPFFusionBlock
from oqpf.pfa import PatchFeatureExtractor


# --------------------------------------------------------------------------- #
# Paths / configuration
# --------------------------------------------------------------------------- #
def get_app_dir() -> Path:
    """Directory next to the frozen exe, or the source directory in dev."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _resolve(app_dir: Path, value: str | None, default: str) -> Path:
    raw = Path(value or default)
    if raw.is_absolute():
        return raw
    candidate = app_dir / raw
    if candidate.exists():
        return candidate
    # Development fallback: allow running from the repository root.
    fallback = SOURCE_ROOT / raw
    return fallback if fallback.exists() else candidate


def _torch_load(path: Path):
    try:  # torch >= 2.0
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # torch 1.13 has no weights_only argument
        return torch.load(str(path), map_location="cpu")


# --------------------------------------------------------------------------- #
# Inference-only model builder (extracted from scripts/train.py)
# --------------------------------------------------------------------------- #
def _fill_missing_args(args: argparse.Namespace, num_classes: int):
    defaults = {
        "patch_size": 8, "roi_dilate": 2, "max_tokens": 8192,
        "max_points": 32768, "roi_mode": "per_instance", "roi_class": 1,
        "point_include_background": False, "local_radius": 1,
        "local_radius_rgb": 1, "local_radius_point": 2, "quality_radius": 1,
        "point_norm": "axis", "pt_use_fused": True, "local_mode": "conv",
        "local_apply_rgb": True, "local_apply_point": True,
        "local_scale_init": 0.1, "d": 256, "latent": 128, "vae_hidden": 128,
        "pt_knn": 8, "use_gate": False, "num_classes": num_classes,
        "rgb_backbone": "vit_base_patch8_224_dino", "rgb_ckpt": "",
        "rgb_pretrained": True, "xyz_backbone": "Point_MAE",
        "group_size": 128, "num_group": 1024,
        "point_ckpt": "checkpoints/pointmae_pretrain.pth",
        "point_pretrained": True, "finetune_point_blocks": 2,
        "finetune_point_stem": False,
    }
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    return args


def build_components_inference(args, device: torch.device,
                               meta: dict):
    extractor = PatchFeatureExtractor(
        device=device,
        rgb_backbone_name=args.rgb_backbone,
        rgb_ckpt_path=args.rgb_ckpt,
        rgb_pretrained=args.rgb_pretrained,
        xyz_backbone_name=args.xyz_backbone,
        group_size=args.group_size,
        num_group=args.num_group,
        point_ckpt_path=args.point_ckpt,
        point_pretrained=args.point_pretrained,
        finetune_point_blocks=args.finetune_point_blocks,
        finetune_point_stem=args.finetune_point_stem,
    ).to(device)
    adapter = NativeAdapter(
        extractor,
        patch_size=args.patch_size,
        grid_size=tuple(int(v) for v in meta["grid"]),
        native_hw=(int(meta["height"]), int(meta["width"])),
        quality_radius=args.quality_radius,
        point_norm=args.point_norm,
    ).to(device)
    fusion = TokenOQPFFusionBlock(
        num_classes=args.num_classes,
        d=args.d,
        latent=args.latent,
        vae_hidden=args.vae_hidden,
        pt_knn=args.pt_knn,
        patch_size=args.patch_size,
        local_radius=args.local_radius,
        local_radius_rgb=args.local_radius_rgb,
        local_radius_point=args.local_radius_point,
        local_mode=args.local_mode,
        local_apply_rgb=args.local_apply_rgb,
        local_apply_point=args.local_apply_point,
        local_scale_init=args.local_scale_init,
        pt_use_fused=args.pt_use_fused,
    ).to(device)
    return extractor, adapter, fusion


def load_checkpoint_inference(path: Path, extractor, fusion, adapter):
    ckpt = _torch_load(path)
    missing, unexpected = fusion.load_state_dict(ckpt["fusion"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"fusion checkpoint mismatch: missing={len(missing)} "
            f"unexpected={len(unexpected)}"
        )
    print("[deploy] fusion checkpoint: 0 missing / 0 unexpected", flush=True)
    if "point_backbone" in ckpt:
        extractor.backbone.xyz_backbone.load_state_dict(
            ckpt["point_backbone"], strict=False
        )
    if "adapter" in ckpt:
        adapter.load_state_dict(ckpt["adapter"], strict=False)
    return ckpt


# --------------------------------------------------------------------------- #
# Post-processing / point-cloud input helpers
# --------------------------------------------------------------------------- #
def postprocess_defects(canvas: np.ndarray, class_ids, kernel_size: int,
                        iterations: int = 1) -> np.ndarray:
    if kernel_size <= 0 or not class_ids:
        return canvas
    import cv2

    out = canvas.copy()
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (int(kernel_size), int(kernel_size))
    )
    for cid in class_ids:
        mask = (canvas == int(cid)).astype(np.uint8)
        closed = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel, iterations=int(iterations)
        )
        out[closed > 0] = int(cid)
    return out


def load_points(path: Path):
    """Load a raw point cloud (pcd/ply/txt/xyz/npy) -> xyz [N,3]."""
    suffix = path.suffix.lower()
    if suffix in {".pcd", ".ply"}:
        from point_rgb_transpose import read_pointcloud
        points, _, _ = read_pointcloud(path)
        return np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if suffix in {".txt", ".xyz"}:
        first = path.open("r", encoding="utf-8", errors="ignore").readline()
        skip = 1 if first.lstrip().startswith("//") else 0
        raw = np.loadtxt(str(path), skiprows=skip)
        raw = raw[None, :] if raw.ndim == 1 else raw
        return np.asarray(raw[:, :3], dtype=np.float64)
    if suffix == ".npy":
        arr = np.load(path)
        arr = arr[None, :] if arr.ndim == 1 else arr
        return np.asarray(arr[:, :3], dtype=np.float64)
    raise ValueError(f"unsupported point cloud format: {path.suffix}")


def project_points(points: np.ndarray, calib_path: Path, map_path: Path,
                   width: int, height: int):
    from point_rgb_transpose import (
        load_calib,
        project_3d_to_rgb_with_map,
    )

    intrinsic, calib = load_calib(str(calib_path))
    map_data = np.load(str(map_path))
    uv, in_image = project_3d_to_rgb_with_map(
        points, intrinsic, calib, map_data, width, height
    )
    uv = np.asarray(uv, dtype=np.float64)
    keep = np.asarray(in_image, dtype=bool) & np.isfinite(uv).all(axis=1)
    return uv, keep


# --------------------------------------------------------------------------- #
# Lightweight YOLOv8/v11-seg ONNX detector (no ultralytics dependency)
# --------------------------------------------------------------------------- #
class YOLOSegDetector:
    def __init__(self, onnx_path: Path, conf: float = 0.25,
                 iou: float = 0.45, imgsz: int = 1024):
        import onnxruntime as ort

        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _letterbox(self, rgb: np.ndarray):
        import cv2

        h, w = rgb.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (self.imgsz - nw) / 2.0, (self.imgsz - nh) / 2.0
        left, top = int(round(dw - 0.1)), int(round(dh - 0.1))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, (left, top, nw, nh)

    @staticmethod
    def _nms(boxes, scores, classes, iou_thresh):
        order = np.argsort(-scores)
        keep = []
        while order.size:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = ((boxes[i, 2] - boxes[i, 0])
                      * (boxes[i, 3] - boxes[i, 1]))
            area_r = ((boxes[rest, 2] - boxes[rest, 0])
                      * (boxes[rest, 3] - boxes[rest, 1]))
            iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
            drop = (iou > iou_thresh) & (classes[rest] == classes[i])
            order = rest[~drop]
        return np.asarray(keep, dtype=np.int64)

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """Run YOLO-seg and return a uint8 instance-ID mask [H,W]."""
        import cv2

        h, w = rgb.shape[:2]
        img, (left, top, nw, nh) = self._letterbox(rgb)
        blob = img.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        outputs = self.session.run(None, {self.input_name: blob})
        pred = next(a for a in outputs if a.ndim == 3)
        proto = next(a for a in outputs if a.ndim == 4)
        pred = pred[0]
        proto = proto[0]
        nm = proto.shape[0]
        # YOLO exports output0 as [1, 4+nc+nm, N]; accept the transposed
        # variant too, including the small-N case where C > N.
        if pred.shape[0] < pred.shape[1] or pred.shape[1] < 5 + nm:
            pred = pred.T
        nc = pred.shape[1] - 4 - nm
        if nc <= 0:
            raise ValueError(
                f"unexpected YOLO output shapes: {pred.shape} / {proto.shape}"
            )
        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:4 + nc]
        coef = pred[:, 4 + nc:]
        cls = cls_scores.argmax(axis=1)
        conf = cls_scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf
        if not bool(keep.any()):
            return np.zeros((h, w), dtype=np.uint8)

        xywh = boxes_xywh[keep]
        scores = conf[keep]
        classes = cls[keep]
        coef = coef[keep]
        boxes = np.stack([
            xywh[:, 0] - xywh[:, 2] / 2.0,
            xywh[:, 1] - xywh[:, 3] / 2.0,
            xywh[:, 0] + xywh[:, 2] / 2.0,
            xywh[:, 1] + xywh[:, 3] / 2.0,
        ], axis=1)
        order = self._nms(boxes, scores, classes, self.iou)
        if order.size == 0:
            return np.zeros((h, w), dtype=np.uint8)
        boxes, scores = boxes[order], scores[order]

        flat_proto = proto.reshape(nm, -1)
        masks = 1.0 / (1.0 + np.exp(-(coef[order] @ flat_proto)))
        masks = masks.reshape(-1, proto.shape[1], proto.shape[2])

        roi = np.zeros((h, w), dtype=np.uint8)
        inst_id = 0
        for k in range(len(masks)):
            m = cv2.resize(
                masks[k], (self.imgsz, self.imgsz),
                interpolation=cv2.INTER_LINEAR,
            )
            x1, y1, x2, y2 = np.round(boxes[k]).astype(np.int32)
            x1 = int(np.clip(x1, 0, self.imgsz))
            y1 = int(np.clip(y1, 0, self.imgsz))
            x2 = int(np.clip(x2, 0, self.imgsz))
            y2 = int(np.clip(y2, 0, self.imgsz))
            cropped = np.zeros_like(m)
            if x2 > x1 and y2 > y1:
                cropped[y1:y2, x1:x2] = m[y1:y2, x1:x2]
            m = cropped[top:top + nh, left:left + nw]
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            pick = (m > 0.5) & (roi == 0)
            if int(pick.sum()) < 1000:
                continue
            inst_id += 1
            roi[pick] = np.uint8(inst_id)
        return roi


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class OQPFDeployEngine:
    def __init__(self, config_path: str | None = None,
                 device_override: str | None = None):
        self.app_dir = get_app_dir()
        self.config = self._load_config(config_path)
        self.lock = threading.Lock()

        classes_path = _resolve(
            self.app_dir, self.config.get("classes"), "classes.yaml"
        )
        if not classes_path.exists():
            classes_path = CLASSES_PATH
        self.class_cfg = load_classes(str(classes_path))

        ckpt_path = _resolve(
            self.app_dir, self.config.get("checkpoint"),
            "checkpoints/oqpf_labelme6_seed2026_r5/best.pt",
        )
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

        req_device = device_override or self.config.get("device", "auto")
        if req_device == "auto":
            req_device = "cuda" if torch.cuda.is_available() else "cpu"
        if req_device.startswith("cuda") and not torch.cuda.is_available():
            print("[deploy] CUDA unavailable, falling back to CPU", flush=True)
            req_device = "cpu"
        self.device = torch.device(req_device)

        ckpt = _torch_load(ckpt_path)
        model_args = argparse.Namespace(**ckpt.get("args", {}))
        model_args = _fill_missing_args(model_args, self.class_cfg.num_classes)
        model_args.num_classes = self.class_cfg.num_classes
        model_args.device = str(self.device)

        # Resolve backbone weights relative to the executable.
        cfg_rgb = self.config.get("rgb_ckpt")
        cfg_pt = self.config.get("point_ckpt")
        if cfg_rgb:
            model_args.rgb_ckpt = str(_resolve(self.app_dir, cfg_rgb, cfg_rgb))
        elif model_args.rgb_ckpt:
            model_args.rgb_ckpt = str(_resolve(
                self.app_dir, model_args.rgb_ckpt, model_args.rgb_ckpt
            ))
        if cfg_pt:
            model_args.point_ckpt = str(_resolve(self.app_dir, cfg_pt, cfg_pt))
        elif model_args.point_ckpt:
            model_args.point_ckpt = str(_resolve(
                self.app_dir, model_args.point_ckpt, model_args.point_ckpt
            ))

        self.args = model_args
        self.patch_size = int(model_args.patch_size)
        self.height = int(self.config.get("height", 4096))
        self.width = int(self.config.get("width", 3120))
        self.meta = {
            "height": self.height,
            "width": self.width,
            "patch_size": self.patch_size,
            "grid": [self.height // self.patch_size,
                     self.width // self.patch_size],
        }
        self.checkpoint_path = ckpt_path
        self.roi_mode = str(
            self.config.get("roi_mode", "per_instance")
        ).lower()
        if self.roi_mode not in {"union", "per_instance"}:
            raise ValueError(
                f"roi_mode must be 'union' or 'per_instance', "
                f"got {self.roi_mode!r}"
            )
        self.min_roi_tokens = int(self.config.get("min_roi_tokens", 20))
        self.roi_dilate = int(self.config.get("roi_dilate",
                                              model_args.roi_dilate))

        self.yolo = None
        yolo_path = _resolve(
            self.app_dir,
            self.config.get("yolo_onnx_path"),
            "checkpoints/yolo_bead_seg.onnx",
        )
        if yolo_path.is_file():
            self.yolo = YOLOSegDetector(
                yolo_path,
                conf=float(self.config.get("yolo_conf_thresh", 0.25)),
                iou=float(self.config.get("yolo_iou_thresh", 0.45)),
                imgsz=int(self.config.get("yolo_imgsz", 1024)),
            )
            print(f"[deploy] YOLO-seg: {yolo_path}", flush=True)
        else:
            print(f"[deploy] WARN: YOLO ONNX not found: {yolo_path}",
                  flush=True)
        debug_mask = self.config.get("debug_roi_mask_path")
        self.debug_roi_mask = (
            _resolve(self.app_dir, debug_mask, debug_mask)
            if debug_mask else None
        )
        self.max_tokens = int(self.config.get("max_tokens",
                                              model_args.max_tokens))
        self.max_points = int(self.config.get("max_points",
                                              model_args.max_points))
        self.morph_kernel = int(self.config.get("morph_kernel", 9))
        self.morph_iterations = int(self.config.get("morph_iterations", 1))
        self.morph_classes = list(self.config.get("morph_classes", [2]))

        self.extractor, self.adapter, self.fusion = \
            build_components_inference(
                model_args, self.device, self.meta
            )
        load_checkpoint_inference(
            ckpt_path, self.extractor, self.fusion, self.adapter
        )
        self.extractor.eval()
        self.adapter.eval()
        self.fusion.eval()
        self._warmup()
        print(f"[deploy] ready on {self.device} ({ckpt_path})", flush=True)

    def _load_config(self, path: str | None) -> dict:
        candidates = []
        if path:
            candidates.append(Path(path))
        candidates += [
            self.app_dir / "deploy_config.json",
            SOURCE_ROOT / "deploy_config.json",
        ]
        for candidate in candidates:
            if candidate.is_file():
                cfg = json.loads(candidate.read_text(encoding="utf-8"))
                print(f"[deploy] config: {candidate}", flush=True)
                return cfg
        print("[deploy] no deploy_config.json, using built-in defaults",
              flush=True)
        return {}

    @torch.no_grad()
    def _warmup(self):
        p = self.patch_size
        n = 16
        coords = torch.tensor(
            [[y, x] for y in range(4) for x in range(4)],
            dtype=torch.long, device=self.device,
        ).unsqueeze(0)
        rgb = torch.zeros(1, n, 3, p, p, device=self.device)
        mask = torch.ones(1, n, dtype=torch.bool, device=self.device)
        npts = 128
        pts = torch.rand(1, npts, 3, device=self.device) * 100.0
        uv = torch.rand(npts, 2, device=self.device) * torch.tensor(
            [self.width, self.height], device=self.device, dtype=torch.float32
        )
        tok = torch.zeros(npts, dtype=torch.long, device=self.device)
        lab = torch.zeros(npts, dtype=torch.long, device=self.device)
        valid = torch.ones(npts, dtype=torch.bool, device=self.device)
        patches = self.adapter(
            rgb, coords, mask, [pts[0]], [uv], [tok], [lab], [valid],
            img_token_valid=mask, pt_token_valid=mask,
            points_per_pixel=torch.tensor([1.0], device=self.device),
        )
        self.fusion(
            patches["rgb_tokens"], patches["pt_tokens"],
            patches["patch_coords"], patches["token_mask"],
            patches["token_has_point"], patches["grid_size"],
            pt_geom_tokens=patches["pt_geom_tokens"],
            quality=patches["s_P"], point_feat=patches["point_feat"],
            point_xyz=patches["point_xyz"],
            point_geom=patches["point_geom"],
            point_uv=patches["point_uv"],
            point_token=patches["point_token"],
            point_valid=patches["point_valid"], sample=False,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _mask_from_npz(self, sample_dir: Path, h: int, w: int):
        """Build an ROI mask from native ``rois.npz`` / ``roi.npz``."""
        p = self.patch_size
        rois_path = sample_dir / "rois.npz"
        if rois_path.is_file():
            z = np.load(rois_path)
            coords = np.asarray(z["coords"], dtype=np.int64)
            token_roi = np.asarray(z["token_roi"], dtype=np.int64)
            mask = np.zeros((h, w), dtype=np.uint8)
            # ``rois.npz`` numbers instances from 0; deploy masks reserve 0
            # for background, so shift every ROI id by one.
            for (y, x), rid in zip(coords, token_roi):
                if rid >= 0:
                    mask[y * p:(y + 1) * p, x * p:(x + 1) * p] = np.uint8(
                        rid + 1
                    )
            n = int(len(np.unique(token_roi[token_roi >= 0])))
            if n:
                print(f"[deploy] ROI mask from rois.npz ({n} instances)",
                      flush=True)
                return mask
        roi_path = sample_dir / "roi.npz"
        if roi_path.is_file():
            z = np.load(roi_path)
            coords = np.asarray(z["coords"], dtype=np.int64)
            mask = np.zeros((h, w), dtype=np.uint8)
            for y, x in coords:
                mask[y * p:(y + 1) * p, x * p:(x + 1) * p] = 1
            print("[deploy] ROI mask from roi.npz (1 instance)", flush=True)
            return mask
        return None

    # ---------------------------- ROI helpers ---------------------------- #
    def _roi_mask_for(self, rgb, h, w, mask_path=None):
        """YOLO-seg output, or a debug mask (.png/.json) supplied out of band."""
        path = Path(mask_path) if mask_path else None
        if path is None and self.debug_roi_mask is not None:
            if self.debug_roi_mask.is_file():
                path = self.debug_roi_mask
        if path is not None:
            if path.suffix.lower() == ".json":
                import cv2

                data = json.loads(path.read_text(encoding="utf-8"))
                shapes = [
                    s for s in data.get("shapes", [])
                    if s.get("shape_type", "polygon") == "polygon"
                    and len(s.get("points", [])) >= 3
                ]

                def _label_id(shape):
                    label = shape.get("label")
                    if label is None:
                        return None
                    cid = self.class_cfg.map_labelme_name(label)
                    if cid is not None:
                        return cid
                    text = str(label).strip().lower()
                    for i in range(self.class_cfg.num_classes):
                        if text == str(self.class_cfg.name_of(i)).strip().lower():
                            return i
                    return None

                ids = [_label_id(s) for s in shapes]
                has_defect = any(cid is not None and cid >= 2 for cid in ids)
                if has_defect:
                    keep = [s for s, cid in zip(shapes, ids) if cid == 1]
                    if not keep:
                        print("[deploy] WARN: LabelMe JSON has defect labels "
                              "but no bead polygon; using all polygons",
                              flush=True)
                        keep = shapes
                else:
                    keep = shapes

                jw, jh = data.get("imageWidth"), data.get("imageHeight")
                sx = float(w) / float(jw) if jw else 1.0
                sy = float(h) / float(jh) if jh else 1.0
                mask = np.zeros((h, w), dtype=np.uint8)
                for inst_id, shape in enumerate(keep, start=1):
                    pts = np.asarray(shape["points"], dtype=np.float32)
                    if sx != 1.0 or sy != 1.0:
                        pts = pts * np.asarray([sx, sy], dtype=np.float32)
                    pts = np.round(pts).astype(np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(mask, [pts], color=int(inst_id))
                print(f"[deploy] ROI mask from {path.name}: "
                      f"{len(keep)} bead polygons", flush=True)
                return mask

            mask = np.asarray(Image.open(path).convert("L"))
            if mask.shape != (h, w):
                import cv2
                mask = cv2.resize(
                    mask, (w, h), interpolation=cv2.INTER_NEAREST
                )
            return mask.astype(np.uint8)
        if self.yolo is None:
            raise RuntimeError(
                "YOLO ONNX is not loaded and no roi_mask_path was provided; "
                "set yolo_onnx_path or debug_roi_mask_path"
            )
        return self.yolo.predict(rgb)


    @staticmethod
    def _point_mask_for(uv, mask, h, w):
        """Points whose projected pixel falls inside ``mask``."""
        uv = np.asarray(uv, dtype=np.float64)
        u = uv[:, 0]
        v = uv[:, 1]
        valid = (
            np.isfinite(u) & np.isfinite(v)
            & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        )
        xi = np.zeros(len(uv), dtype=np.int64)
        yi = np.zeros(len(uv), dtype=np.int64)
        xi[valid] = np.clip(np.floor(u[valid]).astype(np.int64), 0, w - 1)
        yi[valid] = np.clip(np.floor(v[valid]).astype(np.int64), 0, h - 1)
        out = np.zeros(len(uv), dtype=bool)
        out[valid] = np.asarray(mask)[yi[valid], xi[valid]] > 0
        return out.astype(np.uint8)

    def _roi_sets(self, roi_mask, uv, h, w, p):
        roi_mask = np.asarray(roi_mask)
        if roi_mask.shape != (h, w):
            raise ValueError(
                f"roi mask shape {roi_mask.shape} != image {(h, w)}"
            )
        if not bool((roi_mask > 0).any()):
            return []

        if self.roi_mode == "union":
            union = (roi_mask > 0).astype(np.uint8)
            roi = build_roi(
                union, uv, self._point_mask_for(uv, union, h, w),
                h, w, p, dilate=self.roi_dilate,
            )
            if len(roi["coords"]) == 0:
                return []
            return [(
                roi["coords"], roi["img_token_valid"],
                roi["pt_token_valid"], roi["point_token"],
            )]

        sets = []
        for rid in np.unique(roi_mask):
            if int(rid) == 0:
                continue
            inst = (roi_mask == rid).astype(np.uint8)
            roi = build_roi(
                inst, uv, self._point_mask_for(uv, inst, h, w),
                h, w, p, dilate=self.roi_dilate,
            )
            if len(roi["coords"]) < self.min_roi_tokens:
                continue
            sets.append((
                roi["coords"], roi["img_token_valid"],
                roi["pt_token_valid"], roi["point_token"],
            ))
        return sets

    def _cap_roi(self, coords, img_valid, pt_valid, point_token, xyz, uv,
                 h, w, p):
        rng = np.random.default_rng(0)
        if len(coords) > self.max_tokens:
            prefer = np.nonzero(img_valid | pt_valid)[0]
            rest = np.nonzero(~(img_valid | pt_valid))[0]
            if len(prefer) >= self.max_tokens:
                keep = rng.choice(prefer, self.max_tokens, replace=False)
            else:
                room = self.max_tokens - len(prefer)
                fill = (rng.choice(rest, room, replace=False)
                        if len(rest) > room else rest)
                keep = np.concatenate([prefer, fill])
            keep = np.sort(keep)
            coords = coords[keep]
            img_valid = img_valid[keep]
            pt_valid = pt_valid[keep]
            point_token = points_to_tokens(uv, None, coords, h, w, p)

        keep = point_token >= 0
        xyz, uv, point_token = (
            xyz[keep], uv[keep], point_token[keep]
        )
        if len(xyz) > self.max_points:
            sub = np.sort(rng.choice(
                len(xyz), self.max_points, replace=False
            ))
            xyz, uv, point_token = xyz[sub], uv[sub], point_token[sub]
        return coords, img_valid, pt_valid, point_token, xyz, uv

    @torch.no_grad()
    def _run_roi(self, coords, img_valid, pt_valid, point_token, xyz, uv,
                 rgb, h, w):
        p = self.patch_size
        if len(coords) == 0 or len(xyz) < int(self.args.group_size):
            return None

        ys = coords[:, 0] * p
        xs = coords[:, 1] * p
        yi = ys[:, None, None] + np.arange(p)[None, :, None]
        xi = xs[:, None, None] + np.arange(p)[None, None, :]
        patches = rgb[yi, xi].astype(np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        patches = (patches - mean) / std
        patches = np.transpose(patches, (0, 3, 1, 2)).copy()

        to = lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device)
        rgb_t = to(patches)
        coords_t = to(coords.astype(np.int64))
        token_mask = torch.ones((1, len(coords)), dtype=torch.bool,
                                device=self.device)
        point_t = torch.from_numpy(xyz).unsqueeze(0).to(self.device)
        uv_t = torch.from_numpy(uv.astype(np.float32)).unsqueeze(0).to(self.device)
        ptok_t = torch.from_numpy(point_token.astype(np.int64)).unsqueeze(0).to(self.device)
        plab_t = torch.zeros(
            (1, len(xyz)), dtype=torch.long, device=self.device
        )
        pval_t = torch.ones_like(plab_t, dtype=torch.bool)
        img_valid_t = torch.from_numpy(img_valid).unsqueeze(0).to(self.device)
        pt_valid_t = torch.from_numpy(pt_valid).unsqueeze(0).to(self.device)
        ppp = torch.tensor([float(len(xyz)) / float(max(h * w, 1))])

        patches_out = self.adapter(
            rgb_t, coords_t, token_mask, [point_t[0]], [uv_t[0]],
            [ptok_t[0]], [plab_t[0]], [pval_t[0]], img_valid_t, pt_valid_t,
            points_per_pixel=ppp,
        )
        out = self.fusion(
            patches_out["rgb_tokens"], patches_out["pt_tokens"],
            patches_out["patch_coords"], patches_out["token_mask"],
            patches_out["token_has_point"], patches_out["grid_size"],
            pt_geom_tokens=patches_out["pt_geom_tokens"],
            quality=patches_out["s_P"],
            point_feat=patches_out["point_feat"],
            point_xyz=patches_out["point_xyz"],
            point_geom=patches_out["point_geom"],
            point_uv=patches_out["point_uv"],
            point_token=patches_out["point_token"],
            point_valid=patches_out["point_valid"],
            sample=False,
        )
        probs = torch.softmax(out["img_logits"][0], dim=0)
        pt_weight = float(self.config.get("pt_blend_weight", 0.0))
        if (pt_weight > 0.0 and out.get("pt_logits")
                and out["pt_logits"][0].shape[1] > 0):
            import cv2

            pt_probs = torch.softmax(
                out["pt_logits"][0][0], dim=-1
            ).cpu().numpy()                                  # [P,C]
            uv_np = uv_t[0].cpu().numpy()                    # [P,2]
            box = out["roi_boxes"][0].tolist()               # [y0,x0,bh,bw]
            off_x = box[1] * self.patch_size
            off_y = box[0] * self.patch_size
            h_roi, w_roi = probs.shape[1], probs.shape[2]

            pt_grid = np.zeros(
                (probs.shape[0], h_roi, w_roi), dtype=np.float32
            )
            pt_cnt = np.zeros((h_roi, w_roi), dtype=np.float32)
            px = np.clip(
                np.round(uv_np[:, 0] - off_x).astype(np.int32),
                0, w_roi - 1,
            )
            py = np.clip(
                np.round(uv_np[:, 1] - off_y).astype(np.int32),
                0, h_roi - 1,
            )
            for c_idx in range(probs.shape[0]):
                np.add.at(pt_grid[c_idx], (py, px), pt_probs[:, c_idx])
            np.add.at(pt_cnt, (py, px), 1.0)

            if bool((pt_cnt > 0).any()):
                cnt_blur = cv2.GaussianBlur(pt_cnt, (9, 9), 0)
                valid_blur = cnt_blur > 1e-4
                pt_t = torch.from_numpy(pt_grid).to(probs.device)
                for c_idx in range(probs.shape[0]):
                    ch_blur = cv2.GaussianBlur(pt_grid[c_idx], (9, 9), 0)
                    norm_ch = np.where(
                        valid_blur,
                        ch_blur / np.maximum(cnt_blur, 1e-4),
                        0.0,
                    )
                    pt_t[c_idx] = torch.from_numpy(norm_ch).to(
                        probs.device
                    )
                vb_t = torch.from_numpy(valid_blur).to(probs.device)
                probs = torch.where(
                    vb_t.unsqueeze(0),
                    (1.0 - pt_weight) * probs + pt_weight * pt_t,
                    probs,
                )

        pred = probs.argmax(0).cpu().numpy().astype(np.uint8)
        box = out["roi_boxes"][0].cpu().numpy().astype(np.int64)
        return box, pred

    def infer_canvas(self, rgb, xyz, uv, roi_mask, h, w):
        canvas = np.zeros((h, w), dtype=np.uint8)
        rois_count = 0
        for coords, img_v, pt_v, pnt in self._roi_sets(
            roi_mask, uv, h, w, self.patch_size
        ):
            coords, img_v, pt_v, pnt, xyz_i, uv_i = self._cap_roi(
                coords, img_v, pt_v, pnt, xyz, uv, h, w, self.patch_size,
            )
            res = self._run_roi(
                coords, img_v, pt_v, pnt, xyz_i, uv_i, rgb, h, w,
            )
            if res is None:
                continue
            box, pred_dense = res
            y0, x0, bh, bw = [int(v) for v in box]
            p = self.patch_size
            rh, rw = bh * p, bw * p
            canvas[y0 * p:y0 * p + rh, x0 * p:x0 * p + rw] = (
                pred_dense[:rh, :rw]
            )
            rois_count += 1
        canvas = postprocess_defects(
            canvas, self.morph_classes, self.morph_kernel,
            self.morph_iterations,
        )
        return canvas, rois_count

    # ----------------------------- public API ----------------------------- #
    @staticmethod
    def _find_pointcloud(sample_dir: Path):
        preferred = [
            sample_dir / "points.pcd",
            sample_dir / "points.ply",
            sample_dir / "points.txt",
            sample_dir / "points.xyz",
            sample_dir / "points.npy",
        ]
        typed = (sorted(sample_dir.glob("*.pcd"))
                 + sorted(sample_dir.glob("*.ply"))
                 + sorted(sample_dir.glob("*.txt"))
                 + sorted(sample_dir.glob("*.npy")))
        for path in preferred + typed:
            if path.is_file():
                return path
        return None

    def predict_sample(self, sample_dir: str | Path,
                       out_path: str | Path | None = None,
                       roi_mask_path: str | None = None) -> dict:
        t0 = time.time()
        sample_dir = Path(sample_dir)
        meta_path = sample_dir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            h, w = int(meta["height"]), int(meta["width"])
        else:
            img = Image.open(sample_dir / "rgb.png")
            h, w = img.height, img.width
        if (h, w) != (self.height, self.width):
            raise ValueError(
                f"image size {w}x{h} differs from configured "
                f"{self.width}x{self.height}"
            )

        rgb = np.asarray(Image.open(sample_dir / "rgb.png").convert("RGB"))
        npz_path = sample_dir / "points.npz"
        if npz_path.is_file():
            npz = np.load(npz_path)
            xyz = np.asarray(npz["xyz"], dtype=np.float32).reshape(-1, 3)
            if "uv" in npz:
                uv = np.asarray(npz["uv"], dtype=np.float64).reshape(-1, 2)
            else:
                uv, keep = self._project_from_config(xyz, w, h, {})
                uv = uv[keep]
                xyz = xyz[keep]
            if len(uv) != len(xyz):
                raise ValueError("points.npz has mismatched xyz/uv lengths")
        else:
            # Production layout: rgb.png + an unprojected point cloud.
            cloud = self._find_pointcloud(sample_dir)
            if cloud is None:
                raise FileNotFoundError(
                    f"no points.npz or point cloud (*.pcd/.ply/.txt/.npy) "
                    f"under {sample_dir}"
                )
            xyz = load_points(cloud)
            overrides = {}
            calib_local = sample_dir / "calib.npz"
            map_local = sample_dir / "calib_map.npy"
            if calib_local.is_file() and map_local.is_file():
                overrides = {
                    "calib": str(calib_local),
                    "calib_map": str(map_local),
                }
            uv, keep = self._project_from_config(xyz, w, h, overrides)
            uv = uv[keep]
            xyz = xyz[keep]

        local_mask = sample_dir / "roi_mask.png"
        mask_path = roi_mask_path or (
            str(local_mask) if local_mask.is_file() else None
        )
        if mask_path is not None:
            roi_mask = self._roi_mask_for(rgb, h, w, mask_path)
        else:
            roi_mask = self._mask_from_npz(sample_dir, h, w)
            if roi_mask is None:
                roi_mask = self._roi_mask_for(rgb, h, w, None)
        canvas, n_rois = self.infer_canvas(
            rgb, xyz, uv, roi_mask, h, w
        )
        out = Path(out_path) if out_path else sample_dir / "pred.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(canvas, mode="L").save(out)
        return self._result(out, n_rois, canvas, t0)

    def predict_raw(self, rgb_path: str, points_path: str,
                    out_path: str | None = None,
                    calib_path: str | None = None,
                    calib_map_path: str | None = None,
                    roi_mask_path: str | None = None) -> dict:
        t0 = time.time()
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        h, w = rgb.shape[:2]
        if (h, w) != (self.height, self.width):
            raise ValueError(
                f"image size {w}x{h} differs from configured "
                f"{self.width}x{self.height}"
            )
        xyz = load_points(Path(points_path))
        uv, keep = self._project_from_config(
            xyz, w, h,
            {"calib": calib_path, "calib_map": calib_map_path},
        )
        uv = uv[keep]
        xyz = xyz[keep]
        roi_mask = self._roi_mask_for(rgb, h, w, roi_mask_path)
        canvas, n_rois = self.infer_canvas(
            rgb, xyz, uv, roi_mask, h, w
        )
        out = Path(out_path) if out_path else Path(rgb_path).with_name("pred.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(canvas, mode="L").save(out)
        return self._result(out, n_rois, canvas, t0)

    def _project_from_config(self, xyz, w, h, overrides):
        calib = overrides.get("calib") or self.config.get("calib")
        cmap = overrides.get("calib_map") or self.config.get("calib_map")
        if not calib or not cmap:
            raise ValueError(
                "raw point cloud needs 'calib' and 'calib_map' in "
                "deploy_config.json (or in the request)"
            )
        calib_p = _resolve(self.app_dir, calib, calib)
        map_p = _resolve(self.app_dir, cmap, cmap)
        return project_points(xyz, calib_p, map_p, w, h)

    def _result(self, out, n_rois, canvas, t0):
        counts = np.bincount(canvas.reshape(-1),
                             minlength=self.class_cfg.num_classes)
        per_class = {
            self.class_cfg.name_of(i): int(counts[i])
            for i in range(self.class_cfg.num_classes)
        }
        return {
            "code": 0,
            "msg": "ok",
            "out_path": str(Path(out).resolve()),
            "rois_count": int(n_rois),
            "class_pixel_counts": per_class,
            "cost_ms": round((time.time() - t0) * 1000.0, 2),
        }

    def create_app(self):
        from flask import Flask, jsonify, request

        app = Flask(__name__)

        @app.route("/health", methods=["GET"])
        def health():
            return jsonify({
                "status": "ready",
                "device": str(self.device),
                "checkpoint": str(self.checkpoint_path),
            })

        @app.route("/predict", methods=["POST"])
        def predict():
            data = request.get_json(silent=True) or {}
            try:
                t0 = time.time()
                with self.lock:
                    if data.get("sample_dir"):
                        res = self.predict_sample(
                            data["sample_dir"], data.get("out_path"),
                            data.get("roi_mask_path"),
                        )
                    elif data.get("rgb_path") and data.get("points_path"):
                        res = self.predict_raw(
                            data["rgb_path"], data["points_path"],
                            data.get("out_path"),
                            data.get("calib_path"),
                            data.get("calib_map_path"),
                            data.get("roi_mask_path"),
                        )
                    else:
                        raise ValueError(
                            "provide sample_dir, or rgb_path + points_path"
                        )
                res["cost_ms"] = round((time.time() - t0) * 1000.0, 2)
                return jsonify(res)
            except Exception as exc:  # never kill the service
                traceback.print_exc()
                return jsonify({"code": 1, "msg": str(exc)})

        return app

    def serve(self, host: str | None = None, port: int | None = None):
        host = host or self.config.get("host", "127.0.0.1")
        port = int(port or self.config.get("port", 8000))
        app = self.create_app()
        print(f"[deploy] serving on http://{host}:{port}", flush=True)
        try:
            from waitress import serve
            serve(app, host=host, port=port, threads=4)
        except ImportError:
            print("[deploy] waitress not installed; using Flask dev server",
                  flush=True)
            app.run(host=host, port=port, threaded=True, use_reloader=False)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OQ-PF production HTTP service")
    p.add_argument("--config", default="", help="deploy_config.json path")
    p.add_argument("--sample-dir", default="",
                   help="run one sample and exit")
    p.add_argument("--out", default="", help="output PNG for --sample-dir")
    p.add_argument("--roi-mask", default="",
                   help="debug ROI mask (.png/.json) for --sample-dir")
    p.add_argument("--device", default="", help="auto / cuda / cpu")
    p.add_argument("--host", default="", help="override server host")
    p.add_argument("--port", default=0, type=int, help="override server port")
    return p


def main() -> None:
    cli = build_parser().parse_args()
    engine = OQPFDeployEngine(cli.config or None,
                              cli.device or None)
    if cli.sample_dir:
        result = engine.predict_sample(
            cli.sample_dir, cli.out or None, cli.roi_mask or None
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    engine.serve(cli.host or None, cli.port or None)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        try:
            input("启动失败，按回车键退出...")
        except Exception:
            pass
        sys.exit(1)
