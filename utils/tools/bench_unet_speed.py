"""Benchmark PureDualUNet inference latency with CUDA-synchronized timing.

Protocol: batch_size=1, 30 warmup images, 100 measured images, timing bracketed
by ``torch.cuda.synchronize()``.  Both a single deterministic forward (MC=1)
and MC style sampling (default MC=5) are reported.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dataset.native_dataset import build_native_dataset, collate_native
from train import (
    build_components_native, load_checkpoint, move_native, run_forward_native,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",
                   default="checkpoints/oqpf_v4_focal_tversky/best_defect.pt")
    p.add_argument("--args-json",
                   default="checkpoints/oqpf_v4_focal_tversky/args.json")
    p.add_argument("--data-root", default="datasets/waam_r8")
    p.add_argument("--split", default="val")
    p.add_argument("--device", default="cuda")
    p.add_argument("--warmup", default=30, type=int)
    p.add_argument("--iters", default=100, type=int)
    p.add_argument("--mc", nargs="+", type=int, default=[1, 5])
    p.add_argument("--max-tokens", default=0, type=int,
                   help="0 = use checkpoint args")
    p.add_argument("--max-points", default=0, type=int,
                   help="0 = use checkpoint args")
    p.add_argument("--out", default="reports/inference_speed/unet_speed.json")
    return p


def preload(dataset, device) -> list[dict]:
    items = []
    for idx in range(len(dataset)):
        batch = move_native(collate_native([dataset[idx]]), device)
        items.append(batch)
    return items


def measure(model_args, extractor, adapter, fusion, items, device,
            warmup: int, iters: int, mc: int) -> dict:
    use_cuda = device.type == "cuda"

    def sync():
        if use_cuda:
            torch.cuda.synchronize()

    def forward(item):
        with torch.inference_mode():
            run_forward_native(
                item, extractor, adapter, fusion, device, model_args,
                num_samples=mc,
            )

    for i in range(warmup):
        forward(items[i % len(items)])

    sync()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    per_iter = []
    start = time.perf_counter()
    for i in range(iters):
        item = items[i % len(items)]
        sync()
        t0 = time.perf_counter()
        forward(item)
        sync()
        per_iter.append(time.perf_counter() - t0)
    sync()
    total = time.perf_counter() - start
    peak_mb = (
        float(torch.cuda.max_memory_allocated() / 2 ** 20) if use_cuda else 0.0
    )

    tokens = [int(x["token_mask"].sum()) for x in items]
    points = [int(sum(p.shape[0] for p in x["points"])) for x in items]
    mean_s = statistics.mean(per_iter)
    return {
        "mc": int(mc),
        "iters": int(iters),
        "warmup": int(warmup),
        "batch_size": 1,
        "latency_ms_mean": mean_s * 1000.0,
        "latency_ms_median": statistics.median(per_iter) * 1000.0,
        "latency_ms_p95": sorted(per_iter)[max(0, int(0.95 * iters) - 1)] * 1000.0,
        "fps": 1.0 / mean_s,
        "total_s": total,
        "peak_vram_mb": peak_mb,
        "tokens_min": min(tokens), "tokens_max": max(tokens),
        "points_min": min(points), "points_max": max(points),
    }


def main() -> None:
    args = build_parser().parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable; using CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = True

    base = json.loads(Path(args.args_json).read_text(encoding="utf-8"))
    base.update({
        "data_root": args.data_root,
        "val_split": args.split,
        "augment": False,
        "batch_size": 1,
        "num_workers": 0,
        "device": str(device),
    })
    if args.max_tokens:
        base["max_tokens"] = int(args.max_tokens)
    if args.max_points:
        base["max_points"] = int(args.max_points)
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
    meta = dataset._read_meta(dataset.samples[0])
    extractor, adapter, fusion, _ = build_components_native(
        model_args, device, meta,
    )
    load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    adapter.eval()
    fusion.eval()

    items = preload(dataset, device)
    print(f"[data] {len(items)} ROIs; native_hw={meta['height']}x{meta['width']}")
    results = []
    for mc in args.mc:
        result = measure(
            model_args, extractor, adapter, fusion, items, device,
            args.warmup, args.iters, mc,
        )
        result["native_hw"] = [int(meta["height"]), int(meta["width"])]
        result["max_tokens"] = int(model_args.max_tokens)
        result["max_points"] = int(model_args.max_points)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"checkpoint": args.checkpoint, "results": results},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()