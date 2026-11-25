"""Minimal client for the OQPF_Server HTTP API.

Start the server first (``OQPF_Server.exe`` or ``启动推理接口服务.bat``), then::

    python test_api_client.py ^
        --rgb data\第三块，1\rgb.png ^
        --points data\第三块，1\points.pcd ^
        --out out\pred.png

The server must have ``calib`` / ``calib_map`` configured for raw PCD input.
"""

from __future__ import annotations

import argparse
import json
import time

import requests


def main() -> None:
    ap = argparse.ArgumentParser(description="OQPF_Server API test client")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--rgb", required=True, help="raw RGB image path")
    ap.add_argument("--points", required=True,
                    help="raw point cloud path (.pcd/.ply/.txt/.npy)")
    ap.add_argument("--out", required=True, help="output pred.png path")
    ap.add_argument("--calib", default="",
                    help="optional calib.npz override")
    ap.add_argument("--calib-map", default="",
                    help="optional calib_map.npy override")
    ap.add_argument("--roi-mask", default="",
                    help="optional debug ROI mask override")
    ap.add_argument("--timeout", default=120.0, type=float)
    args = ap.parse_args()

    t0 = time.perf_counter()
    health = requests.get(args.base_url.rstrip("/") + "/health",
                          timeout=args.timeout)
    health.raise_for_status()
    print("[health] %.1f ms %s" % (
        (time.perf_counter() - t0) * 1000.0,
        json.dumps(health.json(), ensure_ascii=False),
    ))

    payload = {
        "rgb_path": args.rgb,
        "points_path": args.points,
        "out_path": args.out,
    }
    if args.calib:
        payload["calib_path"] = args.calib
    if args.calib_map:
        payload["calib_map_path"] = args.calib_map
    if args.roi_mask:
        payload["roi_mask_path"] = args.roi_mask

    t0 = time.perf_counter()
    resp = requests.post(args.base_url.rstrip("/") + "/predict",
                         json=payload, timeout=args.timeout)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    result = resp.json()
    print("[predict] round-trip %.1f ms" % elapsed_ms)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
