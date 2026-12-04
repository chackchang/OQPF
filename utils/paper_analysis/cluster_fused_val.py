"""Quantify class clustering of OQ-PF image/point/fused token latents."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "utils"))
sys.path.insert(0, str(ROOT / "scripts"))

import visualize_distribution as VD  # noqa: E402
from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes  # noqa: E402
from dataset.native_dataset import NativePatchDataset  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OQ-PF fused-latent clustering test")
    p.add_argument(
        "--checkpoint",
        default="checkpoints/oqpf_labelme6_seed2026_r5/best.pt",
    )
    p.add_argument(
        "--sample-dir",
        default="datasets/waam_official/val/frame_0003",
        help="any val frame; the whole val split is evaluated",
    )
    p.add_argument("--out-dir", default="vis_r5_val/cluster_fused")
    p.add_argument("--classes", default=str(CLASSES_PATH))
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-per-class", type=int, default=200)
    p.add_argument("--knn", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dpi", type=int, default=200)
    return p


def balanced_indices(labels, eligible, cap, rng):
    keep = []
    for cls in np.unique(labels[eligible]):
        idx = np.nonzero(eligible & (labels == cls))[0]
        if len(idx) < 2:
            print(f"[warn] class {int(cls)} has {len(idx)} token(s); skipped")
            continue
        take = min(cap, len(idx))
        keep.append(rng.choice(idx, size=take, replace=False))
    if not keep:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(keep))


def cluster_metrics(features, labels, k, seed):
    from sklearn.cluster import KMeans
    from sklearn.metrics import (
        adjusted_rand_score,
        calinski_harabasz_score,
        davies_bouldin_score,
        normalized_mutual_info_score,
        silhouette_score,
    )
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    x = StandardScaler().fit_transform(
        np.asarray(features, dtype=np.float64)
    )
    classes = np.unique(labels)
    result = {
        "n_tokens": int(len(labels)),
        "classes": {
            int(c): int((labels == c).sum()) for c in classes
        },
    }
    if len(classes) < 2 or len(labels) <= len(classes):
        result["error"] = "not enough classes/tokens"
        return result

    result["silhouette"] = float(
        silhouette_score(x, labels, metric="euclidean")
    )
    result["calinski_harabasz"] = float(
        calinski_harabasz_score(x, labels)
    )
    result["davies_bouldin"] = float(
        davies_bouldin_score(x, labels)
    )

    n_neighbors = min(int(k) + 1, len(x))
    neighbors = NearestNeighbors(n_neighbors=n_neighbors).fit(x)
    _, idx = neighbors.kneighbors(x)
    neigh_labels = labels[idx[:, 1:]]
    result["knn_k"] = int(n_neighbors - 1)
    result["knn_purity"] = float(
        (neigh_labels == labels[:, None]).mean()
    )

    n_clusters = len(classes)
    km = KMeans(
        n_clusters=n_clusters, n_init=20, random_state=int(seed)
    ).fit(x)
    result["kmeans_ari"] = float(
        adjusted_rand_score(labels, km.labels_)
    )
    result["kmeans_nmi"] = float(
        normalized_mutual_info_score(labels, km.labels_)
    )
    return result


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_classes(args.classes)
    sample_dir = Path(args.sample_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[cluster] loading checkpoint", flush=True)
    device, model_args, extractor, adapter, fusion, meta = VD._load_checkpoint(
        SimpleNamespace(
            checkpoint=args.checkpoint,
            sample_dir=sample_dir,
            classes=args.classes,
            device=args.device,
        ),
        cfg,
        sample_dir,
    )
    split_dir = sample_dir.parent
    root = split_dir.parent
    dataset = NativePatchDataset(
        root,
        split_dir.name,
        patch_size=int(model_args.patch_size),
        roi_dilate=int(model_args.roi_dilate),
        max_tokens=int(model_args.max_tokens),
        max_points=int(model_args.max_points),
        roi_mode=getattr(model_args, "roi_mode", "per_instance"),
        roi_class=getattr(model_args, "roi_class", 1),
        seed=args.seed,
    )
    print(
        f"[cluster] split={split_dir.name} frames={len(dataset.items)}",
        flush=True,
    )
    recs = VD._collect_frame(
        dataset,
        list(range(len(dataset))),
        device,
        extractor,
        adapter,
        fusion,
        model_args,
        cfg.num_classes,
    )
    rec = VD._concat_recs(recs)
    labels = rec["gt"].astype(np.int64)
    has_ctx = rec["has_ctx"].astype(bool)
    n_tokens = len(labels)
    class_counts = {
        cfg.name_of(int(c)): int((labels == c).sum())
        for c in np.unique(labels)
    }
    print("[cluster] tokens", n_tokens, class_counts, flush=True)

    rng = np.random.default_rng(args.seed)
    keep_all = balanced_indices(
        labels, np.ones(n_tokens, dtype=bool), args.max_per_class, rng
    )
    keep_pt = balanced_indices(
        labels, has_ctx, args.max_per_class,
        np.random.default_rng(args.seed + 1),
    )

    metrics = {}
    for name, feature in (
        ("image", rec["mu_I"]),
        ("fused", rec["mu"]),
    ):
        metrics[name] = cluster_metrics(
            feature[keep_all], labels[keep_all], args.knn, args.seed
        )
    metrics["point"] = cluster_metrics(
        rec["mu_P"][keep_pt], labels[keep_pt], args.knn, args.seed
    )

    VD._write_tsne(
        recs, cfg, out_dir / "latent_tsne.png",
        args.max_per_class, args.seed, args.dpi,
    )
    np.savez_compressed(
        out_dir / "latent_tokens.npz",
        mu=rec["mu"].astype(np.float32),
        mu_I=rec["mu_I"].astype(np.float32),
        mu_P=rec["mu_P"].astype(np.float32),
        gt=labels,
        has_ctx=has_ctx,
        coords=rec["coords"],
        roi_id=rec["roi_id"],
        s_I=rec.get("s_I", np.zeros_like(labels, dtype=np.float32)),
        s_I_hat=rec.get("s_I_hat", np.zeros_like(labels, dtype=np.float32)),
    )

    result = {
        "checkpoint": str(args.checkpoint),
        "split": split_dir.name,
        "frames": len(dataset.items),
        "tokens": int(n_tokens),
        "full_class_counts": class_counts,
        "class_balanced_cap": int(args.max_per_class),
        "metrics": metrics,
    }
    (out_dir / "cluster_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"[cluster] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()