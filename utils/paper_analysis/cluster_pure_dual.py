"""Token-level t-SNE for the pure dual-stream U-Net.

Uses the 1/8x RGB bottleneck, point bottleneck and ASPP-fused bottleneck
features.  The image/fused panels use all RoI tokens; the point panel uses
tokens with at least one projected point.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes  # noqa: E402
from dataset.native_dataset import (  # noqa: E402
    build_native_dataset,
    collate_native,
)
import train as T  # noqa: E402
import infer as infer_mod  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--classes", default=str(CLASSES_PATH))
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-per-class", default=1000, type=int)
    p.add_argument("--knn", default=10, type=int)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--dpi", default=220, type=int)
    return p


def token_labels(patches: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros(patches.shape[0], dtype=np.int64)
    for i in range(patches.shape[0]):
        vals = patches[i].reshape(-1)
        out[i] = int(np.bincount(vals, minlength=num_classes).argmax())
    return out


def balanced(features, labels, eligible, cap, rng):
    keep = []
    for c in np.unique(labels[eligible]):
        idx = np.nonzero(eligible & (labels == c))[0]
        if len(idx) < 2:
            continue
        keep.append(rng.choice(idx, size=min(cap, len(idx)), replace=False))
    if not keep:
        return features, labels
    sel = np.sort(np.concatenate(keep))
    return features[sel], labels[sel]


def cluster_metrics(x, y, k, seed):
    from sklearn.cluster import KMeans
    from sklearn.metrics import (
        adjusted_rand_score,
        davies_bouldin_score,
        normalized_mutual_info_score,
        silhouette_score,
    )
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    x = StandardScaler().fit_transform(np.asarray(x, dtype=np.float64))
    res = {
        "n_tokens": int(len(y)),
        "classes": {int(c): int((y == c).sum()) for c in np.unique(y)},
    }
    if len(np.unique(y)) < 2 or len(y) <= len(np.unique(y)):
        res["error"] = "not enough classes/tokens"
        return res
    res["silhouette"] = float(silhouette_score(x, y))
    res["davies_bouldin"] = float(davies_bouldin_score(x, y))
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(x))).fit(x)
    _, idx = nn.kneighbors(x)
    res["knn_k"] = int(idx.shape[1] - 1)
    res["knn_purity"] = float((y[idx[:, 1:]] == y[:, None]).mean())
    km = KMeans(
        n_clusters=len(np.unique(y)), n_init=20, random_state=seed
    ).fit(x)
    res["kmeans_ari"] = float(adjusted_rand_score(y, km.labels_))
    res["kmeans_nmi"] = float(normalized_mutual_info_score(y, km.labels_))
    return res


def tsne_panel(ax, feat, labels, title, cfg, seed):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    if len(feat) < 5:
        ax.set_title(title + " (too few tokens)")
        ax.axis("off")
        return
    x = StandardScaler().fit_transform(feat.astype(np.float64))
    n = len(x)
    perp = min(30.0, max(5.0, (n - 1) / 3.0))
    if n < 10:
        z = PCA(n_components=2, random_state=seed).fit_transform(x)
    else:
        z = TSNE(
            n_components=2, perplexity=perp, init="pca",
            learning_rate="auto", max_iter=1000, random_state=seed,
        ).fit_transform(x)
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(
            z[m, 0], z[m, 1], s=12, alpha=0.75,
            c=[np.asarray(cfg.color_of(int(c))) / 255.0],
            label=cfg.name_of(int(c)),
        )
    ax.set_title(f"{title} (n={n})")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_classes(args.classes)
    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_args = infer_mod._fill_missing_args(
        argparse.Namespace(**ckpt.get("args", {})), cfg.num_classes
    )
    model_args.device = str(device)

    ds = build_native_dataset(
        args.data_root, args.split,
        patch_size=model_args.patch_size,
        roi_dilate=model_args.roi_dilate,
        max_tokens=model_args.max_tokens,
        max_points=model_args.max_points,
        require_label=True,
        seed=args.seed,
        roi_mode=model_args.roi_mode,
        roi_class=model_args.roi_class,
        point_include_background=model_args.point_include_background,
    )
    meta = ds._read_meta(ds.samples[0])
    extractor, adapter, fusion, _ = T.build_components_native(
        model_args, device, meta
    )
    T.load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    fusion.eval()
    loader = DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=collate_native, pin_memory=False,
    )

    feats = {"image": [], "point": [], "fused": []}
    gts, has_pts = [], []
    with torch.no_grad():
        for raw in loader:
            batch = T.move_native(raw, device)
            out, _ = T.run_forward_native(
                batch, extractor, adapter, fusion, device, model_args,
                num_samples=1, return_token_features=True,
            )
            tf = out["token_features"][0]
            coords = batch["patch_coords"][0].cpu().numpy()
            n = len(coords)
            tok = batch["point_token"][0].cpu().numpy()
            has = np.zeros(n, dtype=bool)
            valid_tok = tok >= 0
            if valid_tok.any():
                has[np.unique(tok[valid_tok])] = True
            gt = token_labels(
                batch["img_patch_labels"][0].cpu().numpy(), cfg.num_classes
            )
            for key in feats:
                feats[key].append(tf[key].cpu().numpy())
            gts.append(gt)
            has_pts.append(has)
            print(f"[tsne] {raw['frames'][0]} tokens={n}", flush=True)

    image = np.concatenate(feats["image"], axis=0)
    point = np.concatenate(feats["point"], axis=0)
    fused = np.concatenate(feats["fused"], axis=0)
    gt = np.concatenate(gts, axis=0)
    has = np.concatenate(has_pts, axis=0)
    print("[tsne] class counts", Counter(map(int, gt)), flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    keep_all = np.ones(len(gt), dtype=bool)
    i_img, y_img = balanced(image, gt, keep_all, args.max_per_class, rng)
    i_pt, y_pt = balanced(point, gt, has, args.max_per_class,
                          np.random.default_rng(args.seed + 1))
    i_fu, y_fu = balanced(fused, gt, keep_all, args.max_per_class,
                          np.random.default_rng(args.seed + 2))
    metrics = {
        "checkpoint": args.checkpoint,
        "data_root": args.data_root,
        "split": args.split,
        "tokens": int(len(gt)),
        "class_counts": {int(k): int(v) for k, v in Counter(
            map(int, gt)
        ).items()},
        "image": cluster_metrics(i_img, y_img, args.knn, args.seed),
        "point": cluster_metrics(i_pt, y_pt, args.knn, args.seed),
        "fused": cluster_metrics(i_fu, y_fu, args.knn, args.seed),
    }
    (out_dir / "cluster_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        out_dir / "token_features.npz",
        image=image, point=point, fused=fused, gt=gt, has_point=has,
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    tsne_panel(axes[0], i_img, y_img, "image 1/8x", cfg, args.seed)
    tsne_panel(axes[1], i_pt, y_pt, "point 1/8x (has point)", cfg, args.seed)
    tsne_panel(axes[2], i_fu, y_fu, "fused ASPP 1/8x", cfg, args.seed)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               ncol=len(labels), fontsize=8)
    fig.suptitle("Pure dual-stream U-Net token t-SNE (class-balanced)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / "latent_tsne.png", dpi=args.dpi,
                bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"[tsne] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()