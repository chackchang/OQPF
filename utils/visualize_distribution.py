"""Visualise per-token latent distributions of a trained OQ-PF checkpoint.

Outputs (high-resolution PNG + sampled parameters):

    uncertainty_map.png   mean Sigma_I | varsigma_P | mean Sigma, with RGB/GT
    token_gaussians.png   stratified token 2D 1sigma/2sigma ellipses + 1D pdfs
    latent_tsne.png       t-SNE of mu_I / mu_P / fused mu, class-balanced
    sampled_tokens.npz    parameters of the tokens used in token_gaussians

Example::

    python utils/visualize_distribution.py \
        --checkpoint checkpoints/oqpf_100/best.pt \
        --sample-dir datasets/waam_official/val/frame_0003 \
        --out-dir datasets/waam_official/val/frame_0003/analysis
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes  # noqa: E402
from dataset.native_dataset import NativePatchDataset, collate_native  # noqa: E402
import infer as infer_mod  # noqa: E402
import train as train_mod  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "image": "#1f77b4",
    "point": "#2ca02c",
    "fused": "#d62728",
}
CAT_NAMES = {
    "a": "a: 正常焊道（双模态）",
    "b": "b: 凹陷缺陷",
    "c": "c: 飞溅/边缘",
    "d": "d: 无点云退化",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OQ-PF token distribution analysis")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sample-dir", required=True,
                   help="frame directory, e.g. datasets/.../val/frame_0003")
    p.add_argument("--out-dir", default="",
                   help="default: <sample-dir>/analysis")
    p.add_argument("--classes", default=str(CLASSES_PATH))
    p.add_argument("--device", default="cuda")
    p.add_argument("--samples-per-category", default=3, type=int)
    p.add_argument("--tsne-scope", default="split", choices=("split", "sample"),
                   help="t-SNE over the whole split or only this frame")
    p.add_argument("--max-per-class", default=200, type=int,
                   help="class-balanced cap for t-SNE")
    p.add_argument("--display-width", default=1200, type=int,
                   help="downsample width for spatial panels")
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--dpi", default=300, type=int)
    return p


def _token_labels(img_patches: np.ndarray, point_labels: np.ndarray,
                  point_token: np.ndarray, num_classes: int) -> np.ndarray:
    """Per-token class from image patch labels, falling back to point labels."""
    n = img_patches.shape[0]
    cls = np.zeros(n, dtype=np.int64)
    for i in range(n):
        vals = img_patches[i].reshape(-1)
        vals = vals[vals > 0]
        if vals.size:
            cls[i] = int(np.bincount(vals, minlength=num_classes).argmax())
    counts = np.zeros((n, num_classes), dtype=np.int64)
    valid = (point_token >= 0) & (point_labels > 0)
    if valid.any():
        np.add.at(
            counts,
            (point_token[valid], point_labels[valid]),
            1,
        )
        for i in np.nonzero(cls == 0)[0]:
            row = counts[i].copy()
            row[0] = 0
            if row.sum() > 0:
                cls[i] = int(row.argmax())
    return cls


def _token_category(gt: np.ndarray, has_ctx: np.ndarray,
                    img_valid: np.ndarray, pt_valid: np.ndarray,
                    has_point: np.ndarray | None = None) -> np.ndarray:
    cat = np.full(len(gt), "", dtype="<U1")
    # Strict no-point-context; if every token has some neighbour context,
    # fall back to "no own point" so the degenerate category remains visible.
    no_pt = ~has_ctx
    if has_point is not None and not bool(no_pt.any()):
        no_pt = ~has_point
    cat[no_pt] = "d"
    m = (cat == "") & (gt == 3)
    cat[m] = "c"
    m = (cat == "") & (gt == 2)
    cat[m] = "b"
    m = (cat == "") & (gt == 1) & pt_valid
    cat[m] = "a"
    m = (cat == "") & img_valid & (~pt_valid)
    cat[m] = "c"
    return cat


def _load_checkpoint(args, cfg, sample_dir: Path):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA unavailable; using CPU")
        device = torch.device("cpu")
    try:  # torch >= 2.0
        ckpt = torch.load(args.checkpoint, map_location="cpu",
                          weights_only=False)
    except TypeError:  # torch 1.13 (no weights_only argument)
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    model_args = infer_mod._fill_missing_args(
        argparse.Namespace(**ckpt.get("args", {})), cfg.num_classes
    )
    model_args.device = str(device)
    meta = json.loads((sample_dir / "meta.json").read_text(encoding="utf-8"))
    extractor, adapter, fusion, _ = train_mod.build_components_native(
        model_args, device, meta
    )
    train_mod.load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    fusion.eval()
    return device, model_args, extractor, adapter, fusion, meta


def _run_item(dataset, idx, device, extractor, adapter, fusion, model_args):
    item = dataset[idx]
    batch = train_mod.move_native(collate_native([item]), device)
    with torch.no_grad():
        out, patches = train_mod.run_forward_native(
            batch, extractor, adapter, fusion, device, model_args, sample=False
        )
    return batch, out, patches


def _collect_frame(dataset, frame_items, device, extractor, adapter, fusion,
                   model_args, num_classes):
    recs = []
    for idx in frame_items:
        batch, out, _ = _run_item(
            dataset, idx, device, extractor, adapter, fusion, model_args
        )
        with torch.no_grad():
            N = out["mu_I"].shape[1]
            point_token = batch["point_token"][0].cpu().numpy()
            point_labels = batch["point_labels"][0].cpu().numpy()
            cls = _token_labels(
                batch["img_patch_labels"][0].cpu().numpy(),
                point_labels,
                point_token,
                num_classes,
            )
            recs.append({
                "coords": batch["patch_coords"][0].cpu().numpy(),
                "gt": cls,
                "img_valid": batch["img_token_valid"][0].cpu().numpy().astype(bool),
                "pt_valid": batch["pt_token_valid"][0].cpu().numpy().astype(bool),
                "has_ctx": out["has_point_ctx"][0].cpu().numpy().astype(bool),
                "has_point": out["has_point"][0].cpu().numpy().astype(bool),
                "alpha_I": out["alpha_I"][0, :, 0].cpu().numpy(),
                "alpha_P": out["alpha_P"][0, :, 0].cpu().numpy(),
                "mu_I": out["mu_I"][0].cpu().numpy(),
                "Sigma_I": out["Sigma_I"][0].cpu().numpy(),
                "mu_P": out["mu_P"][0].cpu().numpy(),
                "varsigma_P": out["varsigma_P"][0, :, 0].cpu().numpy(),
                "mu": out["mu"][0].cpu().numpy(),
                "Sigma": out["Sigma"][0].cpu().numpy(),
                "roi_id": int(batch["roi_ids"][0]),
                "N": N,
            })
            for key in ("s_I", "s_I_hat"):
                value = out.get(key)
                if value is not None:
                    recs[-1][key] = value[0].cpu().numpy()
    return recs


def _concat_recs(recs):
    if len(recs) == 1:
        out = dict(recs[0])
        out["roi_id"] = np.full(out["N"], int(out["roi_id"]), dtype=np.int64)
        return out
    keys = recs[0].keys()
    out = {}
    for key in keys:
        if key in ("roi_id", "N"):
            continue
        out[key] = np.concatenate([r[key] for r in recs], axis=0)
    out["N"] = sum(r["N"] for r in recs)
    out["roi_id"] = np.concatenate([
        np.full(r["N"], r["roi_id"], dtype=np.int64) for r in recs
    ])
    return out


def _down(array: np.ndarray, width: int, nearest: bool = False):
    if width <= 0 or array.shape[1] <= width:
        return array
    h = max(1, int(round(array.shape[0] * width / array.shape[1])))
    mode = Image.NEAREST if nearest else Image.BILINEAR
    return np.asarray(Image.fromarray(array).resize((width, h), mode))


def _write_uncertainty(sample_dir: Path, rec: dict, cfg, out_path: Path,
                       display_width: int, dpi: int):
    meta = json.loads((sample_dir / "meta.json").read_text(encoding="utf-8"))
    h, w = int(meta["height"]), int(meta["width"])
    p = int(meta.get("patch_size", 8))
    n = rec["N"]
    img_var = np.full((h, w), np.nan, dtype=np.float32)
    pt_var = np.full((h, w), np.nan, dtype=np.float32)
    fused = np.full((h, w), np.nan, dtype=np.float32)
    for i in range(n):
        gy, gx = rec["coords"][i]
        ys, xs = gy * p, gx * p
        img_var[ys:ys + p, xs:xs + p] = rec["Sigma_I"][i].mean()
        fused[ys:ys + p, xs:xs + p] = rec["Sigma"][i].mean()
        if rec["has_ctx"][i]:
            pt_var[ys:ys + p, xs:xs + p] = rec["varsigma_P"][i]

    rgb = np.asarray(Image.open(sample_dir / "rgb.png").convert("RGB"))
    gt = np.asarray(Image.open(sample_dir / "img_label.png").convert("L"))
    lut = cfg.color_lut()

    rgb_d = _down(rgb, display_width)
    gt_d = _down(gt, display_width, nearest=True)
    img_d = _down(img_var.astype(np.float32), display_width, nearest=True)
    pt_d = _down(pt_var.astype(np.float32), display_width, nearest=True)
    fused_d = _down(fused.astype(np.float32), display_width, nearest=True)

    fig, axes = plt.subplots(1, 5, figsize=(24, 6.2),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1]})

    axes[0].imshow(rgb_d)
    axes[0].set_title("RGB")

    color_gt = lut[gt_d]
    axes[1].imshow(color_gt)
    axes[1].set_title("GT label")
    for c in cfg.sorted_by_priority():
        axes[1].scatter([], [], color=np.array(c.color) / 255.0,
                    label=c.name, s=20)
    axes[1].legend(loc="lower right", fontsize=7, framealpha=0.8)

    def show_var(ax, arr, title, cmap_name="viridis"):
        finite = np.isfinite(arr)
        if finite.any():
            vmin, vmax = np.percentile(arr[finite], [2, 98])
            if vmax <= vmin:
                vmax = vmin + 1e-6
        else:
            vmin, vmax = 0.0, 1.0
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("gray")
        im = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap,
                       vmin=vmin, vmax=vmax)
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    show_var(axes[2], img_d, "mean Sigma_I (image)")
    show_var(axes[3], pt_d, "varsigma_P (point; gray = no point)")
    show_var(axes[4], fused_d, "mean Sigma (gPoE fused)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"Token uncertainty: {sample_dir.name}  tokens={n}  "
        f"(top: variance before/after gPoE)", fontsize=12
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _sample_tokens(rec: dict, per_cat: int, rng) -> np.ndarray:
    cat = _token_category(
        rec["gt"], rec["has_ctx"], rec["img_valid"], rec["pt_valid"],
        rec.get("has_point"),
    )
    chosen = []
    for key in ("a", "b", "c", "d"):
        idx = np.nonzero(cat == key)[0]
        if len(idx) == 0:
            print(f"[warn] category {key} has no tokens")
            continue
        take = min(per_cat, len(idx))
        chosen.append(rng.choice(idx, size=take, replace=False))
    if not chosen:
        raise ValueError("no stratified tokens found")
    return np.sort(np.concatenate(chosen))


def _ellipse(ax, mu, var, color, label, level, linestyle="-"):
    width = 2.0 * math.sqrt(max(float(var[0]), 1e-9)) * level
    height = 2.0 * math.sqrt(max(float(var[1]), 1e-9)) * level
    ax.add_patch(Ellipse(
        (float(mu[0]), float(mu[1])), width, height,
        facecolor="none", edgecolor=color, linewidth=1.6,
        linestyle=linestyle, label=label if level == 1 else None,
    ))


def _gaussian_pdf(x, mean, var):
    var = max(float(var), 1e-9)
    return np.exp(-0.5 * (x - mean) ** 2 / var) / math.sqrt(2 * math.pi * var)


def _write_gaussians(rec: dict, cfg, out_path: Path, sampled: np.ndarray,
                     dpi: int):
    cat = _token_category(
        rec["gt"], rec["has_ctx"], rec["img_valid"], rec["pt_valid"],
        rec.get("has_point"),
    )
    fig, axes = plt.subplots(
        len(sampled), 2, figsize=(13, 3.5 * len(sampled)),
        squeeze=False,
    )
    for row, idx in enumerate(sampled):
        ax2, ax1 = axes[row]
        si = rec["Sigma_I"][idx]
        sp = np.full_like(si, rec["varsigma_P"][idx])
        sf = rec["Sigma"][idx]
        # Prefer dimensions where the two modality means actually separate;
        # fall back to variance discrimination for an image-only token.
        mean_score = np.abs(rec["mu_I"][idx] - rec["mu_P"][idx])
        if not rec["has_ctx"][idx] or float(mean_score.max()) < 1e-6:
            with np.errstate(divide="ignore", invalid="ignore"):
                mean_score = (
                    np.abs(np.log(si + 1e-8) - np.log(sp + 1e-8))
                    + np.abs(np.log(si + 1e-8) - np.log(sf + 1e-8))
                    + np.abs(np.log(sp + 1e-8) - np.log(sf + 1e-8))
                )
        dims = np.argsort(-mean_score)[:2]
        mui = rec["mu_I"][idx][dims]
        mup = rec["mu_P"][idx][dims]
        muf = rec["mu"][idx][dims]

        _ellipse(ax2, mui, si[dims], COLORS["image"], "image", 1)
        _ellipse(ax2, mui, si[dims], COLORS["image"], "image", 2, "--")
        if rec["has_ctx"][idx]:
            _ellipse(ax2, mup, sp[dims], COLORS["point"], "point", 1)
            _ellipse(ax2, mup, sp[dims], COLORS["point"], "point", 2, "--")
        _ellipse(ax2, muf, sf[dims], COLORS["fused"], "fused", 1)
        _ellipse(ax2, muf, sf[dims], COLORS["fused"], "fused", 2, "--")
        ax2.scatter(mui[0], mui[1], c=COLORS["image"], s=18)
        if rec["has_ctx"][idx]:
            ax2.scatter(mup[0], mup[1], c=COLORS["point"], s=18)
        ax2.scatter(muf[0], muf[1], c=COLORS["fused"], s=18, marker="x")
        ax2.set_aspect("equal", adjustable="datalim")
        ax2.set_xlabel(f"z[{dims[0]}]")
        ax2.set_ylabel(f"z[{dims[1]}]")
        ax2.set_title("2D Gaussian, 1σ/2σ")

        d = dims[0]
        vals = [rec["mu_I"][idx, d]]
        stds = [math.sqrt(max(rec["Sigma_I"][idx, d], 1e-9))]
        if rec["has_ctx"][idx]:
            vals.append(rec["mu_P"][idx, d])
            stds.append(math.sqrt(max(rec["varsigma_P"][idx], 1e-9)))
        vals.append(rec["mu"][idx, d])
        stds.append(math.sqrt(max(rec["Sigma"][idx, d], 1e-9)))
        lo = min(v - 4 * s for v, s in zip(vals, stds))
        hi = max(v + 4 * s for v, s in zip(vals, stds))
        x = np.linspace(lo, hi, 300)
        ax1.plot(x, _gaussian_pdf(x, rec["mu_I"][idx, d],
                                  rec["Sigma_I"][idx, d]),
                 color=COLORS["image"], label="image prior")
        ax1.fill_between(x, _gaussian_pdf(x, rec["mu_I"][idx, d],
                                          rec["Sigma_I"][idx, d]),
                         color=COLORS["image"], alpha=0.12)
        if rec["has_ctx"][idx]:
            ax1.plot(x, _gaussian_pdf(x, rec["mu_P"][idx, d],
                                      rec["varsigma_P"][idx]),
                     color=COLORS["point"], label="point prior")
            ax1.fill_between(x, _gaussian_pdf(x, rec["mu_P"][idx, d],
                                              rec["varsigma_P"][idx]),
                             color=COLORS["point"], alpha=0.12)
        ax1.plot(x, _gaussian_pdf(x, rec["mu"][idx, d],
                                  rec["Sigma"][idx, d]),
                 color=COLORS["fused"], linewidth=2, label="gPoE fused")
        ax1.fill_between(x, _gaussian_pdf(x, rec["mu"][idx, d],
                                          rec["Sigma"][idx, d]),
                         color=COLORS["fused"], alpha=0.10)
        ax1.set_xlabel(f"z[{d}]")
        ax1.set_ylabel("density")
        ax1.set_title(f"1D density, primary dim {d}")
        ax1.legend(fontsize=7)

        gy, gx = rec["coords"][idx]
        gname = cfg.name_of(int(rec["gt"][idx]))
        title = (
            f"{CAT_NAMES.get(cat[idx], cat[idx])} | tok ({gy},{gx}) "
            f"| gt={gname} | alpha_I={rec['alpha_I'][idx]:.3f} "
            f"alpha_P={rec['alpha_P'][idx]:.3f}"
        )
        fig.suptitle("")
        ax2.set_title(title + "\n" + ax2.get_title(), fontsize=8)
    fig.legend(
        handles=[
            plt.Line2D([], [], color=COLORS["image"], label="image prior"),
            plt.Line2D([], [], color=COLORS["point"], label="point prior"),
            plt.Line2D([], [], color=COLORS["fused"], label="gPoE fused"),
        ],
        loc="upper center", ncol=3, fontsize=8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _balanced_sample(feats, labels, max_per_class, rng):
    keep = []
    for c in np.unique(labels):
        idx = np.nonzero(labels == c)[0]
        if len(idx) == 0:
            continue
        take = min(max_per_class, len(idx))
        keep.append(rng.choice(idx, size=take, replace=False))
    if not keep:
        return feats, labels
    keep = np.sort(np.concatenate(keep))
    return feats[keep], labels[keep]


def _tsne_panel(ax, feats, labels, title, cfg, seed):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    if len(feats) < 5:
        ax.set_title(title + " (too few tokens)")
        ax.axis("off")
        return
    x = StandardScaler().fit_transform(feats.astype(np.float64))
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
        ax.scatter(z[m, 0], z[m, 1], s=12, alpha=0.75,
                   c=[np.array(cfg.color_of(int(c))) / 255.0],
                   label=cfg.name_of(int(c)))
    ax.set_title(f"{title} (n={n})")
    ax.set_xticks([])
    ax.set_yticks([])


def _write_tsne(all_recs, cfg, out_path, max_per_class, seed, dpi):
    # Gather everything first; the caller may pass one or several frames.
    mu_i = np.concatenate([r["mu_I"] for r in all_recs], axis=0)
    mu_p = np.concatenate([r["mu_P"] for r in all_recs], axis=0)
    mu_f = np.concatenate([r["mu"] for r in all_recs], axis=0)
    gt = np.concatenate([r["gt"] for r in all_recs], axis=0)
    has = np.concatenate([r["has_ctx"] for r in all_recs], axis=0)
    rng = np.random.default_rng(seed)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, feats, mask, title in (
        (axes[0], mu_i, np.ones(len(gt), dtype=bool), "image mu_I"),
        (axes[1], mu_p, has, "point mu_P (has point context)"),
        (axes[2], mu_f, np.ones(len(gt), dtype=bool), "fused mu"),
    ):
        f = feats[mask]
        y = gt[mask]
        f, y = _balanced_sample(f, y, max_per_class, rng)
        _tsne_panel(ax, f, y, title, cfg, seed)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=8)
    fig.suptitle("Latent t-SNE: image / point / fused (class-balanced)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    rng = np.random.default_rng(args.seed)
    cfg = load_classes(args.classes)
    sample_dir = Path(args.sample_dir).resolve()
    if not (sample_dir / "rgb.png").is_file():
        raise FileNotFoundError(f"not a native sample directory: {sample_dir}")
    out_dir = Path(args.out_dir) if args.out_dir else sample_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_dir = sample_dir.parent
    root = split_dir.parent
    frame = sample_dir.name

    device, model_args, extractor, adapter, fusion, meta = _load_checkpoint(
        args, cfg, sample_dir
    )
    dataset = NativePatchDataset(
        root, split_dir.name,
        patch_size=int(model_args.patch_size),
        roi_dilate=int(model_args.roi_dilate),
        max_tokens=int(model_args.max_tokens),
        max_points=int(model_args.max_points),
        roi_mode=getattr(model_args, "roi_mode", "per_instance"),
        roi_class=getattr(model_args, "roi_class", 1),
        seed=args.seed,
    )
    frame_items = [
        i for i, (path, _) in enumerate(dataset.items) if path.name == frame
    ]
    if not frame_items:
        raise FileNotFoundError(f"frame {frame} not found in {dataset.split_dir}")
    print(f"[analysis] frame items: {frame_items}")

    frame_recs = _collect_frame(
        dataset, frame_items, device, extractor, adapter, fusion,
        model_args, cfg.num_classes,
    )
    rec = _concat_recs(frame_recs)
    print(f"[analysis] tokens: {rec['N']}  categories:",
          {k: int((_token_category(
              rec['gt'], rec['has_ctx'], rec['img_valid'], rec['pt_valid'],
              rec.get('has_point')) == k).sum())
           for k in ("a", "b", "c", "d")})

    _write_uncertainty(
        sample_dir, rec, cfg, out_dir / "uncertainty_map.png",
        args.display_width, args.dpi,
    )
    sampled = _sample_tokens(rec, args.samples_per_category, rng)
    _write_gaussians(rec, cfg, out_dir / "token_gaussians.png", sampled, args.dpi)

    np.savez_compressed(
        out_dir / "sampled_tokens.npz",
        token_index=sampled,
        coords=rec["coords"][sampled],
        roi_id=rec["roi_id"][sampled],
        frame=np.array(frame),
        gt_class=rec["gt"][sampled],
        category=_token_category(
            rec["gt"], rec["has_ctx"], rec["img_valid"], rec["pt_valid"],
            rec.get("has_point"),
        )[sampled],
        has_point_ctx=rec["has_ctx"][sampled],
        has_point=rec.get("has_point", rec["has_ctx"])[sampled],
        img_token_valid=rec["img_valid"][sampled],
        pt_token_valid=rec["pt_valid"][sampled],
        alpha_I=rec["alpha_I"][sampled],
        alpha_P=rec["alpha_P"][sampled],
        mu_I=rec["mu_I"][sampled],
        Sigma_I=rec["Sigma_I"][sampled],
        mu_P=rec["mu_P"][sampled],
        varsigma_P=rec["varsigma_P"][sampled],
        mu=rec["mu"][sampled],
        Sigma=rec["Sigma"][sampled],
        class_names=np.array(
            [cfg.name_of(i) for i in range(cfg.num_classes)]
        ),
    )

    if args.tsne_scope == "split":
        tsne_items = list(range(len(dataset)))
    else:
        tsne_items = frame_items
    tsne_recs = _collect_frame(
        dataset, tsne_items, device, extractor, adapter, fusion,
        model_args, cfg.num_classes,
    )
    _write_tsne(tsne_recs, cfg, out_dir / "latent_tsne.png",
                args.max_per_class, args.seed, args.dpi)

    print(f"[analysis] wrote {out_dir}")
    for name in ("uncertainty_map.png", "token_gaussians.png",
                 "latent_tsne.png", "sampled_tokens.npz"):
        print("  ", out_dir / name)


if __name__ == "__main__":
    main()
