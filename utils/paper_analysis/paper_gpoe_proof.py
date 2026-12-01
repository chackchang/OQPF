"""Paper-level gPoE mechanism proof: 128-D disagreement projection + heatmaps."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "utils"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import TwoSlopeNorm

import train as T
import model_utils as MU
from dataset.classes import DEFAULT_PATH as CLASSES_PATH
from PIL import Image

MODELS = {
    "baseline": "oqpf_labelme_dy/baseline",
    "mid": "oqpf_labelme6_seed2026_r5",
    "hybrid_v2": "oqpf_labelme_dy/hybrid_v2",
}
COLORS = {"baseline": "#4C72B0", "mid": "#55A868", "hybrid_v2": "#7B52AB"}
COMP = {"image": "#3B6FB6", "point": "#E28E2B", "fused": "#7A4FA3"}


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    x = x - x.mean(); y = y - y.mean()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x * y).sum() / den) if den > 1e-12 else float("nan")


def expand_var(v, d):
    v = np.asarray(v, dtype=np.float64)
    return v if v.size > 1 else np.full(d, float(v.reshape(-1)[0]))


def binned(x, y, edges):
    idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    cx, cy, cs = [], [], []
    for b in range(len(edges) - 1):
        vals = y[idx == b]
        if len(vals) == 0:
            continue
        cx.append(float(x[idx == b].mean()))
        cy.append(float(vals.mean()))
        cs.append(float(vals.std()))
    return np.asarray(cx), np.asarray(cy), np.asarray(cs)


def gauss(x, mu, var):
    var = max(float(var), 1e-9)
    return np.exp(-0.5 * (x - float(mu)) ** 2 / var) / np.sqrt(2 * np.pi * var)


@torch.no_grad()
def collect(model_name, ckpt, data_root, split, checkpoints_root="",
            legacy=False, path_override=""):
    if path_override:
        path = Path(path_override)
    elif checkpoints_root:
        path = Path(checkpoints_root) / model_name / "best.pt"
    else:
        path = ROOT / "checkpoints" / ckpt / "best.pt"
    args, _ = MU.build_args(SimpleNamespace(
        checkpoint=str(path), data_root=data_root,
        classes=str(CLASSES_PATH), device="cuda",
    ))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor, adapter, fusion, _, _, loader = MU.build_model(
        args, device, legacy_geom=legacy
    )
    if legacy and hasattr(fusion, "vae"):
        fusion.vae.point.legacy_variance = True
    extractor.eval(); adapter.eval(); fusion.eval()

    pieces = []
    records = []
    for raw in loader:
        batch = T.move_native(raw, device)
        out, _ = T.run_forward_native(
            batch, extractor, adapter, fusion, device, args, sample=False
        )
        valid = (out["has_point"].bool() & out["token_mask"].bool())[0]
        s = out["s_P"].float().squeeze(-1)[0][valid].cpu().numpy()
        w = (
            (out["alpha_P"].float() * out["T_P"].float())
            / (out["alpha_I"].float() * out["T_I"].float()
               + out["alpha_P"].float() * out["T_P"].float()).clamp_min(1e-8)
        ).mean(-1)[0][valid].cpu().numpy()
        g = out["g_I"].float().mean(-1)[0][valid].cpu().numpy()
        vars_full = out["varsigma_P"].float()[0][valid].cpu().numpy()
        sigi_full = out["Sigma_I"].float()[0][valid].cpu().numpy()
        pieces.append({
            "s": s, "w": w, "g": g,
            "vars_mean": vars_full.mean(-1),
            "sigi_mean": sigi_full.mean(-1),
            "muI": out["mu_I"].float()[0][valid].cpu().numpy(),
            "muP": out["mu_P"].float()[0][valid].cpu().numpy(),
            "mu": out["mu"].float()[0][valid].cpu().numpy(),
            "SigmaI": sigi_full,
            "varsigma": vars_full,
            "Sigma": out["Sigma"].float()[0][valid].cpu().numpy(),
        })
        coords = batch["patch_coords"][0].cpu().numpy()[valid.cpu().numpy()]
        records.append({
            "frame": batch["frames"][0],
            "coords": coords,
            "s": s, "w": w,
        })
    data = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    data["records"] = records
    print(f"[proof] {model_name}: tokens={len(data['s'])}", flush=True)
    del extractor, adapter, fusion, loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return data


def project(data, idx):
    u = data["muI"][idx] - data["muP"][idx]
    u = u / max(np.linalg.norm(u), 1e-12)
    d = len(u)
    def one(mu, var):
        return float(mu @ u), float((expand_var(var, d) * u * u).sum())
    return one(data["muI"][idx], data["SigmaI"][idx]), \
           one(data["muP"][idx], data["varsigma"][idx]), \
           one(data["mu"][idx], data["Sigma"][idx]), u


def draw_projection(ax, data, idx, title):
    (mi, vi), (mp, vp), (mf, vf), _ = project(data, idx)
    lo = min(mi - 4 * np.sqrt(vi), mp - 4 * np.sqrt(vp), mf - 4 * np.sqrt(vf))
    hi = max(mi + 4 * np.sqrt(vi), mp + 4 * np.sqrt(vp), mf + 4 * np.sqrt(vf))
    x = np.linspace(lo, hi, 600)
    ax.plot(x, gauss(x, mi, vi), color=COMP["image"], ls="--", lw=2,
            label="Image posterior")
    ax.plot(x, gauss(x, mp, vp), color=COMP["point"], ls="--", lw=2,
            label="Point posterior")
    ax.plot(x, gauss(x, mf, vf), color=COMP["fused"], lw=3,
            label="gPoE fused")
    ax.axvline(mf, color=COMP["fused"], lw=1, alpha=0.55)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("projection onto disagreement axis")
    ax.set_ylabel("density")
    ax.grid(alpha=0.18)


def heat_panel(ax, data, frame, field, cmap, title):
    rec = next((r for r in data["records"] if r["frame"] == frame), None)
    if rec is None:
        raise RuntimeError(f"frame {frame} not found")
    meta = json.loads(
        (Path(data["data_root"]) / data["split"] / frame / "meta.json").read_text(
            encoding="utf-8"
        )
    )
    gy, gx = int(meta["grid"][0]), int(meta["grid"][1])
    p = int(meta["patch_size"])
    s_map = np.full((gy, gx), np.nan, dtype=np.float32)
    coords = rec["coords"]
    vals = rec[field]
    s_map[coords[:, 0], coords[:, 1]] = vals
    y0 = max(0, int(coords[:, 0].min()) - 3)
    y1 = min(gy, int(coords[:, 0].max()) + 4)
    x0 = max(0, int(coords[:, 1].min()) - 3)
    x1 = min(gx, int(coords[:, 1].max()) + 4)
    rgb_path = Path(data["data_root"]) / data["split"] / frame / "rgb.png"
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    rgb_crop = rgb[y0 * p:y1 * p, x0 * p:x1 * p]
    heat = s_map[y0:y1, x0:x1]
    heat = np.nan_to_num(heat, nan=0.0)
    heat = np.asarray(
        Image.fromarray(heat).resize(
            (rgb_crop.shape[1], rgb_crop.shape[0]), Image.Resampling.NEAREST
        )
    )
    ax.imshow(rgb_crop)
    im = ax.imshow(heat, cmap=cmap, alpha=0.55)
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.015)


def heat_arrays(data, frame, field):
    """Return a cropped RGB image and a patch-resolution heat map for one frame."""
    rec = next((r for r in data["records"] if r["frame"] == frame), None)
    if rec is None:
        raise RuntimeError(f"frame {frame} not found")
    meta = json.loads(
        (Path(data["data_root"]) / data["split"] / frame / "meta.json").read_text(
            encoding="utf-8"
        )
    )
    gy, gx = int(meta["grid"][0]), int(meta["grid"][1])
    p = int(meta["patch_size"])
    grid = np.full((gy, gx), np.nan, dtype=np.float32)
    coords = rec["coords"]
    grid[coords[:, 0], coords[:, 1]] = rec[field]
    y0 = max(0, int(coords[:, 0].min()) - 3)
    y1 = min(gy, int(coords[:, 0].max()) + 4)
    x0 = max(0, int(coords[:, 1].min()) - 3)
    x1 = min(gx, int(coords[:, 1].max()) + 4)
    rgb = np.asarray(
        Image.open(Path(data["data_root"]) / data["split"] / frame / "rgb.png").convert("RGB")
    )
    rgb_crop = rgb[y0 * p:y1 * p, x0 * p:x1 * p]
    raw = grid[y0:y1, x0:x1]
    valid = ~np.isnan(raw)
    fill = 0.5 if field == "w" else 0.0
    heat = np.nan_to_num(raw, nan=fill)
    return rgb_crop, heat, valid


def gray_background(rgb_crop, valid):
    """Return a normalized grayscale base with a slightly dark context."""
    gray = np.asarray(
        Image.fromarray(rgb_crop).convert("L"), dtype=np.float32
    ) / 255.0 * 0.55
    valid_full = np.asarray(
        Image.fromarray(valid.astype(np.uint8)).resize(
            (rgb_crop.shape[1], rgb_crop.shape[0]), Image.Resampling.NEAREST
        )
    ).astype(bool)
    gray[~valid_full] *= 0.70
    return gray


def draw_heat_triptych(fig, subspec, datasets, frame, field, cmap, title,
                       show_input=False):
    """Three architecture heat maps vertically aligned with one colorbar."""
    nrows = len(datasets) + (1 if show_input else 0)
    sub = subspec.subgridspec(nrows, 1, hspace=0.06)
    loaded = []
    values = []
    for name, data in datasets:
        rgb, heat, valid = heat_arrays(data, frame, field)
        loaded.append((name, rgb, heat, valid))
        values.append(heat)
    if field == "w":
        # Data-driven symmetric range: the new quality-aware run reaches
        # w_P ~0.6-0.8, so the archived 0.42-0.64 window would saturate it.
        lo = min(float(np.nanpercentile(v, 1)) for v in values)
        hi = max(float(np.nanpercentile(v, 99)) for v in values)
        if hi - lo < 0.05:
            hi = lo + 0.05
        norm = TwoSlopeNorm(vmin=lo, vcenter=0.5 * (lo + hi), vmax=hi)
        vmin = vmax = None
    else:
        vmin = min(float(np.nanmin(v)) for v in values)
        vmax = max(float(np.nanmax(v)) for v in values)
        norm = None

    heat_axes = []
    images = []
    offset = 0
    if show_input:
        ax_in = fig.add_subplot(sub[0, 0])
        ax_in.imshow(loaded[0][1])
        ax_in.text(
            0.008, 0.96, "Input RGB", transform=ax_in.transAxes,
            ha="left", va="top", fontsize=7.5, color="white",
            bbox=dict(facecolor="black", alpha=0.35, pad=1.5, edgecolor="none"),
        )
        ax_in.axis("off")
        ax_in.set_title(title, fontsize=10.5, pad=6)
        offset = 1

    for j, (name, rgb, heat, valid) in enumerate(loaded):
        ax = fig.add_subplot(sub[j + offset, 0])
        h, w = rgb.shape[:2]
        heat_full = np.asarray(
            Image.fromarray(heat).resize((w, h), Image.Resampling.BILINEAR)
        )
        valid_full = np.asarray(
            Image.fromarray(valid.astype(np.uint8)).resize(
                (w, h), Image.Resampling.NEAREST
            )
        ).astype(bool)
        ax.imshow(
            gray_background(rgb, valid), cmap="gray",
            vmin=0.0, vmax=1.0, zorder=1,
        )
        alpha = np.where(valid_full, 0.85, 0.0)
        im = ax.imshow(
            heat_full, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax,
            alpha=alpha, interpolation="bilinear", zorder=2,
        )
        ax.contour(
            valid_full.astype(np.float32), levels=[0.5],
            colors=["white"], linewidths=0.8, linestyles="dashed",
            alpha=0.95, zorder=3,
        )
        images.append(im)
        ax.text(
            0.008, 0.96, name.replace("_", "-"), transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5, color="white",
            bbox=dict(facecolor="black", alpha=0.35, pad=1.5, edgecolor="none"),
        )
        ax.axis("off")
        heat_axes.append(ax)
    if not show_input:
        heat_axes[0].set_title(title, fontsize=10.5, pad=6)
    align_axes = ([ax_in] + heat_axes) if show_input else heat_axes
    fig.colorbar(images[-1], ax=align_axes, fraction=0.025, pad=0.012)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "datasets/waam_official"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--checkpoints-root", default="")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--mid", default="")
    ap.add_argument("--hybrid-v2", dest="hybrid_v2", default="")
    ap.add_argument("--legacy-models", nargs="+",
                    default=["baseline"],
                    help="models evaluated with the pre-2026-11 variance "
                         "formula they were trained with")
    ap.add_argument("--models", nargs="+", default=["baseline", "mid"],
                    choices=list(MODELS),
                    help="models to include; must contain mid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--heat-frame", default="frame_0028")
    args = ap.parse_args()

    model_names = [n for n in MODELS if n in args.models]
    if "mid" not in model_names:
        raise SystemExit("--models must include mid")

    overrides = {
        "baseline": args.baseline,
        "mid": args.mid,
        "hybrid_v2": args.hybrid_v2,
    }
    legacy = set(args.legacy_models)
    data = {}
    for name in model_names:
        ckpt = MODELS[name]
        data[name] = collect(name, ckpt, args.data_root, args.split,
                             args.checkpoints_root,
                             legacy=(name in legacy),
                             path_override=overrides.get(name, ""))
        data[name]["data_root"] = args.data_root
        data[name]["split"] = args.split

    ref = data[model_names[0]]
    s = ref["s"]
    edges = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        edges = np.linspace(s.min(), s.max(), 11)

    def qidx(arr, q):
        order = np.argsort(arr)
        return int(order[int(q * (len(order) - 1))])

    high = qidx(data["mid"]["s"], 0.10)

    def select_degraded(data):
        s = data["s"]
        w = data["w"]
        w_thr = float(np.quantile(w, 0.20))
        candidates = np.where((s > 0.3) & (w <= w_thr))[0]
        best = None
        for i in candidates:
            (_, vi), (_, vp), (_, _), _ = project(data, int(i))
            if vp > 1.3 * vi:
                # Prefer a representative degraded token near s_P=0.6 rather
                # than an extreme outlier at the tail of the distribution.
                score = (-abs(float(s[i]) - 0.572), float(vp / max(vi, 1e-9)))
                if best is None or score > best[0]:
                    best = (score, int(i), float(vp / max(vi, 1e-9)))
        if best is not None:
            return best[1], {
                "s": float(s[best[1]]), "w": float(w[best[1]]),
                "ratio": best[2],
            }
        # Conservative fallback if the strict condition is empty.
        i = int(np.argmin(np.abs(s - 0.6)))
        (_, vi), (_, vp), (_, _), _ = project(data, i)
        return i, {
            "s": float(s[i]), "w": float(w[i]),
            "ratio": float(vp / max(vi, 1e-9)),
        }

    low, low_info = select_degraded(data["mid"])
    print(
        f"[proof] panel D token s_P={low_info['s']:.3f}, "
        f"w_P={low_info['w']:.3f}, projected ratio={low_info['ratio']:.2f}",
        flush=True,
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11.5, "axes.labelsize": 10,
        "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    })
    fig = plt.figure(figsize=(18, 11.5), dpi=300, constrained_layout=True)
    gs = gridspec.GridSpec(2, 3, figure=fig)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0])

    for name in model_names:
        x, y, sd = binned(data[name]["s"], data[name]["vars_mean"], edges)
        r = pearson(data[name]["s"], data[name]["vars_mean"])
        ax_a.plot(x, y, color=COLORS[name], marker="o", ms=3.5, lw=2.2,
                  label=f"{name} (r={r:+.2f})")
        ax_a.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.12)
    ax_a.set_title("A  Quality-conditioned variance response", loc="left",
                   fontweight="bold")
    ax_a.set_xlabel(r"geometric badness $s_P$")
    ax_a.set_ylabel(r"mean point variance $\bar{\varsigma}_P$")
    ax_a.grid(alpha=0.18)
    ax_a.legend(frameon=False)

    for name in model_names:
        x, y, sd = binned(data[name]["s"], data[name]["w"], edges)
        ax_b.plot(x, y, color=COLORS[name], lw=2.2, marker="o", ms=3.5,
                  label=f"{name} $w_P$ (r={pearson(data[name]['s'], data[name]['w']):+.2f})")
        ax_b.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.08)
        xg, yg, sdg = binned(data[name]["s"], data[name]["g"], edges)
        ax_b.plot(xg, yg, color=COLORS[name], lw=2.0, ls="--", marker="s", ms=3,
                  label=f"{name} $g_I$ (r={pearson(data[name]['s'], data[name]['g']):+.2f})")
    ax_b.set_title("B  Dynamic reweighting and private gating", loc="left",
                   fontweight="bold")
    ax_b.set_xlabel(r"geometric badness $s_P$")
    ax_b.set_ylabel("weight / gate value")
    ax_b.grid(alpha=0.18)
    b_vals = np.concatenate([
        data[n][k] for n in model_names for k in ("w", "g")
    ])
    b_lo = max(0.0, float(np.quantile(b_vals, 0.01)) - 0.03)
    b_hi = min(1.0, float(np.quantile(b_vals, 0.99)) + 0.03)
    ax_b.set_ylim(b_lo, b_hi)
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=3,
                fontsize=6.6, frameon=True, framealpha=0.92,
                borderpad=0.25, handlelength=1.3, columnspacing=0.65)

    draw_projection(ax_c, data["mid"], high,
                    "C  Mid: high-quality token\n"
                    f"$s_P={data['mid']['s'][high]:.3f}$")
    draw_projection(ax_d, data["mid"], low,
                    "D  Mid: degraded token\n"
                    f"$s_P={low_info['s']:.3f}$, "
                    f"$w_P={low_info['w']:.3f}$")
    ax_c.legend(frameon=False)
    ax_d.legend(frameon=False)

    draw_heat_triptych(
        fig, gs[1, 1],
        [(n, data[n]) for n in model_names],
        args.heat_frame, "s", "RdYlBu_r",
        f"E  {args.heat_frame}: geometric badness $s_P$",
        show_input=True,
    )
    draw_heat_triptych(
        fig, gs[1, 2],
        [(n, data[n]) for n in model_names],
        args.heat_frame, "w", "RdBu_r",
        f"F  {args.heat_frame}: point fusion weight $w_P$",
    )

    fig.suptitle("Quality-Aware gPoE Dynamic Modulation and Spatial Adaptation",
                 fontsize=16, fontweight="bold")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[proof] saved {out}", flush=True)

    if args.json_out:
        summary = {}
        for name, d in data.items():
            summary[name] = {
                "tokens": int(len(d["s"])),
                "corr_sP_varsigmaP": pearson(d["s"], d["vars_mean"]),
                "corr_sP_wP": pearson(d["s"], d["w"]),
                "corr_sP_gI": pearson(d["s"], d["g"]),
            }
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[proof] saved {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
