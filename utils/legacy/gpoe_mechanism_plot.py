"""Paper-style gPoE mechanism figure for baseline / dy / mid / final."""
from __future__ import annotations

import argparse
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
from matplotlib.ticker import MaxNLocator

import train as T
import model_utils as MU
from dataset.classes import DEFAULT_PATH as CLASSES_PATH

MODELS = {
    "baseline": "oqpf_labelme4_seed2026",
    "dy": "oqpf_labelme4_dyn_seed2026",
    "mid": "oqpf_labelme4_mid_seed2026",
    "final": "oqpf_labelme4_final_seed2026",
}
COLORS = {
    "baseline": "#4C72B0",
    "dy": "#DD8452",
    "mid": "#55A868",
    "final": "#C44E52",
}
COMP_COLORS = {"image": "#3B6FB6", "point": "#E28E2B", "fused": "#7A4FA3"}


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x * y).sum() / d) if d > 1e-12 else float("nan")


@torch.no_grad()
def collect(model_name: str, ckpt: str, data_root: str, split: str):
    args, _ = MU.build_args(SimpleNamespace(
        checkpoint=ckpt, data_root=data_root,
        classes=str(CLASSES_PATH), device="cuda",
    ))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor, adapter, fusion, _, _, val_loader = MU.build_model(args, device)
    extractor.eval(); adapter.eval(); fusion.eval()

    chunks = []
    for raw in val_loader:
        batch = T.move_native(raw, device)
        out, _ = T.run_forward_native(
            batch, extractor, adapter, fusion, device, args, sample=False
        )
        valid = out["has_point"].bool() & out["token_mask"].bool()
        s = out["s_P"].float()
        if s.dim() == 3:
            s = s.squeeze(-1)
        w = ((out["alpha_P"].float() * out["T_P"].float())
             / (out["alpha_I"].float() * out["T_I"].float()
                + out["alpha_P"].float() * out["T_P"].float()).clamp_min(1e-8)
             ).mean(-1)
        g = out["g_I"].float().mean(-1)
        chunks.append({
            "s": s[valid].cpu(),
            "varsigma": out["varsigma_P"].float().mean(-1)[valid].cpu(),
            "SigmaI": out["Sigma_I"].float().mean(-1)[valid].cpu(),
            "varsigma_vec": out["varsigma_P"].float()[valid].cpu(),
            "SigmaI_vec": out["Sigma_I"].float()[valid].cpu(),
            "w": w[valid].cpu(),
            "g": g[valid].cpu(),
            "muI": out["mu_I"].float()[valid].cpu(),
            "muP": out["mu_P"].float()[valid].cpu(),
            "mu": out["mu"].float()[valid].cpu(),
            "Sigma": out["Sigma"].float()[valid].cpu(),
        })
    data = {k: torch.cat([c[k] for c in chunks]).numpy() for k in chunks[0]}
    print(f"[plot] {model_name}: tokens={len(data['s'])}", flush=True)
    return data


def binned_stats(x, y, edges):
    idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    centers, means, stds = [], [], []
    for b in range(len(edges) - 1):
        vals = y[idx == b]
        if len(vals) == 0:
            continue
        centers.append(float(np.mean(x[idx == b])))
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals)))
    return np.asarray(centers), np.asarray(means), np.asarray(stds)


def pdf(x, mu, var):
    var = max(float(var), 1e-8)
    return np.exp(-0.5 * (x - float(mu)) ** 2 / var) / np.sqrt(2 * np.pi * var)


def draw_pdf_panel(ax, data, idx, title):
    mu_i = data["muI"][idx]
    mu_p = data["muP"][idx]
    k = int(np.argmax(np.abs(mu_i - mu_p)))
    mi, mp, mf = float(mu_i[k]), float(mu_p[k]), float(data["mu"][idx, k])
    vi = float(data["SigmaI_vec"][idx, k])
    # varsigma_P is a scalar point variance shared across latent dimensions.
    vp = float(data["varsigma"][idx])
    vf = float(data["Sigma"][idx, k])
    lo = min(mi - 4 * np.sqrt(vi), mp - 4 * np.sqrt(vp), mf - 4 * np.sqrt(vf))
    hi = max(mi + 4 * np.sqrt(vi), mp + 4 * np.sqrt(vp), mf + 4 * np.sqrt(vf))
    x = np.linspace(lo, hi, 500)
    ax.plot(x, pdf(x, mi, vi), color=COMP_COLORS["image"], ls="--", lw=2,
            label="Image posterior")
    ax.plot(x, pdf(x, mp, vp), color=COMP_COLORS["point"], ls="--", lw=2,
            label="Point posterior")
    ax.plot(x, pdf(x, mf, vf), color=COMP_COLORS["fused"], ls="-", lw=3,
            label="gPoE fused")
    ax.axvline(mf, color=COMP_COLORS["fused"], lw=1, alpha=0.55)
    ax.set_title(f"{title}\n$k^*={k}$, $s_P$={data['s'][idx]:.3f}", fontsize=11)
    ax.set_xlabel(f"latent dimension {k}")
    ax.set_ylabel("density")
    ax.grid(alpha=0.18)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "datasets/waam_official"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--checkpoints-root", default="",
                    help="Archive root with <baseline|dy|mid|final>/best.pt; "
                         "empty uses the server checkpoint names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    all_data = {}
    for name, ckpt in MODELS.items():
        if args.checkpoints_root:
            ckpt_path = Path(args.checkpoints_root) / name / "best.pt"
        else:
            ckpt_path = ROOT / "checkpoints" / ckpt / "best.pt"
        all_data[name] = collect(
            name, str(ckpt_path), args.data_root, args.split,
        )

    base = all_data["baseline"]
    lengths = {k: len(v["s"]) for k, v in all_data.items()}
    if len(set(lengths.values())) != 1:
        raise RuntimeError(f"token count mismatch: {lengths}")

    s = base["s"]
    edges = np.quantile(s, np.linspace(0, 1, 11))
    edges = np.unique(edges)
    if len(edges) < 3:
        edges = np.linspace(float(s.min()), float(s.max()), 11)
    def quantile_idx(data, frac):
        order = np.argsort(data["s"])
        return int(order[min(len(order) - 1, max(0, round(frac * (len(order) - 1))))])

    # Use each model's own high/low representatives so the panels show the
    # model's actual quality response rather than forcing one model's token
    # ranking onto another model.  The low-quality representative is chosen
    # among the worst 10% of s_P tokens with the largest predicted point
    # variance, which is exactly the "bad / hole" regime the mechanism figure
    # is meant to expose.
    def low_quality_idx(data):
        order = np.argsort(data["s"])
        worst = order[int(0.90 * (len(order) - 1)):]
        return int(worst[np.argmax(data["varsigma"][worst])])

    base_hi = quantile_idx(all_data["baseline"], 0.10)
    base_lo = low_quality_idx(all_data["baseline"])
    mid_hi = quantile_idx(all_data["mid"], 0.10)
    mid_lo = low_quality_idx(all_data["mid"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.2), dpi=300,
                             constrained_layout=True)
    ax_a, ax_b, ax_c = axes[0]
    ax_d, ax_e, ax_f = axes[1]

    # A: s_P -> point variance
    for name, data in all_data.items():
        x, y, sd = binned_stats(data["s"], data["varsigma"], edges)
        r = _pearson(data["s"], data["varsigma"])
        ax_a.plot(x, y, color=COLORS[name], lw=2.2, marker="o", ms=3.5,
                  label=f"{name}  r={r:+.2f}")
        ax_a.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.13)
    ax_a.set_title("A  Quality-conditioned point variance", loc="left", fontweight="bold")
    ax_a.set_xlabel(r"geometry badness $s_P$")
    ax_a.set_ylabel(r"point posterior variance $\varsigma_P$")
    ax_a.grid(alpha=0.18)
    ax_a.legend(frameon=False)

    # B: dynamic switching and image-private compensation
    for name in ("baseline", "mid"):
        data = all_data[name]
        r_w = _pearson(data["s"], data["w"])
        r_g = _pearson(data["s"], data["g"])
        x, y, sd = binned_stats(data["s"], data["w"], edges)
        ax_b.plot(x, y, color=COLORS[name], lw=2.2, marker="o", ms=3.5,
                  label=f"{name} $w_P$ (r={r_w:+.2f})")
        ax_b.fill_between(x, y - sd, y + sd, color=COLORS[name], alpha=0.10)
        xg, yg, sdg = binned_stats(data["s"], data["g"], edges)
        ax_b.plot(xg, yg, color=COLORS[name], lw=2.0, ls="--", marker="s", ms=3,
                  label=f"{name} $g_I$ (r={r_g:+.2f})")
    ax_b.set_title("B  Dynamic fusion and private-image compensation", loc="left",
                   fontweight="bold")
    ax_b.set_xlabel(r"geometry badness $s_P$")
    ax_b.set_ylabel("weight / gate value")
    ax_b.set_ylim(0.33, 0.62)
    ax_b.grid(alpha=0.18)
    # Keep the legend above the curve cluster at the left-center/top, but
    # inside the axes; correlations live in the labels so no separate text
    # box is needed.
    ax_b.legend(
        loc="center left", bbox_to_anchor=(0.01, 0.30), ncol=2,
        fontsize=7.2, frameon=True, framealpha=0.92, borderpad=0.3,
        handlelength=1.5, columnspacing=0.8,
    )

    draw_pdf_panel(ax_c, all_data["baseline"], base_hi,
                   "C  Baseline: high-quality token")
    draw_pdf_panel(ax_d, all_data["baseline"], base_lo,
                   "D  Baseline: low-quality token")
    draw_pdf_panel(ax_e, all_data["mid"], mid_hi,
                   "E  Mid: high-quality token")
    draw_pdf_panel(ax_f, all_data["mid"], mid_lo,
                   "F  Mid: low-quality token")
    ax_c.legend(frameon=False)
    for ax in (ax_d, ax_e, ax_f):
        ax.legend(frameon=False)

    fig.suptitle(
        "gPoE dynamic modulation and image-private compensation",
        fontsize=15, fontweight="bold",
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] saved {out}", flush=True)

    if args.json_out:
        summary = {
            name: {
                "tokens": int(len(data["s"])),
                "corr_sP_varsigmaP": _pearson(data["s"], data["varsigma"]),
                "corr_sP_wP": _pearson(data["s"], data["w"]),
                "corr_sP_gI": _pearson(data["s"], data["g"]),
                "w_P_mean": float(np.mean(data["w"])),
                "g_I_mean": float(np.mean(data["g"])),
                "varsigma_P_mean": float(np.mean(data["varsigma"])),
                "Sigma_I_mean": float(np.mean(data["SigmaI"])),
            }
            for name, data in all_data.items()
        }
        Path(args.json_out).write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"[plot] saved {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
