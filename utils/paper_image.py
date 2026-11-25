import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(16, 9.2), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 58)
ax.axis("off")

C_RGB = ("#DCEBFA", "#4A86E8")
C_PT  = ("#FCE5CD", "#E69138")
C_FUS = ("#EAD1DC", "#8E7CC3")
C_DEC = ("#D9EAD3", "#6AA84F")
C_NEU = ("#F3F3F3", "#7F7F7F")

def box(x, y, w, h, text, color=C_NEU, fontsize=8.5, bold=False, lw=1.3):
    fc, ec = color
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.25,rounding_size=0.6",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color="#1A1A1A"
    )

def arrow(x1, y1, x2, y2, text="", color="#333333", style="-|>", ls="-", rad=0.0, tx=0, ty=0.6, fs=7.8):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=11,
        color=color, linewidth=1.25, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}"
    )
    ax.add_patch(a)
    if text:
        ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text,
                ha="center", va="center", fontsize=fs, color=color, fontweight="bold")

# ==================== Panel (a) ====================
ax.add_patch(FancyBboxPatch((0.8, 32.5), 98.4, 24.5, boxstyle="round,pad=0.3,rounding_size=0.8",
                            facecolor="#FAFAFA", edgecolor="#CCCCCC", linewidth=1.0))
ax.text(50, 33.4, "(a) Overall Native-Resolution OQ-PF Pipeline (Asymmetric Design)",
        ha="center", va="center", fontsize=11, fontweight="bold")

# RGB top row
box(2.2, 49.5, 9.5, 5.2, "Native RGB\nRoI (8x8)", C_RGB, bold=True)
box(14.2, 49.5, 11.0, 5.2, "Patch Embed +\nBicubic Pos", C_RGB)
box(27.7, 49.5, 11.5, 5.2, "Frozen DINO\nViT-B/8 (Frozen)", C_RGB, bold=True)
box(41.7, 49.5, 9.5, 5.2, "RGB Tokens\n[N, 768]", C_RGB)

arrow(11.95, 52.1, 13.95, 52.1)
arrow(25.45, 52.1, 27.45, 52.1)
arrow(39.45, 52.1, 41.45, 52.1)

# Point bottom row
box(2.2, 39.5, 9.5, 5.2, "Native Point\nCloud (RoI)", C_PT, bold=True)
box(14.2, 39.5, 9.5, 5.2, "Axis Norm +\nFPS / k-NN", C_PT)
box(25.7, 39.5, 11.0, 5.2, "Point-MAE\n(Finetune Last 2)", C_PT, bold=True)
box(38.7, 39.5, 9.5, 5.2, "PFA IDW\nInterpolation", C_PT)
box(50.2, 39.5, 10.5, 5.2, "Mean+Max Pool\nTokens [N, 1152]", C_PT)

arrow(11.95, 42.1, 13.95, 42.1)
arrow(23.95, 42.1, 25.45, 42.1)
arrow(36.95, 42.1, 38.45, 42.1)
arrow(48.45, 42.1, 49.95, 42.1)

# Quality estimator
box(26.0, 34.6, 22.0, 3.3, "Physical Quality Estimator (Density, Hole, Plane Residual)", C_DEC, fontsize=8)
arrow(7.0, 39.25, 25.75, 36.2, rad=0.12, color="#38761D")

# Central Fusion Block
box(63.2, 40.5, 11.5, 13.5, "Asymmetric\nOQ-PF\nFusion Block\n(TokenOQPF)", C_FUS, fontsize=9, bold=True)
arrow(51.45, 51.8, 62.95, 50.5)
arrow(60.95, 42.5, 62.95, 44.5)
arrow(48.25, 36.2, 62.95, 41.8, text="s_P", color="#38761D", ty=0.8)

# Right Decoders
box(77.2, 49.5, 11.5, 5.2, "Sparse Scatter ->\n3x3 Conv ->\nPixelShuffle(x8)", C_RGB)
box(90.5, 49.5, 7.5, 5.2, "2D Defect\nMask", C_RGB, bold=True)
arrow(74.95, 51.8, 76.95, 51.8, text="F_I", ty=0.8)
arrow(88.95, 52.1, 90.25, 52.1, text="H_I", ty=0.8)

box(77.2, 39.5, 11.5, 5.2, "Cross-Modal Gate\n+ Point Feature\nPropagation", C_DEC)
box(90.5, 39.5, 7.5, 5.2, "3D Point\nMask", C_DEC, bold=True)
arrow(74.95, 42.5, 76.95, 42.5, text="F_P", ty=0.8)
arrow(88.95, 42.1, 90.25, 42.1)

# Cross-modal High-Res Sampling H_I -> 3D
arrow(83.0, 49.25, 83.0, 44.95, text="GridSample H_I", color="#1155CC", tx=4.5, ty=0.0)

# Skip path from per-point features & local geometry to 3D decoder
arrow(43.5, 39.25, 80.5, 39.25, text="Per-point x_point + Local Geom [xyz, Δxyz]",
      color="#B45F06", ls="--", rad=0.14, ty=-1.4)

# ==================== Panel (b) ====================
ax.add_patch(FancyBboxPatch((0.8, 0.8), 98.4, 30.8, boxstyle="round,pad=0.3,rounding_size=0.8",
                            facecolor="#FAFAFA", edgecolor="#CCCCCC", linewidth=1.0))
ax.text(50, 1.7, "(b) Asymmetric Shared-Private gPoE Fusion & Cross-Modal Edge Gate Detail",
        ha="center", va="center", fontsize=11, fontweight="bold")

# Left: Asymmetric Decomposition
box(2.2, 23.0, 9.5, 5.5, "RGB Token\nProj + LocalMix\n(d=256)", C_RGB)
box(2.2, 10.5, 9.5, 5.5, "Point Token\nProj + LocalMix\n(d=256)", C_PT)

box(14.5, 25.5, 7.5, 4.2, "P_I\n(RGB Private)", C_RGB, bold=True)
box(14.5, 19.8, 7.5, 4.2, "S_I\n(RGB Shared)", C_RGB)
box(14.5, 11.2, 7.5, 4.2, "S_P\n(Pt Shared Only)", C_PT, bold=True)
box(14.5, 5.2, 7.5, 3.8, "P_P Pruned\n(Zero Noise)", C_NEU, fontsize=7.5)

arrow(11.95, 26.2, 14.25, 27.5)
arrow(11.95, 25.0, 14.25, 22.0)
arrow(11.95, 13.3, 14.25, 13.3)
arrow(11.95, 12.0, 14.25, 7.2, ls=":", color="#888888")

# Middle: Shared VAE & gPoE
box(24.8, 19.8, 8.8, 4.2, "Shared VAE\n(μ_I, Σ_I)", C_FUS)
box(24.8, 11.2, 8.8, 4.2, "Quality VAE\n(μ_P, ς_P(s_P))", C_FUS)
arrow(22.25, 21.9, 24.55, 21.9)
arrow(22.25, 13.3, 24.55, 13.3)
arrow(29.2, 19.55, 29.2, 15.65, text="L_cal / L_align", style="<->", color="#674EA7", tx=4.3, ty=0.0, fs=7.3)

box(36.5, 14.5, 9.5, 6.8, "gPoE Precision\nFusion N(μ, Σ)\n-> Sample h", C_FUS, bold=True)
arrow(33.85, 21.5, 36.25, 18.8)
arrow(33.85, 13.8, 36.25, 16.8)

# Right-Top: 2D Decoding (F_I -> H_I)
box(49.5, 24.8, 8.5, 4.2, "Gated Private\ng_I · P_I", C_RGB)
box(49.5, 19.2, 8.5, 4.0, "Shared Dec\nDec_I(h)", C_FUS)
arrow(22.25, 27.6, 49.25, 27.2, rad=-0.06, color="#1155CC")
arrow(46.25, 19.5, 49.25, 25.8, rad=-0.12)
arrow(46.25, 18.2, 49.25, 21.0)

box(61.0, 21.8, 9.5, 4.6, "F_I = Dec_I(h)\n+ g_I · P_I", C_RGB, bold=True)
arrow(58.25, 26.8, 60.75, 24.8)
arrow(58.25, 21.2, 60.75, 23.4)

box(73.2, 21.8, 10.5, 4.6, "Scatter + Conv\n+ PixelShuffle", C_RGB)
box(86.2, 21.8, 10.5, 4.6, "High-Res Feature\nH_I -> img_head", C_RGB, bold=True)
arrow(70.75, 24.1, 72.95, 24.1)
arrow(83.95, 24.1, 85.95, 24.1)

# Right-Bottom: Cross-Modal Edge Gate & 4-Way Point Fusion
box(49.5, 12.8, 11.5, 4.2, "GAP -> Linear ->\nSigmoid (γ_hr)", C_NEU)
box(63.8, 12.8, 11.5, 4.2, "Blend H_I & sg(H_I)\n-> GridSample(u,v)", C_RGB, bold=True)
arrow(91.4, 21.55, 55.2, 17.25, rad=-0.18, color="#1155CC")
arrow(91.4, 21.55, 69.5, 17.25, rad=-0.12, color="#1155CC", text="H_I", tx=2.0, ty=0.6)
arrow(61.25, 14.9, 63.55, 14.9, text="γ_hr", ty=0.7)

box(49.5, 4.5, 25.8, 6.2,
    "4-Way Point Feature Sum:\n"
    "(1) Per-point x_point   (2) Local Geom [xyz, Δxyz]\n"
    "(3) img_to_pt(Sampled H_I)   (4) γ_pt · Dec_P(h)",
    C_DEC, fontsize=7.6, bold=True)

arrow(69.5, 12.55, 67.5, 10.95, color="#1155CC")
arrow(46.25, 16.0, 52.0, 10.95, rad=0.18, text="Dec_P(h)", tx=-2.2, ty=-0.3)

box(78.2, 5.2, 9.2, 4.8, "Point Feature\nPropagation", C_DEC)
box(89.5, 5.2, 7.5, 4.8, "3D Point\nHead", C_DEC, bold=True)
arrow(75.55, 7.6, 77.95, 7.6)
arrow(87.65, 7.6, 89.25, 7.6)

plt.tight_layout(pad=0.3)
plt.savefig("oqpf_arch_b.pdf", bbox_inches="tight")
plt.savefig("oqpf_arch_b.png", dpi=300, bbox_inches="tight")
print("Saved oqpf_arch_b.pdf and oqpf_arch_b.png")
