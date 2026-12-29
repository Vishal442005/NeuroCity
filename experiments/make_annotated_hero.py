"""Create a razor-sharp, museum-grade ANNOTATED version of the NeuroCity isometric hero artwork!

Composites the clean text-free isometric illustration onto a generous vector canvas and adds
crisp, non-overlapping callouts labeling EVERY tier, mesh element, and controller level:
- Input Streams & Layer-1 SensorHealthGate
- Tier 4: Super Unit (E_S) Gateway Hub
- L4 Global Controller: NSAR Attractor-Repeller Router, Veto Domes & Patch Bank
- Quarantine Pod (Q)
- Tier 3: City Mesh (Cities 1-4: Vision / Text / IMU / ECG+IMU)
- L3 City Controller (MMU), Tier 2 Blocks, L2 Block Controller (BMU) & Tier 1 Houses
- Live Fault Bypass pointing right at the cracked red micro-cube in City 3
- Weighted Fusion & Readout Prism
- Clean 4-Level Controller Summary Strip along the bottom
"""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})

INK = "#0F172A"
MUTED = "#475569"
LINE = "#CBD5E1"
BLUE = "#2563EB"
BLUE_BG = "#EFF6FF"
NAVY = "#1E3A5F"
GREEN = "#15803D"
GREEN_BG = "#F0FDF4"
RED = "#DC2626"
RED_BG = "#FEF2F2"
AMBER = "#B45309"
AMBER_BG = "#FFFBEB"
VIOLET = "#6D28D9"
VIOLET_BG = "#F5F3FF"
TEAL = "#0F766E"
TEAL_BG = "#F0FDFA"
SLATE_BG = "#F1F5F9"


def callout(ax, tx, ty, px, py, title, sub="", fc="white", ec=INK, tc=INK,
            ha="center", va="center", fs=8.8, ss=6.8, rad=0.0, lw=1.3, arrow_lw=1.3, pad=0.22):
    txt = f"{title}\n{sub}" if sub else title
    # Draw subtle leader arrow FIRST (behind badge)
    if px is not None and py is not None:
        ax.annotate(
            "", xy=(px, py), xytext=(tx, ty),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.45,head_width=0.25",
                color=ec, lw=arrow_lw,
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=6, shrinkB=2,
            ),
            zorder=5,
        )
        # Small anchor dot on the exact target feature
        ax.scatter([px], [py], s=26, facecolor=ec, edgecolor="white", linewidth=0.9, zorder=7)

    # Crisp badge box
    if sub:
        ax.text(
            tx, ty, title,
            ha=ha, va="bottom", fontsize=fs, fontweight="bold", color=tc,
            zorder=9,
        )
        ax.text(
            tx, ty - 0.035, sub,
            ha=ha, va="top", fontsize=ss, color=MUTED,
            zorder=9,
        )
    else:
        ax.text(
            tx, ty, title,
            ha=ha, va="center", fontsize=fs, fontweight="bold", color=tc,
            bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.14", fc=fc, ec=ec, lw=lw),
            zorder=9,
        )


def card(ax, x, y, w, h, title, sub, fc="white", ec=INK, tc=INK, fs=8.8, ss=6.6, lw=1.35, r=0.16, align="center"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=8,
    )
    ax.add_patch(p)
    tx = x + w / 2 if align == "center" else x + 0.14
    ha = "center" if align == "center" else "left"
    ax.text(tx, y + h * 0.66, title, ha=ha, va="center", fontsize=fs, fontweight="bold", color=tc, zorder=9)
    ax.text(tx, y + h * 0.28, sub, ha=ha, va="center", fontsize=ss, color=MUTED, zorder=9)
    return p


def link(ax, x1, y1, x2, y2, color=INK, lw=1.35, rad=0.0, ls="-"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.42,head_width=0.24",
            color=color, lw=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=6,
    )
    ax.scatter([x2], [y2], s=26, facecolor=color, edgecolor="white", linewidth=0.9, zorder=7)


def main():
    os.makedirs("results/figures", exist_ok=True)
    # Load the crisp original hero artwork (1344 x 756, 16:9)
    src_path = "results/figures/fig_hero_concept.png"
    img = np.asarray(Image.open(src_path).convert("RGB"))
    h, w, _ = img.shape

    # Crop tight around the isometric artwork so we get generous airy margins top & bottom!
    img_crop = img[55:705, :, :]      # (650, 1344, 3) -> ratio 2.068
    ch, cw, _ = img_crop.shape
    art_w = 11.90
    art_h = art_w * (ch / cw)         # 5.755
    art_x0 = (16.0 - art_w) / 2.0     # 2.05 (perfectly centered? nudge slightly left!)
    art_x0 = 1.55
    art_x1 = art_x0 + art_w           # 13.45
    art_y0 = 2.98
    art_y1 = art_y0 + art_h           # 8.735

    fig, ax = plt.subplots(figsize=(15.4, 10.6))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 11.1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Place artwork cleanly
    ax.imshow(img_crop, extent=[art_x0, art_x1, art_y0, art_y1], aspect="auto", zorder=1)

    # Helper: convert original pixel fraction (fx in [0,1], fy_from_top in [0,1]) to canvas coords
    def px(fx, fy_orig):
        # Map original y_px = fy_orig * h through crop [55, 705]
        y_crop_frac = (fy_orig * h - 55) / (705 - 55)
        cx = art_x0 + fx * art_w
        cy = art_y1 - y_crop_frac * art_h
        return cx, cy

    # ==================== HEADER ====================
    ax.text(8.0, 10.66, "NeuroCity: Complete Hierarchical Neural Mesh & Multi-Level Controller Architecture",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color=INK)
    ax.text(8.0, 10.22, "Super Unit (Tier 4)  →  NSAR Router & Veto Domes  →  City Mesh (Tier 3 / MMU)  →  Blocks (Tier 2 / BMU)  →  Houses (Tier 1)",
            ha="center", va="center", fontsize=10.0, color=MUTED)

    # ==================== 1. LEFT: INPUTS & SENSOR GATE ====================
    card(ax, 0.22, 6.85, 2.30, 0.88,
         "Multi-Modal Inputs  x",
         "Vision · Text · IMU · ECG+IMU\n(4 distinct signal streams)",
         fc=SLATE_BG, ec="#64748B", tc=INK, fs=8.0, ss=6.0)
    link(ax, 1.37, 6.83, *px(0.065, 0.440), color="#475569", lw=1.4)

    # Clean vertical modality pills right at the left edge of the 4 incoming lines
    for (fy, mname, mcol) in [
        (0.427, "Vision", TEAL),
        (0.456, "Text", AMBER),
        (0.487, "IMU", VIOLET),
        (0.517, "ECG", RED),
    ]:
        _, my = px(0.0, fy)
        ax.text(1.48, my, mname, ha="right", va="center", fontsize=6.4, fontweight="bold", color=mcol,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec=mcol, lw=0.85), zorder=8)

    # Layer-1 SensorHealthGate callout below incoming streams
    card(ax, 0.22, 3.92, 2.40, 0.90,
         "L1 Input: SensorHealthGate",
         "Masks dead / 50× spiking sensors\nRescales survivors:  rsqrt(η̄)",
         fc=AMBER_BG, ec=AMBER, tc=AMBER, fs=7.5, ss=5.9)
    link(ax, 1.42, 4.84, *px(0.112, 0.512), color=AMBER, lw=1.4, rad=-0.06)

    # ==================== 2. TIER 4: SUPER UNIT ====================
    card(ax, 2.65, 8.85, 2.88, 0.98,
         "TIER 4  ·  SUPER UNIT  E_S(x)",
         "Global Gateway Hub  (≤15% params)\nOutputs routing ẑ ∈ S^(d−1) + feat u₀",
         fc=BLUE_BG, ec=BLUE, tc=NAVY, fs=7.9, ss=5.9, lw=1.55)
    link(ax, 4.09, 8.83, *px(0.225, 0.405), color=BLUE, lw=1.5)

    # ==================== 3. ATTRACTOR ARCS & REPELLER VETO DOMES ====================
    card(ax, 5.82, 8.85, 2.95, 0.98,
         "ATTRACTOR ARCS  (A_i)",
         "Pull matching signals into target City\nα_i · LSE( ⟨ẑ, a_{i,m}⟩ )  •  Positive pull",
         fc=GREEN_BG, ec=GREEN, tc=GREEN, fs=7.9, ss=5.9, lw=1.55)
    link(ax, 7.15, 8.83, *px(0.440, 0.280), color=GREEN, lw=1.5, rad=0.05)

    # Repeller veto domes — cleanly BELOW artwork!
    card(ax, 0.35, 2.02, 4.05, 0.96,
         "REPELLER VETO DOMES  (R_i + Patch Bank P)",
         "−β_i · Σ φ_γ(⟨ẑ, r_{i,n}⟩ − δ_{i,n})  •  Carves non-convex pockets\nTheorem 2 Patch:  0.00% touched outside spherical cap!",
         fc=RED_BG, ec=RED, tc=RED, fs=7.6, ss=5.7, lw=1.55)
    link(ax, 3.00, 3.00, *px(0.295, 0.675), color=RED, lw=1.45, rad=0.10)
    link(ax, 3.85, 3.00, *px(0.432, 0.640), color=RED, lw=1.35, rad=-0.08, ls="--")

    # Quarantine Pod Q — cleanly BELOW artwork!
    card(ax, 4.70, 2.02, 3.10, 0.96,
         "QUARANTINE POD  Q",
         "O(d) safe abstention  •  0% leak\nTriggered if  max_i g_i(ẑ) < τ_q",
         fc=SLATE_BG, ec="#475569", tc=INK, fs=7.9, ss=5.9, lw=1.5)
    link(ax, 6.00, 3.00, *px(0.365, 0.845), color="#475569", lw=1.45, rad=0.05)

    # ==================== 4. TIER 3: CITY MESH (CITIES 1–4) ====================
    card(ax, 9.08, 8.85, 3.95, 0.98,
         "TIER 3  ·  CITY MESH  (N_C Domain Cities)",
         "Each platform = 1 specialized City + MMU controller\nSkipped entirely (0 FLOPs) if inactive in sparse mode!",
         fc=VIOLET_BG, ec=VIOLET, tc=VIOLET, fs=7.8, ss=5.8, lw=1.55)
    link(ax, 10.60, 8.83, *px(0.630, 0.165), color=VIOLET, lw=1.5)

    # Compact City labels cleanly in the open lane BETWEEN the Cities and the Prism (ZERO occlusion!)
    city_info = [
        (0.210, "City 1 · Vision", "MMU₁ · Blocks · Houses", TEAL),
        (0.390, "City 2 · Text", "MMU₂ · Blocks · Houses", AMBER),
        (0.600, "City 3 · IMU (Fault)", "MMU₃ · BMU bypass", RED),
        (0.805, "City 4 · ECG+IMU", "MMU₄ · Blocks · Houses", BLUE),
    ]
    for fy, cname, csub, ccol in city_info:
        _, cy = px(0.0, fy)
        card(ax, 10.08, cy - 0.24, 1.70, 0.48, cname, csub,
             fc="white", ec=ccol, tc=ccol, fs=6.2, ss=4.75, lw=1.1, r=0.09, align="center")
        link(ax, 10.06, cy, *px(0.692, fy), color=ccol, lw=1.1)

    # Specific zoom callout cleanly BELOW artwork pointing straight to the cracked red cube inside City 3!
    card(ax, 8.15, 2.02, 5.10, 0.96,
         "ZOOM: INSIDE CITY 3  ·  BMU FAULT BYPASS",
         "Red cracked cube = dead / NaN / 100× spiking House H_k (η_k = 0)\nGlowing blue trace = BMU renormalizes surviving healthy Houses\nZero retraining  •  +18.3 pp CLINC150  •  +9.6 pp CIFAR-100!",
         fc=TEAL_BG, ec=TEAL, tc=TEAL, fs=7.5, ss=5.6, lw=1.55)
    link(ax, 9.65, 3.00, *px(0.625, 0.620), color=RED, lw=1.5, rad=-0.04)

    # ==================== 5. FAR RIGHT: FUSION & READOUT PRISM ====================
    card(ax, 13.38, 7.20, 2.38, 0.94,
         "FUSION & READOUT",
         "Weighted residual merge:\nŷ = Readout( Σ w_i · y_i )",
         fc=BLUE_BG, ec=NAVY, tc=NAVY, fs=7.9, ss=6.0, lw=1.55)
    link(ax, 14.30, 7.18, *px(0.908, 0.375), color=NAVY, lw=1.5)

    card(ax, 13.42, 3.55, 2.32, 0.86,
         "True Sparse Speed",
         "Active Cities only execute!\n2.03× faster vs Dense @ d=640",
         fc=GREEN_BG, ec=GREEN, tc=GREEN, fs=7.6, ss=5.8, lw=1.3)
    link(ax, 14.30, 4.43, *px(0.908, 0.655), color=GREEN, lw=1.3, ls="--")

    # ==================== 6. BOTTOM: 4-LEVEL CONTROLLER HIERARCHY STRIP ====================
    strip_bg = FancyBboxPatch((0.25, 0.22), 15.50, 1.68, boxstyle="round,pad=0.02,rounding_size=0.16",
                              facecolor="#F8FAFC", edgecolor=LINE, linewidth=1.2, zorder=2)
    ax.add_patch(strip_bg)
    ax.text(8.0, 1.68, "THE 4 LEVELS OF HIERARCHICAL MESH CONTROLLERS  (Governance Decoupled from Compute)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK, zorder=4)

    levels = [
        (0.45,  3.52, "LEVEL 4  ·  Global Controller",
         "Super Unit E_S + NSAR Router",
         "• Projects input → ẑ ∈ S^(d−1) & u₀\n• Attractors + Repeller veto cones\n• Prior-aware EMA bias + Patch Bank P\n• Routes OOD to Quarantine Pod Q",
         GREEN_BG, GREEN),
        (4.25,  3.52, "LEVEL 3  ·  City Controller (MMU)",
         "Major Management Unit  (per City)",
         "• Dispatches u₀ to top-k_B Blocks\n• Cross-block residual projection\n• Detached EMA Block load bias\n• Aggregates Block health η^B → η^C",
         VIOLET_BG, VIOLET),
        (8.05,  3.52, "LEVEL 2  ·  Block Controller (BMU)",
         "Block Management Unit  (per Block)",
         "• Dispatches to top-k_H local Houses\n• Tracks EMA output norms (μ_k, σ_k)\n• Scores online health η_k ∈ [0, 1]\n• Bypasses dead / NaN / spiking cubes",
         AMBER_BG, AMBER),
        (11.85, 3.70, "LEVEL 1  ·  Compute Tiles (Houses)",
         "Atomic Micro-Units  H_{i,j,k}",
         "• Lightweight MLP-GLU / Conv tiles\n• Holds bulk of total parameters\n• Executed ONLY via sparse gather\n• Neighbor tiles cover any failed cube",
         BLUE_BG, BLUE),
    ]
    for idx, (lx, lw, ltitle, lsub, lbody, lfc, lec) in enumerate(levels):
        p = FancyBboxPatch((lx, 0.34), lw, 1.18, boxstyle="round,pad=0.02,rounding_size=0.12",
                           facecolor=lfc, edgecolor=lec, linewidth=1.35, zorder=3)
        ax.add_patch(p)
        ax.text(lx + lw / 2, 1.32, ltitle, ha="center", va="center", fontsize=7.6, fontweight="bold", color=lec, zorder=4)
        ax.text(lx + lw / 2, 1.09, lsub, ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK, zorder=4)
        ax.text(lx + 0.14, 0.67, lbody, ha="left", va="center", fontsize=5.9, color=MUTED, linespacing=1.38, zorder=4)
        if idx < 3:
            ax.annotate("", xy=(lx + lw + 0.26, 0.93), xytext=(lx + lw + 0.02, 0.93),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.25", color=NAVY, lw=1.6), zorder=5)

    out_pdf = "results/figures/fig_hero_annotated.pdf"
    out_png = "results/figures/fig_hero_annotated.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {out_pdf} & {out_png}!")


if __name__ == "__main__":
    main()
