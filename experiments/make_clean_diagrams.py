"""Redesign all 4 NeuroCity architecture & mechanism diagrams with editorial clarity:
- Follows the 3-second rule (generous whitespace, zero crossing lines, large legible fonts).
- Exports BOTH vector PDF (infinitely sharp in LaTeX!) and high-DPI PNG (for preview/GitHub).
"""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Wedge, Polygon
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})

# Refined modern academic palette (high contrast, calm, harmonious)
INK = "#0F172A"
MUTED = "#64748B"
LINE = "#CBD5E1"
BG_SOFT = "#F8FAFC"

NAVY = "#1E3A5F"
BLUE = "#2563EB"
BLUE_BG = "#EFF6FF"

TEAL = "#0F766E"
TEAL_BG = "#F0FDFA"

GREEN = "#15803D"
GREEN_BG = "#F0FDF4"

RED = "#DC2626"
RED_BG = "#FEF2F2"

AMBER = "#D97706"
AMBER_BG = "#FFFBEB"

VIOLET = "#6D28D9"
VIOLET_BG = "#F5F3FF"

GRAY = "#94A3B8"
GRAY_BG = "#F1F5F9"


def rbox(ax, x, y, w, h, label="", sub="", fc="white", ec=INK, lw=1.6,
         tc=INK, sc=MUTED, fs=11, ss=8.5, r=0.18, ls="-", zorder=3, bold=True, pad=0.02):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    if label and sub:
        ax.text(x + w / 2, y + h * 0.62, label, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=tc, zorder=zorder + 1)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center",
                fontsize=ss, color=sc, zorder=zorder + 1)
    elif label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=tc, zorder=zorder + 1)
    return patch


def arr(ax, x1, y1, x2, y2, color=NAVY, lw=1.9, ls="-", style="-|>,head_length=6.5,head_width=4", rad=0.0, z=2):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(a)
    return a


def save_both(fig, out_dir: str, stem: str):
    fig.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.15)
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), dpi=220, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================================================
# 1. MACRO-TO-MICRO ZOOM ARCHITECTURE (Transformer / ViT Style!)
# ============================================================
def make_arch(out_dir: str):
    fig, ax = plt.subplots(figsize=(13.0, 6.2))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    # Title
    ax.text(7.0, 6.26, "NeuroCity Architecture", ha="center", va="center",
            fontsize=17, fontweight="bold", color=INK)
    ax.text(7.0, 5.96, "Macro-to-micro hierarchy:  Super Unit  →  Cities  →  Blocks  →  Houses",
            ha="center", va="center", fontsize=11, color=MUTED)

    # ---------- TOP ROW: CLEAN LEFT-TO-RIGHT MAIN SPINE ----------
    row_y = 3.55
    row_h = 1.40

    # Input pill
    rbox(ax, 0.25, row_y + 0.15, 1.45, 1.10, "Input", "Vision · Text\nIMU · ECG",
         fc=GRAY_BG, ec=GRAY, lw=1.4, fs=11.5, ss=8.5, r=0.22)

    # SensorHealthGate
    rbox(ax, 2.15, row_y, 1.55, row_h, "Sensor\nGate", "Masks faults",
         fc=AMBER_BG, ec=AMBER, lw=1.8, tc=AMBER, fs=11, ss=8.5, r=0.20)

    # Super Unit (Tier 4)
    rbox(ax, 4.15, row_y, 1.75, row_h, "Super Unit", "Tier 4 · Encoder",
         fc=BLUE_BG, ec=BLUE, lw=1.8, tc=NAVY, fs=11.5, ss=8.5, r=0.20)

    # NSAR Router
    rbox(ax, 6.45, row_y, 1.95, row_h, "NSAR Router", "Attract & Repel",
         fc=GREEN_BG, ec=GREEN, lw=2.2, tc=GREEN, fs=11.5, ss=8.8, r=0.20)

    # Surgical patch & Quarantine cleanly below NSAR (no crossing!)
    rbox(ax, 5.80, 2.35, 1.55, 0.68, "Patch Bank", "0.5 ms fix",
         fc=RED_BG, ec=RED, lw=1.5, tc=RED, fs=9.5, ss=7.6, r=0.14)
    rbox(ax, 7.55, 2.35, 1.55, 0.68, "Quarantine", "Reject OOD",
         fc=GRAY_BG, ec=MUTED, lw=1.4, tc=INK, fs=9.5, ss=7.6, r=0.14)
    arr(ax, 6.57, 3.06, 6.85, 3.51, color=RED, lw=1.5)
    arr(ax, 8.05, 3.51, 8.32, 3.06, color=MUTED, lw=1.5, ls="--")

    # Cities stack (Tier 3) — clean visual stack!
    rbox(ax, 9.05, row_y + 0.90, 2.25, 0.56, "City 1   (Active)", "",
         fc=VIOLET_BG, ec=VIOLET, lw=2.0, tc=VIOLET, fs=10.5, r=0.14)
    rbox(ax, 9.05, row_y + 0.22, 2.25, 0.54, "City 2   (Skipped)", "",
         fc=GRAY_BG, ec=LINE, lw=1.2, tc=GRAY, fs=10.0, r=0.14, bold=False)
    rbox(ax, 9.05, row_y - 0.44, 2.25, 0.54, "City N   (Skipped)", "",
         fc=GRAY_BG, ec=LINE, lw=1.2, tc=GRAY, fs=10.0, r=0.14, bold=False)
    ax.text(10.175, row_y + 1.62, "Tier 3 · Cities", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=VIOLET,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none"))

    # Readout
    rbox(ax, 12.00, row_y + 0.15, 1.65, 1.10, "Output", "Prediction ŷ",
         fc=NAVY, ec=NAVY, lw=1.6, tc="white", sc="#CBD5E1", fs=12, ss=8.8, r=0.22)

    # Main horizontal arrows
    arr(ax, 1.74, row_y + 0.70, 2.11, row_y + 0.70)
    arr(ax, 3.74, row_y + 0.70, 4.11, row_y + 0.70)
    arr(ax, 5.94, row_y + 0.70, 6.41, row_y + 0.70)
    ax.text(6.17, row_y + 0.94, "$\\hat{z}$", ha="center", fontsize=10.5, color=GREEN, fontweight="bold")
    arr(ax, 8.44, row_y + 0.70, 9.00, row_y + 1.17, color=GREEN, lw=2.2)
    arr(ax, 11.34, row_y + 1.17, 11.96, row_y + 0.78, color=VIOLET, lw=2.0)

    # Clean dashed feature bypass along TOP (well above Tier 3 label!)
    ax.plot([5.02, 5.02, 10.18, 10.18], [5.00, 5.56, 5.56, 5.29],
            color=BLUE, lw=1.4, linestyle="--", zorder=1)
    arr(ax, 10.18, 5.42, 10.18, 5.05, color=BLUE, lw=1.4)
    ax.text(7.60, 5.68, "Task features  $u_0$", ha="center", fontsize=9.2, color=BLUE, fontweight="bold")

    # Subtle divider line
    ax.plot([0.35, 13.65], [1.98, 1.98], color="#E2E8F0", lw=1.2, ls="-", zorder=0)

    # ---------- BOTTOM ROW: TWO CLEAN MAGNIFICATION ZOOM CARDS ----------
    # Dashed zoom lines from City 1 to Zoom Card 1
    zoom_poly = Polygon([[9.05, 4.43], [11.30, 4.43], [6.40, 1.72], [0.35, 1.72]],
                        closed=True, facecolor=VIOLET_BG, edgecolor="none", alpha=0.28, zorder=0)
    ax.add_patch(zoom_poly)

    # Zoom Card 1: Inside ONE City (Tier 3 -> Tier 2)
    rbox(ax, 0.35, 0.25, 6.05, 1.48, "", "", fc=VIOLET_BG, ec=VIOLET, lw=1.5, r=0.20, zorder=1)
    ax.text(3.375, 1.50, "Zoom Inside 1 City   (Tier 3 → Tier 2)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=VIOLET, zorder=4)
    rbox(ax, 0.65, 0.45, 1.45, 0.85, "MMU", "Balances\nBlocks",
         fc="white", ec=VIOLET, lw=1.7, tc=VIOLET, fs=11, ss=7.8, r=0.14)
    rbox(ax, 2.65, 0.45, 1.55, 0.85, "Block 1", "Active",
         fc=TEAL_BG, ec=TEAL, lw=2.0, tc=TEAL, fs=11, ss=8.5, r=0.14)
    rbox(ax, 4.55, 0.45, 1.55, 0.85, "Block 2", "Active / Skip",
         fc="white", ec=LINE, lw=1.4, tc=MUTED, fs=10.5, ss=8.0, r=0.14, bold=False)
    arr(ax, 2.14, 0.88, 2.61, 0.88, color=VIOLET, lw=1.8)
    arr(ax, 2.14, 0.72, 4.51, 0.72, color=LINE, lw=1.3, ls="--", rad=0.22)

    # Zoom Card 2: Inside ONE Block (Tier 2 -> Tier 1)
    rbox(ax, 7.15, 0.25, 6.50, 1.48, "", "", fc=TEAL_BG, ec=TEAL, lw=1.5, r=0.20, zorder=1)
    ax.text(10.40, 1.50, "Zoom Inside 1 Block   (Tier 2 → Tier 1)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=TEAL, zorder=4)
    rbox(ax, 7.45, 0.45, 1.38, 0.85, "BMU", "Health\n+ bias",
         fc=AMBER_BG, ec=AMBER, lw=1.7, tc=AMBER, fs=11, ss=7.8, r=0.14)
    rbox(ax, 9.35, 0.45, 1.18, 0.85, "House 1", "MLP-GLU",
         fc=GREEN_BG, ec=GREEN, lw=1.8, tc=GREEN, fs=10, ss=7.6, r=0.14)
    rbox(ax, 10.78, 0.45, 1.18, 0.85, "House 2", "Fault ×",
         fc=RED_BG, ec=RED, lw=1.8, tc=RED, fs=10, ss=8.0, r=0.14, ls="--")
    rbox(ax, 12.21, 0.45, 1.18, 0.85, "House 3", "MLP-GLU",
         fc=GREEN_BG, ec=GREEN, lw=1.8, tc=GREEN, fs=10, ss=7.6, r=0.14)
    arr(ax, 8.87, 0.90, 9.31, 0.90, color=GREEN, lw=1.7)
    # Clean square bypass line BELOW House 2 (zero touching!)
    ax.plot([8.14, 8.14, 12.80, 12.80], [0.43, 0.32, 0.32, 0.43], color=GREEN, lw=1.55, zorder=1)
    arr(ax, 12.80, 0.33, 12.80, 0.44, color=GREEN, lw=1.55)
    # Connector between zoom cards
    arr(ax, 6.46, 0.92, 7.10, 0.92, color=TEAL, lw=2.0)

    save_both(fig, out_dir, "fig_arch_neurocity")


# ============================================================
# 2. CLEAN TWO-TRACK SWIMLANE LEARNING PIPELINE
# ============================================================
def make_learning(out_dir: str):
    fig, ax = plt.subplots(figsize=(12.8, 4.9))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(6.8, 4.86, "How NeuroCity Learns", ha="center", va="center",
            fontsize=17, fontweight="bold", color=INK)
    ax.text(6.8, 4.48, "Two decoupled tracks prevent load-balancing from fighting task accuracy",
            ha="center", va="center", fontsize=10.8, color=MUTED)

    # Track 1 background: Gradient Training
    rbox(ax, 0.25, 2.38, 13.10, 1.78, "", "", fc=BLUE_BG, ec="#BFDBFE", lw=1.4, r=0.20, zorder=0)
    ax.text(0.55, 3.88, "TRACK A  ·  DIFFERENTIABLE TRAINING   (Backprop / AdamW)",
            ha="left", va="center", fontsize=9.2, fontweight="bold", color=BLUE)

    steps_a = [
        (0.55, 1.75, "1. Batch", "(x, y, c)", "white", BLUE),
        (2.75, 1.95, "2. Super Unit", "ẑ on sphere", "white", BLUE),
        (5.15, 2.05, "3. NSAR Route", "Attract − Repel", GREEN_BG, GREEN),
        (7.65, 1.95, "4. Active Mesh", "Predict ŷ", VIOLET_BG, VIOLET),
        (10.05, 3.00, "5. Composite Loss", "Task + Margin + Ortho", RED_BG, RED),
    ]
    for sx, sw, st, ss, sfc, sec in steps_a:
        rbox(ax, sx, 2.68, sw, 0.96, st, ss, fc=sfc, ec=sec, lw=1.8, tc=INK, fs=10.8, ss=8.5, r=0.16)
    arr(ax, 2.34, 3.16, 2.71, 3.16, color=BLUE, lw=1.8)
    arr(ax, 4.74, 3.16, 5.11, 3.16, color=BLUE, lw=1.8)
    arr(ax, 7.24, 3.16, 7.61, 3.16, color=GREEN, lw=1.8)
    arr(ax, 9.64, 3.16, 10.01, 3.16, color=VIOLET, lw=1.8)

    # Track 2 background: Detached EMA Governance (NO gradients!)
    rbox(ax, 0.25, 0.25, 13.10, 1.72, "", "", fc=AMBER_BG, ec="#FDE68A", lw=1.4, r=0.20, zorder=0)
    ax.text(0.55, 1.71, "TRACK B  ·  DETACHED GOVERNANCE   (Zero Gradients — Never Conflicts!)",
            ha="left", va="center", fontsize=8.8, fontweight="bold", color=AMBER,
            bbox=dict(boxstyle="round,pad=0.12", fc=AMBER_BG, ec="none", zorder=5))

    steps_b = [
        (0.55, 2.95, "Prior-Aware Bias", "EMA dispatch freq → bᵢ", "white", AMBER, AMBER),
        (3.85, 2.95, "Health Telemetry", "EMA norms → (μₖ, σₖ)", "white", TEAL, TEAL),
        (7.15, 2.90, "OOD Threshold τq", "Set on Val split only", "white", MUTED, INK),
        (10.40, 2.65, "Surgical Patch", "0.5 ms after deploy", RED_BG, RED, RED),
    ]
    for sx, sw, st, ss, sfc, sec, stc in steps_b:
        rbox(ax, sx, 0.46, sw, 0.92, st, ss, fc=sfc, ec=sec, lw=1.7, tc=stc, fs=10.6, ss=8.3, r=0.16)

    # Clean orthogonal non-crossing connectors in the whitespace gap!
    ax.plot([5.85, 5.85, 2.02, 2.02], [2.64, 2.18, 2.18, 1.50], color=AMBER, lw=1.4, ls="--", zorder=2)
    arr(ax, 2.02, 1.60, 2.02, 1.42, color=AMBER, lw=1.4, ls="--")
    ax.plot([8.62, 8.62, 5.32, 5.32], [2.64, 2.08, 2.08, 1.50], color=TEAL, lw=1.4, ls="--", zorder=2)
    arr(ax, 5.32, 1.60, 5.32, 1.42, color=TEAL, lw=1.4, ls="--")
    ax.plot([6.50, 6.50, 8.60, 8.60], [2.64, 2.28, 2.28, 1.50], color=MUTED, lw=1.3, ls=":", zorder=2)
    arr(ax, 8.60, 1.60, 8.60, 1.42, color=MUTED, lw=1.3, ls=":")

    save_both(fig, out_dir, "fig_learning_loop")


# ============================================================
# 3. MINIMALIST 3-STEP VISUAL STORY: SPHERICAL-CAP LOCALITY
# ============================================================
def make_locality(out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5))
    fig.suptitle("Why Veto Cones Work:  Exact Spherical-Cap Locality",
                 fontsize=16.5, fontweight="bold", color=INK, y=1.02)

    panels = [
        ("1.  Veto Cone", "Carve one pocket inside a basin"),
        ("2.  Surgical Patch  (Thm 2)", "Fix hijacks  ·  0.00% touched outside"),
        ("3.  Local Certificate  (Thm 4)", "Ignore far caps  ·  1.73–4.57× tighter"),
    ]

    for idx, (ax, (ttl, sub)) in enumerate(zip(axes, panels)):
        ax.set_xlim(-1.28, 1.28)
        ax.set_ylim(-1.32, 1.28)
        ax.set_aspect("equal")
        ax.axis("off")

        ax.text(0, 1.18, ttl, ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK)
        ax.text(0, -1.18, sub, ha="center", va="center", fontsize=9.5, color=MUTED)

        # Clean circle
        ax.add_patch(Circle((0, 0), 0.96, facecolor=BG_SOFT, edgecolor=NAVY, lw=2.0, zorder=1))
        # Positive basin
        ax.add_patch(Wedge((0, 0), 0.96, -55, 72, facecolor=GREEN_BG, edgecolor=GREEN, lw=1.3, zorder=2))
        # Attractor star
        ax.scatter([0.96 * np.cos(np.radians(8))], [0.96 * np.sin(np.radians(8))],
                   s=220, marker="*", c=GREEN, edgecolor="white", linewidth=0.9, zorder=7)
        ax.text(1.13, 0.14, "$a_i$", fontsize=11.5, fontweight="bold", color=GREEN)

        if idx == 0:
            ax.add_patch(Wedge((0, 0), 0.96, 38, 68, width=0.45,
                               facecolor="#FECACA", edgecolor=RED, lw=2.0, zorder=4))
            ax.scatter([0.96 * np.cos(np.radians(53))], [0.96 * np.sin(np.radians(53))],
                       s=110, marker="X", c=RED, edgecolor="white", linewidth=0.8, zorder=7)
            ax.text(0.68, 0.90, "$r_i$", fontsize=11.5, fontweight="bold", color=RED)
            ax.text(0.35, -0.10, "City $i$\nbasin", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=GREEN, zorder=5)

        elif idx == 1:
            rng = np.random.default_rng(7)
            ac = np.radians(rng.uniform(-42, 22, 11))
            ax.scatter(0.86 * np.cos(ac), 0.86 * np.sin(ac), s=52, c=GREEN, edgecolor="white", lw=0.6, zorder=6)
            ab = np.radians(rng.uniform(44, 62, 7))
            ax.scatter(0.86 * np.cos(ab), 0.86 * np.sin(ab), s=65, c=RED, marker="x", lw=2.0, zorder=6)
            ax.add_patch(Wedge((0, 0), 1.00, 38, 68, width=0.42,
                               facecolor="#FEE2E2", edgecolor=RED, lw=2.0, ls="--", zorder=3))
            ax.text(0.76, 0.93, "Patch", ha="center", fontsize=9.5, fontweight="bold", color=RED)
            rbox(ax, -0.78, -0.45, 0.86, 0.42, "$\\Delta g = 0$", "exact",
                 fc="white", ec=BLUE, lw=1.5, tc=BLUE, fs=11, ss=8, r=0.12, zorder=8)
            arr(ax, 0.12, -0.24, 0.68, -0.24, color=BLUE, lw=1.7)

        else:
            zx, zy = 0.78 * np.cos(np.radians(8)), 0.78 * np.sin(np.radians(8))
            ax.add_patch(Circle((zx, zy), 0.30, facecolor="#DBEAFE", edgecolor=BLUE, lw=2.0, alpha=0.80, zorder=4))
            ax.scatter([zx], [zy], s=80, c=NAVY, edgecolor="white", lw=0.8, zorder=7)
            ax.text(zx - 0.10, zy - 0.16, "$\\hat{z}$", fontsize=11.5, fontweight="bold", color=NAVY, zorder=8)

            ax.add_patch(Wedge((0, 0), 0.96, 148, 192, width=0.40,
                               facecolor=GRAY_BG, edgecolor=GRAY, lw=1.6, ls=":", zorder=3))
            rbox(ax, -0.82, 0.38, 0.90, 0.42, "Pruned", "slope = 0",
                 fc="white", ec=GRAY, lw=1.3, tc=MUTED, fs=9.5, ss=8, r=0.12, zorder=8)
            ax.add_patch(Wedge((0, 0), 0.96, 38, 68, width=0.40,
                               facecolor="#FECACA", edgecolor=RED, lw=1.8, zorder=3))
            ax.text(0.68, 0.90, "Active", ha="center", fontsize=9.2, fontweight="bold", color=RED)

    save_both(fig, out_dir, "fig_locality_unification")


# ============================================================
# 4. ULTRA-CLEAN HEALTH FAILOVER SIGNAL-FLOW DIAGRAM
# ============================================================
def make_failover(out_dir: str):
    fig, ax = plt.subplots(figsize=(12.6, 4.1))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    ax.text(6.7, 4.18, "Zero-Retraining Fault Failover", ha="center", va="center",
            fontsize=17, fontweight="bold", color=INK)
    ax.text(6.7, 3.80, "Broken sensors and spiking nodes are silenced automatically — survivors take over",
            ha="center", va="center", fontsize=10.6, color=MUTED)

    # Left card: Physical Sensors
    rbox(ax, 0.25, 0.40, 5.95, 3.05, "", "", fc=AMBER_BG, ec=AMBER, lw=1.6, r=0.22, zorder=0)
    ax.text(3.22, 3.16, "Layer 1  ·  Physical Sensors  (SensorHealthGate)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=AMBER)

    s_rows = [
        (2.26, "Chest ECG", "50× spike", RED_BG, RED, "×  0"),
        (1.44, "Ankle IMU", "Unplugged", RED_BG, RED, "×  0"),
        (0.62, "Wrist IMU", "Healthy", GREEN_BG, GREEN, "✓  1.0"),
    ]
    for ry, name, state, fc, ec, badge in s_rows:
        rbox(ax, 0.55, ry, 1.80, 0.62, name, state, fc=fc, ec=ec, lw=1.6, tc=ec, fs=10, ss=8, r=0.14)
        arr(ax, 2.39, ry + 0.31, 2.84, ry + 0.31, color=ec, lw=1.6, ls="--" if ec == RED else "-")
        rbox(ax, 2.88, ry + 0.08, 0.90, 0.46, badge, "", fc="white", ec=ec, lw=1.4, tc=ec, fs=9.5, r=0.12)
        arr(ax, 3.82, ry + 0.31, 4.26, 1.72, color=ec, lw=2.4 if ec == GREEN else 1.2, ls="-" if ec == GREEN else ":")

    rbox(ax, 4.30, 1.06, 1.62, 1.36, "Clean\nPacket", "+46 pp spike\n+24 pp drop",
         fc=GREEN_BG, ec=GREEN, lw=2.0, tc=GREEN, fs=10.2, ss=7.8, r=0.16)

    # Center arrow
    arr(ax, 6.26, 1.85, 6.84, 1.85, color=NAVY, lw=2.4)

    # Right card: Internal Houses
    rbox(ax, 6.90, 0.40, 6.25, 3.05, "", "", fc=BLUE_BG, ec=BLUE, lw=1.6, r=0.22, zorder=0)
    ax.text(10.02, 3.16, "Layer 2  ·  Internal Nodes  (BMU / MMU)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=BLUE)

    h_rows = [
        (2.26, "House 1", "w = 0.45", GREEN_BG, GREEN, "w̃ = 0.56"),
        (1.44, "House 2", "100× / NaN", RED_BG, RED, "w̃ = 0.00"),
        (0.62, "House 3", "w = 0.35", GREEN_BG, GREEN, "w̃ = 0.44"),
    ]
    for ry, name, state, fc, ec, badge in h_rows:
        rbox(ax, 7.20, ry, 1.75, 0.62, name, state, fc=fc, ec=ec, lw=1.6, tc=ec, fs=10, ss=8, r=0.14)
        arr(ax, 8.99, ry + 0.31, 9.44, ry + 0.31, color=ec, lw=1.6, ls="--" if ec == RED else "-")
        rbox(ax, 9.48, ry + 0.08, 1.15, 0.46, badge, "", fc="white", ec=ec, lw=1.4, tc=ec, fs=9.5, r=0.12)
        arr(ax, 10.67, ry + 0.31, 11.12, 1.72, color=ec, lw=2.4 if ec == GREEN else 1.2, ls="-" if ec == GREEN else ":")

    rbox(ax, 11.16, 1.06, 1.72, 1.36, "Stable\nOutput", "+18 pp NLP\n+9.6 pp Vision",
         fc=GREEN_BG, ec=GREEN, lw=2.0, tc=GREEN, fs=10.2, ss=7.8, r=0.16)

    save_both(fig, out_dir, "fig_health_failover")


def main():
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    make_arch(out_dir)
    make_learning(out_dir)
    make_locality(out_dir)
    make_failover(out_dir)
    print("Generated 4 clean editorial diagrams (PDF + PNG)!")


if __name__ == "__main__":
    main()
