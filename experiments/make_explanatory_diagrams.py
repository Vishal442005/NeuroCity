"""Generate 4 publication-grade vector-crisp explanatory diagrams for NeuroCity:
1. fig_arch_neurocity.png      — Complete 4-Tier Architecture + Tensor Shapes + Quarantine + Health Flow
2. fig_learning_loop.png       — End-to-End Training & Detached Governance Pipeline
3. fig_locality_unification.png— Exact Spherical-Cap Locality (NSAR -> Thm 2 Patch -> Thm 3b Local Cert)
4. fig_health_failover.png     — Dual-Layer Health Failover (SensorHealthGate + BMU/MMU Bypass)
"""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Wedge, Circle
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

NAVY = "#1B365D"
BLUE = "#2B6CB0"
LBLUE = "#EBF4FF"
MBLUE = "#90CDF4"
TEAL = "#0D9488"
LTEAL = "#E6FFFA"
GREEN = "#15803D"
LGREEN = "#DCFCE7"
RED = "#B91C1C"
LRED = "#FEE2E2"
AMBER = "#B45309"
LAMBER = "#FEF3C7"
SLATE = "#475569"
LSLATE = "#F1F5F9"
PURPLE = "#6D28D9"
LPURPLE = "#EDE9FE"


def box(ax, x, y, w, h, title, sub="", fc=LBLUE, ec=BLUE, lw=1.3, title_color=NAVY, fontsize=8.0, subsize=6.8, rad=0.14, ty=0.64, sy=0.29):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * ty, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * sy, sub, ha="center", va="center", fontsize=subsize, color=SLATE, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
    return p


def arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.3, ls="-", label="", lx=None, ly=None, label_color=None, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=2,
    )
    ax.add_patch(arr)
    if label:
        mx = (x1 + x2) / 2 if lx is None else lx
        my = (y1 + y2) / 2 if ly is None else ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=6.6,
                color=label_color or color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=5)


def make_fig_arch(out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 5.5))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Header banner
    ax.text(7.2, 5.90, "NeuroCity: Complete 4-Tier Hierarchical Neural Mesh Architecture", ha="center", va="center", fontsize=12.5, fontweight="bold", color=NAVY)
    ax.text(7.2, 5.56, "Explicit Separation of Routing, Governance (BMU / MMU), Micro-Compute (Houses), OOD Quarantine & Health Telemetry", ha="center", va="center", fontsize=8.3, color=SLATE)

    # Subtle tier lane backgrounds
    lanes = [
        (0.15, 2.35, "INPUT & GATE", "#F8FAFC"),
        (2.65, 2.05, "TIER 4: SUPER UNIT", "#F0F9FF"),
        (4.85, 2.35, "NSAR ROUTER", "#F0FDF4"),
        (7.35, 5.30, "TIERS 3 → 2 → 1: CITY → BLOCK → HOUSE", "#FAFAF9"),
        (12.80, 1.45, "READOUT", "#F8FAFC"),
    ]
    for lx, lw, ltitle, lcol in lanes:
        bg = FancyBboxPatch((lx, 0.35), lw, 4.95, boxstyle="round,pad=0.02,rounding_size=0.15",
                            facecolor=lcol, edgecolor="#CBD5E1", linewidth=0.9, linestyle="--", zorder=0)
        ax.add_patch(bg)
        ax.text(lx + lw / 2, 5.10, ltitle, ha="center", va="center", fontsize=6.7, fontweight="bold", color="#64748B")

    # Input modalities + SensorHealthGate
    mods = [
        (4.05, "Vision (RGB/Gray)\nCIFAR-100 / FMNIST", "#DBEAFE", BLUE),
        (3.15, "Language / Intent\nCLINC150 / 20News", "#EDE9FE", PURPLE),
        (2.25, "IMU / Robotics\nUCI HAR (9×128)", "#CCFBF1", TEAL),
        (1.35, "Biosignal (ECG+IMU)\nMHEALTH (23 ch)", "#FEE2E2", RED),
    ]
    for my, mlbl, mfc, mec in mods:
        box(ax, 0.28, my, 1.34, 0.72, mlbl, fc=mfc, ec=mec, lw=1.0, fontsize=5.3, rad=0.1)
        arrow(ax, 1.65, my + 0.36, 1.82, 2.85 + (my - 2.7) * 0.25, color=mec, lw=1.0)

    box(ax, 1.82, 1.55, 0.56, 2.90, "", fc=LAMBER, ec=AMBER, lw=1.2, rad=0.08)
    ax.text(2.10, 3.00, "SensorHealthGate\nEMA energy/finite\nη_s ∈ [0,1]", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=AMBER, rotation=90, zorder=4)

    # Tier 4: Super Unit
    box(ax, 2.85, 2.50, 1.65, 1.45, "Super Unit  E_S(x)", "Budgeted Encoder\n(≤15% total params;\nLinear / 1D / 2D CNN)", fc=LBLUE, ec=BLUE, lw=1.5, fontsize=8.0, subsize=6.3)
    box(ax, 2.85, 1.25, 1.65, 0.78, "Anti-Cheat Probe", "Frozen E_S linear probe\nverifies router burden", fc=LSLATE, ec=SLATE, lw=0.9, fontsize=7.0, subsize=5.9)
    arrow(ax, 2.42, 3.05, 2.81, 3.22, color=NAVY, lw=1.4)
    arrow(ax, 3.67, 2.46, 3.67, 2.07, color=SLATE, lw=0.9, ls=":")

    # Split to u_0 (features) and z_hat (routing vector)
    arrow(ax, 4.54, 3.45, 5.02, 3.45, color=GREEN, lw=1.6, label="$\\hat{z}\\in\\mathbb{S}^{d-1}$", ly=3.74)
    arrow(ax, 4.54, 2.80, 7.50, 4.65, color=BLUE, lw=1.1, ls="--", label="$u_0\\in\\mathbb{R}^{d_f}$", lx=6.05, ly=4.55, rad=-0.18)

    # NSAR Router + Surgical Patches
    box(ax, 5.05, 2.40, 1.95, 2.00, "NSAR Router",
        "Attractors  $\\mathcal{A}_i$ ($M_a$)\nRepellers   $\\mathcal{R}_i$ ($M_r$)\nVeto thr.   $\\delta_{i,n}$\n+$b_i^{\\mathrm{MMU}}$ (detached EMA)\n\n$g_i = \\alpha_i\\mathrm{LSE} - \\beta_i\\sum\\phi_\\gamma$",
        fc=LGREEN, ec=GREEN, lw=1.6, title_color="#14532D", fontsize=8.0, subsize=6.2)
    box(ax, 5.05, 1.45, 1.95, 0.70, "Surgical Patch Bank $\\mathcal{P}$",
        "Hard-ReLU $(r_p, \\delta_p, \\beta_p)$\nThm 2: 0.00% outside cap",
        fc=LRED, ec=RED, lw=1.2, title_color=RED, fontsize=6.9, subsize=5.8)
    arrow(ax, 6.02, 2.19, 6.02, 2.38, color=RED, lw=1.2)

    # Quarantine Unit Q
    box(ax, 5.05, 0.50, 1.95, 0.68, "Quarantine Unit  Q",
        "$\\mathcal{O}(d)$ abstention • 0% leak\nif $\\max_i g_i(\\hat{z}) < \\tau_q$",
        fc="#E2E8F0", ec="#475569", lw=1.2, fontsize=7.2, subsize=5.8)
    arrow(ax, 6.02, 2.37, 6.02, 1.21, color="#475569", lw=1.0, ls=":", rad=0.35, label="reject", lx=4.95, ly=1.80)

    # Tier 3: Cities (show City 1 expanded, City 2..N compact)
    city_outer = FancyBboxPatch((7.52, 1.85), 4.95, 2.85, boxstyle="round,pad=0.04,rounding_size=0.14",
                                facecolor="#FFFFFF", edgecolor=BLUE, linewidth=1.6, zorder=1)
    ax.add_patch(city_outer)
    ax.text(9.99, 4.50, "City $C_i$ (Top-$k_C$ Domain Cluster) • $(B_i, d_f)\\rightarrow(B_i, d_f)$",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=NAVY)

    # MMU inside City
    box(ax, 7.68, 2.25, 0.85, 1.95, "", fc=LPURPLE, ec=PURPLE, lw=1.3, rad=0.09)
    ax.text(8.10, 3.22, "MMU$_i$\nTop-$k_B$ dispatch\nEMA bias $b_{i,j}$\nBlock health $\\eta^B_{i,j}$\nCross-block proj.",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=PURPLE, rotation=90, zorder=4)

    # Two Blocks inside City
    for bi, (by, btitle, houses_spec) in enumerate([
        (3.22, "Block $B_{i,1}$  (Sub-task Neighborhood)", [("H₁", LGREEN, GREEN), ("H₂", LGREEN, GREEN), ("H₃", LSLATE, SLATE)]),
        (2.02, "Block $B_{i,2}$  (Sub-task Neighborhood)", [("H₁", LGREEN, GREEN), ("H₂", LRED, RED), ("H₃", LGREEN, GREEN)]),
    ]):
        bpatch = FancyBboxPatch((8.72, by), 3.60, 1.04, boxstyle="round,pad=0.03,rounding_size=0.1",
                                facecolor="#F8FAFC", edgecolor=TEAL, linewidth=1.2, zorder=2)
        ax.add_patch(bpatch)
        ax.text(10.52, by + 0.88, btitle, ha="center", va="center", fontsize=6.5, fontweight="bold", color=TEAL, zorder=3)
        # BMU inside Block
        box(ax, 8.82, by + 0.12, 0.90, 0.62, "BMU", "EMA bias\n+ $\\eta_k$ gate", fc=LAMBER, ec=AMBER, lw=1.1, title_color=AMBER, fontsize=6.5, subsize=5.3)
        arrow(ax, 8.55, 3.22 if bi == 0 else 2.85, 8.80, by + 0.43, color=PURPLE, lw=1.1)
        for hi, (hlbl, hfc, hec) in enumerate(houses_spec):
            hx = 9.95 + hi * 0.77
            box(ax, hx, by + 0.12, 0.64, 0.62, hlbl, "MLP-GLU\n(d→h→d)", fc=hfc, ec=hec, lw=1.0, fontsize=6.4, subsize=4.7)
            arrow(ax, 9.74, by + 0.43, hx - 0.02, by + 0.43, color=RED if hec == RED else TEAL, lw=0.85, ls=":" if hec == RED else "-")
        if bi == 1:
            ax.text(11.04, by + 0.04, "× spike/dead bypassed!", ha="center", va="center", fontsize=4.8, fontweight="bold", color=RED, zorder=5)

    # Compact City 2 & City N below
    box(ax, 7.52, 1.15, 2.38, 0.56, "City $C_j$  (Skipped if inactive)", "True index-gather sparse dispatch", fc=LSLATE, ec="#94A3B8", lw=1.0, fontsize=5.9, subsize=5.0)
    box(ax, 10.09, 1.15, 2.38, 0.56, "City $C_{N_C}$  (Blocks + Houses)", "Same topology across all domains", fc=LSLATE, ec="#94A3B8", lw=1.0, fontsize=5.9, subsize=5.0)
    box(ax, 7.52, 0.50, 4.95, 0.52, "Upward Health Telemetry  ($\\eta^{\\mathrm{H}}_k \\rightarrow \\eta^{\\mathrm{B}}_{i,j} \\rightarrow \\eta^{\\mathrm{C}}_i$)",
        "Zero-retraining failover: dead, NaN, or >μ+cσ spikes renormalized automatically",
        fc=LAMBER, ec=AMBER, lw=1.0, title_color=AMBER, fontsize=6.2, subsize=4.9)

    # Router -> Cities arrows
    arrow(ax, 7.03, 3.35, 7.49, 3.35, color=GREEN, lw=1.7, label="top-$k_C$\nweight", lx=7.26, ly=3.75)
    arrow(ax, 7.03, 2.75, 7.49, 1.43, color="#94A3B8", lw=1.0, ls=":")

    # Readout
    box(ax, 12.95, 2.50, 1.15, 1.45, "Fusion &\nReadout", "Weighted sum\n$\\sum w_i y_i$\n$\\rightarrow \\hat{y}$", fc=LBLUE, ec=NAVY, lw=1.5, fontsize=7.6, subsize=6.0)
    arrow(ax, 12.51, 3.22, 12.92, 3.22, color=NAVY, lw=1.6)
    arrow(ax, 7.03, 0.84, 13.52, 2.46, color="#64748B", lw=0.9, ls=":", rad=0.14, label="abstain\nlogits", lx=13.52, ly=1.80)

    # Legend strip at bottom
    leg_items = [
        mpatches.Patch(fc=LGREEN, ec=GREEN, label="Active / Healthy Compute"),
        mpatches.Patch(fc=LRED, ec=RED, label="Veto Patch / Faulty Node (Bypassed)"),
        mpatches.Patch(fc=LAMBER, ec=AMBER, label="Health & EMA Bias Governance"),
        mpatches.Patch(fc=LPURPLE, ec=PURPLE, label="City Coordination (MMU)"),
        mpatches.Patch(fc=LSLATE, ec="#94A3B8", label="Skipped (0 FLOPs in Sparse Mode)"),
    ]
    ax.legend(handles=leg_items, loc="lower center", ncol=5, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, -0.02))

    fig.savefig(os.path.join(out_dir, "fig_arch_neurocity.png"))
    plt.close(fig)


def make_fig_learning_loop(out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    ax.text(6.6, 4.50, "NeuroCity Learning & Detached Governance Pipeline (Single Training Step + Post-Deployment)", ha="center", va="center", fontsize=11.8, fontweight="bold", color=NAVY)
    ax.text(6.6, 4.18, "Solid arrows = differentiable autograd path  |  Dashed amber arrows = detached EMA state updates (ZERO gradient conflict!)", ha="center", va="center", fontsize=8.0, color=SLATE)

    # Top row: Differentiable forward + composite loss
    box(ax, 0.25, 2.55, 1.45, 1.10, "Mini-Batch", "$(x, y, c)$\n+ sensor mask", fc=LSLATE, ec=SLATE, fontsize=7.8, subsize=6.3)
    box(ax, 2.05, 2.55, 1.65, 1.10, "Super Unit $E_S$", "$u_0, \\hat{z} \\in \\mathbb{S}^{d-1}$\n(capped ≤15%)", fc=LBLUE, ec=BLUE, fontsize=7.8, subsize=6.3)
    box(ax, 4.05, 2.55, 1.90, 1.10, "NSAR Router", "$g_i(\\hat{z})$ via $\\mathcal{A}_i, \\mathcal{R}_i, \\delta$\n+ $b_i$ (dispatch only)", fc=LGREEN, ec=GREEN, fontsize=7.8, subsize=6.1)
    box(ax, 6.30, 2.55, 1.85, 1.10, "Active Mesh", "MMU → BMU → Houses\n$\\hat{y} = f(u_0; w_i)$", fc=LPURPLE, ec=PURPLE, fontsize=7.8, subsize=6.1)
    box(ax, 8.50, 2.55, 2.35, 1.10, "Composite Loss $\\mathcal{L}$",
        "$\\mathcal{L}_{\\mathrm{task}} + \\lambda_1\\mathcal{L}_{\\mathrm{rep\\_margin}}$\n$+ \\lambda_2\\mathcal{L}_{\\mathrm{ortho}} + \\lambda_3\\mathcal{L}_{\\mathrm{sparse}}$",
        fc=LRED, ec=RED, fontsize=7.6, subsize=6.3)
    box(ax, 11.20, 2.55, 1.75, 1.10, "AdamW Step", "Update weights,\n$\\mathcal{A}_i, \\mathcal{R}_i, \\alpha, \\beta, \\delta$\n(clip norm 2.0)", fc=LBLUE, ec=NAVY, fontsize=7.6, subsize=6.0)

    arrow(ax, 1.74, 3.10, 2.01, 3.10, color=NAVY, lw=1.4)
    arrow(ax, 3.74, 3.10, 4.01, 3.10, color=NAVY, lw=1.4)
    arrow(ax, 5.99, 3.10, 6.26, 3.10, color=NAVY, lw=1.4)
    arrow(ax, 8.19, 3.10, 8.46, 3.10, color=NAVY, lw=1.4)
    arrow(ax, 10.89, 3.10, 11.16, 3.10, color=RED, lw=1.4, label="∇L", ly=3.34)
    # Backward arc
    arrow(ax, 12.07, 3.69, 2.87, 3.69, color=RED, lw=1.1, ls="-", label="Backpropagation (Task + Margin + Ortho — NO Load-Balance Penalty Conflict!)", ly=3.92, rad=0.05)

    # Bottom row: Detached Governance + Post-Deployment Surgery
    box(ax, 0.25, 0.65, 3.20, 1.20, "1. Prior-Aware Aux-Free Bias Update",
        "Detached from autograd! (DeepSeek-style + prior)\n$\\bar{f}_i \\leftarrow 0.95\\bar{f}_i + 0.05 f_{\\mathrm{batch},i}$\n$b_i \\leftarrow \\mathrm{clip}(b_i + \\nu\\,\\mathrm{sign}(k\\,p_{\\mathrm{data}}(i) - \\bar{f}_i), \\pm 1.5)$",
        fc=LAMBER, ec=AMBER, lw=1.2, title_color=AMBER, fontsize=7.2, subsize=5.9)
    box(ax, 3.85, 0.65, 3.10, 1.20, "2. Online EMA Health Statistics",
        "Track healthy active norm stats per House & Sensor\n$\\mu_k \\leftarrow (1-m)\\mu_k + m\\|\\bar{h}_k\\|_2$,  $\\sigma_k^2 \\leftarrow \\mathrm{EMA}(\\mathrm{Var})$\nEnables instant failover at inference (0 fine-tuning!)",
        fc=LTEAL, ec=TEAL, lw=1.2, title_color=TEAL, fontsize=7.2, subsize=5.9)
    box(ax, 7.35, 0.65, 2.70, 1.20, "3. Val-Only Quarantine Calib.",
        "Post-training on ID validation split ONLY:\n$\\tau_q = \\mathrm{quantile}(\\max_i g_i(\\hat{z}_{\\mathrm{val}}),\\, 0.02)$\nNo OOD peeking allowed!",
        fc=LSLATE, ec=SLATE, lw=1.2, fontsize=7.2, subsize=5.9)
    box(ax, 10.45, 0.65, 2.50, 1.20, "4. Post-Deploy Surgery",
        "Frozen weights! Bug/backdoor found:\nAppend $(r_p, \\delta_p, \\beta_p)$ in ~0.5 ms\n0.00% change outside cap (Thm 2!)",
        fc=LRED, ec=RED, lw=1.3, title_color=RED, fontsize=7.2, subsize=5.9)

    arrow(ax, 4.75, 2.51, 2.00, 1.89, color=AMBER, lw=1.2, ls="--", label="dispatch freq $f$", lx=3.05, ly=2.22)
    arrow(ax, 7.05, 2.51, 5.45, 1.89, color=TEAL, lw=1.2, ls="--", label="healthy norms", lx=6.50, ly=2.22)
    arrow(ax, 5.35, 2.51, 8.65, 1.89, color=SLATE, lw=1.0, ls=":", label="val scores", lx=7.65, ly=2.18)
    arrow(ax, 11.70, 1.89, 5.75, 2.51, color=RED, lw=1.0, ls=":", rad=0.10, label="add patch", lx=9.80, ly=2.12)

    # Loss role callouts along bottom
    ax.text(6.6, 0.22,
            "Why each loss matters (Scenario D ablation):   • $\\mathcal{L}_{\\mathrm{rep\\_margin}}$: cuts CDLR 20× (67.1% → 3.4%)   • Detached Bias: cuts Load CV 62× (0.459 → 0.007)   • $\\mathcal{L}_{\\mathrm{ortho}}$: prevents bank collapse (Rank 3.82/4.0)",
            ha="center", va="center", fontsize=6.7, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F1F5F9", ec="#CBD5E1", lw=0.7))

    fig.savefig(os.path.join(out_dir, "fig_learning_loop.png"))
    plt.close(fig)


def make_fig_locality_unification(out_dir: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    titles = [
        "1. NSAR Veto Cone\n(Non-Convex Basin on $\\mathbb{S}^{d-1}$)",
        "2. Theorem 2: Surgical Patch\n(Exact 0.0000 Outside Cap!)",
        "3. Theorem 3b: Local Certificate\n(Prune Inactive Caps via Cauchy–Schwarz)",
    ]

    for idx, (ax, ttl) in enumerate(zip(axes, titles)):
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(ttl, fontsize=9.2, fontweight="bold", color=NAVY, pad=6)

        # Unit circle S^{d-1}
        sphere = Circle((0, 0), 1.0, facecolor="#F8FAFC", edgecolor=NAVY, linewidth=1.6, zorder=1)
        ax.add_patch(sphere)
        # Positive City basin arc
        basin = Wedge((0, 0), 1.0, -55, 75, facecolor="#DCFCE7", edgecolor=GREEN, linewidth=1.0, alpha=0.7, zorder=2)
        ax.add_patch(basin)
        # Attractor star
        ax.scatter([np.cos(np.radians(10))], [np.sin(np.radians(10))], s=150, marker="*", c=GREEN, edgecolor="black", zorder=6)
        ax.text(0.84, 0.34, "$a_i$", fontsize=8.5, fontweight="bold", color=GREEN, zorder=7)

        if idx == 0:
            # Show two repeller veto cones inside/edge of basin
            cone1 = Wedge((0, 0), 1.0, 42, 68, width=0.52, facecolor="#FEE2E2", edgecolor=RED, linewidth=1.4, hatch="///", alpha=0.9, zorder=4)
            ax.add_patch(cone1)
            ax.scatter([np.cos(np.radians(55))], [np.sin(np.radians(55))], s=85, marker="X", c=RED, edgecolor="black", zorder=6)
            ax.text(0.50, 0.96, "$r_{i,1}$", fontsize=8.2, fontweight="bold", color=RED)
            # Distant inactive repeller
            cone2 = Wedge((0, 0), 1.0, 155, 185, width=0.45, facecolor="#FEE2E2", edgecolor=RED, linewidth=1.1, alpha=0.5, zorder=4)
            ax.add_patch(cone2)
            ax.scatter([np.cos(np.radians(170))], [np.sin(np.radians(170))], s=85, marker="X", c=RED, edgecolor="black", zorder=6)
            ax.text(-1.17, 0.25, "$r_{i,2}$", fontsize=8.2, fontweight="bold", color=RED)
            ax.text(0.0, -1.16, "Carves localized pocket inside $a_i$'s basin", ha="center", fontsize=7.0, color=SLATE)
            ax.text(0.32, 0.12, "Clean\nCity $i$", ha="center", fontsize=7.0, fontweight="bold", color="#166534", zorder=5)

        elif idx == 1:
            # Clean samples (green dots) + hijack pocket (red X) + surgical cap!
            rng = np.random.default_rng(7)
            ang_c = np.radians(rng.uniform(-42, 24, 18))
            ax.scatter(0.92 * np.cos(ang_c), 0.92 * np.sin(ang_c), s=22, c=GREEN, alpha=0.85, zorder=5, label="Clean old tokens")
            ang_b = np.radians(rng.uniform(48, 63, 12))
            ax.scatter(0.91 * np.cos(ang_b), 0.91 * np.sin(ang_b), s=26, c=RED, marker="x", linewidth=1.4, zorder=6, label="Hijack / backdoor")
            patch_cap = Wedge((0, 0), 1.04, 41, 71, width=0.44, facecolor="#FECACA", edgecolor=RED, linewidth=1.8, linestyle="--", alpha=0.75, zorder=3)
            ax.add_patch(patch_cap)
            ax.text(0.50, 1.08, "Patch $(r_p, \\delta_p, \\beta_p)$", ha="center", fontsize=6.7, fontweight="bold", color=RED)
            # Zero-delta region annotation
            ax.annotate("$\\Delta g_i \\equiv 0.0000$\n(Exact!)", xy=(0.72, -0.35), xytext=(-0.82, -0.45),
                        fontsize=7.3, fontweight="bold", color=NAVY,
                        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
                        bbox=dict(boxstyle="round,pad=0.2", fc="#EBF4FF", ec=BLUE, lw=0.8), zorder=7)
            ax.text(0.0, -1.16, "0.49 ms • zero edits to $W$ • 0.00% touched", ha="center", fontsize=7.0, color=SLATE)
            ax.legend(loc="upper left", fontsize=6.2, framealpha=0.95, bbox_to_anchor=(-0.05, 0.99))

        else:
            # Query point z_hat with epsilon ball, nearby active repeller vs far pruned repeller!
            zx, zy = np.cos(np.radians(8)), np.sin(np.radians(8))
            eps_r = 0.28
            ball = Circle((zx * 0.85, zy * 0.85), eps_r, facecolor="#DBEAFE", edgecolor=BLUE, linewidth=1.6, linestyle="-", alpha=0.75, zorder=4)
            ax.add_patch(ball)
            ax.scatter([zx * 0.85], [zy * 0.85], s=55, c=NAVY, zorder=6)
            ax.text(zx * 0.85 - 0.14, zy * 0.85 - 0.15, "$\\hat{z}$", fontsize=8.5, fontweight="bold", color=NAVY, zorder=7)
            ax.text(zx * 0.85, zy * 0.85 + 0.33, "$B_2(\\hat{z},\\epsilon)$", ha="center", fontsize=6.7, fontweight="bold", color=BLUE, zorder=7)

            # Inactive pruned repeller far away
            cone_far = Wedge((0, 0), 1.0, 148, 188, width=0.42, facecolor="#E2E8F0", edgecolor="#64748B", linewidth=1.2, linestyle=":", alpha=0.75, zorder=3)
            ax.add_patch(cone_far)
            ax.scatter([np.cos(np.radians(168))], [np.sin(np.radians(168))], s=80, marker="X", c="#64748B", edgecolor="black", zorder=6)
            ax.text(-0.55, 0.50, "PRUNED!\n$\\langle\\hat{z},r\\rangle+\\epsilon\\leq\\delta$\nSlope = 0", ha="center", fontsize=6.4, fontweight="bold", color="#334155",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#F1F5F9", ec="#64748B", lw=0.7), zorder=7)
            # Active cap touching ball edge
            cone_near = Wedge((0, 0), 1.0, 40, 70, width=0.42, facecolor="#FEE2E2", edgecolor=RED, linewidth=1.3, alpha=0.85, zorder=3)
            ax.add_patch(cone_near)
            ax.text(0.45, 0.96, "Active ($+\\beta$)", ha="center", fontsize=6.3, fontweight="bold", color=RED)
            ax.text(0.0, -1.16, "1.73–4.57× tighter radius • 0/23,200 violations", ha="center", fontsize=7.0, color=SLATE)

    fig.suptitle("Unifying Principle: Exact Spherical-Cap Locality of Negative Veto Cones", fontsize=11.8, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_locality_unification.png"))
    plt.close(fig)


def make_fig_health_failover(out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(11.8, 4.0))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    ax.text(6.4, 4.02, "Dual-Layer Zero-Retraining Health Failover (Physical Sensors + Internal Neural Nodes)", ha="center", va="center", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.text(6.4, 3.70, "Survives unplugged sensors, dead/zeroed Houses, NaN outputs, and 50×–1000× spikes — NO fine-tuning required!", ha="center", va="center", fontsize=8.0, color=SLATE)

    # Layer 1: SensorHealthGate
    p1 = FancyBboxPatch((0.25, 0.55), 5.65, 2.85, boxstyle="round,pad=0.05,rounding_size=0.14",
                        facecolor="#FFFBEB", edgecolor=AMBER, linewidth=1.4, zorder=0)
    ax.add_patch(p1)
    ax.text(3.07, 3.16, "Layer 1: Input Boundary — SensorHealthGate  (e.g., MHEALTH)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=AMBER)

    sensors = [
        (2.30, "Chest ECG+Acc", "50× SPIKE!", LRED, RED, "η = 0.00"),
        (1.50, "Ankle IMU", "UNPLUGGED (0)", LRED, RED, "η = 0.00"),
        (0.76, "Wrist IMU", "HEALTHY", LGREEN, GREEN, "η = 1.00"),
    ]
    for sy, sname, sstate, sfc, sec, seta in sensors:
        box(ax, 0.48, sy, 1.55, 0.58, sname, sstate, fc=sfc, ec=sec, lw=1.2, title_color=sec, fontsize=7.0, subsize=5.8)
        arrow(ax, 2.07, sy + 0.29, 2.52, sy + 0.29, color=sec, lw=1.1, ls=":" if sec == RED else "-")
        box(ax, 2.56, sy + 0.06, 0.90, 0.46, seta, fc=sfc, ec=sec, lw=1.0, title_color=sec, fontsize=6.6)
        arrow(ax, 3.50, sy + 0.29, 3.88, 1.80, color=sec, lw=1.0, ls=":" if sec == RED else "-")

    box(ax, 3.92, 1.02, 1.82, 1.58, "Masked & Scaled\nPacket",
        "Zero stale/spiking slice\nMultiply survivors by\n$\\mathrm{rsqrt}(\\bar{\\eta})$\n\n+46.0 pp spike!\n+24.2 pp ankle drop!",
        fc=LGREEN, ec=GREEN, lw=1.3, title_color="#14532D", fontsize=6.9, subsize=5.6, ty=0.80, sy=0.35)

    # Connector between layers
    arrow(ax, 5.95, 1.95, 6.45, 1.95, color=NAVY, lw=1.8, label="$E_S \\rightarrow$", ly=2.22)

    # Layer 2: BMU / MMU internal health failover
    p2 = FancyBboxPatch((6.50, 0.55), 6.05, 2.85, boxstyle="round,pad=0.05,rounding_size=0.14",
                        facecolor="#EFF6FF", edgecolor=BLUE, linewidth=1.4, zorder=0)
    ax.add_patch(p2)
    ax.text(9.52, 3.16, "Layer 2: Internal Nodes — BMU / MMU Health Renormalization", ha="center", va="center", fontsize=8.3, fontweight="bold", color=BLUE)

    houses = [
        (2.30, "House H₁", "w=0.45 • HEALTHY", LGREEN, GREEN, "w̃ = 0.56"),
        (1.50, "House H₂", "w=0.20 • 100×/NaN!", LRED, RED, "w̃ = 0.00"),
        (0.76, "House H₃", "w=0.35 • HEALTHY", LGREEN, GREEN, "w̃ = 0.44"),
    ]
    for hy, hname, hstate, hfc, hec, hw in houses:
        box(ax, 6.72, hy, 1.62, 0.58, hname, hstate, fc=hfc, ec=hec, lw=1.2, title_color=hec, fontsize=7.0, subsize=5.6)
        arrow(ax, 8.38, hy + 0.29, 8.85, hy + 0.29, color=hec, lw=1.1, ls=":" if hec == RED else "-")
        box(ax, 8.89, hy + 0.06, 0.96, 0.46, hw, fc=hfc, ec=hec, lw=1.0, title_color=hec, fontsize=6.6)
        arrow(ax, 9.89, hy + 0.29, 10.30, 1.80, color=hec, lw=1.0, ls=":" if hec == RED else "-")

    box(ax, 10.34, 1.02, 2.02, 1.58, "Healthy Residual\nOutput",
        "$\\tilde{w}_k = \\eta_k w_k / (\\sum\\eta_{k'} w_{k'}+\\varepsilon)$\nFallback if all active die!\n\nCLINC150: +18.3 pp!\nCIFAR-100: +9.6 pp!\nMHEALTH: −0.12 pp drop!",
        fc=LGREEN, ec=GREEN, lw=1.3, title_color="#14532D", fontsize=6.9, subsize=5.3, ty=0.80, sy=0.35)

    ax.text(6.4, 0.24,
            "Health Score Formula:   $\\eta_k = \\mathbb{I}[\\mathrm{finite}(h_k)] \\cdot \\mathbb{I}[\\|h_k\\|_2 > \\epsilon_{\\mathrm{dead}}] \\cdot \\exp\\!\\left(-\\frac{\\max(0,\\, \\|h_k\\|_2 - (\\mu_k + c\\sigma_k))^2}{2\\sigma_k^2}\\right)$   where $(\\mu_k, \\sigma_k)$ are tracked via training EMA",
            ha="center", va="center", fontsize=6.8, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#CBD5E1", lw=0.7))

    fig.savefig(os.path.join(out_dir, "fig_health_failover.png"))
    plt.close(fig)


def main():
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    make_fig_arch(out_dir)
    make_fig_learning_loop(out_dir)
    make_fig_locality_unification(out_dir)
    make_fig_health_failover(out_dir)
    print("Generated 4 schematic diagrams in results/figures/!")


if __name__ == "__main__":
    main()
