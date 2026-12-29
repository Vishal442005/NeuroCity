"""Generate publication-grade figures for NeuroCity Suite 0 results."""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from neurocity.routers import LinearDualPrototypeRouter, NSARRouter

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig1_theorem1_geometry(out_dir: str) -> None:
    """2D angular slice on S^2 comparing Linear Dual-Prototype (B7) vs NSAR veto cone."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))
    n = 260
    theta = np.linspace(-np.pi, np.pi, n)
    phi = np.linspace(-np.pi / 2, np.pi / 2, n)
    TH, PH = np.meshgrid(theta, phi)
    X = np.cos(PH) * np.cos(TH)
    Y = np.cos(PH) * np.sin(TH)
    Z = np.sin(PH)
    pts = torch.tensor(np.stack([X, Y, Z], axis=-1), dtype=torch.float32).view(-1, 3)

    # Fixed attractor at (1, 0, 0) and localized Trojan repeller inside its basin!
    a = F.normalize(torch.tensor([[1.0, 0.0, 0.0]]), dim=-1)
    r = F.normalize(torch.tensor([[0.86, 0.48, 0.16]]), dim=-1)

    lin = LinearDualPrototypeRouter(latent_dim=3, num_cities=1, init_alpha=2.2, init_beta=1.2)
    nsar = NSARRouter(
        latent_dim=3, num_cities=1, num_attractors=1, num_repellers=1,
        init_alpha=2.2, init_beta=5.0, init_delta=0.68, gamma=24.0,
    )
    with torch.no_grad():
        lin.attractors.copy_(a)
        lin.repellers.copy_(r)
        nsar.attractors.copy_(a)
        nsar.repellers.copy_(r)
        s_lin = lin(pts).scores[:, 0].view(n, n).numpy()
        s_nsar = nsar(pts).scores[:, 0].view(n, n).numpy()

    titles = [
        "B7: Linear Dual-Prototype (Thm. 1)\nFlat half-space — cannot carve pocket",
        "NSAR: Thresholded Veto Cone (Ours)\nCurved non-convex pocket inside basin",
    ]
    for ax, Zval, title in zip(axes, [s_lin, s_nsar], titles):
        im = ax.contourf(np.degrees(TH), np.degrees(PH), Zval, levels=24, cmap="RdBu_r", vmin=-2.2, vmax=2.2)
        ax.contour(np.degrees(TH), np.degrees(PH), Zval, levels=[0.0], colors="black", linewidths=1.5, linestyles="--")
        # Mark attractor and Trojan repeller
        ax.scatter([0.0], [0.0], s=140, c="#2ca02c", marker="*", edgecolor="black", zorder=5, label="Attractor $a_i$")
        r_th = np.degrees(np.arctan2(r[0, 1].item(), r[0, 0].item()))
        r_ph = np.degrees(np.arcsin(r[0, 2].item()))
        ax.scatter([r_th], [r_ph], s=95, c="#d62728", marker="X", edgecolor="black", zorder=5, label="Interferer Repeller $r_i$")
        ax.set_xlim(-110, 110)
        ax.set_ylim(-75, 75)
        ax.set_xlabel("Longitude $\\theta$ (deg)")
        ax.set_ylabel("Latitude $\\phi$ (deg)")
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.legend(loc="lower left", framealpha=0.9)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("Routing Affinity $g_i(\\hat{z})$")
    fig.savefig(os.path.join(out_dir, "fig1_theorem1_geometry.png"))
    plt.close(fig)


def fig2_main_comparison(data: dict, out_dir: str) -> None:
    """Hard-Negative Interferer Accuracy & CDLR across NSAR and baselines."""
    s = data["summary"]
    order = [
        "NSAR_Full", "A1_NSAR_ReLU", "A2_NoOrtho", "A4_AvgPool", "A5_AuxLoss",
        "B7_LinearDual", "B6_CosineOnly", "B4_HMoE_Softmax",
        "B8_AuxFreeFlatMoE", "B3_FlatMoE", "B5_SoftMoE", "B1_Dense",
    ]
    labels = [o.replace("_", " ") for o in order]
    int_means = [s[m]["int_acc"]["mean"] * 100 for m in order]
    int_errs = [s[m]["int_acc"]["sd"] * 100 for m in order]
    colors = ["#1f77b4" if m == "NSAR_Full" else ("#6baed6" if m.startswith("A") else "#9e9e9e") for m in order]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    y = np.arange(len(order))
    axes[0].barh(y, int_means, xerr=int_errs, color=colors, edgecolor="black", linewidth=0.5, capsize=3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Hard-Negative Interferer Accuracy (%)")
    axes[0].set_title("H1: Accuracy on Trojan Interferers (5 seeds)")
    lo = max(0, min(int_means) - 10)
    axes[0].set_xlim(lo, 102)

    # Panel 2: CDLR on interferers (only City-routed models)
    routed = ["NSAR_Full", "A1_NSAR_ReLU", "A2_NoOrtho", "A4_AvgPool", "A5_AuxLoss", "B7_LinearDual", "B6_CosineOnly", "B4_HMoE_Softmax"]
    r_labels = [o.replace("_", " ") for o in routed]
    cdlr_m = [s[m]["cdlr_int"]["mean"] * 100 for m in routed]
    cdlr_e = [s[m]["cdlr_int"]["sd"] * 100 for m in routed]
    r_colors = ["#1f77b4" if m == "NSAR_Full" else ("#6baed6" if m.startswith("A") else "#d62728") for m in routed]
    yr = np.arange(len(routed))
    axes[1].barh(yr, cdlr_m, xerr=cdlr_e, color=r_colors, edgecolor="black", linewidth=0.5, capsize=3)
    axes[1].set_yticks(yr)
    axes[1].set_yticklabels(r_labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Cross-Domain Leakage Rate on Interferers (%) ↓")
    axes[1].set_title("H2: Wrong-City Leakage Suppression (lower is better)")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_interferer_cdlr.png"))
    plt.close(fig)


def fig3_ood_and_blends(data: dict, out_dir: str) -> None:
    """H3: Zero-shot OOD AUROC & S3 convex-blend quarantine transition."""
    s = data["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # OOD AUROC comparison
    cats = ["NSAR\n(raw max g)", "NSAR\n(Softmax MSP)", "NSAR\n(Energy)", "B7 Linear\n(raw max g)", "B4 H-MoE\n(MSP)", "B1 Dense\n(MSP)", "B1 Dense\n(Energy)"]
    vals = [
        s["NSAR_Full"]["ood_nsar_auroc"]["mean"],
        s["NSAR_Full"]["ood_msp_auroc"]["mean"],
        s["NSAR_Full"]["ood_eng_auroc"]["mean"],
        s["B7_LinearDual"]["ood_nsar_auroc"]["mean"],
        s["B4_HMoE_Softmax"]["ood_msp_auroc"]["mean"],
        s["B1_Dense"]["ood_msp_auroc"]["mean"],
        s["B1_Dense"]["ood_eng_auroc"]["mean"],
    ]
    errs = [
        s["NSAR_Full"]["ood_nsar_auroc"]["sd"],
        s["NSAR_Full"]["ood_msp_auroc"]["sd"],
        s["NSAR_Full"]["ood_eng_auroc"]["sd"],
        s["B7_LinearDual"]["ood_nsar_auroc"]["sd"],
        s["B4_HMoE_Softmax"]["ood_msp_auroc"]["sd"],
        s["B1_Dense"]["ood_msp_auroc"]["sd"],
        s["B1_Dense"]["ood_eng_auroc"]["sd"],
    ]
    cols = ["#1f77b4", "#6baed6", "#9ecae1", "#d62728", "#fd8d3c", "#7f7f7f", "#bdbdbd"]
    x = np.arange(len(cats))
    axes[0].bar(x, vals, yerr=errs, color=cols, edgecolor="black", linewidth=0.5, capsize=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=7.5)
    axes[0].set_ylim(0.4, 1.03)
    axes[0].set_ylabel("Zero-Shot OOD AUROC ↑")
    axes[0].set_title("H3: Novel OOD Detection (no OOD training)")

    # S3 convex blends
    blends = data["blends"]
    lams = sorted([float(k) for k in blends["NSAR_Full"].keys()])
    q_nsar = [blends["NSAR_Full"][str(l)]["quarantine_rate"] * 100 for l in lams]
    w0_nsar = [blends["NSAR_Full"][str(l)]["w_city0"] * 100 for l in lams]
    w1_nsar = [blends["NSAR_Full"][str(l)]["w_city1"] * 100 for l in lams]
    axes[1].plot(lams, w0_nsar, "o-", label="NSAR → City 0 weight (%)")
    axes[1].plot(lams, w1_nsar, "s-", label="NSAR → City 1 weight (%)")
    axes[1].plot(lams, q_nsar, "^--", color="#d62728", linewidth=2, label="NSAR Quarantine rate (%)")
    axes[1].set_xlabel("Blend Factor $\\lambda$  ($x = (1-\\lambda)x_{C0} + \\lambda x_{C1}$)")
    axes[1].set_ylabel("Share of Samples / Weight (%)")
    axes[1].set_title("S3: Ambiguous Cross-Domain Blend Transition")
    axes[1].legend(loc="center right", fontsize=8)
    axes[1].set_ylim(-3, 105)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_ood_blends.png"))
    plt.close(fig)


def fig4_fault_tolerance_and_latency(data: dict, out_dir: str) -> None:
    """H4: Zero-retraining fault tolerance & H5: True sparse dispatch latency."""
    s = data["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    scenarios = ["acc", "fault_house_drop_33", "fault_house_drop_67", "fault_block_drop_50", "fault_house_spike_100x"]
    sc_labels = ["Clean", "House\n-33%", "House\n-67%", "Block\n-50%", "House\n100x Spike"]
    x = np.arange(len(scenarios))
    w = 0.25
    for i, (m_name, lbl, col) in enumerate([
        ("NSAR_Full", "NSAR + Health BMU/MMU", "#1f77b4"),
        ("NSAR_NoHealth", "NSAR (No Health Gate)", "#ff7f0e"),
        ("A4_AvgPool", "NSAR + Avg Pool", "#9467bd"),
    ]):
        vals = [s[m_name][k]["mean"] * 100 for k in scenarios]
        errs = [s[m_name][k]["sd"] * 100 for k in scenarios]
        axes[0].bar(x + (i - 1) * w, vals, width=w, yerr=errs, label=lbl, color=col, edgecolor="black", linewidth=0.5, capsize=2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sc_labels, fontsize=8.5)
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("H4: Zero-Retraining Fault Tolerance")
    axes[0].legend(fontsize=8)

    # Latency
    lat = data["latency"]
    bss = ["1", "8", "32", "128"]
    xl = np.arange(len(bss))
    axes[1].plot(xl, [lat[b]["nsar_sparse"]["p95_ms"] for b in bss], "o-", label="NSAR (True Sparse Gather)", color="#1f77b4")
    axes[1].plot(xl, [lat[b]["nsar_dense"]["p95_ms"] for b in bss], "s--", label="NSAR (Masked Dense)", color="#ff7f0e")
    axes[1].plot(xl, [lat[b]["b1_dense"]["p95_ms"] for b in bss], "^:", label="B1 Dense (Param-Matched)", color="#2ca02c")
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels([f"BS={b}" for b in bss])
    axes[1].set_ylabel("Wall-Clock Latency p95 (ms)")
    axes[1].set_title("H5: True Sparse vs Masked Dense Latency (CPU)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_fault_latency.png"))
    plt.close(fig)


def main():
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    with open("results/suite0_results.json") as f:
        data = json.load(f)
    fig1_theorem1_geometry(out_dir)
    fig2_main_comparison(data, out_dir)
    fig3_ood_and_blends(data, out_dir)
    fig4_fault_tolerance_and_latency(data, out_dir)
    print(f"Generated 4 figures in {out_dir}/")


if __name__ == "__main__":
    main()
