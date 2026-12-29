"""Generate final publication-grade figures (fig6-fig10) from ablations & real suites."""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig6_ablation_router_and_banks(ab: dict, out_dir: str) -> None:
    """Scenarios A, B, C: d x Router, Ma x Mr heatmap, delta x gamma heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.8))

    # Panel 1: Scenario A (dim x router Trojan accuracy)
    dims = ["4", "8", "16"]
    x = np.arange(len(dims))
    styles = [
        ("NSAR", "o-", "#1f77b4", "NSAR Softplus"),
        ("NSAR_ReLU", "s-", "#2ca02c", "NSAR ReLU"),
        ("B7_LinearDual", "^--", "#d62728", "B7 Linear Dual"),
        ("B6_CosineOnly", "v:", "#ff7f0e", "B6 Cosine Only"),
        ("Softmax", "x:", "#7f7f7f", "Softmax Linear"),
    ]
    for rn, fmt, col, lbl in styles:
        ys = [ab["A_dim_router"][d][rn]["trojan_acc"][0] * 100 for d in dims]
        es = [ab["A_dim_router"][d][rn]["trojan_acc"][1] * 100 for d in dims]
        axes[0].errorbar(x, ys, yerr=es, fmt=fmt, color=col, label=lbl, capsize=2.5, linewidth=1.6)
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"d={d}" for d in dims])
    axes[0].set_ylabel("Trojan Interferer Accuracy (%)")
    axes[0].set_title("A: Router Geometry vs Dimension $d$")
    axes[0].set_ylim(55, 102); axes[0].legend(fontsize=7.2, loc="lower right")

    # Panel 2: Scenario B (Ma x Mr heatmap)
    mas = [1, 2, 4]
    mrs = [0, 1, 2, 4, 8]
    grid_b = np.array([[ab["B_bank_sweep"][f"Ma{ma}_Mr{mr}"]["trojan_acc"][0] * 100 for mr in mrs] for ma in mas])
    im1 = axes[1].imshow(grid_b, cmap="viridis", aspect="auto", vmin=68, vmax=98)
    axes[1].set_xticks(range(len(mrs))); axes[1].set_xticklabels(mrs)
    axes[1].set_yticks(range(len(mas))); axes[1].set_yticklabels(mas)
    axes[1].set_xlabel("Repellers per City ($M_r$)")
    axes[1].set_ylabel("Attractors per City ($M_a$)")
    axes[1].set_title("B: Trojan Acc (%) — $M_a \\times M_r$ Sweep")
    for i in range(len(mas)):
        for j in range(len(mrs)):
            axes[1].text(j, i, f"{grid_b[i,j]:.1f}", ha="center", va="center", color="white" if grid_b[i,j] < 85 else "black", fontsize=8)

    # Panel 3: Scenario C (delta x gamma heatmap)
    deltas = [0.1, 0.25, 0.45, 0.65, 0.8]
    gammas = [3, 8, 18, 40]
    grid_c = np.array([[ab["C_delta_gamma"][f"d{d}_g{g}"]["trojan_acc"][0] * 100 for g in gammas] for d in deltas])
    im2 = axes[2].imshow(grid_c, cmap="magma", aspect="auto", vmin=70, vmax=96)
    axes[2].set_xticks(range(len(gammas))); axes[2].set_xticklabels(gammas)
    axes[2].set_yticks(range(len(deltas))); axes[2].set_yticklabels(deltas)
    axes[2].set_xlabel("Softplus Sharpness ($\\gamma$)")
    axes[2].set_ylabel("Veto Threshold ($\\delta$)")
    axes[2].set_title("C: Trojan Acc (%) — $\\delta \\times \\gamma$ Sweep")
    for i in range(len(deltas)):
        for j in range(len(gammas)):
            axes[2].text(j, i, f"{grid_c[i,j]:.1f}", ha="center", va="center", color="white" if grid_c[i,j] < 86 else "black", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_ablation_geometry.png"))
    plt.close(fig)


def fig7_loss_es_depth(ab: dict, out_dir: str) -> None:
    """Scenarios D, E, H: Loss leave-one-out, SuperUnit bottleneck, Depth."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))

    # Panel 1: Loss ablation (CDLR_int & Acc)
    lkeys = list(ab["D_loss_ablation"].keys())
    x = np.arange(len(lkeys))
    accs = [ab["D_loss_ablation"][k]["acc"][0] * 100 for k in lkeys]
    cdlrs = [ab["D_loss_ablation"][k]["cdlr_int"][0] * 100 for k in lkeys]
    ax1b = axes[0].twinx()
    axes[0].bar(x - 0.18, accs, width=0.35, color="#1f77b4", label="Acc (%)")
    ax1b.bar(x + 0.18, cdlrs, width=0.35, color="#d62728", alpha=0.85, label="CDLR_int (%) ↓")
    axes[0].set_xticks(x); axes[0].set_xticklabels([k.replace("_", "\n") for k in lkeys], fontsize=7)
    axes[0].set_ylabel("Accuracy (%)", color="#1f77b4")
    ax1b.set_ylabel("CDLR_int (%) ↓", color="#d62728")
    axes[0].set_title("D: Loss Term Leave-One-Out")
    axes[0].set_ylim(max(0, min(accs) - 10), 96)

    # Panel 2: SuperUnit bottleneck strength
    kinds = ["Linear_ES", "SmallMLP_ES", "WideMLP_ES"]
    xk = np.arange(len(kinds))
    w = 0.25
    for i, (rt, lbl, col) in enumerate([("nsar", "NSAR", "#1f77b4"), ("linear_dual", "B7 Linear", "#d62728"), ("softmax", "Softmax", "#7f7f7f")]):
        vals = [ab["E_super_unit"][k][rt]["cdlr_int"][0] * 100 for k in kinds]
        axes[1].bar(xk + (i - 1) * w, vals, width=w, color=col, edgecolor="black", linewidth=0.4, label=lbl)
    axes[1].set_xticks(xk); axes[1].set_xticklabels(["Linear\n$E_S$", "Small MLP\n$E_S$", "Wide MLP\n$E_S$"])
    axes[1].set_ylabel("CDLR on Interferers (%) ↓")
    axes[1].set_title("E: Encoder Capacity vs Repeller Value")
    axes[1].legend(fontsize=7.5)

    # Panel 3: Hierarchy depth
    dk = list(ab["H_depth"].keys())
    xd = np.arange(len(dk))
    d_acc = [ab["H_depth"][k]["acc"][0] * 100 for k in dk]
    d_err = [ab["H_depth"][k]["acc"][1] * 100 for k in dk]
    axes[2].bar(xd, d_acc, yerr=d_err, color=["#9e9e9e", "#6baed6", "#1f77b4"], edgecolor="black", linewidth=0.5, capsize=3)
    axes[2].set_xticks(xd); axes[2].set_xticklabels(["2-Tier\nFlat MoE", "3-Tier\nCity→House", "4-Tier\nCity→Block→H"])
    axes[2].set_ylabel("Test Accuracy (%)")
    axes[2].set_ylim(max(0, min(d_acc) - 8), min(100, max(d_acc) + 6))
    axes[2].set_title("H: Hierarchy Depth Ablation")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig7_ablation_loss_es_depth.png"))
    plt.close(fig)


def fig8_fault_noise_and_ood(ab: dict, out_dir: str) -> None:
    """Scenarios F & G: Spike+NaN survival, Gaussian noise, Hybrid OOD AUROC."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.8))

    # Panel 1: Spikes + NaN
    skeys = ["1.0", "5.0", "10.0", "50.0", "100.0", "1000.0", "nan"]
    slabels = ["1×", "5×", "10×", "50×", "100×", "1000×", "NaN"]
    xs = np.arange(len(skeys))
    for mn, col, ls, lbl in [
        ("Full_Health", "#1f77b4", "-", "BMU Full Health"),
        ("Bias_Only", "#ff7f0e", "--", "Bias Only (No Health)"),
        ("Static_BMU", "#d62728", ":", "Static BMU"),
        ("AvgPool", "#9467bd", "-.", "Avg Pool"),
    ]:
        ys = [ab["F_fault_noise"][mn]["spikes"][k][0] * 100 for k in skeys]
        axes[0].plot(xs, ys, marker="o", linestyle=ls, color=col, label=lbl, markersize=4.5)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(slabels, fontsize=8)
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_ylim(-3, 95)
    axes[0].set_title("F1: House Spike & NaN Survival (Zero-Retrain)")
    axes[0].legend(fontsize=7.2, loc="lower left")

    # Panel 2: Additive input noise
    nkeys = ["0.0", "0.25", "0.5", "0.75", "1.0"]
    xn = [float(k) for k in nkeys]
    for mn, col, ls, lbl in [
        ("Full_Health", "#1f77b4", "-", "BMU Full Health"),
        ("Static_BMU", "#d62728", ":", "Static BMU"),
        ("AvgPool", "#9467bd", "-.", "Avg Pool"),
    ]:
        ys = [ab["F_fault_noise"][mn]["noise_sigma"][k][0] * 100 for k in nkeys]
        axes[1].plot(xn, ys, marker="s", linestyle=ls, color=col, label=lbl)
    axes[1].set_xlabel("Additive Gaussian Noise $\\sigma$")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_title("F2: Robustness to Sensor Input Noise")
    axes[1].legend(fontsize=7.5)

    # Panel 3: Scenario G — OOD Scorers (All / Near / Far)
    okeys = ["Hybrid_EnergyVeto", "Raw_MaxG", "Cosine_MaxAttr", "Softmax_Energy", "Softmax_MSP"]
    olbls = ["Hybrid\nE+Veto", "Raw\nmax $g$", "Cosine\nAttr", "Softmax\nEnergy", "Softmax\nMSP"]
    xo = np.arange(len(okeys))
    w = 0.25
    for i, (sub, lbl, col) in enumerate([("all", "All OOD", "#1f77b4"), ("near", "Near-Manifold", "#ff7f0e"), ("far", "Far-Field", "#2ca02c")]):
        vals = [ab["G_ood_methods"][k][sub][0] for k in okeys]
        axes[2].bar(xo + (i - 1) * w, vals, width=w, color=col, edgecolor="black", linewidth=0.4, label=lbl)
    axes[2].set_xticks(xo); axes[2].set_xticklabels(olbls, fontsize=7.5)
    axes[2].set_ylabel("Zero-Shot OOD AUROC ↑")
    axes[2].set_ylim(0.5, 1.03)
    axes[2].set_title("G: Upgraded Hybrid Energy+Veto OOD Score")
    axes[2].legend(fontsize=7.2, loc="lower left")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig8_fault_noise_ood.png"))
    plt.close(fig)


def fig9_real_suites_summary(rs: dict, out_dir: str) -> None:
    """Real-world accuracy & spike robustness across CLINC150, UCI HAR, MHEALTH, NeuroCity-4C."""
    suites = [
        ("CLINC150", "CLINC150\n(2.5 MB, 10 Cities)"),
        ("UCI_HAR", "UCI HAR\n(61 MB, Subj-Disjoint)"),
        ("MHEALTH", "MHEALTH\n(76 MB, ECG+IMU)"),
        ("NeuroCity_4C", "NeuroCity-4C\n(4-Modality Mesh)"),
    ]
    models = ["NSAR_Full", "B7_LinearDual", "B6_CosineOnly", "B4_HMoE_Softmax", "B1_Dense"]
    cols = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#7f7f7f"]
    lbls = ["NSAR (Ours)", "B7 Linear Dual", "B6 Cosine Only", "B4 H-MoE Softmax", "B1 Dense"]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2))
    for ax, (sk, title) in zip(axes.ravel(), suites):
        if sk not in rs:
            continue
        s = rs[sk]["summary"]
        x = np.arange(len(models))
        vals = [s[m]["acc"]["mean"] * 100 for m in models]
        errs = [s[m]["acc"]["sd"] * 100 for m in models]
        bars = ax.bar(x, vals, yerr=errs, color=cols, edgecolor="black", linewidth=0.5, capsize=3)
        ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.5, rotation=10)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(title)
        lo = max(0, min(vals) - 8)
        hi = min(102, max(vals) + 6)
        ax.set_ylim(lo, hi)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (hi - lo) * 0.02, f"{v:.1f}%", ha="center", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig9_real_suites_acc.png"))
    plt.close(fig)


def fig10_mhealth_sensors_and_real_ood(rs: dict, out_dir: str) -> None:
    """MHEALTH physical sensor disconnect & real-world Hybrid OOD on CLINC150 / NeuroCity-4C."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

    # Panel 1: MHEALTH physical sensor disconnect
    if "MHEALTH" in rs:
        s = rs["MHEALTH"]["summary"]
        conds = ["Full\nSensors", "No Chest\nECG+Acc", "No Ankle\nIMU", "No Wrist\nIMU"]
        x = np.arange(len(conds))
        w = 0.25
        for i, (m, col, lbl) in enumerate([("NSAR_Full", "#1f77b4", "NSAR"), ("B7_LinearDual", "#d62728", "B7 Linear"), ("B4_HMoE_Softmax", "#9467bd", "B4 H-MoE")]):
            vals = [
                s[m]["acc"]["mean"] * 100,
                s[m]["sensor_drop"]["chest_ecg_acc"][0] * 100,
                s[m]["sensor_drop"]["ankle_imu"][0] * 100,
                s[m]["sensor_drop"]["wrist_imu"][0] * 100,
            ]
            axes[0].bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="black", linewidth=0.4, label=lbl)
        axes[0].set_xticks(x); axes[0].set_xticklabels(conds, fontsize=8)
        axes[0].set_ylabel("Subject-Disjoint Acc (%)")
        axes[0].set_title("MHEALTH: Physical Sensor Disconnect")
        axes[0].legend(fontsize=7.5)

    # Panel 2: Real 100x Spike retention across all 4 suites
    skeys = [k for k in ["CLINC150", "UCI_HAR", "MHEALTH", "NeuroCity_4C"] if k in rs]
    xs = np.arange(len(skeys))
    w = 0.22
    for i, (m, col, lbl) in enumerate([("NSAR_Full", "#1f77b4", "NSAR (Ours)"), ("B7_LinearDual", "#d62728", "B7 Linear"), ("B4_HMoE_Softmax", "#9467bd", "B4 H-MoE")]):
        drops = [(rs[k]["summary"][m]["fault_spk100"]["mean"] - rs[k]["summary"][m]["acc"]["mean"]) * 100 for k in skeys]
        axes[1].bar(xs + (i - 1) * w, drops, width=w, color=col, edgecolor="black", linewidth=0.4, label=lbl)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(xs); axes[1].set_xticklabels([k.replace("_", "\n") for k in skeys], fontsize=8)
    axes[1].set_ylabel("Acc Δ under 100× Spike (pp)")
    axes[1].set_title("Real-World Zero-Retrain Spike Robustness")
    axes[1].legend(fontsize=7.5)

    # Panel 3: Real-world OOD (CLINC150-OOS & NeuroCity-4C KMNIST+OOS)
    ood_suites = [k for k in ["CLINC150", "NeuroCity_4C"] if k in rs]
    xo = np.arange(len(ood_suites))
    w = 0.2
    for i, (key, col, lbl) in enumerate([
        ("hybrid_auroc", "#1f77b4", "NSAR Hybrid E+Veto"),
        ("raw_auroc", "#6baed6", "NSAR Raw max g"),
        ("msp_auroc", "#ff7f0e", "NSAR Softmax MSP"),
        ("eng_auroc", "#2ca02c", "NSAR Energy"),
    ]):
        vals = [rs[k]["summary"]["NSAR_Full"][key]["mean"] for k in ood_suites]
        axes[2].bar(xo + (i - 1.5) * w, vals, width=w, color=col, edgecolor="black", linewidth=0.4, label=lbl)
    axes[2].set_xticks(xo); axes[2].set_xticklabels(["CLINC150\n(Official OOS)", "NeuroCity-4C\n(KMNIST+OOS)"], fontsize=8.5)
    axes[2].set_ylabel("Zero-Shot OOD AUROC ↑")
    axes[2].set_ylim(0.5, 1.02)
    axes[2].set_title("Real-World Zero-Shot OOD Detection")
    axes[2].legend(fontsize=7.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig10_mhealth_sensors_ood.png"))
    plt.close(fig)


def main():
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists("results/ablations_full.json"):
        ab = json.load(open("results/ablations_full.json"))
        fig6_ablation_router_and_banks(ab, out_dir)
        fig7_loss_es_depth(ab, out_dir)
        fig8_fault_noise_and_ood(ab, out_dir)
        print("Generated fig6, fig7, fig8!")
    if os.path.exists("results/real_suites_results.json"):
        rs = json.load(open("results/real_suites_results.json"))
        fig9_real_suites_summary(rs, out_dir)
        fig10_mhealth_sensors_and_real_ood(rs, out_dir)
        print("Generated fig9, fig10!")


if __name__ == "__main__":
    main()
