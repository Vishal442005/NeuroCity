"""Regenerate fig11, fig13, fig14, fig15 from verified JSONs with clean typography (no stray $, Theorem 4 numbering, zero overlap)."""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
})


def load(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return json.load(f)


def make_fig11():
    d = load("phase6_breakthrough.json")
    ctrl = d["exp1_theorem2_controls"]
    cross = d["exp2_wide_sparse_crossover"]
    dims = ["4", "8", "16"]
    xs = np.arange(len(dims))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    series = [
        ("NSAR_1a4r", "NSAR (1a+4r, Ours)", "#1f77b4", "o", "-"),
        ("MultiAttr_6p", "Multi-Attractor (6p, +only)", "#2ca02c", "s", "--"),
        ("MLP_Gate", "MLP Gate (equal params)", "#9467bd", "o", "-."),
        ("RBF_6p", "RBF Kernel (6p)", "#ff7f0e", "o", ":"),
        ("B7_LinearDual", "B7 Linear Dual (Thm. 1)", "#d62728", "o", ":"),
    ]
    for key, label, col, mk, ls in series:
        means = [ctrl[dm][key]["trojan"][0] * 100.0 for dm in dims]
        stds = [ctrl[dm][key]["trojan"][1] * 100.0 for dm in dims]
        ax1.errorbar(xs, means, yerr=stds, label=label, color=col, marker=mk,
                     linestyle=ls, linewidth=2.0, capsize=3, markersize=6)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"d={dm}" for dm in dims])
    ax1.set_ylim(60, 102)
    ax1.set_ylabel("Trojan Pocket Accuracy (%)")
    ax1.set_title(r"Killer Router Controls (10 seeds, $\mathbb{S}^{d-1}$)")
    ax1.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    widths = ["64", "192", "384", "640"]
    xw = np.arange(len(widths))
    sp = [cross[w]["bs1"]["sparse_ms"] for w in widths]
    dn = [cross[w]["bs1"]["dense_ms"] for w in widths]
    mk = [cross[w]["bs1"]["masked_ms"] for w in widths]
    ax2.plot(xw, sp, "-o", color="#1f77b4", linewidth=2.2, markersize=6.5,
             label="NSAR True Sparse (20.2M @ d=640)")
    ax2.plot(xw, dn, "--s", color="#2ca02c", linewidth=2.2, markersize=6.5,
             label="Monolithic Dense (10.3M @ d=640)")
    ax2.plot(xw, mk, ":^", color="#d62728", linewidth=2.0, markersize=6.5,
             label="NSAR Masked Dense")
    ax2.axvline(2, color="#888888", linestyle="--", linewidth=1.2)
    ax2.text(2.05, 1.55, "Crossover\nd=384\n(1.00×)", fontsize=8.2, color="#444444")
    ax2.text(2.94, 0.14, "2.03× faster", fontsize=8.5, fontweight="bold",
             color="#1f77b4", ha="right", va="bottom")
    ax2.set_xticks(xw)
    ax2.set_xticklabels([f"d={w}" for w in widths])
    ax2.set_ylim(-0.2, 5.8)
    ax2.set_ylabel("CPU BS=1 Latency p50 (ms) ↓")
    ax2.set_title("True Sparse Wall-Clock Crossover vs. Dense")
    ax2.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(os.path.join(OUT_DIR, "fig11_phase6_controls_crossover.png"))
    plt.close(fig)


def make_fig13():
    d = load("phase7_novelty.json")
    p = d["exp7a_surgical_patching"]
    cert = d["exp7b_certified_robustness"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
    methods = [
        ("NSAR_Patch", "NSAR Patch\n(Ours, 0.49 ms)", "#1f77b4"),
        ("Softmax_FT", "Softmax FT\n(4.82 ms)", "#ff7f0e"),
        ("MultiAttr_FT", "MultiAttr FT\n(12.16 ms)", "#9467bd"),
        ("MLP_Gate_FT", "MLP Gate FT\n(10.71 ms)", "#d62728"),
    ]
    ax = axes[0]
    for i, (k, lbl, col) in enumerate(methods):
        val = p[k]["old_drop_pp"][0]
        tch = p[k]["collateral_pct"][0]
        ax.bar(i, val, color=col, edgecolor="#222222", linewidth=0.7, width=0.68)
        if abs(val) < 0.05:
            ax.text(i, 0.9, f"+0.00 pp\n({tch:.0f}% touched)", ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold")
        else:
            ax.text(i, val - 1.0, f"{val:.2f} pp\n({tch:.0f}% touched)", ha="center", va="top",
                    fontsize=7.6, fontweight="bold")
    ax.axhline(0, color="#222222", linewidth=0.9)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m[1] for m in methods], fontsize=8.0)
    ax.set_ylim(-34, 5.5)
    ax.set_ylabel("Old-Domain Accuracy Change (pp)")
    ax.set_title("Theorem 2: Zero-Forgetting Patching\n(All fix 99–100% of hijack cluster)")

    for ax, ds_key, title in [
        (axes[1], "NeuroCity_4C", "Theorem 3: NeuroCity-4C\n(0 Violations / 4,800 Attacks)"),
        (axes[2], "UCI_HAR", "Theorem 3: UCI HAR\n(0 Violations / 4,800 Attacks)"),
    ]:
        curve = cert[ds_key]["curve"]
        eps = [c["eps"] for c in curve]
        pgd = [c["empirical_pgd_stable_pct"] for c in curve]
        crt = [c["certified_pct"] for c in curve]
        ax.plot(eps, pgd, "-o", color="#2ca02c", linewidth=2.1, markersize=5.5,
                label="Empirical PGD Stability (%)")
        ax.plot(eps, crt, "--s", color="#1f77b4", linewidth=2.1, markersize=5.5,
                label="Certified Radius Bound (%)")
        ax.fill_between(eps, crt, 0, color="#1f77b4", alpha=0.14)
        ax.set_ylim(-3, 106)
        ax.set_xlabel(r"Spherical Perturbation Budget $\epsilon$")
        ax.set_ylabel("Routing Stability (%)")
        ax.set_title(title)
        ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT_DIR, "fig13_phase7_patching_cert.png"))
    plt.close(fig)


def make_fig14():
    d = load("phase8_perfection.json")
    seq = d["exp8a_sequential_real_patching"]
    cert = d["exp8b_local_cap_aware_cert"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
    order = [
        ("NSAR_Patch", "NSAR\nPatch"),
        ("Replay_10", "Replay\n(10%)"),
        ("Softmax_FT", "Softmax\nFT"),
        ("EWC", "EWC"),
        ("MultiAttr_FT", "MultiAttr\nFT"),
        ("MLP_Gate_FT", "MLP Gate\nFT"),
    ]
    xs = np.arange(len(order))
    w = 0.36
    clinc = [abs(seq["CLINC150_OOS"]["methods"][k]["old_drop_pp"][0]) for k, _ in order]
    nc4c = [abs(seq["NeuroCity4C_RealOOD"]["methods"][k]["old_drop_pp"][0]) for k, _ in order]
    ax = axes[0]
    ax.bar(xs - w/2, clinc, width=w, color="#1f77b4", edgecolor="#222222", linewidth=0.6,
           label="CLINC150-OOS (K=5)")
    ax.bar(xs + w/2, nc4c, width=w, color="#ff7f0e", edgecolor="#222222", linewidth=0.6,
           label="NeuroCity-4C OOD (K=4)")
    ax.text(0, 4.2, "≤3.6%\ntouched", ha="center", va="bottom", fontsize=7.6,
            fontweight="bold", color="#1f77b4")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.0)
    ax.set_ylim(0, 95)
    ax.set_ylabel("Old-Domain Forgetting |ΔAcc| (pp) ↓")
    ax.set_title("Sequential Real-OOD Patching\n(Lower forgetting is better)")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    for ax, ds_key, gain in [
        (axes[1], "NeuroCity_4C", cert["NeuroCity_4C"]["tightness_gain_x"]),
        (axes[2], "UCI_HAR", cert["UCI_HAR"]["tightness_gain_x"]),
    ]:
        curve = cert[ds_key]["curve"]
        eps = [c["eps"] for c in curve]
        pgd = [c["empirical_pgd_pct"] for c in curve]
        loc = [c["local_cert_pct"] for c in curve]
        glb = [c["global_cert_pct"] for c in curve]
        ax.plot(eps, pgd, "-o", color="#2ca02c", linewidth=2.0, markersize=5.0,
                label="Empirical PGD (15-step)")
        ax.plot(eps, loc, "-s", color="#1f77b4", linewidth=2.1, markersize=5.0,
                label="Local Cap-Aware (Thm. 4)")
        ax.plot(eps, glb, "--^", color="#d62728", linewidth=1.8, markersize=5.0,
                label="Global Bound (Thm. 3)")
        ax.fill_between(eps, glb, loc, color="#1f77b4", alpha=0.14, label="Tightness Gain")
        nice_name = "NeuroCity-4C" if "NeuroCity" in ds_key else "UCI HAR"
        ax.set_ylim(-3, 106)
        ax.set_xlabel(r"Spherical Perturbation Budget $\epsilon$")
        ax.set_ylabel("Routing Stability (%)")
        ax.set_title(f"Theorem 4: {nice_name}\n({gain:.2f}× Tighter Mean R, 0 Violations)")
        ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT_DIR, "fig14_phase8_seqpatch_localcert.png"))
    plt.close(fig)


def make_fig15():
    d9 = load("phase9_scale.json")
    d8 = load("phase8_perfection.json")
    ol = d9["exp9a_olmoe_real"]
    cif = d9["exp9b_cifar100"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
    layers = [f"layer_{i}" for i in range(6)]
    xl = np.arange(6)
    w = 0.36
    patch_flips = [ol[l]["nsar_patch"]["clean_top1_flip_pct"] for l in layers]
    ft_flips = [ol[l]["weight_ft"]["clean_top1_flip_pct"] for l in layers]
    ax = axes[0]
    ax.bar(xl - w/2, patch_flips, width=w, color="#1f77b4", edgecolor="#222222", linewidth=0.6,
           label="NSAR Patch (0%/0% Hijack)")
    ax.bar(xl + w/2, ft_flips, width=w, color="#d62728", edgecolor="#222222", linewidth=0.6,
           label="Weight FT (100% Top-8 Hijack)")
    for i in range(6):
        ax.text(i - w/2, 1.2, "0%", ha="center", va="bottom", fontsize=7.6,
                fontweight="bold", color="#1f77b4")
        ax.text(i + w/2, ft_flips[i] + 1.2, f"{ft_flips[i]:.0f}%", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#d62728")
    ax.set_xticks(xl)
    ax.set_xticklabels([f"L{i}" for i in range(6)])
    ax.set_ylim(0, 73)
    ax.set_ylabel("Clean Token Top-1 Flip Rate (%) ↓")
    ax.set_title("OLMoE-1B-7B (64×2048): Collateral Flips\n(Patch = 0.00% touched, all 6 layers)")
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    ax = axes[1]
    mods = [
        ("nsar_relu", "NSAR-ReLU\n+ Health BMU"),
        ("softmax", "B4 H-MoE\nSoftmax"),
        ("linear_dual", "B7 Linear\nDual"),
    ]
    xm = np.arange(3)
    clean_v = [cif[k]["acc"][0] * 100.0 for k, _ in mods]
    spk_v = [cif[k]["spk100"][0] * 100.0 for k, _ in mods]
    ax.bar(xm - w/2, clean_v, width=w, color="#6baed6", edgecolor="#222222", linewidth=0.6,
           label="Clean 100-Class Acc (%)")
    ax.bar(xm + w/2, spk_v, width=w, color="#1f77b4", edgecolor="#222222", linewidth=0.6,
           label="100× House Spike Acc (%)")
    for i in range(3):
        ax.text(i - w/2, clean_v[i] + 0.5, f"{clean_v[i]:.1f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold")
        ax.text(i + w/2, spk_v[i] + 0.5, f"{spk_v[i]:.1f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in mods], fontsize=8.0)
    ax.set_ylim(10, 35.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("CIFAR-100 (20 Cities, RGB 2D-CNN)\n+9.6 pp Spike Win vs. B7")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.92)

    ax = axes[2]
    bnames = ["CIFAR-100\n(20-City CNN)", "NeuroCity-4C\n(4-Modality)", "UCI HAR\n(IMU)"]
    rg = [
        cif["nsar_relu"]["cert_mean_r_glob"],
        d8["exp8b_local_cap_aware_cert"]["NeuroCity_4C"]["mean_r_glob"],
        d8["exp8b_local_cap_aware_cert"]["UCI_HAR"]["mean_r_glob"],
    ]
    rl = [
        cif["nsar_relu"]["cert_mean_r_loc"],
        d8["exp8b_local_cap_aware_cert"]["NeuroCity_4C"]["mean_r_loc"],
        d8["exp8b_local_cap_aware_cert"]["UCI_HAR"]["mean_r_loc"],
    ]
    xb = np.arange(3)
    ax.bar(xb - w/2, rg, width=w, color="#d62728", edgecolor="#222222", linewidth=0.6,
           label="Global Bound (Thm. 3)")
    ax.bar(xb + w/2, rl, width=w, color="#2ca02c", edgecolor="#222222", linewidth=0.6,
           label="Local Cap-Aware (Thm. 4)")
    for i in range(3):
        ratio = rl[i] / rg[i]
        ax.text(i + w/2, rl[i] + 0.002, f"{ratio:.2f}×", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color="#2ca02c")
    ax.set_xticks(xb)
    ax.set_xticklabels(bnames, fontsize=8.0)
    ax.set_ylim(0, 0.095)
    ax.set_ylabel(r"Mean Certified $\ell_2$ Radius ↑")
    ax.set_title("Theorem 4 Tightness Gain\n(0 Violations Across All Attacks)")
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT_DIR, "fig15_phase9_olmoe_cifar100.png"))
    plt.close(fig)


if __name__ == "__main__":
    make_fig11()
    make_fig13()
    make_fig14()
    make_fig15()
    # Copy all fixed plots into submission folders
    for dst in [os.path.join(ROOT, "submission", "tmlr", "figures"),
                os.path.join(ROOT, "submission", "arxiv", "figures")]:
        for fn in ["fig11_phase6_controls_crossover.png",
                   "fig13_phase7_patching_cert.png",
                   "fig14_phase8_seqpatch_localcert.png",
                   "fig15_phase9_olmoe_cifar100.png"]:
            shutil.copy2(os.path.join(OUT_DIR, fn), os.path.join(dst, fn))
    print("OK: regenerated fig11, fig13, fig14, fig15 and copied to submission/*/figures/")
