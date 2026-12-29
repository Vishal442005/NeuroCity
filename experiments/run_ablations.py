"""Comprehensive Multi-Scenario Ablation Study (Scenarios A-H).

Covers EVERY dimension needed for top-tier peer review validation:
- A: Router Geometry x Embedding Dimension d in {4, 8, 16} (Theorem 1 + NSAR)
- B: Bank Capacity Sweep: M_r in {0, 1, 2, 4, 8} x M_a in {1, 2, 4}
- C: Veto-Cone Geometry Sweep: delta in {0.1, 0.25, 0.45, 0.65, 0.8} x gamma in {3, 8, 18, 40}
- D: Loss Component Leave-One-Out: Full vs No-Sep vs No-Ortho vs No-Quiet vs Aux-Loss
- E: Super Unit Bottleneck Strength: Linear E_S vs Small-MLP E_S vs Wide-MLP E_S
- F: Full Fault-Tolerance & Noise Matrix: House drop 0-67%, Block drop 50%,
     Spike 1x-1000x, NaN injection, Input Gaussian noise sigma 0-1.0
- G: OOD Scoring Ablation: Hybrid Energy+Veto vs Raw max g vs Attractor-only vs MSP vs Energy
- H: Hierarchy Depth Ablation: 2-tier Flat vs 3-tier City->House vs 4-tier City->Block->House
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from neurocity import (
    CosineAttractorRouter,
    FlatSparseMoENet,
    HierarchicalMeshNet,
    LinearDualPrototypeRouter,
    NSARLoss,
    NSARRouter,
    SoftmaxRouter,
)
from neurocity.datasets import make_neurocity_syn, make_sphere_trojan_dataset
from neurocity.metrics import (
    compute_cdlr,
    compute_load_cv,
    compute_ood_metrics,
    compute_softmax_energy,
    compute_softmax_msp,
)
from neurocity.stats import bootstrap_ci, paired_comparison

torch.set_num_threads(1)


def set_seed(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


def scenario_a_dim_and_router(seeds=(1, 2, 3, 4, 5)) -> Dict:
    """Scenario A: Theorem 1 vs NSAR across sphere dimensions d in {4, 8, 16}."""
    out = {}
    for d in [4, 8, 16]:
        out[str(d)] = {}
        for rname in ["NSAR", "NSAR_ReLU", "B7_LinearDual", "B6_CosineOnly", "Softmax"]:
            all_a, tr_a, cl_a, cdlrs = [], [], [], []
            for s in seeds:
                set_seed(s + d * 100)
                X_tr, C_tr, T_tr = make_sphere_trojan_dataset(n=2600, dim=d, seed=s + d * 100)
                X_te, C_te, T_te = make_sphere_trojan_dataset(n=1400, dim=d, seed=s + d * 100 + 999)
                if rname == "NSAR":
                    r = NSARRouter(d, 2, 1, 2, init_alpha=2.5, init_beta=5.0, init_delta=0.65, gamma=18.0, use_quarantine=False, use_aux_free_bias=False)
                elif rname == "NSAR_ReLU":
                    r = NSARRouter(d, 2, 1, 2, init_alpha=2.5, init_beta=5.0, init_delta=0.65, use_hard_relu=True, use_quarantine=False, use_aux_free_bias=False)
                elif rname == "B7_LinearDual":
                    r = LinearDualPrototypeRouter(d, 2, init_alpha=2.5, init_beta=2.5)
                elif rname == "B6_CosineOnly":
                    r = CosineAttractorRouter(d, 2, init_alpha=2.5)
                else:
                    r = SoftmaxRouter(d, 2)
                opt = torch.optim.Adam(r.parameters(), lr=0.04)
                for _ in range(180):
                    r.train(); opt.zero_grad()
                    ro = r(X_tr)
                    loss = F.cross_entropy(ro.scores, C_tr)
                    if hasattr(r, "orthogonality_loss"):
                        loss = loss + 0.05 * r.orthogonality_loss()
                    loss.backward(); opt.step()
                r.eval()
                with torch.no_grad():
                    ro = r(X_te)
                    p = ro.scores.argmax(-1)
                    all_a.append(float((p == C_te).float().mean()))
                    tr_a.append(float((p[T_te] == C_te[T_te]).float().mean()))
                    cl_a.append(float((p[~T_te] == C_te[~T_te]).float().mean()))
                    cdlrs.append(compute_cdlr(F.softmax(ro.scores, -1)[T_te], C_te[T_te]))
            out[str(d)][rname] = {
                "all_acc": [float(np.mean(all_a)), float(np.std(all_a, ddof=1))],
                "trojan_acc": [float(np.mean(tr_a)), float(np.std(tr_a, ddof=1))],
                "clean_acc": [float(np.mean(cl_a)), float(np.std(cl_a, ddof=1))],
                "cdlr_trojan": [float(np.mean(cdlrs)), float(np.std(cdlrs, ddof=1))],
            }
    print("Scenario A (d x Router) done.")
    return out


def scenario_b_bank_sweep(seeds=(1, 2, 3, 4, 5)) -> Dict:
    """Scenario B: Sweep M_r in {0, 1, 2, 4, 8} x M_a in {1, 2, 4} on S^3 Trojan benchmark."""
    out = {}
    for ma in [1, 2, 4]:
        for mr in [0, 1, 2, 4, 8]:
            tr_a, all_a = [], []
            for s in seeds:
                set_seed(s)
                X_tr, C_tr, _ = make_sphere_trojan_dataset(n=2600, dim=4, seed=s)
                X_te, C_te, T_te = make_sphere_trojan_dataset(n=1400, dim=4, seed=s + 999)
                if mr == 0:
                    r = NSARRouter(4, 2, ma, 1, init_alpha=2.5, init_beta=0.001, init_delta=0.9, gamma=18.0, use_quarantine=False, use_aux_free_bias=False)
                    r._beta_raw.requires_grad_(False)
                    with torch.no_grad():
                        r._beta_raw.fill_(-20.0)
                else:
                    r = NSARRouter(4, 2, ma, mr, init_alpha=2.5, init_beta=5.0, init_delta=0.65, gamma=18.0, use_quarantine=False, use_aux_free_bias=False)
                opt = torch.optim.Adam(r.parameters(), lr=0.04)
                for _ in range(180):
                    r.train(); opt.zero_grad()
                    ro = r(X_tr)
                    loss = F.cross_entropy(ro.scores, C_tr)
                    if mr > 0:
                        loss = loss + 0.05 * r.orthogonality_loss()
                    loss.backward(); opt.step()
                r.eval()
                with torch.no_grad():
                    p = r(X_te).scores.argmax(-1)
                    all_a.append(float((p == C_te).float().mean()))
                    tr_a.append(float((p[T_te] == C_te[T_te]).float().mean()))
            out[f"Ma{ma}_Mr{mr}"] = {
                "all_acc": [float(np.mean(all_a)), float(np.std(all_a, ddof=1))],
                "trojan_acc": [float(np.mean(tr_a)), float(np.std(tr_a, ddof=1))],
            }
    print("Scenario B (Ma x Mr bank sweep) done.")
    return out


def scenario_c_delta_gamma_sweep(seeds=(1, 2, 3, 4)) -> Dict:
    """Scenario C: Veto-cone threshold delta x softplus sharpness gamma."""
    out = {}
    for delta in [0.10, 0.25, 0.45, 0.65, 0.80]:
        for gamma in [3.0, 8.0, 18.0, 40.0]:
            tr_a, all_a = [], []
            for s in seeds:
                set_seed(s)
                X_tr, C_tr, _ = make_sphere_trojan_dataset(n=2600, dim=4, seed=s)
                X_te, C_te, T_te = make_sphere_trojan_dataset(n=1400, dim=4, seed=s + 999)
                r = NSARRouter(4, 2, 1, 2, init_alpha=2.5, init_beta=5.0, init_delta=delta, gamma=gamma, use_quarantine=False, use_aux_free_bias=False)
                opt = torch.optim.Adam(r.parameters(), lr=0.04)
                for _ in range(180):
                    r.train(); opt.zero_grad()
                    ro = r(X_tr)
                    loss = F.cross_entropy(ro.scores, C_tr) + 0.05 * r.orthogonality_loss()
                    loss.backward(); opt.step()
                r.eval()
                with torch.no_grad():
                    p = r(X_te).scores.argmax(-1)
                    all_a.append(float((p == C_te).float().mean()))
                    tr_a.append(float((p[T_te] == C_te[T_te]).float().mean()))
            out[f"d{delta}_g{int(gamma)}"] = {
                "all_acc": [float(np.mean(all_a)), float(np.std(all_a, ddof=1))],
                "trojan_acc": [float(np.mean(tr_a)), float(np.std(tr_a, ddof=1))],
            }
    print("Scenario C (delta x gamma sweep) done.")
    return out


def _d_worker(args):
    cname, cfg, s = args
    torch.set_num_threads(1)
    set_seed(s)
    b = make_neurocity_syn(n_train=4200, n_val=1000, n_test=1800, n_ood=900, seed=s)
    m = HierarchicalMeshNet(
        b.input_dim, b.num_classes, b.num_cities, num_blocks=2, num_houses=3,
        feat_dim=28, latent_dim=16, house_hidden=28, router_type="nsar",
        num_attractors=2, num_repellers=4, gov_mode="full",
        use_health_gating=True, use_aux_free_bias=cfg["aux_free"], use_quarantine=False,
    )
    m.super_unit.proj = nn.Linear(b.input_dim, 28)
    crit = NSARLoss(lam_sep=cfg["lam_sep"], lam_ortho=cfg["lam_ortho"], lam_bal=cfg["lam_bal"], lam_sparse=0.0, quiet_weight=cfg["quiet_weight"])
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=1e-4)
    ldr = DataLoader(b.train_ds, batch_size=256, shuffle=True)
    for _ in range(18):
        m.train()
        for bx, by, bc in ldr:
            opt.zero_grad(); lg, rt = m(bx)
            loss, _ = crit(lg, by, rt, city_labels=bc, ortho_loss=m.ortho_loss())
            loss.backward(); opt.step()
    m.eval()
    te_x, te_y, te_c = b.test_ds.tensors
    im = b.test_interferer_mask
    with torch.no_grad():
        lg, rt = m(te_x); _, ort = m(b.ood_x)
        p = lg.argmax(-1)
        return cname, {
            "acc": float((p == te_y).float().mean()),
            "int_acc": float((p[im] == te_y[im]).float().mean()),
            "cdlr_int": compute_cdlr(rt.weights[im], te_c[im]),
            "load_cv": compute_load_cv(rt.mask),
            "rep_rank": m.router.effective_repeller_rank(),
            "hybrid_ood_auroc": compute_ood_metrics(m.router.hybrid_ood_score(rt).numpy(), m.router.hybrid_ood_score(ort).numpy())["auroc"],
        }


def scenario_d_loss_ablation(seeds=(1, 2, 3, 4, 5)) -> Dict:
    """Scenario D: Loss component leave-one-out on NeuroCity-Syn v3 with LINEAR SuperUnit."""
    from concurrent.futures import ProcessPoolExecutor
    configs = {
        "Full_Loss": dict(lam_sep=0.55, lam_ortho=0.25, quiet_weight=0.5, lam_bal=0.0, aux_free=True),
        "No_Sep": dict(lam_sep=0.0, lam_ortho=0.25, quiet_weight=0.0, lam_bal=0.0, aux_free=True),
        "No_Ortho": dict(lam_sep=0.55, lam_ortho=0.0, quiet_weight=0.5, lam_bal=0.0, aux_free=True),
        "No_Quiet": dict(lam_sep=0.55, lam_ortho=0.25, quiet_weight=0.0, lam_bal=0.0, aux_free=True),
        "Task_Only": dict(lam_sep=0.0, lam_ortho=0.0, quiet_weight=0.0, lam_bal=0.0, aux_free=False),
        "Switch_AuxLoss": dict(lam_sep=0.55, lam_ortho=0.25, quiet_weight=0.5, lam_bal=0.05, aux_free=False),
    }
    bucket = {k: [] for k in configs}
    tasks = [(cn, cfg, s) for cn, cfg in configs.items() for s in seeds]
    with ProcessPoolExecutor(max_workers=6) as ex:
        for cn, res in ex.map(_d_worker, tasks):
            bucket[cn].append(res)
    out = {
        cn: {mk: [float(np.mean([r[mk] for r in rs])), float(np.std([r[mk] for r in rs], ddof=1))] for mk in rs[0].keys()}
        for cn, rs in bucket.items()
    }
    print("Scenario D (Loss leave-one-out) done.", flush=True)
    return out


def _e_worker(args):
    su_kind, rtype, s = args
    torch.set_num_threads(1)
    set_seed(s)
    b = make_neurocity_syn(n_train=4200, n_val=1000, n_test=1800, n_ood=800, seed=s)
    m = HierarchicalMeshNet(
        b.input_dim, b.num_classes, b.num_cities, num_blocks=2, num_houses=3,
        feat_dim=28, latent_dim=16, house_hidden=28, router_type=rtype,
        num_attractors=2, num_repellers=4, gov_mode="static",
        use_health_gating=False, use_aux_free_bias=False, use_quarantine=False,
    )
    if su_kind == "Linear_ES":
        m.super_unit.proj = nn.Linear(b.input_dim, 28)
    elif su_kind == "WideMLP_ES":
        m.super_unit.proj = nn.Sequential(
            nn.Linear(b.input_dim, 96), nn.LayerNorm(96), nn.GELU(),
            nn.Linear(96, 96), nn.LayerNorm(96), nn.GELU(),
            nn.Linear(96, 28),
        )
    crit = NSARLoss(lam_sep=0.55, lam_ortho=0.2 if rtype == "nsar" else 0.0, lam_bal=0.05 if rtype == "softmax" else 0.0, lam_sparse=0.0)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=1e-4)
    ldr = DataLoader(b.train_ds, batch_size=256, shuffle=True)
    for _ in range(18):
        m.train()
        for bx, by, bc in ldr:
            opt.zero_grad(); lg, rt = m(bx)
            loss, _ = crit(lg, by, rt, city_labels=bc, ortho_loss=m.ortho_loss())
            loss.backward(); opt.step()
    m.eval()
    te_x, te_y, te_c = b.test_ds.tensors
    im = b.test_interferer_mask
    with torch.no_grad():
        lg, rt = m(te_x)
        p = lg.argmax(-1)
        return su_kind, rtype, {
            "acc": float((p == te_y).float().mean()),
            "int_acc": float((p[im] == te_y[im]).float().mean()),
            "cdlr_int": compute_cdlr(rt.weights[im], te_c[im]),
        }


def scenario_e_super_unit_bottleneck(seeds=(1, 2, 3, 4)) -> Dict:
    """Scenario E: Verify our core discovery — Linear E_S vs Small MLP E_S vs Wide MLP E_S."""
    from concurrent.futures import ProcessPoolExecutor
    kinds = ["Linear_ES", "SmallMLP_ES", "WideMLP_ES"]
    rtypes = ["nsar", "linear_dual", "softmax"]
    bucket = {(k, r): [] for k in kinds for r in rtypes}
    tasks = [(k, r, s) for k in kinds for r in rtypes for s in seeds]
    with ProcessPoolExecutor(max_workers=6) as ex:
        for k, r, res in ex.map(_e_worker, tasks):
            bucket[(k, r)].append(res)
    out = {k: {} for k in kinds}
    for (k, r), rs in bucket.items():
        out[k][r] = {mk: [float(np.mean([x[mk] for x in rs])), float(np.std([x[mk] for x in rs], ddof=1))] for mk in rs[0].keys()}
    print("Scenario E (SuperUnit bottleneck) done.", flush=True)
    return out


def _f_worker(args):
    mname, mcfg, s = args
    torch.set_num_threads(1)
    set_seed(s)
    spikes = [1.0, 5.0, 10.0, 50.0, 100.0, 1000.0, float("nan")]
    noises = [0.0, 0.25, 0.5, 0.75, 1.0]
    b = make_neurocity_syn(n_train=4200, n_val=1000, n_test=1800, n_ood=800, seed=s)
    m = HierarchicalMeshNet(
        b.input_dim, b.num_classes, b.num_cities, num_blocks=2, num_houses=3,
        feat_dim=28, latent_dim=16, house_hidden=28, router_type="nsar",
        num_attractors=2, num_repellers=4, use_quarantine=False, **mcfg,
    )
    crit = NSARLoss(lam_sep=0.55, lam_ortho=0.25, lam_sparse=0.0, lam_bal=0.0)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=1e-4)
    ldr = DataLoader(b.train_ds, batch_size=256, shuffle=True)
    for _ in range(18):
        m.train()
        for bx, by, bc in ldr:
            opt.zero_grad(); lg, rt = m(bx)
            loss, _ = crit(lg, by, rt, city_labels=bc, ortho_loss=m.ortho_loss())
            loss.backward(); opt.step()
    m.eval()
    te_x, te_y, _ = b.test_ds.tensors
    sp_r, hd_r, ns_r = {}, {}, {}
    with torch.no_grad():
        for sp in spikes:
            fcfg = {"cities": {i: {"spike_houses": {0: (0, sp)}} for i in range(3)}}
            lg, _ = m(te_x, fault_cfg=fcfg)
            sp_r[str(sp)] = float((lg.argmax(-1) == te_y).float().mean()) if torch.isfinite(lg).all() else 0.0
        for pct, mask_t in [("0", [False, False, False]), ("33", [True, False, False]), ("67", [True, True, False])]:
            fcfg = {"cities": {i: {"drop_house_masks": {j: torch.tensor(mask_t) for j in range(2)}} for i in range(3)}}
            hd_r[pct] = float((m(te_x, fault_cfg=fcfg)[0].argmax(-1) == te_y).float().mean())
        bd_r = float((m(te_x, fault_cfg={"cities": {i: {"drop_blocks": {0}} for i in range(3)}})[0].argmax(-1) == te_y).float().mean())
        gen = torch.Generator().manual_seed(s + 555)
        for sig in noises:
            ns_r[str(sig)] = float((m(te_x + sig * torch.randn(te_x.shape, generator=gen))[0].argmax(-1) == te_y).float().mean())
    return mname, {"spikes": sp_r, "house_drops": hd_r, "noise_sigma": ns_r, "block_drop_50": bd_r}


def scenario_f_fault_and_noise_matrix(seeds=(1, 2, 3, 4)) -> Dict:
    """Scenario F: Full fault matrix (spikes 1x-1000x, NaN, House drop, Block drop, input noise)."""
    from concurrent.futures import ProcessPoolExecutor
    modes = {
        "Full_Health": dict(gov_mode="full", use_health_gating=True, use_aux_free_bias=True),
        "Bias_Only": dict(gov_mode="full", use_health_gating=False, use_aux_free_bias=True),
        "Static_BMU": dict(gov_mode="static", use_health_gating=False, use_aux_free_bias=False),
        "AvgPool": dict(gov_mode="avg_pool", use_health_gating=False, use_aux_free_bias=False),
    }
    bucket = {k: [] for k in modes}
    tasks = [(mn, mc, s) for mn, mc in modes.items() for s in seeds]
    with ProcessPoolExecutor(max_workers=6) as ex:
        for mn, res in ex.map(_f_worker, tasks):
            bucket[mn].append(res)
    out = {}
    for mn, rs in bucket.items():
        out[mn] = {
            "spikes": {k: [float(np.mean([r["spikes"][k] for r in rs])), float(np.std([r["spikes"][k] for r in rs], ddof=1))] for k in rs[0]["spikes"]},
            "house_drops": {k: [float(np.mean([r["house_drops"][k] for r in rs])), float(np.std([r["house_drops"][k] for r in rs], ddof=1))] for k in rs[0]["house_drops"]},
            "noise_sigma": {k: [float(np.mean([r["noise_sigma"][k] for r in rs])), float(np.std([r["noise_sigma"][k] for r in rs], ddof=1))] for k in rs[0]["noise_sigma"]},
            "block_drop_50": [float(np.mean([r["block_drop_50"] for r in rs])), float(np.std([r["block_drop_50"] for r in rs], ddof=1))],
        }
    print("Scenario F (Fault & Noise Matrix) done.", flush=True)
    return out


def scenario_g_ood_methods(seeds=(1, 2, 3, 4, 5)) -> Dict:
    """Scenario G: Compare Hybrid Energy+Veto vs Raw max g vs MSP vs Energy on BOTH OOD types!"""
    res = {k: {"all": [], "near": [], "far": []} for k in ["Hybrid_EnergyVeto", "Raw_MaxG", "Softmax_MSP", "Softmax_Energy", "Cosine_MaxAttr"]}
    for s in seeds:
        set_seed(s)
        b = make_neurocity_syn(n_train=4800, n_val=1200, n_test=2000, n_ood=1200, seed=s)
        m = HierarchicalMeshNet(
            b.input_dim, b.num_classes, b.num_cities, num_blocks=2, num_houses=3,
            feat_dim=28, latent_dim=16, house_hidden=28, router_type="nsar",
            num_attractors=2, num_repellers=4, gov_mode="full",
            use_health_gating=True, use_aux_free_bias=True, use_quarantine=False,
        )
        crit = NSARLoss(lam_sep=0.55, lam_ortho=0.25, lam_sparse=0.0, lam_bal=0.0)
        opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-4)
        ldr = DataLoader(b.train_ds, batch_size=128, shuffle=True)
        for _ in range(22):
            m.train()
            for bx, by, bc in ldr:
                opt.zero_grad()
                lg, rt = m(bx)
                loss, _ = crit(lg, by, rt, city_labels=bc, ortho_loss=m.ortho_loss())
                loss.backward(); opt.step()
        m.eval()
        te_x = b.test_ds.tensors[0]
        near_m = (b.ood_kind == 0)
        far_m = (b.ood_kind == 1)
        with torch.no_grad():
            id_lg, id_rt = m(te_x)
            ood_lg, ood_rt = m(b.ood_x)
            scorers = {
                "Hybrid_EnergyVeto": (m.router.hybrid_ood_score(id_rt, 1.0, 1.0).numpy(), m.router.hybrid_ood_score(ood_rt, 1.0, 1.0).numpy()),
                "Raw_MaxG": (id_rt.scores.max(-1).values.numpy(), ood_rt.scores.max(-1).values.numpy()),
                "Softmax_MSP": (compute_softmax_msp(id_lg), compute_softmax_msp(ood_lg)),
                "Softmax_Energy": (compute_softmax_energy(id_lg), compute_softmax_energy(ood_lg)),
                "Cosine_MaxAttr": (id_rt.attr_sim.max(-1).values.max(-1).values.numpy(), ood_rt.attr_sim.max(-1).values.max(-1).values.numpy()),
            }
            for k, (si, so) in scorers.items():
                res[k]["all"].append(compute_ood_metrics(si, so)["auroc"])
                res[k]["near"].append(compute_ood_metrics(si, so[near_m.numpy()])["auroc"])
                res[k]["far"].append(compute_ood_metrics(si, so[far_m.numpy()])["auroc"])
    out = {k: {sub: [float(np.mean(v)), float(np.std(v, ddof=1))] for sub, v in d.items()} for k, d in res.items()}
    print("Scenario G (OOD scoring ablation) done.")
    return out


def scenario_h_depth(seeds=(1, 2, 3, 4, 5)) -> Dict:
    """Scenario H: Hierarchy Depth (2-tier Flat MoE vs 3-tier City->House vs 4-tier City->Block->House)."""
    out = {}
    for name in ["Tier2_FlatMoE", "Tier3_CityHouse", "Tier4_CityBlockHouse"]:
        accs, ints, cdlrs, params_v = [], [], [], 0
        for s in seeds:
            set_seed(s)
            b = make_neurocity_syn(n_train=4800, n_val=1200, n_test=2000, n_ood=800, seed=s)
            if name == "Tier2_FlatMoE":
                m = FlatSparseMoENet(b.input_dim, b.num_classes, num_experts=18, top_k=4, feat_dim=28, latent_dim=16, expert_hidden=28, use_aux_free_bias=True)
                crit = NSARLoss(lam_sep=0.0, lam_ortho=0.0, lam_bal=0.0, lam_sparse=0.0)
            elif name == "Tier3_CityHouse":
                m = HierarchicalMeshNet(b.input_dim, b.num_classes, b.num_cities, num_blocks=1, num_houses=6, feat_dim=28, latent_dim=16, house_hidden=28, top_k_blocks=1, top_k_houses=4, router_type="nsar", gov_mode="full", use_quarantine=False)
                crit = NSARLoss(lam_sep=0.55, lam_ortho=0.25, lam_bal=0.0, lam_sparse=0.0)
            else:
                m = HierarchicalMeshNet(b.input_dim, b.num_classes, b.num_cities, num_blocks=2, num_houses=3, feat_dim=28, latent_dim=16, house_hidden=28, top_k_blocks=2, top_k_houses=2, router_type="nsar", gov_mode="full", use_quarantine=False)
                crit = NSARLoss(lam_sep=0.55, lam_ortho=0.25, lam_bal=0.0, lam_sparse=0.0)
            params_v = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-4)
            ldr = DataLoader(b.train_ds, batch_size=128, shuffle=True)
            for _ in range(22):
                m.train()
                for bx, by, bc in ldr:
                    opt.zero_grad()
                    lg, rt = m(bx)
                    ort = m.ortho_loss() if hasattr(m, "ortho_loss") else None
                    cl = bc if hasattr(m, "num_cities") else None
                    loss, _ = crit(lg, by, rt, city_labels=cl, ortho_loss=ort)
                    loss.backward(); opt.step()
            m.eval()
            te_x, te_y, te_c = b.test_ds.tensors
            im = b.test_interferer_mask
            with torch.no_grad():
                lg, rt = m(te_x)
                p = lg.argmax(-1)
                accs.append(float((p == te_y).float().mean()))
                ints.append(float((p[im] == te_y[im]).float().mean()))
                cdlrs.append(compute_cdlr(rt.weights[im], te_c[im]) if hasattr(m, "num_cities") else float("nan"))
        out[name] = {
            "params": params_v,
            "acc": [float(np.mean(accs)), float(np.std(accs, ddof=1))],
            "int_acc": [float(np.mean(ints)), float(np.std(ints, ddof=1))],
            "cdlr_int": None if any(np.isnan(v) for v in cdlrs) else [float(np.mean(cdlrs)), float(np.std(cdlrs, ddof=1))],
        }
    print("Scenario H (Hierarchy depth) done.")
    return out


def main():
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    payload = {
        "A_dim_router": scenario_a_dim_and_router(),
        "B_bank_sweep": scenario_b_bank_sweep(),
        "C_delta_gamma": scenario_c_delta_gamma_sweep(),
        "D_loss_ablation": scenario_d_loss_ablation(),
        "E_super_unit": scenario_e_super_unit_bottleneck(),
        "F_fault_noise": scenario_f_fault_and_noise_matrix(),
        "G_ood_methods": scenario_g_ood_methods(),
        "H_depth": scenario_h_depth(),
    }
    payload["elapsed_sec"] = float(time.time() - t0)
    with open("results/ablations_full.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"ALL 8 ABLATION SCENARIOS SAVED in {time.time() - t0:.1f}s -> results/ablations_full.json")


if __name__ == "__main__":
    main()
