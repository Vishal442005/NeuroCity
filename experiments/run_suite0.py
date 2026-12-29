"""Suite 0 (NeuroCity-Syn v3) + Isolated Sphere Theorem 1 Benchmark.

Parallelized safely across CPU cores with OMP_NUM_THREADS=1 per worker.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

from neurocity import (
    CosineAttractorRouter,
    DenseMonolithicNet,
    FlatSparseMoENet,
    HierarchicalMeshNet,
    LinearDualPrototypeRouter,
    NSARLoss,
    NSARRouter,
    SoftMoENet,
    SoftmaxRouter,
)
from neurocity.datasets import make_convex_blends, make_neurocity_syn, make_sphere_trojan_dataset
from neurocity.metrics import (
    compute_cdlr,
    compute_ece,
    compute_load_cv,
    compute_macro_and_worst_f1,
    compute_ood_metrics,
    compute_routing_purity,
    compute_softmax_energy,
    compute_softmax_msp,
    count_params,
    profile_latency,
)
from neurocity.stats import bootstrap_ci, holm_bonferroni, paired_comparison

torch.set_num_threads(1)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def run_isolated_sphere_theorem1(seeds=(11, 22, 33, 44, 55)) -> Dict:
    """Encoder-FREE proof of Theorem 1 on unit sphere S^3 with Trojan pockets."""
    results = {k: {"all_acc": [], "trojan_acc": [], "clean_acc": [], "cdlr_trojan": []}
               for k in ["NSAR", "NSAR_ReLU", "B7_LinearDual", "B6_CosineOnly", "Softmax_Linear"]}

    for s in seeds:
        set_seed(s)
        X_tr, C_tr, T_tr = make_sphere_trojan_dataset(n=3000, dim=4, seed=s)
        X_te, C_te, T_te = make_sphere_trojan_dataset(n=1500, dim=4, seed=s + 1000)

        routers = {
            "NSAR": NSARRouter(4, 2, num_attractors=1, num_repellers=2, init_alpha=2.5, init_beta=5.0, init_delta=0.65, gamma=18.0, use_quarantine=False, use_aux_free_bias=False),
            "NSAR_ReLU": NSARRouter(4, 2, num_attractors=1, num_repellers=2, init_alpha=2.5, init_beta=5.0, init_delta=0.65, use_hard_relu=True, use_quarantine=False, use_aux_free_bias=False),
            "B7_LinearDual": LinearDualPrototypeRouter(4, 2, init_alpha=2.5, init_beta=2.5),
            "B6_CosineOnly": CosineAttractorRouter(4, 2, init_alpha=2.5),
            "Softmax_Linear": SoftmaxRouter(4, 2),
        }

        for name, router in routers.items():
            opt = torch.optim.Adam(router.parameters(), lr=0.04)
            for _ in range(180):
                router.train()
                opt.zero_grad()
                out = router(X_tr)
                loss = F.cross_entropy(out.scores, C_tr)
                if hasattr(router, "orthogonality_loss"):
                    loss = loss + 0.05 * router.orthogonality_loss()
                loss.backward()
                opt.step()

            router.eval()
            with torch.no_grad():
                out = router(X_te)
                preds = out.scores.argmax(dim=-1)
                all_acc = float((preds == C_te).float().mean().item())
                tr_acc = float((preds[T_te] == C_te[T_te]).float().mean().item())
                cl_acc = float((preds[~T_te] == C_te[~T_te]).float().mean().item())
                # Soft probability leakage on Trojan pockets
                probs = F.softmax(out.scores, dim=-1)
                cdlr_tr = compute_cdlr(probs[T_te], C_te[T_te])
            results[name]["all_acc"].append(all_acc)
            results[name]["trojan_acc"].append(tr_acc)
            results[name]["clean_acc"].append(cl_acc)
            results[name]["cdlr_trojan"].append(cdlr_tr)

    summary = {}
    print("\n=== ISOLATED SPHERE S^3 THEOREM 1 VERIFICATION (NO ENCODER!) ===")
    for name, d in results.items():
        summary[name] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in d.items()}
        print(
            f"{name:15s} | All={summary[name]['all_acc']['mean']*100:5.1f}% "
            f"| Clean={summary[name]['clean_acc']['mean']*100:5.1f}% "
            f"| TROJAN={summary[name]['trojan_acc']['mean']*100:5.1f}%±{summary[name]['trojan_acc']['sd']*100:.1f}% "
            f"| CDLR_Trojan={summary[name]['cdlr_trojan']['mean']*100:5.1f}%"
        )
    return {"raw": results, "summary": summary}


def build_model(name: str, input_dim: int, num_classes: int, num_cities: int) -> Tuple[nn.Module, Dict]:
    common = dict(
        input_dim=input_dim,
        num_classes=num_classes,
        num_cities=num_cities,
        num_blocks=2,
        num_houses=3,
        feat_dim=32,
        latent_dim=16,
        house_hidden=32,
        top_k_cities=1,
        top_k_blocks=2,
        top_k_houses=2,
    )
    if name == "NSAR_Full":
        return (
            HierarchicalMeshNet(**common, router_type="nsar", num_attractors=2, num_repellers=4, gov_mode="full", use_health_gating=True, use_aux_free_bias=True, use_quarantine=True),
            dict(lam_sep=0.55, lam_ortho=0.25, lam_sparse=0.0, lam_bal=0.0),
        )
    if name == "A1_NSAR_ReLU":
        return (
            HierarchicalMeshNet(**common, router_type="nsar_relu", num_attractors=2, num_repellers=4, gov_mode="full", use_health_gating=True, use_aux_free_bias=True, use_quarantine=True),
            dict(lam_sep=0.55, lam_ortho=0.25, lam_sparse=0.0, lam_bal=0.0),
        )
    if name == "A2_NoOrtho":
        return (
            HierarchicalMeshNet(**common, router_type="nsar", num_attractors=2, num_repellers=4, gov_mode="full", use_health_gating=True, use_aux_free_bias=True, use_quarantine=True),
            dict(lam_sep=0.55, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0),
        )
    if name == "A4_AvgPool":
        return (
            HierarchicalMeshNet(**common, router_type="nsar", num_attractors=2, num_repellers=4, gov_mode="avg_pool", use_health_gating=False, use_aux_free_bias=True, use_quarantine=True),
            dict(lam_sep=0.55, lam_ortho=0.25, lam_sparse=0.0, lam_bal=0.0),
        )
    if name == "A5_AuxLoss":
        return (
            HierarchicalMeshNet(**common, router_type="nsar", num_attractors=2, num_repellers=4, gov_mode="full", use_health_gating=True, use_aux_free_bias=False, use_quarantine=True),
            dict(lam_sep=0.55, lam_ortho=0.25, lam_sparse=0.0, lam_bal=0.05),
        )
    if name == "NSAR_NoHealth":
        return (
            HierarchicalMeshNet(**common, router_type="nsar", num_attractors=2, num_repellers=4, gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=True),
            dict(lam_sep=0.55, lam_ortho=0.25, lam_sparse=0.0, lam_bal=0.0),
        )
    if name == "B7_LinearDual":
        return (
            HierarchicalMeshNet(**common, router_type="linear_dual", gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=False),
            dict(lam_sep=0.55, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0),
        )
    if name == "B6_CosineOnly":
        return (
            HierarchicalMeshNet(**common, router_type="cosine", gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=False),
            dict(lam_sep=0.55, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0),
        )
    if name == "B4_HMoE_Softmax":
        return (
            HierarchicalMeshNet(**common, router_type="softmax", gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=False),
            dict(lam_sep=0.55, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.05),
        )
    if name == "B3_FlatMoE":
        return (
            FlatSparseMoENet(input_dim=input_dim, num_classes=num_classes, num_experts=18, top_k=4, feat_dim=32, latent_dim=16, expert_hidden=32, use_aux_free_bias=False),
            dict(lam_sep=0.0, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.05),
        )
    if name == "B8_AuxFreeFlatMoE":
        return (
            FlatSparseMoENet(input_dim=input_dim, num_classes=num_classes, num_experts=18, top_k=4, feat_dim=32, latent_dim=16, expert_hidden=32, use_aux_free_bias=True),
            dict(lam_sep=0.0, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0),
        )
    if name == "B5_SoftMoE":
        return (
            SoftMoENet(input_dim=input_dim, num_classes=num_classes, num_experts=16, feat_dim=32, latent_dim=16, expert_hidden=32),
            dict(lam_sep=0.0, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0),
        )
    if name == "B1_Dense":
        return (
            DenseMonolithicNet(input_dim=input_dim, num_classes=num_classes, feat_dim=32, latent_dim=16, hidden_dim=136, depth=3),
            dict(lam_sep=0.0, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0),
        )
    raise ValueError(name)


def calibrate_quarantine_tau(model: nn.Module, val_x: torch.Tensor, target_fpr: float = 0.02) -> None:
    if not hasattr(model, "router") or not hasattr(model.router, "quarantine_tau"):
        return
    model.eval()
    with torch.no_grad():
        _, route = model(val_x)
        tau = torch.quantile(route.scores.max(dim=-1).values, target_fpr)
        model.router.quarantine_tau.fill_(tau.item())


def evaluate_model(model: nn.Module, bundle) -> Dict[str, float]:
    model.eval()
    te_x, te_y, te_c = bundle.test_ds.tensors
    int_mask = bundle.test_interferer_mask

    orig_q = getattr(getattr(model, "router", None), "use_quarantine", False)
    if hasattr(getattr(model, "router", None), "use_quarantine"):
        model.router.use_quarantine = False

    with torch.no_grad():
        logits, route = model(te_x)
        preds = logits.argmax(dim=-1)
        acc = float((preds == te_y).float().mean().item())
        macro_f1, worst_f1 = compute_macro_and_worst_f1(preds.numpy(), te_y.numpy())
        ece = compute_ece(logits, te_y)
        int_acc = float((preds[int_mask] == te_y[int_mask]).float().mean().item())
        clean_acc = float((preds[~int_mask] == te_y[~int_mask]).float().mean().item())

        is_city_routed = hasattr(model, "num_cities")
        if is_city_routed:
            cdlr_all = compute_cdlr(route.weights, te_c)
            cdlr_int = compute_cdlr(route.weights[int_mask], te_c[int_mask])
            cdlr_clean = compute_cdlr(route.weights[~int_mask], te_c[~int_mask])
            purity, nmi = compute_routing_purity(route.mask, te_c)
            load_cv = compute_load_cv(route.mask)
        else:
            cdlr_all = cdlr_int = cdlr_clean = float("nan")
            purity = nmi = float("nan")
            load_cv = compute_load_cv(route.mask) if route.mask.size(1) > 1 else 0.0

        if hasattr(getattr(model, "router", None), "use_quarantine"):
            model.router.use_quarantine = orig_q

        # Zero-shot OOD
        ood_logits, ood_route = model(bundle.ood_x)
        msp_ood = compute_ood_metrics(compute_softmax_msp(logits), compute_softmax_msp(ood_logits))
        eng_ood = compute_ood_metrics(compute_softmax_energy(logits), compute_softmax_energy(ood_logits))

        if is_city_routed:
            id_q = route.scores.max(dim=-1).values.numpy()
            ood_q = ood_route.scores.max(dim=-1).values.numpy()
            nsar_ood = compute_ood_metrics(id_q, ood_q)
            q_rate_ood = float(ood_route.quarantined.float().mean().item())
            q_rate_id = float(route.quarantined.float().mean().item()) if hasattr(model.router, "quarantine_tau") else 0.0
        else:
            nsar_ood = {"auroc": float("nan"), "aupr": float("nan"), "fpr95": float("nan")}
            q_rate_ood = q_rate_id = 0.0

        # Fault tolerance stress tests (H4)
        fault_accs = {}
        if is_city_routed:
            f_h1 = {"cities": {i: {"drop_house_masks": {j: torch.tensor([True, False, False]) for j in range(2)}} for i in range(3)}}
            f_h2 = {"cities": {i: {"drop_house_masks": {j: torch.tensor([True, True, False]) for j in range(2)}} for i in range(3)}}
            f_b1 = {"cities": {i: {"drop_blocks": {0}} for i in range(3)}}
            f_sp = {"cities": {i: {"spike_houses": {0: (0, 100.0)}} for i in range(3)}}
            if hasattr(model.router, "use_quarantine"):
                model.router.use_quarantine = False
            for f_name, f_cfg in [("house_drop_33", f_h1), ("house_drop_67", f_h2), ("block_drop_50", f_b1), ("house_spike_100x", f_sp)]:
                fl, _ = model(te_x, fault_cfg=f_cfg)
                fault_accs[f_name] = float((fl.argmax(dim=-1) == te_y).float().mean().item())
            if hasattr(model.router, "use_quarantine"):
                model.router.use_quarantine = orig_q

        eff_rank = model.router.effective_repeller_rank() if hasattr(getattr(model, "router", None), "effective_repeller_rank") else float("nan")

    # Anti-cheating E_S frozen linear probe
    tr_x, tr_y, _ = bundle.train_ds.tensors
    with torch.no_grad():
        su_tr = model.super_unit(tr_x)[0].numpy()
        su_te = model.super_unit(te_x)[0].numpy()
    clf = LogisticRegression(max_iter=200)
    clf.fit(su_tr[:2500], tr_y.numpy()[:2500])
    su_probe_acc = float(clf.score(su_te, te_y.numpy()))

    su_ratio = model.super_unit_param_ratio() if hasattr(model, "super_unit_param_ratio") else (
        sum(p.numel() for p in model.super_unit.parameters()) / max(1, count_params(model))
    )

    return {
        "params": count_params(model),
        "su_param_ratio": su_ratio,
        "su_probe_acc": su_probe_acc,
        "acc": acc,
        "clean_acc": clean_acc,
        "int_acc": int_acc,
        "macro_f1": macro_f1,
        "worst_f1": worst_f1,
        "ece": ece,
        "cdlr_all": cdlr_all,
        "cdlr_int": cdlr_int,
        "cdlr_clean": cdlr_clean,
        "purity": purity,
        "nmi": nmi,
        "load_cv": load_cv,
        "eff_rep_rank": eff_rank,
        "ood_nsar_auroc": nsar_ood["auroc"],
        "ood_nsar_fpr95": nsar_ood["fpr95"],
        "ood_msp_auroc": msp_ood["auroc"],
        "ood_msp_fpr95": msp_ood["fpr95"],
        "ood_eng_auroc": eng_ood["auroc"],
        "ood_eng_fpr95": eng_ood["fpr95"],
        "q_rate_ood": q_rate_ood,
        "q_rate_id": q_rate_id,
        **{f"fault_{k}": v for k, v in fault_accs.items()},
    }


def _worker_train(args):
    name, seed, epochs = args
    torch.set_num_threads(1)
    set_seed(seed)
    bundle = make_neurocity_syn(seed=seed)
    model, loss_cfg = build_model(name, bundle.input_dim, bundle.num_classes, bundle.num_cities)
    criterion = NSARLoss(**loss_cfg, margin=1.0, quiet_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loader = DataLoader(bundle.train_ds, batch_size=128, shuffle=True)
    va_x = bundle.val_ds.tensors[0]

    if hasattr(getattr(model, "router", None), "use_quarantine"):
        model.router.use_quarantine = False

    for _ in range(epochs):
        model.train()
        for bx, by, bc in loader:
            optimizer.zero_grad()
            logits, route = model(bx)
            ortho = model.ortho_loss() if hasattr(model, "ortho_loss") else None
            city_lbl = bc if hasattr(model, "num_cities") else None
            loss, _ = criterion(logits, by, route, city_labels=city_lbl, ortho_loss=ortho)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

    if name in ("NSAR_Full", "A1_NSAR_ReLU", "A2_NoOrtho", "A4_AvgPool", "A5_AuxLoss", "NSAR_NoHealth"):
        model.router.use_quarantine = True
        calibrate_quarantine_tau(model, va_x, target_fpr=0.02)

    met = evaluate_model(model, bundle)
    return name, seed, met


def run_all():
    os.makedirs("results", exist_ok=True)
    t_start = time.time()
    seeds = [11, 22, 33, 44, 55]
    epochs = 26

    # 1. Encoder-free isolated Theorem 1 proof on S^3
    sphere_res = run_isolated_sphere_theorem1(seeds=seeds)

    # 2. Full 4-Tier Mesh Benchmark (parallel across 5 workers!)
    models = [
        "NSAR_Full",
        "A1_NSAR_ReLU",
        "A2_NoOrtho",
        "A4_AvgPool",
        "A5_AuxLoss",
        "NSAR_NoHealth",
        "B7_LinearDual",
        "B6_CosineOnly",
        "B4_HMoE_Softmax",
        "B8_AuxFreeFlatMoE",
        "B3_FlatMoE",
        "B5_SoftMoE",
        "B1_Dense",
    ]
    tasks = [(m, s, epochs) for m in models for s in seeds]
    all_results: Dict[str, List[Dict[str, float]]] = {m: [] for m in models}

    print(f"\n=== SUITE 0: NEUROCITY-SYN v3 (13 models x {len(seeds)} seeds, parallel CPU) ===")
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        for name, seed, met in ex.map(_worker_train, tasks):
            all_results[name].append(met)

    for m_name in models:
        runs = all_results[m_name]
        accs = [r["acc"] for r in runs]
        cdlrs = [r["cdlr_int"] for r in runs if not np.isnan(r["cdlr_int"])]
        oods = [r["ood_nsar_auroc"] for r in runs if not np.isnan(r["ood_nsar_auroc"])]
        c_str = f"{np.mean(cdlrs)*100:5.1f}±{np.std(cdlrs)*100:.1f}%" if cdlrs else "    N/A    "
        o_str = f"{np.mean(oods):.3f}" if oods else " N/A "
        print(
            f"{m_name:18s} | P={runs[0]['params']:6d} | Acc={np.mean(accs)*100:5.2f}±{np.std(accs)*100:.2f}% "
            f"| Int={np.mean([r['int_acc'] for r in runs])*100:5.2f}% | CDLR_int={c_str} "
            f"| OOD={o_str} | SU_prb={np.mean([r['su_probe_acc'] for r in runs])*100:4.1f}% "
            f"| Spk100={np.mean([r.get('fault_house_spike_100x', np.nan) for r in runs])*100:4.1f}%"
        )

    # 3. Statistical significance tests vs NSAR_Full
    stat_summary = {}
    nsar_int_acc = [r["int_acc"] for r in all_results["NSAR_Full"]]
    nsar_cdlr = [r["cdlr_int"] for r in all_results["NSAR_Full"]]
    raw_p_int, raw_p_cdlr = {}, {}
    for m_name in ["B7_LinearDual", "B6_CosineOnly", "B4_HMoE_Softmax", "B3_FlatMoE", "B8_AuxFreeFlatMoE", "B5_SoftMoE", "B1_Dense"]:
        comp_int = paired_comparison(nsar_int_acc, [r["int_acc"] for r in all_results[m_name]])
        stat_summary[f"int_acc_vs_{m_name}"] = comp_int
        raw_p_int[m_name] = comp_int["t_pval"]
        if m_name in ("B7_LinearDual", "B6_CosineOnly", "B4_HMoE_Softmax"):
            comp_c = paired_comparison(nsar_cdlr, [r["cdlr_int"] for r in all_results[m_name]])
            stat_summary[f"cdlr_int_vs_{m_name}"] = comp_c
            raw_p_cdlr[m_name] = comp_c["t_pval"]
    stat_summary["holm_int_acc"] = holm_bonferroni(raw_p_int)
    stat_summary["holm_cdlr_int"] = holm_bonferroni(raw_p_cdlr)

    # 4. Train single representative seed for S3 blends & H5 true sparse latency profiling
    bundle = make_neurocity_syn(seed=seeds[0])
    rep_models = {}
    for name in ["NSAR_Full", "B7_LinearDual", "B4_HMoE_Softmax", "B1_Dense"]:
        set_seed(seeds[0])
        m, lcfg = build_model(name, bundle.input_dim, bundle.num_classes, bundle.num_cities)
        crit = NSARLoss(**lcfg, margin=1.0, quiet_weight=0.5)
        opt = torch.optim.AdamW(m.parameters(), lr=3.5e-3, weight_decay=1e-4)
        ldr = DataLoader(bundle.train_ds, batch_size=128, shuffle=True)
        if hasattr(getattr(m, "router", None), "use_quarantine"):
            m.router.use_quarantine = False
        for _ in range(epochs):
            m.train()
            for bx, by, bc in ldr:
                opt.zero_grad()
                lg, rt = m(bx)
                ort = m.ortho_loss() if hasattr(m, "ortho_loss") else None
                loss, _ = crit(lg, by, rt, city_labels=bc if hasattr(m, "num_cities") else None, ortho_loss=ort)
                loss.backward()
                opt.step()
        if name == "NSAR_Full":
            m.router.use_quarantine = True
            calibrate_quarantine_tau(m, bundle.val_ds.tensors[0], target_fpr=0.02)
        rep_models[name] = m

    blends = make_convex_blends(bundle.test_ds.tensors[0], bundle.test_ds.tensors[2])
    blend_curves = {}
    for m_name in ["NSAR_Full", "B7_LinearDual", "B4_HMoE_Softmax"]:
        m = rep_models[m_name]
        m.eval()
        curve = {}
        with torch.no_grad():
            for lam, bx in blends.items():
                _, r = m(bx)
                curve[str(lam)] = {
                    "w_city0": float(r.weights[:, 0].mean().item()),
                    "w_city1": float(r.weights[:, 1].mean().item()),
                    "quarantine_rate": float(r.quarantined.float().mean().item()),
                }
        blend_curves[m_name] = curve

    latency = {}
    for bs in [1, 8, 32, 128]:
        sx = torch.randn(bs, bundle.input_dim)
        latency[str(bs)] = {
            "nsar_sparse": profile_latency(rep_models["NSAR_Full"], sx, sparse_dispatch=True),
            "nsar_dense": profile_latency(rep_models["NSAR_Full"], sx, sparse_dispatch=False),
            "b1_dense": profile_latency(rep_models["B1_Dense"], sx, sparse_dispatch=False),
        }

    # Aggregate with 95% bootstrap CIs
    agg = {}
    for m_name, runs in all_results.items():
        agg[m_name] = {}
        for k in runs[0].keys():
            vals = [float(r[k]) for r in runs]
            if any(np.isnan(v) for v in vals):
                agg[m_name][k] = {"mean": None, "sd": None, "ci95": None}
            else:
                mean, lo, hi = bootstrap_ci(vals)
                agg[m_name][k] = {"mean": mean, "sd": float(np.std(vals, ddof=1)), "ci95": [lo, hi]}

    payload = {
        "seeds": seeds,
        "elapsed_sec": float(time.time() - t_start),
        "sphere_theorem1": sphere_res,
        "raw": all_results,
        "summary": agg,
        "stats": stat_summary,
        "blends": blend_curves,
        "latency": latency,
    }
    with open("results/suite0_results.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nDONE! Saved results/suite0_results.json in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_all()
