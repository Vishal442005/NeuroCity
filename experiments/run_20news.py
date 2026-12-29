"""Real-World Compact Benchmark (~15 MB): 20 Newsgroups Hierarchical Routing.

Tests NeuroCity NSAR on REAL human text with a natural City->Block taxonomy:
- City 0 (comp): 5 computer sub-topics
- City 1 (rec):  4 recreation/sports sub-topics
- City 2 (sci):  4 science/engineering sub-topics
- City 3 (talk/soc/alt): 6 politics/religion sub-topics
- HELD-OUT OOD (`misc.forsale`): NEVER seen in training -> true zero-shot OOD!

Uses stripped headers/footers/quotes and a frozen TF-IDF -> SVD(96) representation
(no pretrained >100 MB LM checkpoint needed — strictly <= 15 MB total!).
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset

from neurocity import DenseMonolithicNet, HierarchicalMeshNet, NSARLoss
from neurocity.metrics import (
    compute_cdlr,
    compute_macro_and_worst_f1,
    compute_ood_metrics,
    compute_routing_purity,
    compute_softmax_energy,
    compute_softmax_msp,
    count_params,
)
from neurocity.stats import bootstrap_ci, holm_bonferroni, paired_comparison

torch.set_num_threads(1)

CITY_MAP = {
    "comp.graphics": 0, "comp.os.ms-windows.misc": 0, "comp.sys.ibm.pc.hardware": 0,
    "comp.sys.mac.hardware": 0, "comp.windows.x": 0,
    "rec.autos": 1, "rec.motorcycles": 1, "rec.sport.baseball": 1, "rec.sport.hockey": 1,
    "sci.crypt": 2, "sci.electronics": 2, "sci.med": 2, "sci.space": 2,
    "alt.atheism": 3, "soc.religion.christian": 3, "talk.politics.guns": 3,
    "talk.politics.mideast": 3, "talk.politics.misc": 3, "talk.religion.misc": 3,
}
OOD_CAT = "misc.forsale"


def load_20news_features(svd_dim: int = 96):
    tr = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    te = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))

    def filter_id_ood(ds):
        id_txt, id_y, id_c, ood_txt = [], [], [], []
        id_names = sorted(CITY_MAP.keys())
        y_map = {name: i for i, name in enumerate(id_names)}
        for txt, tgt in zip(ds.data, ds.target):
            name = ds.target_names[tgt]
            if name == OOD_CAT:
                ood_txt.append(txt)
            else:
                id_txt.append(txt)
                id_y.append(y_map[name])
                id_c.append(CITY_MAP[name])
        return id_txt, np.array(id_y, np.int64), np.array(id_c, np.int64), ood_txt

    tr_txt, tr_y, tr_c, _ = filter_id_ood(tr)
    te_txt, te_y, te_c, ood_txt = filter_id_ood(te)

    vec = TfidfVectorizer(max_features=12000, sublinear_tf=True, stop_words="english", min_df=2)
    X_tr_sp = vec.fit_transform(tr_txt)
    X_te_sp = vec.transform(te_txt)
    X_ood_sp = vec.transform(ood_txt)

    svd = TruncatedSVD(n_components=svd_dim, random_state=42)
    X_tr = svd.fit_transform(X_tr_sp).astype(np.float32)
    X_te = svd.transform(X_te_sp).astype(np.float32)
    X_ood = svd.transform(X_ood_sp).astype(np.float32)

    # Standardize per feature using train stats only
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr = (X_tr - mu) / sd
    X_te = (X_te - mu) / sd
    X_ood = (X_ood - mu) / sd

    # Stratified train/val split (85/15) for threshold calibration
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tr_y))
    n_val = int(0.15 * len(tr_y))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Linear probe baseline on raw SVD(96)
    lr = LogisticRegression(max_iter=400, C=0.5)
    lr.fit(X_tr[tr_idx], tr_y[tr_idx])
    raw_lin_acc = float(lr.score(X_te, te_y))

    return {
        "train": (torch.from_numpy(X_tr[tr_idx]), torch.from_numpy(tr_y[tr_idx]), torch.from_numpy(tr_c[tr_idx])),
        "val": (torch.from_numpy(X_tr[va_idx]), torch.from_numpy(tr_y[va_idx]), torch.from_numpy(tr_c[va_idx])),
        "test": (torch.from_numpy(X_te), torch.from_numpy(te_y), torch.from_numpy(te_c)),
        "ood": torch.from_numpy(X_ood),
        "input_dim": svd_dim,
        "num_classes": len(CITY_MAP),
        "num_cities": 4,
        "raw_linear_probe_acc": raw_lin_acc,
    }


def _train_eval_one(args):
    name, seed, data = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    d_in, n_cls, n_c = data["input_dim"], data["num_classes"], data["num_cities"]
    common = dict(
        input_dim=d_in, num_classes=n_cls, num_cities=n_c,
        num_blocks=2, num_houses=3, feat_dim=64, latent_dim=32, house_hidden=48,
        top_k_cities=1, top_k_blocks=2, top_k_houses=2,
    )
    if name == "NSAR_Full":
        model = HierarchicalMeshNet(**common, router_type="nsar", num_attractors=2, num_repellers=4, gov_mode="full", use_health_gating=True, use_aux_free_bias=True, use_quarantine=True)
        lcfg = dict(lam_sep=0.5, lam_ortho=0.2, lam_sparse=0.0, lam_bal=0.0)
    elif name == "B7_LinearDual":
        model = HierarchicalMeshNet(**common, router_type="linear_dual", gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=False)
        lcfg = dict(lam_sep=0.5, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0)
    elif name == "B6_CosineOnly":
        model = HierarchicalMeshNet(**common, router_type="cosine", gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=False)
        lcfg = dict(lam_sep=0.5, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0)
    elif name == "B4_HMoE_Softmax":
        model = HierarchicalMeshNet(**common, router_type="softmax", gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=False)
        lcfg = dict(lam_sep=0.5, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.05)
    elif name == "B1_Dense":
        model = DenseMonolithicNet(input_dim=d_in, num_classes=n_cls, feat_dim=64, latent_dim=32, hidden_dim=196, depth=3)
        lcfg = dict(lam_sep=0.0, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0)
    else:
        raise ValueError(name)

    crit = NSARLoss(**lcfg, margin=1.0, quiet_weight=0.4)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-3)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_ds = TensorDataset(*data["train"])
    loader = DataLoader(tr_ds, batch_size=128, shuffle=True)
    va_x, va_y, va_c = data["val"]
    te_x, te_y, te_c = data["test"]

    if hasattr(getattr(model, "router", None), "use_quarantine"):
        model.router.use_quarantine = False

    best_val, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for bx, by, bc in loader:
            opt.zero_grad()
            lg, rt = model(bx)
            ort = model.ortho_loss() if hasattr(model, "ortho_loss") else None
            loss, _ = crit(lg, by, rt, city_labels=bc if hasattr(model, "num_cities") else None, ortho_loss=ort)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl, _ = model(va_x)
            va = float((vl.argmax(dim=-1) == va_y).float().mean().item())
            if va > best_val:
                best_val = va
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    # Calibrate quarantine on val set (5% ID FPR)
    if name == "NSAR_Full":
        model.router.use_quarantine = True
        with torch.no_grad():
            _, vrt = model(va_x)
            model.router.quarantine_tau.fill_(torch.quantile(vrt.scores.max(dim=-1).values, 0.05).item())

    orig_q = getattr(getattr(model, "router", None), "use_quarantine", False)
    if hasattr(getattr(model, "router", None), "use_quarantine"):
        model.router.use_quarantine = False

    with torch.no_grad():
        lg, rt = model(te_x)
        preds = lg.argmax(dim=-1)
        acc = float((preds == te_y).float().mean().item())
        macro_f1, worst_f1 = compute_macro_and_worst_f1(preds.numpy(), te_y.numpy())

        is_routed = hasattr(model, "num_cities")
        if is_routed:
            cdlr = compute_cdlr(rt.weights, te_c)
            purity, nmi = compute_routing_purity(rt.mask, te_c)
            city_acc = float((rt.mask.float().argmax(dim=-1) == te_c).float().mean().item())
        else:
            cdlr = purity = nmi = city_acc = float("nan")

        if hasattr(getattr(model, "router", None), "use_quarantine"):
            model.router.use_quarantine = orig_q

        ood_lg, ood_rt = model(data["ood"])
        msp_ood = compute_ood_metrics(compute_softmax_msp(lg), compute_softmax_msp(ood_lg))
        eng_ood = compute_ood_metrics(compute_softmax_energy(lg), compute_softmax_energy(ood_lg))
        if is_routed:
            raw_ood = compute_ood_metrics(
                rt.scores.max(dim=-1).values.numpy(),
                ood_rt.scores.max(dim=-1).values.numpy(),
            )
            q_ood = float(ood_rt.quarantined.float().mean().item())
        else:
            raw_ood = {"auroc": float("nan"), "fpr95": float("nan")}
            q_ood = 0.0

        # Real-text fault tolerance: House 100x spike & 33% House drop
        fault_h33 = fault_spk = float("nan")
        if is_routed:
            if hasattr(model.router, "use_quarantine"):
                model.router.use_quarantine = False
            f_h1 = {"cities": {i: {"drop_house_masks": {j: torch.tensor([True, False, False]) for j in range(2)}} for i in range(4)}}
            f_sp = {"cities": {i: {"spike_houses": {0: (0, 100.0)}} for i in range(4)}}
            fault_h33 = float((model(te_x, fault_cfg=f_h1)[0].argmax(dim=-1) == te_y).float().mean().item())
            fault_spk = float((model(te_x, fault_cfg=f_sp)[0].argmax(dim=-1) == te_y).float().mean().item())

    return name, seed, {
        "params": count_params(model),
        "acc": acc,
        "macro_f1": macro_f1,
        "worst_f1": worst_f1,
        "city_acc": city_acc,
        "cdlr": cdlr,
        "purity": purity,
        "nmi": nmi,
        "ood_raw_auroc": raw_ood["auroc"],
        "ood_raw_fpr95": raw_ood["fpr95"],
        "ood_msp_auroc": msp_ood["auroc"],
        "ood_eng_auroc": eng_ood["auroc"],
        "q_ood_rate": q_ood,
        "fault_h33": fault_h33,
        "fault_spk100": fault_spk,
    }


def main():
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    data = load_20news_features(svd_dim=96)
    print(f"20 Newsgroups loaded | train={len(data['train'][1])} val={len(data['val'][1])} test={len(data['test'][1])} ood={len(data['ood'])} | raw SVD linear probe={data['raw_linear_probe_acc']*100:.2f}%")

    models = ["NSAR_Full", "B7_LinearDual", "B6_CosineOnly", "B4_HMoE_Softmax", "B1_Dense"]
    seeds = [11, 22, 33, 44, 55]
    all_res: Dict[str, List[Dict]] = {m: [] for m in models}

    # Run in parallel across CPU cores for fast completion
    tasks = [(m, s, data) for m in models for s in seeds]
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        for name, seed, met in ex.map(_train_eval_one, tasks):
            all_res[name].append(met)

    for m in models:
        r = all_res[m]
        c_str = f"{np.mean([x['city_acc'] for x in r])*100:5.2f}%" if not np.isnan(r[0]["city_acc"]) else "  N/A "
        d_str = f"{np.mean([x['cdlr'] for x in r])*100:5.2f}%" if not np.isnan(r[0]["cdlr"]) else "  N/A "
        o_raw = f"{np.mean([x['ood_raw_auroc'] for x in r]):.3f}" if not np.isnan(r[0]["ood_raw_auroc"]) else " N/A "
        print(
            f"{m:16s} | P={r[0]['params']:6d} | Acc={np.mean([x['acc'] for x in r])*100:5.2f}±{np.std([x['acc'] for x in r])*100:.2f}% "
            f"| F1={np.mean([x['macro_f1'] for x in r])*100:5.2f}% | CityAcc={c_str} | CDLR={d_str} "
            f"| OOD_raw={o_raw} | OOD_MSP={np.mean([x['ood_msp_auroc'] for x in r]):.3f} "
            f"| OOD_Eng={np.mean([x['ood_eng_auroc'] for x in r]):.3f} | q_OOD={np.mean([x['q_ood_rate'] for x in r])*100:4.1f}%"
        )

    # Stats vs NSAR_Full
    stats = {}
    nsar_raw_ood = [x["ood_raw_auroc"] for x in all_res["NSAR_Full"]]
    nsar_city = [x["city_acc"] for x in all_res["NSAR_Full"]]
    raw_p = {}
    for m in ["B7_LinearDual", "B6_CosineOnly", "B4_HMoE_Softmax"]:
        stats[f"city_acc_vs_{m}"] = paired_comparison(nsar_city, [x["city_acc"] for x in all_res[m]])
        stats[f"ood_raw_vs_{m}"] = paired_comparison(nsar_raw_ood, [x["ood_raw_auroc"] for x in all_res[m]])
        raw_p[m] = stats[f"ood_raw_vs_{m}"]["t_pval"]
    stats["holm_ood_raw"] = holm_bonferroni(raw_p)

    agg = {}
    for m, runs in all_res.items():
        agg[m] = {}
        for k in runs[0].keys():
            vals = [float(x[k]) for x in runs]
            if any(np.isnan(v) for v in vals):
                agg[m][k] = {"mean": None, "sd": None, "ci95": None}
            else:
                mu, lo, hi = bootstrap_ci(vals)
                agg[m][k] = {"mean": mu, "sd": float(np.std(vals, ddof=1)), "ci95": [lo, hi]}

    payload = {
        "dataset": "20 Newsgroups (~15MB, headers/footers/quotes stripped, misc.forsale=OOD)",
        "raw_linear_probe_acc": data["raw_linear_probe_acc"],
        "elapsed_sec": float(time.time() - t0),
        "raw": all_res,
        "summary": agg,
        "stats": stats,
    }
    with open("results/news20_results.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"DONE! Saved results/news20_results.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
