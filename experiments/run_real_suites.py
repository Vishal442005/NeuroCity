"""Real-World Multi-Domain Benchmark Suites (ALL strictly <= 100 MB/dataset!).

1. CLINC150 (2.50 MB): 10 Domains (Cities) x 15 intents = 150 classes + official OOS/OOD!
2. UCI HAR (61.01 MB): Official 21/9 subject-disjoint smartphone IMU + noise/fault stress!
3. MHEALTH (~72 MB): Real synchronous chest ECG + ankle/wrist IMU, subject-disjoint split
   + REAL physical sensor-disconnect stress test!
4. NeuroCity-4C (Unified Cross-Domain Mesh): ONE single 4-City mesh routing real
   Vision (Fashion-MNIST) + Text (CLINC150) + IMU (UCI HAR) + Biosignal (MHEALTH),
   with real held-out OOD probes (KMNIST + CLINC150-OOS)!
"""

from __future__ import annotations

import gzip
import io
import json
import os
import struct
import time
import zipfile
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset

from neurocity import DenseMonolithicNet, HierarchicalMeshNet, NSARLoss
from neurocity.metrics import (
    compute_cdlr,
    compute_load_cv,
    compute_macro_and_worst_f1,
    compute_ood_metrics,
    compute_routing_purity,
    compute_softmax_energy,
    compute_softmax_msp,
    count_params,
)
from neurocity.stats import bootstrap_ci, holm_bonferroni, paired_comparison

torch.set_num_threads(1)


def set_seed(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


# ============================================================
# Dataset Loaders (all strictly <= 100 MB zip/file)
# ============================================================

def load_clinc150(svd_dim: int = 96):
    with open("data/clinc150.json") as f:
        raw = json.load(f)

    intents = sorted({lbl for _, lbl in raw["train"]})
    intent_to_y = {it: i for i, it in enumerate(intents)}

    tr_txt = [t for t, _ in raw["train"]]
    tr_y = np.array([intent_to_y[l] for _, l in raw["train"]], np.int64)

    va_txt = [t for t, _ in raw["val"]]
    va_y = np.array([intent_to_y[l] for _, l in raw["val"]], np.int64)

    te_txt = [t for t, _ in raw["test"]]
    te_y = np.array([intent_to_y[l] for _, l in raw["test"]], np.int64)

    ood_txt = [t for t, _ in raw["oos_test"]]

    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
    X_tr = vec.fit_transform(tr_txt)
    X_va = vec.transform(va_txt)
    X_te = vec.transform(te_txt)
    X_ood = vec.transform(ood_txt)

    svd = TruncatedSVD(n_components=svd_dim, random_state=42)
    Z_tr = svd.fit_transform(X_tr).astype(np.float32)
    Z_va = svd.transform(X_va).astype(np.float32)
    Z_te = svd.transform(X_te).astype(np.float32)
    Z_ood = svd.transform(X_ood).astype(np.float32)

    # Derive 10 semantic Cities strictly from TRAINING intent centroids (zero test leakage!)
    from sklearn.cluster import KMeans
    centroids = np.stack([Z_tr[tr_y == i].mean(0) for i in range(len(intents))])
    km = KMeans(n_clusters=10, random_state=42, n_init=10).fit(centroids)
    y_to_city = km.labels_.astype(np.int64)
    tr_c = y_to_city[tr_y]
    va_c = y_to_city[va_y]
    te_c = y_to_city[te_y]

    mu = Z_tr.mean(0, keepdims=True)
    sd = Z_tr.std(0, keepdims=True) + 1e-6
    return {
        "train": ((Z_tr - mu) / sd, tr_y, tr_c),
        "val": ((Z_va - mu) / sd, va_y, va_c),
        "test": ((Z_te - mu) / sd, te_y, te_c),
        "ood": (Z_ood - mu) / sd,
        "input_dim": svd_dim,
        "num_classes": len(intents),
        "num_cities": 10,
    }


def load_uci_har(pca_dim: int = 96):
    # Inner zip inside UCI wrapper zip!
    with zipfile.ZipFile("data/uci_har.zip") as outer:
        inner_name = [n for n in outer.namelist() if n.endswith(".zip")][0]
        inner_bytes = io.BytesIO(outer.read(inner_name))
    with zipfile.ZipFile(inner_bytes) as z:
        def read_arr(path):
            return np.loadtxt(io.BytesIO(z.read(path)), dtype=np.float32)
        X_tr = read_arr("UCI HAR Dataset/train/X_train.txt")
        y_tr = read_arr("UCI HAR Dataset/train/y_train.txt").astype(np.int64) - 1
        X_te = read_arr("UCI HAR Dataset/test/X_test.txt")
        y_te = read_arr("UCI HAR Dataset/test/y_test.txt").astype(np.int64) - 1
        subj_tr = read_arr("UCI HAR Dataset/train/subject_train.txt").astype(np.int64)

    # Subject-disjoint val split (4 of 21 train subjects!)
    val_subjs = set(np.unique(subj_tr)[-4:])
    va_mask = np.isin(subj_tr, list(val_subjs))
    tr_mask = ~va_mask

    # Group 6 activities into 2 natural Cities: Locomotion {0,1,2} vs Posture {3,4,5}
    city_map = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)

    pca = PCA(n_components=pca_dim, random_state=42)
    Z_tr = pca.fit_transform(X_tr[tr_mask]).astype(np.float32)
    Z_va = pca.transform(X_tr[va_mask]).astype(np.float32)
    Z_te = pca.transform(X_te).astype(np.float32)
    mu, sd = Z_tr.mean(0, keepdims=True), Z_tr.std(0, keepdims=True) + 1e-6

    return {
        "train": ((Z_tr - mu) / sd, y_tr[tr_mask], city_map[y_tr[tr_mask]]),
        "val": ((Z_va - mu) / sd, y_tr[va_mask], city_map[y_tr[va_mask]]),
        "test": ((Z_te - mu) / sd, y_te, city_map[y_te]),
        "input_dim": pca_dim,
        "num_classes": 6,
        "num_cities": 2,
    }


def load_mhealth(window: int = 100, step: int = 50, max_per_subj: int = 900):
    """Load real synchronous MHEALTH (23 channels: chest ECG+Acc, ankle IMU, wrist IMU).

    Subject-disjoint split: subjects 1-7 train, 8 val, 9-10 test!
    """
    with zipfile.ZipFile("data/mhealth.zip") as z:
        logs = sorted([n for n in z.namelist() if n.endswith(".log")])
        tr_x, tr_y, va_x, va_y, te_x, te_y = [], [], [], [], [], []
        rng = np.random.default_rng(42)

        for idx, name in enumerate(logs, start=1):
            arr = np.loadtxt(io.BytesIO(z.read(name)), dtype=np.float32)
            # cols 0..22 = 23 sensor channels; col 23 = label (0=null, 1..12=activity)
            feats = arr[:, :23]
            lbls = arr[:, 23].astype(np.int64)
            wx, wy = [], []
            for start in range(0, len(lbls) - window, step):
                w_lbl = lbls[start : start + window]
                if (w_lbl == 0).mean() > 0.5:
                    continue
                vals, cnts = np.unique(w_lbl[w_lbl > 0], return_counts=True)
                maj = vals[cnts.argmax()] - 1  # 0..11
                seg = feats[start : start + window]
                # Compact multi-modal feature vector: per-sensor [mean, std, max-min, rms] = 23*4 = 92 dims
                # Preserves EXACT sensor block boundaries:
                #   Chest (ch 0..4: 3 acc + 2 ECG) -> dims 0..19
                #   Ankle (ch 5..13: 3 acc + 3 gyro + 3 mag) -> dims 20..55
                #   Wrist (ch 14..22: 3 acc + 3 gyro + 3 mag) -> dims 56..91
                f_vec = np.concatenate([
                    seg.mean(0),
                    seg.std(0),
                    seg.max(0) - seg.min(0),
                    np.sqrt((seg ** 2).mean(0)),
                ]).astype(np.float32)
                wx.append(f_vec)
                wy.append(maj)

            wx = np.array(wx, np.float32)
            wy = np.array(wy, np.int64)
            if len(wx) > max_per_subj:
                sel = rng.choice(len(wx), size=max_per_subj, replace=False)
                wx, wy = wx[sel], wy[sel]
            if idx <= 7:
                tr_x.append(wx); tr_y.append(wy)
            elif idx == 8:
                va_x.append(wx); va_y.append(wy)
            else:
                te_x.append(wx); te_y.append(wy)

    X_tr = np.concatenate(tr_x); y_tr = np.concatenate(tr_y)
    X_va = np.concatenate(va_x); y_va = np.concatenate(va_y)
    X_te = np.concatenate(te_x); y_te = np.concatenate(te_y)

    # Reorder features by physical sensor site (chest/ankle/wrist) so we can disconnect real sensors!
    def reorder_by_sensor(X):
        # X has [mean(23), std(23), rng(23), rms(23)]
        m, s, r, rms = X[:, :23], X[:, 23:46], X[:, 46:69], X[:, 69:92]
        chest = np.concatenate([m[:, :5], s[:, :5], r[:, :5], rms[:, :5]], axis=1)      # 20 dims
        ankle = np.concatenate([m[:, 5:14], s[:, 5:14], r[:, 5:14], rms[:, 5:14]], axis=1)  # 36 dims
        wrist = np.concatenate([m[:, 14:23], s[:, 14:23], r[:, 14:23], rms[:, 14:23]], axis=1)  # 36 dims
        return np.concatenate([chest, ankle, wrist], axis=1)

    X_tr = reorder_by_sensor(X_tr)
    X_va = reorder_by_sensor(X_va)
    X_te = reorder_by_sensor(X_te)
    mu, sd = X_tr.mean(0, keepdims=True), X_tr.std(0, keepdims=True) + 1e-6

    # 3 natural kinematic Cities for 12 activities
    # City 0: static postures (standing, sitting, lying), City 1: walking/stairs/cycling, City 2: vigorous/arm
    city_map = np.array([0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 2], dtype=np.int64)

    return {
        "train": ((X_tr - mu) / sd, y_tr, city_map[y_tr]),
        "val": ((X_va - mu) / sd, y_va, city_map[y_va]),
        "test": ((X_te - mu) / sd, y_te, city_map[y_te]),
        "input_dim": 92,
        "num_classes": 12,
        "num_cities": 3,
        "sensor_slices": {"chest_ecg_acc": (0, 20), "ankle_imu": (20, 56), "wrist_imu": (56, 92)},
    }


def load_idx_images(img_gz: str, lbl_gz: str, max_n: int = 12000, seed: int = 42):
    with gzip.open(img_gz, "rb") as f:
        _, n, r, c = struct.unpack(">IIII", f.read(16))
        imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r * c).astype(np.float32) / 255.0
    with gzip.open(lbl_gz, "rb") as f:
        struct.unpack(">II", f.read(8))
        lbls = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    if len(imgs) > max_n:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(imgs), size=max_n, replace=False)
        imgs, lbls = imgs[sel], lbls[sel]
    return imgs, lbls


# ============================================================
# Shared Training / Eval Helper
# ============================================================

def build_and_train(
    name: str, data: Dict, seed: int, epochs: int = 20,
    feat_dim: int = 64, latent_dim: int = 32, house_hidden: int = 48,
    linear_su: bool = False,
):
    set_seed(seed)
    d_in, n_cls, n_c = data["input_dim"], data["num_classes"], data["num_cities"]
    nb = 1 if n_c >= 8 else 2
    nh = 2 if n_c >= 8 else 3
    common = dict(
        input_dim=d_in, num_classes=n_cls, num_cities=n_c,
        num_blocks=nb, num_houses=nh, feat_dim=feat_dim, latent_dim=latent_dim,
        house_hidden=house_hidden, top_k_cities=1, top_k_blocks=min(2, nb), top_k_houses=min(2, nh),
    )
    if name == "NSAR_Full":
        model = HierarchicalMeshNet(**common, router_type="nsar", num_attractors=2, num_repellers=4, gov_mode="full", use_health_gating=True, use_aux_free_bias=True, use_quarantine=True)
        lcfg = dict(lam_sep=0.55, lam_ortho=0.25, lam_sparse=0.0, lam_bal=0.0)
    elif name == "B7_LinearDual":
        model = HierarchicalMeshNet(**common, router_type="linear_dual", gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=False)
        lcfg = dict(lam_sep=0.55, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0)
    elif name == "B6_CosineOnly":
        model = HierarchicalMeshNet(**common, router_type="cosine", gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=False)
        lcfg = dict(lam_sep=0.55, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0)
    elif name == "B4_HMoE_Softmax":
        model = HierarchicalMeshNet(**common, router_type="softmax", gov_mode="static", use_health_gating=False, use_aux_free_bias=False, use_quarantine=False)
        lcfg = dict(lam_sep=0.55, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.05)
    elif name == "B1_Dense":
        model = DenseMonolithicNet(input_dim=d_in, num_classes=n_cls, feat_dim=feat_dim, latent_dim=latent_dim, hidden_dim=180, depth=3)
        lcfg = dict(lam_sep=0.0, lam_ortho=0.0, lam_sparse=0.0, lam_bal=0.0)
    else:
        raise ValueError(name)

    if linear_su:
        model.super_unit.proj = nn.Linear(d_in, feat_dim)

    crit = NSARLoss(**lcfg, margin=1.0, quiet_weight=0.45)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_x, tr_y, tr_c = (torch.from_numpy(a) for a in data["train"])
    va_x, va_y, va_c = (torch.from_numpy(a) for a in data["val"])
    te_x, te_y, te_c = (torch.from_numpy(a) for a in data["test"])
    loader = DataLoader(TensorDataset(tr_x, tr_y, tr_c), batch_size=256, shuffle=True)

    if hasattr(getattr(model, "router", None), "use_quarantine"):
        model.router.use_quarantine = False

    best_va, best_st = -1.0, None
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
            va = float((model(va_x)[0].argmax(-1) == va_y).float().mean())
            if va > best_va:
                best_va = va
                best_st = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()

    with torch.no_grad():
        lg, rt = model(te_x)
        preds = lg.argmax(-1)
        acc = float((preds == te_y).float().mean())
        macro_f1, worst_f1 = compute_macro_and_worst_f1(preds.numpy(), te_y.numpy())
        is_r = hasattr(model, "num_cities")
        cdlr = compute_cdlr(rt.weights, te_c) if is_r else float("nan")
        city_acc = float((rt.mask.float().argmax(-1) == te_c).float().mean()) if is_r else float("nan")

        # OOD if provided
        ood_metrics = {}
        if "ood" in data:
            ood_x = torch.from_numpy(data["ood"])
            olg, ort = model(ood_x)
            ood_metrics["msp_auroc"] = compute_ood_metrics(compute_softmax_msp(lg), compute_softmax_msp(olg))["auroc"]
            ood_metrics["eng_auroc"] = compute_ood_metrics(compute_softmax_energy(lg), compute_softmax_energy(olg))["auroc"]
            if is_r and hasattr(model.router, "hybrid_ood_score"):
                ood_metrics["hybrid_auroc"] = compute_ood_metrics(
                    model.router.hybrid_ood_score(rt).numpy(),
                    model.router.hybrid_ood_score(ort).numpy(),
                )["auroc"]
                ood_metrics["raw_auroc"] = compute_ood_metrics(
                    rt.scores.max(-1).values.numpy(),
                    ort.scores.max(-1).values.numpy(),
                )["auroc"]
            elif is_r:
                ood_metrics["raw_auroc"] = compute_ood_metrics(
                    rt.scores.max(-1).values.numpy(),
                    ort.scores.max(-1).values.numpy(),
                )["auroc"]

        # Fault tolerance: 100x House spike & 33% House drop
        fault_spk = fault_h33 = float("nan")
        if is_r:
            f_sp = {"cities": {i: {"spike_houses": {0: (0, 100.0)}} for i in range(n_c)}}
            hmask = torch.tensor([True] + [False] * (nh - 1))
            f_h1 = {"cities": {i: {"drop_house_masks": {j: hmask for j in range(nb)}} for i in range(n_c)}}
            fault_spk = float((model(te_x, fault_cfg=f_sp)[0].argmax(-1) == te_y).float().mean())
            fault_h33 = float((model(te_x, fault_cfg=f_h1)[0].argmax(-1) == te_y).float().mean())

        # Physical sensor disconnect test for MHEALTH!
        sensor_drop = {}
        if "sensor_slices" in data:
            for sname, (lo, hi) in data["sensor_slices"].items():
                sx = te_x.clone()
                sx[:, lo:hi] = 0.0
                sensor_drop[sname] = float((model(sx)[0].argmax(-1) == te_y).float().mean())

    return {
        "params": count_params(model),
        "acc": acc,
        "macro_f1": macro_f1,
        "worst_f1": worst_f1,
        "city_acc": city_acc,
        "cdlr": cdlr,
        "fault_spk100": fault_spk,
        "fault_h33": fault_h33,
        "sensor_drop": sensor_drop,
        **ood_metrics,
    }


def _bench_worker(args):
    m, data, s, epochs, linear_su = args
    torch.set_num_threads(1)
    return m, build_and_train(m, data, seed=s, epochs=epochs, linear_su=linear_su)


def run_benchmark(label: str, data: Dict, seeds=(11, 22, 33, 44, 55), linear_su: bool = False, epochs: int = 24) -> Dict:
    from concurrent.futures import ProcessPoolExecutor
    print(f"\n=== {label} (seeds={len(seeds)}, linear_su={linear_su}) ===", flush=True)
    models = ["NSAR_Full", "B7_LinearDual", "B6_CosineOnly", "B4_HMoE_Softmax", "B1_Dense"]
    raw: Dict[str, List[Dict]] = {m: [] for m in models}
    tasks = [(m, data, s, epochs, linear_su) for m in models for s in seeds]
    with ProcessPoolExecutor(max_workers=5) as ex:
        for m, res in ex.map(_bench_worker, tasks):
            raw[m].append(res)
    for m in models:
        r = raw[m]
        c_str = f"{np.mean([x['city_acc'] for x in r])*100:5.2f}%" if not np.isnan(r[0]["city_acc"]) else "  N/A "
        d_str = f"{np.mean([x['cdlr'] for x in r])*100:5.2f}%" if not np.isnan(r[0]["cdlr"]) else "  N/A "
        sp_str = f"{np.mean([x['fault_spk100'] for x in r])*100:5.2f}%" if not np.isnan(r[0]["fault_spk100"]) else "  N/A "
        ood_str = ""
        if "hybrid_auroc" in r[0]:
            ood_str = f" | HybOOD={np.mean([x['hybrid_auroc'] for x in r]):.3f} MSP={np.mean([x['msp_auroc'] for x in r]):.3f}"
        elif "msp_auroc" in r[0]:
            ood_str = f" | MSP={np.mean([x['msp_auroc'] for x in r]):.3f} Eng={np.mean([x['eng_auroc'] for x in r]):.3f}"
        print(
            f"{m:16s} | P={r[0]['params']:6d} | Acc={np.mean([x['acc'] for x in r])*100:5.2f}±{np.std([x['acc'] for x in r])*100:.2f}% "
            f"| F1={np.mean([x['macro_f1'] for x in r])*100:5.2f}% | City={c_str} | CDLR={d_str} | Spk100={sp_str}{ood_str}"
        )

    # Aggregate
    agg = {}
    for m, runs in raw.items():
        agg[m] = {}
        for k in runs[0].keys():
            if k == "sensor_drop":
                if runs[0][k]:
                    agg[m][k] = {sk: [float(np.mean([x[k][sk] for x in runs])), float(np.std([x[k][sk] for x in runs], ddof=1))] for sk in runs[0][k]}
                continue
            vals = [float(x[k]) for x in runs]
            if any(np.isnan(v) for v in vals):
                agg[m][k] = None
            else:
                mu, lo, hi = bootstrap_ci(vals)
                agg[m][k] = {"mean": mu, "sd": float(np.std(vals, ddof=1)), "ci95": [lo, hi]}

    stats = {}
    for m in ["B7_LinearDual", "B6_CosineOnly", "B4_HMoE_Softmax", "B1_Dense"]:
        stats[f"acc_vs_{m}"] = paired_comparison([x["acc"] for x in raw["NSAR_Full"]], [x["acc"] for x in raw[m]])
    return {"raw": raw, "summary": agg, "stats": stats}


def build_neurocity_4c(dim: int = 64, n_per_domain_tr: int = 2200, n_per_domain_te: int = 700):
    """Unified 4-Modality Cross-Domain Benchmark (ALL real datasets <= 72 MB each!).

    City 0: Fashion-MNIST (Vision, 3 classes grouped or first 4 classes -> 3 classes)
    City 1: CLINC150      (Language, 3 domain clusters)
    City 2: UCI HAR       (Smartphone IMU, 3 dynamic/static clusters)
    City 3: MHEALTH       (Wearable ECG+IMU, 3 activity clusters)
    OOD:    KMNIST (Japanese cursive Vision) + CLINC150-OOS (Out-of-Scope Text)!
    """
    rng = np.random.default_rng(42)

    def proj_to_d(X_tr, X_te, extra=None):
        pca = PCA(n_components=dim, random_state=42)
        A = pca.fit_transform(X_tr).astype(np.float32)
        B = pca.transform(X_te).astype(np.float32)
        # Normalize each domain independently to unit variance per sample for realistic routing!
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)
        B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)
        if extra is not None:
            E = pca.transform(extra).astype(np.float32)
            E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)
            return A, B, E
        return A, B

    # City 0: Fashion-MNIST (map 10 classes -> 3 sub-classes)
    fm_tr_x, fm_tr_y = load_idx_images("data/fmnist_tr_img.gz", "data/fmnist_tr_lbl.gz", max_n=6000)
    fm_te_x, fm_te_y = load_idx_images("data/fmnist_te_img.gz", "data/fmnist_te_lbl.gz", max_n=2000)
    km_te_x, _ = load_idx_images("data/kmnist_te_img.gz", "data/kmnist_te_lbl.gz", max_n=600)
    c0_tr, c0_te, ood_km = proj_to_d(fm_tr_x, fm_te_x, km_te_x)
    c0_ytr, c0_yte = fm_tr_y % 3, fm_te_y % 3

    # City 1: CLINC150
    cl = load_clinc150(svd_dim=dim)
    c1_tr, c1_ytr, _ = cl["train"]
    c1_te, c1_yte, _ = cl["test"]
    c1_ytr, c1_yte = c1_ytr % 3, c1_yte % 3
    ood_cl = cl["ood"][:600]
    c1_tr = c1_tr / (np.linalg.norm(c1_tr, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)
    c1_te = c1_te / (np.linalg.norm(c1_te, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)
    ood_cl = ood_cl / (np.linalg.norm(ood_cl, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)

    # City 2: UCI HAR
    hr = load_uci_har(pca_dim=dim)
    c2_tr, c2_ytr, _ = hr["train"]
    c2_te, c2_yte, _ = hr["test"]
    c2_ytr, c2_yte = c2_ytr % 3, c2_yte % 3
    c2_tr = c2_tr / (np.linalg.norm(c2_tr, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)
    c2_te = c2_te / (np.linalg.norm(c2_te, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)

    # City 3: MHEALTH
    mh = load_mhealth()
    mh_pca = PCA(n_components=dim, random_state=42)
    c3_tr = mh_pca.fit_transform(mh["train"][0]).astype(np.float32)
    c3_te = mh_pca.transform(mh["test"][0]).astype(np.float32)
    c3_ytr, c3_yte = mh["train"][1] % 3, mh["test"][1] % 3
    c3_tr = c3_tr / (np.linalg.norm(c3_tr, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)
    c3_te = c3_te / (np.linalg.norm(c3_te, axis=1, keepdims=True) + 1e-6) * np.sqrt(dim)

    # Apply ONE shared random orthogonal rotation across ALL 4 domains so modality isn't leaked by axis position!
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)).astype(np.float32))

    def stack_city(parts_x, parts_y, n_cap):
        xs, ys, cs = [], [], []
        for cid, (px, py) in enumerate(zip(parts_x, parts_y)):
            sel = rng.choice(len(px), size=min(n_cap, len(px)), replace=False)
            xs.append(px[sel] @ Q)
            ys.append(py[sel] + cid * 3)
            cs.append(np.full(len(sel), cid, np.int64))
        X = np.concatenate(xs).astype(np.float32)
        Y = np.concatenate(ys).astype(np.int64)
        C = np.concatenate(cs).astype(np.int64)
        p = rng.permutation(len(Y))
        return X[p], Y[p], C[p]

    all_tr = stack_city([c0_tr, c1_tr, c2_tr, c3_tr], [c0_ytr, c1_ytr, c2_ytr, c3_ytr], n_per_domain_tr)
    all_te = stack_city([c0_te, c1_te, c2_te, c3_te], [c0_yte, c1_yte, c2_yte, c3_yte], n_per_domain_te)
    n_val = int(0.15 * len(all_tr[1]))
    val = (all_tr[0][:n_val], all_tr[1][:n_val], all_tr[2][:n_val])
    trn = (all_tr[0][n_val:], all_tr[1][n_val:], all_tr[2][n_val:])
    ood = np.concatenate([ood_km, ood_cl]).astype(np.float32) @ Q

    return {
        "train": trn, "val": val, "test": all_te, "ood": ood,
        "input_dim": dim, "num_classes": 12, "num_cities": 4,
    }


def main():
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    results = {}

    cl_data = load_clinc150(svd_dim=96)
    results["CLINC150"] = run_benchmark("SUITE 3A: CLINC150 (2.50 MB, 10 Cities, 150 intents + OOS)", cl_data, seeds=(11, 22, 33, 44, 55), epochs=20)

    har_data = load_uci_har(pca_dim=96)
    results["UCI_HAR"] = run_benchmark("SUITE 2A: UCI HAR (61.01 MB, Subject-Disjoint IMU)", har_data, seeds=(11, 22, 33, 44, 55), epochs=20)

    mh_data = load_mhealth()
    results["MHEALTH"] = run_benchmark("SUITE 2B: MHEALTH (~72 MB, Chest ECG + Ankle/Wrist IMU)", mh_data, seeds=(11, 22, 33, 44, 55), epochs=20)

    nc4 = build_neurocity_4c()
    results["NeuroCity_4C"] = run_benchmark("SUITE 1: NeuroCity-4C (Unified Vision+Text+IMU+ECG + KMNIST/OOS OOD)", nc4, seeds=(11, 22, 33, 44, 55), linear_su=True, epochs=22)

    results["elapsed_sec"] = float(time.time() - t0)
    with open("results/real_suites_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL 4 REAL-WORLD SUITES COMPLETE in {time.time() - t0:.1f}s -> results/real_suites_results.json")


if __name__ == "__main__":
    main()
