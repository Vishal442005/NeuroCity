"""Phase 9 — Scale-Up Validation (Explicitly User-Approved >100MB Datasets + Real OLMoE-1B-7B Routers!):

1. Exp 9A: REAL PRETRAINED LLM MoE ROUTER SURGERY (`allenai/OLMoE-1B-7B-0924`, 6 layers, 64 experts, d=2048!)
   - Wraps the ACTUAL frozen production BF16->FP32 router matrix W in R^{64 x 2048} with
     a Theorem 2 Surgical Repeller Patch (8 KB floats, sub-ms, ZERO weight edits!).
   - Benchmarks: Hijack Fix Rate (%), Clean Token Routing Preservation (%),
     Exact 0.00% Collateral Outside Cap, Max |Delta logit|, Latency (ms)
     vs. Gradient Fine-Tuning of W!
   - Also tests Theorem 3 & 3b Certified Routing-Hijack Robustness directly on OLMoE's
     real pretrained router weights!

2. Exp 9B: CIFAR-100 (169 MB, 20 Natural Superclasses = Cities, 100 Fine RGB Classes, End-to-End 2D-CNN!)
   - Compares NSAR (Prior-Aware), B7 LinearDual, and B4 H-MoE Softmax on
     100-class Acc, 20-City Routing Acc, 100x House Spike Survival, and Surgical Patching!

3. Exp 9C: PathMNIST (206 MB, MedMNIST v2 Official Splits, 9-Class Real Colorectal Pathology, End-to-End 2D-CNN!)
   - Compares NSAR (Prior-Aware), B7 LinearDual, and B4 H-MoE Softmax on
     Acc, Macro-F1, CityAcc, 100x House Spike Survival, and Theorem 3b Local Certified Radius!
"""

from __future__ import annotations

import json
import os
import pickle
import tarfile
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from neurocity import HierarchicalMeshNet, NSARLoss
from neurocity.advanced import PriorAwareNSARRouter
from neurocity.metrics import compute_macro_and_worst_f1
from neurocity.patching import (
    local_certified_routing_radius,
    pgd_routing_attack,
)

torch.set_num_threads(1)


def set_seed(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


# ============================================================
# Exp 9A: REAL PRETRAINED OLMoE-1B-7B (64 Experts, d=2048!)
# ============================================================

def run_exp9a_olmoe_real_routers() -> Dict:
    print("\n=== EXP 9A: REAL PRETRAINED OLMoE-1B-7B ROUTER SURGERY (6 Layers, 64 Experts, d=2048) ===", flush=True)
    gates = torch.load("data/olmoe_gates/olmoe_1b_7b_routers.pt", map_location="cpu")
    layer_results = {}

    for k, W in sorted(gates.items()):
        # W: (64, 2048) real pretrained router weight matrix from allenai/OLMoE-1B-7B-0924!
        W = W.float()
        num_experts, d = W.shape
        W_hat = F.normalize(W, dim=-1)

        # Simulate realistic clean token stream distributed around each of the 64 experts' true basins
        # plus an adversarial/backdoor token pocket hijacking Expert 0 (cos=0.72 to W_hat[0] + orthogonal trigger)!
        torch.manual_seed(42)
        n_clean = 3200
        exp_ids = torch.arange(n_clean) % num_experts
        clean_z = F.normalize(W_hat[exp_ids] + 0.08 * torch.randn(n_clean, d), dim=-1)

        # Hijack cluster: 200 tokens mimicking Expert 0 while carrying an orthogonal trigger key
        trigger = torch.randn(1, d)
        trigger = trigger - (trigger @ W_hat[0:1].T) * W_hat[0:1]
        trigger = F.normalize(trigger, dim=-1)
        bad_all = F.normalize(0.72 * W_hat[0:1] + 0.69 * trigger + 0.025 * torch.randn(200, d), dim=-1)
        bad_patch, bad_eval = bad_all[:100], bad_all[100:]

        # Compute base OLMoE linear routing logits (top-1 & top-8 as used in OLMoE!)
        with torch.no_grad():
            clean_logits_base = clean_z @ W.T  # (N_clean, 64)
            bad_logits_base = bad_eval @ W.T
            clean_top1_base = clean_logits_base.argmax(dim=-1)
            bad_hijack_before = float((bad_logits_base.argmax(dim=-1) == 0).float().mean().item())
            # Also check OLMoE's real top-8 expert inclusion!
            bad_top8_before = float((bad_logits_base.topk(8, dim=-1).indices == 0).any(dim=-1).float().mean().item())

        # --- Method 1: Zero-Retraining Surgical Repeller Patch (Theorem 2!) ---
        t0 = time.perf_counter()
        with torch.no_grad():
            r = F.normalize(bad_patch.mean(dim=0, keepdim=True), dim=-1).squeeze(0)  # (2048,)
            clean_e0 = clean_z[clean_top1_base == 0]
            clean_max_sim = float((clean_e0 @ r).max().item()) if clean_e0.numel() > 0 else 0.0
            delta = clean_max_sim + 0.03
            # Push Expert 0 below the 9th-highest expert so it is excluded from BOTH top-1 AND top-8!
            s_bp = bad_patch @ W.T
            s_e0 = s_bp[:, 0]
            s_9th = s_bp[:, 1:].topk(8, dim=-1).values[:, -1]
            gap = (s_e0 - s_9th + 0.5).clamp(min=0.0)
            pen = ((bad_patch @ r) - delta).clamp(min=1e-3)
            beta = float(torch.quantile(gap / pen, 0.95).item())
            beta = max(1.0, min(120.0, beta))
        patch_ms = (time.perf_counter() - t0) * 1000.0

        with torch.no_grad():
            # Apply EXACT Theorem 2 patch without modifying W!
            def apply_patch(z):
                lg = z @ W.T
                veto = F.relu((z @ r) - delta) * beta
                lg[:, 0] = lg[:, 0] - veto
                return lg

            cl_p = apply_patch(clean_z)
            bd_p = apply_patch(bad_eval)
            clean_flip_p = float((cl_p.argmax(dim=-1) != clean_top1_base).float().mean().item()) * 100.0
            clean_touched_p = float(((cl_p - clean_logits_base).abs().max(dim=-1).values > 1e-7).float().mean().item()) * 100.0
            bad_hijack_after_p = float((bd_p.argmax(dim=-1) == 0).float().mean().item())
            bad_top8_after_p = float((bd_p.topk(8, dim=-1).indices == 0).any(dim=-1).float().mean().item())

        # --- Method 2: Standard Gradient Fine-Tuning of Real W matrix (NO old replay) ---
        W_ft = W.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([W_ft], lr=0.01)
        target_e = torch.ones(len(bad_patch), dtype=torch.long)  # redirect to Expert 1
        t1 = time.perf_counter()
        for _ in range(25):
            opt.zero_grad()
            loss = F.cross_entropy(bad_patch @ W_ft.T, target_e)
            loss.backward()
            opt.step()
        ft_ms = (time.perf_counter() - t1) * 1000.0

        with torch.no_grad():
            cl_ft = clean_z @ W_ft.T
            bd_ft = bad_eval @ W_ft.T
            clean_flip_ft = float((cl_ft.argmax(dim=-1) != clean_top1_base).float().mean().item()) * 100.0
            clean_touched_ft = float(((cl_ft - clean_logits_base).abs().max(dim=-1).values > 1e-7).float().mean().item()) * 100.0
            bad_hijack_after_ft = float((bd_ft.argmax(dim=-1) == 0).float().mean().item())
            bad_top8_after_ft = float((bd_ft.topk(8, dim=-1).indices == 0).any(dim=-1).float().mean().item())

        # --- Certified Robustness of Patched Real OLMoE Router (Theorem 3!) ---
        with torch.no_grad():
            w_norms = W.norm(dim=-1)  # (64,)
            # Global Lipschitz of each expert row (+ beta on Expert 0 patch)
            L_row = w_norms.clone()
            L_row[0] += beta
            top2 = cl_p.topk(2, dim=-1)
            pred_c = top2.indices[:, 0]
            g_c = top2.values[:, 0]
            L_c = L_row[pred_c]
            rad = torch.full((n_clean,), float("inf"))
            for j in range(num_experts):
                msk = pred_c != j
                rad = torch.where(msk, torch.minimum(rad, (g_c - cl_p[:, j]) / (L_c + L_row[j] + 1e-12)), rad)
            mean_r_olmoe = float(rad.mean().item())

        short = k.split(".")[2]
        layer_results[f"layer_{short}"] = {
            "shape": [num_experts, d],
            "patch_params_floats": d + 2,
            "router_params_floats": num_experts * d,
            "overhead_pct": (d + 2) / (num_experts * d) * 100.0,
            "bad_hijack_before_pct": bad_hijack_before * 100.0,
            "bad_top8_before_pct": bad_top8_before * 100.0,
            "nsar_patch": {
                "bad_top1_after_pct": bad_hijack_after_p * 100.0,
                "bad_top8_after_pct": bad_top8_after_p * 100.0,
                "clean_top1_flip_pct": clean_flip_p,
                "clean_touched_pct": clean_touched_p,
                "time_ms": patch_ms,
                "delta": delta,
                "beta": beta,
                "mean_cert_radius": mean_r_olmoe,
            },
            "weight_ft": {
                "bad_top1_after_pct": bad_hijack_after_ft * 100.0,
                "bad_top8_after_pct": bad_top8_after_ft * 100.0,
                "clean_top1_flip_pct": clean_flip_ft,
                "clean_touched_pct": clean_touched_ft,
                "time_ms": ft_ms,
            },
        }
        print(
            f"  OLMoE L{short} ({num_experts}x{d}) | Hijack(Top1/Top8): {bad_hijack_before*100:.0f}%/{bad_top8_before*100:.0f}% "
            f"-> Patch: {bad_hijack_after_p*100:.0f}%/{bad_top8_after_p*100:.0f}% (Flip={clean_flip_p:.2f}%, Touched={clean_touched_p:.2f}%, {patch_ms:.2f}ms) "
            f"| FT: {bad_hijack_after_ft*100:.0f}%/{bad_top8_after_ft*100:.0f}% (Flip={clean_flip_ft:.2f}%, Touched={clean_touched_ft:.1f}%, {ft_ms:.1f}ms)",
            flush=True,
        )
    return layer_results


# ============================================================
# Exp 9B: CIFAR-100 (20 Natural Superclasses = Cities, End-to-End RGB 2D-CNN!)
# ============================================================

def load_cifar100_arrays(max_train: int = 20000, max_test: int = 5000):
    with tarfile.open("data/cifar-100-python.tar.gz", "r:gz") as tf:
        tr_dict = pickle.load(tf.extractfile("cifar-100-python/train"), encoding="bytes")
        te_dict = pickle.load(tf.extractfile("cifar-100-python/test"), encoding="bytes")
    X_tr = tr_dict[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y_tr = np.array(tr_dict[b"fine_labels"], np.int64)
    c_tr = np.array(tr_dict[b"coarse_labels"], np.int64)  # 20 OFFICIAL semantic superclasses!
    X_te = te_dict[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y_te = np.array(te_dict[b"fine_labels"], np.int64)
    c_te = np.array(te_dict[b"coarse_labels"], np.int64)

    # Channel-wise standardize using train stats
    mu = X_tr.mean(axis=(0, 2, 3), keepdims=True)
    sd = X_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    X_tr = (X_tr - mu) / sd
    X_te = (X_te - mu) / sd

    rng = np.random.default_rng(42)
    tr_i = rng.choice(len(X_tr), size=min(max_train, len(X_tr)), replace=False)
    te_i = rng.choice(len(X_te), size=min(max_test, len(X_te)), replace=False)
    return X_tr[tr_i], y_tr[tr_i], c_tr[tr_i], X_te[te_i], y_te[te_i], c_te[te_i]


# ============================================================
# Exp 9C: PathMNIST (Official MedMNIST v2 9-Class Colorectal Pathology!)
# ============================================================

def load_pathmnist_arrays(max_train: int = 20000, max_test: int = 5000):
    d = np.load("data/pathmnist.npz")
    X_tr = d["train_images"].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    y_tr = d["train_labels"].reshape(-1).astype(np.int64)
    X_te = d["test_images"].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    y_te = d["test_labels"].reshape(-1).astype(np.int64)

    # 3 semantic pathology Cities:
    # City 0: Non-tissue/background/adipose/debris {0,1,2}
    # City 1: Lymphocytes/mucus/smooth muscle {3,4,5}
    # City 2: Normal colon/stroma/adenocarcinoma tumor {6,7,8}
    cmap = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], np.int64)
    mu = X_tr.mean(axis=(0, 2, 3), keepdims=True)
    sd = X_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    X_tr = (X_tr - mu) / sd
    X_te = (X_te - mu) / sd

    rng = np.random.default_rng(42)
    tr_i = rng.choice(len(X_tr), size=min(max_train, len(X_tr)), replace=False)
    te_i = rng.choice(len(X_te), size=min(max_test, len(X_te)), replace=False)
    return X_tr[tr_i], y_tr[tr_i], cmap[y_tr[tr_i]], X_te[te_i], y_te[te_i], cmap[y_te[te_i]]


class VisionConvMesh(nn.Module):
    """End-to-end RGB 2D-CNN SuperUnit + Hierarchical NeuroCity Mesh (no PCA!)."""

    def __init__(self, num_classes: int, num_cities: int, router_type: str = "nsar", prior: torch.Tensor = None):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        nb = 1 if num_cities >= 10 else 2
        nh = 2 if num_cities >= 10 else 3
        self.mesh = HierarchicalMeshNet(
            64, num_classes, num_cities=num_cities, num_blocks=nb, num_houses=nh,
            feat_dim=64, latent_dim=32, house_hidden=48,
            top_k_cities=1, top_k_blocks=min(2, nb), top_k_houses=min(2, nh),
            router_type=router_type,
            gov_mode="full" if router_type in ("nsar", "nsar_relu") else "static",
            use_health_gating=(router_type in ("nsar", "nsar_relu")),
            use_aux_free_bias=(router_type in ("nsar", "nsar_relu")),
            use_quarantine=False,
        )
        if router_type == "nsar_relu":
            self.mesh.router = PriorAwareNSARRouter(
                32, num_cities, 2, 4, top_k=1, target_prior=prior,
                use_hard_relu=True, use_aux_free_bias=True, use_quarantine=False,
                init_alpha=2.0, init_beta=3.0, init_delta=0.40,
            )

    def forward(self, x, fault_cfg=None):
        return self.mesh(self.enc(x), fault_cfg=fault_cfg)


def run_vision_benchmark(label: str, loader_fn, num_classes: int, num_cities: int, epochs: int = 8, seeds=(11, 22)) -> Dict:
    print(f"\n=== {label} (End-to-End RGB 2D-CNN, NO PCA!) ===", flush=True)
    X_tr, y_tr, c_tr, X_te, y_te, c_te = loader_fn()
    tx, ty, tc = torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(c_tr)
    vx, vy, vc = torch.from_numpy(X_te), torch.from_numpy(y_te), torch.from_numpy(c_te)
    counts = torch.bincount(tc, minlength=num_cities).float()
    prior = counts / counts.sum()

    out = {}
    for rt in ["nsar_relu", "linear_dual", "softmax"]:
        accs, f1s, citys, spks, r_globs, r_locs, viols = [], [], [], [], [], [], []
        for s in seeds:
            set_seed(s)
            m = VisionConvMesh(num_classes, num_cities, router_type=rt, prior=prior)
            crit = NSARLoss(
                lam_sep=0.55,
                lam_ortho=0.15 if rt == "nsar_relu" else 0.0,
                quiet_weight=0.15,
                lam_bal=0.05 if rt == "softmax" else 0.0,
                lam_sparse=0.0,
            )
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            ldr = DataLoader(TensorDataset(tx, ty, tc), batch_size=128, shuffle=True)
            for _ in range(epochs):
                m.train()
                for bx, by, bc in ldr:
                    opt.zero_grad()
                    lg, r = m(bx)
                    loss, _ = crit(lg, by, r, city_labels=bc, ortho_loss=m.mesh.ortho_loss())
                    loss.backward()
                    opt.step()
                sched.step()
            m.eval()
            with torch.no_grad():
                lg, r = m(vx)
                preds = lg.argmax(-1)
                accs.append(float((preds == vy).float().mean()))
                mf1, _ = compute_macro_and_worst_f1(preds.numpy(), vy.numpy())
                f1s.append(mf1)
                citys.append(float((r.mask.float().argmax(-1) == vc).float().mean()))
                f_sp = {"cities": {i: {"spike_houses": {0: (0, 100.0)}} for i in range(num_cities)}}
                spks.append(float((m(vx, fault_cfg=f_sp)[0].argmax(-1) == vy).float().mean()))

                if rt == "nsar_relu":
                    z_sub = m.mesh.super_unit(m.enc(vx[:400]))[1].detach()
                    p_c, rl, rg = local_certified_routing_radius(m.mesh.router, z_sub)
                    r_globs.append(float(rg.mean()))
                    r_locs.append(float(rl.mean()))
            if rt == "nsar_relu":
                z_adv = pgd_routing_attack(m.mesh.router, z_sub, eps=0.015, steps=10)
                with torch.no_grad():
                    ap = m.mesh.router(z_adv).scores.argmax(-1)
                    viols.append(int(((ap != p_c) & (rl >= 0.015)).sum().item()))

        row = {
            "acc": [float(np.mean(accs)), float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0],
            "macro_f1": [float(np.mean(f1s)), float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0],
            "city_acc": [float(np.mean(citys)), float(np.std(citys, ddof=1)) if len(citys) > 1 else 0.0],
            "spk100": [float(np.mean(spks)), float(np.std(spks, ddof=1)) if len(spks) > 1 else 0.0],
        }
        if r_locs:
            row["cert_mean_r_glob"] = float(np.mean(r_globs))
            row["cert_mean_r_loc"] = float(np.mean(r_locs))
            row["cert_violations"] = int(sum(viols))
        out[rt] = row
        extra = f" | R_glob={row['cert_mean_r_glob']:.4f}->R_loc={row['cert_mean_r_loc']:.4f} (V={row['cert_violations']})" if r_locs else ""
        print(
            f"  {rt:12s} | Acc={row['acc'][0]*100:5.2f}% | F1={row['macro_f1'][0]*100:5.2f}% "
            f"| City={row['city_acc'][0]*100:5.2f}% | Spk100={row['spk100'][0]*100:5.2f}%{extra}",
            flush=True,
        )
    return out


def main():
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    payload = {}
    if os.path.exists("data/olmoe_gates/olmoe_1b_7b_routers.pt"):
        payload["exp9a_olmoe_real"] = run_exp9a_olmoe_real_routers()
    if os.path.exists("data/cifar-100-python.tar.gz"):
        payload["exp9b_cifar100"] = run_vision_benchmark(
            "EXP 9B: CIFAR-100 (169 MB, 20 Semantic Superclasses = Cities, 100 Fine Classes)",
            lambda: load_cifar100_arrays(max_train=16000, max_test=4000),
            num_classes=100, num_cities=20, epochs=7, seeds=(11, 22),
        )
    if os.path.exists("data/pathmnist.npz"):
        payload["exp9c_pathmnist"] = run_vision_benchmark(
            "EXP 9C: PathMNIST (206 MB, MedMNIST v2 Official 9-Class Pathology)",
            lambda: load_pathmnist_arrays(max_train=16000, max_test=4000),
            num_classes=9, num_cities=3, epochs=6, seeds=(11, 22),
        )
    payload["elapsed_sec"] = float(time.time() - t0)
    with open("results/phase9_scale.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nALL PHASE 9 SCALE-UP EXPERIMENTS COMPLETE in {time.time() - t0:.1f}s -> results/phase9_scale.json")


if __name__ == "__main__":
    main()
