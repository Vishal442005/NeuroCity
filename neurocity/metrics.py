"""Evaluation metrics, OOD scores, Calibration, and True Sparse Latency Profiler."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, normalized_mutual_info_score, roc_auc_score


def compute_cdlr(weights: torch.Tensor, city_labels: torch.Tensor) -> float:
    """Cross-Domain Leakage Rate (CDLR): mean routing mass sent to incorrect Cities."""
    B, N = weights.shape
    if N <= 1:
        return 0.0
    c = city_labels.long().unsqueeze(1)
    true_w = weights.gather(1, c).squeeze(1)
    total_w = weights.sum(dim=-1)
    # Quarantined samples have total_w = 0 -> zero leakage into wrong domains!
    wrong_w = (total_w - true_w).clamp(min=0.0)
    return float(wrong_w.mean().item())


def compute_routing_purity(mask: torch.Tensor, city_labels: torch.Tensor) -> Tuple[float, float]:
    """Return (top-1 purity accuracy ignoring quarantined, NMI)."""
    accepted = mask.any(dim=-1)
    if not accepted.any():
        return 0.0, 0.0
    preds = mask[accepted].float().argmax(dim=-1).cpu().numpy()
    trues = city_labels[accepted].cpu().numpy()
    # Map each predicted City to majority true City for unsupervised-safe purity
    purity_sum = 0
    for c in np.unique(preds):
        idx = preds == c
        vals, counts = np.unique(trues[idx], return_counts=True)
        purity_sum += counts.max()
    purity = float(purity_sum / len(trues))
    nmi = float(normalized_mutual_info_score(trues, preds))
    return purity, nmi


def compute_load_cv(mask: torch.Tensor) -> float:
    """Coefficient of variation (std/mean) of dispatch counts across Cities."""
    counts = mask.float().sum(dim=0).cpu().numpy()
    if counts.mean() < 1e-8:
        return 0.0
    return float(counts.std() / counts.mean())


def compute_ece(logits: torch.Tensor, targets: torch.Tensor, n_bins: int = 15) -> float:
    """Expected Calibration Error."""
    probs = F.softmax(logits, dim=-1)
    conf, preds = probs.max(dim=-1)
    acc = (preds == targets).float()
    ece = 0.0
    bins = torch.linspace(0, 1, n_bins + 1, device=logits.device)
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            prop = in_bin.float().mean().item()
            ece += prop * abs(acc[in_bin].mean().item() - conf[in_bin].mean().item())
    return float(ece)


def compute_ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict[str, float]:
    """Higher score = MORE in-distribution."""
    y = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    s = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y, s))
    aupr = float(average_precision_score(y, s))
    # FPR@95% TPR: false positive rate on OOD when 95% of ID is accepted
    thresh = np.quantile(id_scores, 0.05)
    fpr95 = float((ood_scores >= thresh).mean())
    return {"auroc": auroc, "aupr": aupr, "fpr95": fpr95}


def compute_softmax_energy(logits: torch.Tensor, T: float = 1.0) -> np.ndarray:
    """Negative free energy (higher = more in-distribution)."""
    return (T * torch.logsumexp(logits / T, dim=-1)).detach().cpu().numpy()


def compute_softmax_msp(logits: torch.Tensor) -> np.ndarray:
    """Maximum Softmax Probability (higher = more in-distribution)."""
    return F.softmax(logits, dim=-1).max(dim=-1).values.detach().cpu().numpy()


def compute_macro_and_worst_f1(preds: np.ndarray, targets: np.ndarray) -> Tuple[float, float]:
    per_cls = f1_score(targets, preds, average=None, zero_division=0)
    return float(per_cls.mean()), float(per_cls.min())


def profile_latency(
    model: torch.nn.Module,
    sample_x: torch.Tensor,
    sparse_dispatch: bool = False,
    warmup: int = 10,
    iters: int = 60,
) -> Dict[str, float]:
    """Measure p50 / p95 / p99 wall-clock inference latency (ms)."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            if hasattr(model, "router") and isinstance(model, torch.nn.Module):
                try:
                    model(sample_x, sparse_dispatch=sparse_dispatch)
                except TypeError:
                    model(sample_x)
            else:
                model(sample_x)

        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            try:
                model(sample_x, sparse_dispatch=sparse_dispatch)
            except TypeError:
                model(sample_x)
            times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
    }


def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
