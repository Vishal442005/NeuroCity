"""Statistical rigor utilities: bootstrap CIs, Wilcoxon, paired t, Holm-Bonferroni, Cohen's dz."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


def bootstrap_ci(values: List[float], n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return float(arr.mean()), lo, hi


def paired_comparison(a: List[float], b: List[float]) -> Dict[str, float]:
    """Paired statistical comparison of method A vs baseline B."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    diff = x - y
    mean_diff = float(diff.mean())
    std_diff = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    dz = float(mean_diff / (std_diff + 1e-12))

    # Paired t-test
    if std_diff < 1e-12:
        t_p = 1.0 if abs(mean_diff) < 1e-12 else 0.0
    else:
        _, t_p = stats.ttest_rel(x, y)
        t_p = float(t_p)

    # Wilcoxon signed-rank (robust non-parametric)
    if np.allclose(diff, 0.0):
        w_p = 1.0
    else:
        try:
            _, w_p = stats.wilcoxon(x, y)
            w_p = float(w_p)
        except ValueError:
            w_p = t_p

    return {"mean_diff": mean_diff, "cohen_dz": dz, "t_pval": t_p, "wilcoxon_pval": w_p}


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Adjust p-values across multiple comparisons using Holm-Bonferroni."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj
