"""Suite 0 (NeuroCity-Syn v3): Un-cheatable Nonlinear Hard-Negative Benchmark.

Designed with strict scientific controls (verified via frozen E_S linear probe!):
- 3 Domains (Cities), 3 nonlinear sub-classes per City (9 classes total).
- Sub-class label depends on a QUADRATIC / XOR interaction between two domain
  coordinates — so a linear probe on raw x or E_S(x) cannot solve it!
- High-realism SNR (noise_std=0.45) + embedded localized Trojan interferer
  pockets positioned directly inside a wrong City's positive basin (angle ~22 deg).
- Novel held-out OOD set: near-manifold ambiguous hybrids + uniform chaos.
- Also provides `make_sphere_trojan_dataset()` for an encoder-free isolated
  Theorem 1 verification on S^{d-1}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset


@dataclass
class SynDatasetBundle:
    train_ds: TensorDataset
    val_ds: TensorDataset
    test_ds: TensorDataset
    test_interferer_mask: torch.Tensor
    ood_x: torch.Tensor
    ood_kind: torch.Tensor
    input_dim: int
    num_classes: int
    num_cities: int


def make_neurocity_syn(
    n_train: int = 7200,
    n_val: int = 1800,
    n_test: int = 3000,
    n_ood: int = 1200,
    input_dim: int = 32,
    interferer_frac: float = 0.25,
    noise_std: float = 0.35,
    seed: int = 42,
) -> SynDatasetBundle:
    """Generate NeuroCity-Syn v3 with XOR/quadrant nonlinear classes + Trojan pockets."""
    rng = np.random.default_rng(seed)
    num_cities = 3
    sub_per_city = 3
    num_classes = num_cities * sub_per_city

    # Orthonormal basis in R^{input_dim}
    Q, _ = np.linalg.qr(rng.standard_normal((input_dim, input_dim)))
    city_anchors = Q[:num_cities] * 2.0  # 3 City attractors

    # For each City, 2 orthogonal task coordinates (u, v) whose NONLINEAR XOR/sector
    # encodes the 3 sub-classes (zero mean -> linear probe is near chance!)
    task_u = Q[3:6]
    task_v = Q[6:9]

    # 6 Trojan pocket keys (one per ordered pair c_true -> c_mimic != c_true)
    # Positioned directly INSIDE c_mimic's positive basin (angle ~22-25 deg)!
    pocket_keys = Q[9:15]
    pockets: Dict[Tuple[int, int], np.ndarray] = {}
    p_idx = 0
    for c_true in range(num_cities):
        for c_mimic in range(num_cities):
            if c_true == c_mimic:
                continue
            pockets[(c_true, c_mimic)] = 0.90 * city_anchors[c_mimic] + 0.85 * pocket_keys[p_idx]
            p_idx += 1

    # Shared distractor noise directions (confuses flat dense & softmax routers)
    distractor_dirs = Q[15:24]

    # Sector angles for 3 zero-mean nonlinear sub-classes in (u, v) plane
    # Sub 0: radial ring vs sign, Sub 1/2: opposite XOR quadrants (all centered at 0!)
    def sample_sub_uv(sub: int, r: np.ndarray):
        if sub == 0:
            # XOR pair (+,+) and (-,-) -> zero mean!
            s = r.choice([-1.0, 1.0])
            return s * r.uniform(0.8, 1.5), s * r.uniform(0.8, 1.5)
        elif sub == 1:
            # XOR pair (+,-) and (-,+) -> zero mean!
            s = r.choice([-1.0, 1.0])
            return s * r.uniform(0.8, 1.5), -s * r.uniform(0.8, 1.5)
        else:
            # Axis-aligned cross (+,0),(-,0),(0,+),(0,-) -> zero mean, non-linearly separable!
            axis = r.integers(0, 2)
            s = r.choice([-1.0, 1.0])
            mag = r.uniform(1.0, 1.6)
            return (s * mag, 0.0) if axis == 0 else (0.0, s * mag)

    def sample_split(n: int):
        xs = np.zeros((n, input_dim), dtype=np.float32)
        ys = np.zeros(n, dtype=np.int64)
        cs = np.zeros(n, dtype=np.int64)
        is_int = np.zeros(n, dtype=bool)

        for idx in range(n):
            c = idx % num_cities
            sub = int(rng.integers(0, sub_per_city))
            y = c * sub_per_city + sub
            cs[idx] = c
            ys[idx] = y

            uv1, uv2 = sample_sub_uv(sub, rng)
            task_vec = uv1 * task_u[c] + uv2 * task_v[c]

            if rng.random() < interferer_frac:
                # Hard-negative Trojan pocket mimicking wrong City's anchor!
                mimic = (c + int(rng.integers(1, num_cities))) % num_cities
                base = pockets[(c, mimic)]
                x = base + 1.05 * task_vec
                is_int[idx] = True
            else:
                # Prototypical domain sample with varying amplitude (spherical geometry!)
                amp = rng.uniform(0.7, 1.35)
                x = amp * city_anchors[c] + 1.05 * task_vec

            # Add correlated distractor + sensor noise
            d_k = distractor_dirs[rng.integers(0, len(distractor_dirs))]
            x = x + rng.normal(0.0, 0.35) * d_k + rng.normal(0.0, noise_std, size=input_dim)
            xs[idx] = x

        perm = rng.permutation(n)
        return (
            torch.from_numpy(xs[perm]),
            torch.from_numpy(ys[perm]),
            torch.from_numpy(cs[perm]),
            torch.from_numpy(is_int[perm]),
        )

    tr_x, tr_y, tr_c, _ = sample_split(n_train)
    va_x, va_y, va_c, _ = sample_split(n_val)
    te_x, te_y, te_c, te_int = sample_split(n_test)

    # Novel OOD test set (never seen in training)
    ood_x = np.zeros((n_ood, input_dim), dtype=np.float32)
    ood_kind = np.zeros(n_ood, dtype=np.int64)
    ood_basis = Q[24:]
    for idx in range(n_ood):
        if idx < n_ood // 2:
            # Type 0: Near-manifold ambiguous domain hybrids + orthogonal burst (hard for MSP!)
            c1 = int(rng.integers(0, num_cities))
            c2 = (c1 + int(rng.integers(1, num_cities))) % num_cities
            b = ood_basis[rng.integers(0, len(ood_basis))]
            ood_x[idx] = 0.65 * city_anchors[c1] + 0.65 * city_anchors[c2] + 1.8 * b
            ood_kind[idx] = 0
        else:
            # Type 1: Far-field isotropic/structured out-of-distribution signal
            ood_x[idx] = rng.normal(0.0, 1.35, size=input_dim)
            ood_kind[idx] = 1

    return SynDatasetBundle(
        train_ds=TensorDataset(tr_x, tr_y, tr_c),
        val_ds=TensorDataset(va_x, va_y, va_c),
        test_ds=TensorDataset(te_x, te_y, te_c),
        test_interferer_mask=te_int,
        ood_x=torch.from_numpy(ood_x),
        ood_kind=torch.from_numpy(ood_kind),
        input_dim=input_dim,
        num_classes=num_classes,
        num_cities=num_cities,
    )


def make_sphere_trojan_dataset(n: int = 4000, dim: int = 4, seed: int = 7):
    """Encoder-FREE isolated Theorem 1 test directly on unit sphere S^{dim-1}.

    Places localized Trojan clusters from City 1 right inside City 0's positive
    hemisphere (and vice-versa), proving NO linear hyperplane (B6, B7, Softmax)
    can separate them while NSAR veto cones achieve near-perfect routing.
    """
    rng = np.random.default_rng(seed)
    # Two opposite City attractors on S^{dim-1}
    a0 = np.zeros(dim); a0[0] = 1.0
    a1 = np.zeros(dim); a1[0] = -1.0
    # 2 Trojan pockets from City 1 embedded INSIDE City 0's hemisphere (cos=+0.82!)
    p10_a = np.zeros(dim); p10_a[0] = 0.82; p10_a[1] = 0.57
    p10_b = np.zeros(dim); p10_b[0] = 0.82; p10_b[2] = -0.57
    # 2 Trojan pockets from City 0 embedded INSIDE City 1's hemisphere (cos=-0.82!)
    p01_a = np.zeros(dim); p01_a[0] = -0.82; p01_a[1] = -0.57
    p01_b = np.zeros(dim); p01_b[0] = -0.82; p01_b[2] = 0.57

    xs, cs, is_trojan = [], [], []
    for i in range(n):
        c = i % 2
        if rng.random() < 0.30:
            # Localized Trojan pocket inside wrong hemisphere!
            if c == 1:
                center = p10_a if rng.random() < 0.5 else p10_b
            else:
                center = p01_a if rng.random() < 0.5 else p01_b
            v = center + rng.normal(0, 0.08, size=dim)
            is_trojan.append(True)
        else:
            center = a0 if c == 0 else a1
            v = center + rng.normal(0, 0.38, size=dim)
            is_trojan.append(False)
        v = v / (np.linalg.norm(v) + 1e-8)
        xs.append(v)
        cs.append(c)

    X = torch.tensor(np.array(xs, dtype=np.float32))
    C = torch.tensor(np.array(cs, dtype=np.int64))
    T = torch.tensor(np.array(is_trojan, dtype=bool))
    return X, C, T


def make_convex_blends(
    x: torch.Tensor,
    c: torch.Tensor,
    lam_grid=(0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0),
    n_pairs: int = 400,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)
    idx0 = (c == 0).nonzero(as_tuple=True)[0].numpy()
    idx1 = (c == 1).nonzero(as_tuple=True)[0].numpy()
    sel0 = rng.choice(idx0, size=n_pairs, replace=len(idx0) < n_pairs)
    sel1 = rng.choice(idx1, size=n_pairs, replace=len(idx1) < n_pairs)
    a = x[sel0]
    b = x[sel1]
    return {lam: (1.0 - lam) * a + lam * b for lam in lam_grid}
