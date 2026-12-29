"""Zero-Forgetting Surgical Repeller Patching (Theorem 2) & Certified Routing-Hijack
Robustness Radius (Theorem 3) for deployed frozen NSAR routers.

Provides:
1. NSARPatch: A single hard-thresholded veto cone (r_p, delta_p, beta_p) attached to
   one target City i WITHOUT touching ANY existing router or expert weights.
   - Theorem 2 (Exact Locality): Delta g_i(z_hat) == 0.0 EXACTLY for every input with
     <z_hat, r_p> <= delta_p.
2. SurgicalRepellerPatcher: Identifies an offending failure/backdoor cluster on a
   frozen deployed model, computes the exact safe aperture delta_p guaranteeing
   <= max_collateral impact on clean old data, and appends O(d) floats in milliseconds.
3. certified_routing_radius(): Closed-form L2/angular certified robustness radius R(z_hat)
   using the tight local/global NSAR Lipschitz constant (Theorem 3).
4. pgd_routing_attack(): Strong spherical PGD adversary attempting to hijack routing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .routers import NSARRouter, _l2_normalize


@dataclass
class SurgicalPatch:
    city_idx: int
    repeller: torch.Tensor   # (d,) unit vector on S^{d-1}
    delta: float             # spherical cap threshold in (0, 1)
    beta: float              # positive veto strength
    patch_time_ms: float
    clean_max_sim: float     # max cosine sim observed on clean old data of target City


class PatchedNSARRouter(nn.Module):
    """Wraps a frozen NSARRouter with O(K * d) exact-locality hard-ReLU veto patches."""

    def __init__(self, base_router: NSARRouter) -> None:
        super().__init__()
        self.base_router = base_router
        self.num_cities = base_router.num_cities
        self.latent_dim = base_router.latent_dim
        self.patches: List[SurgicalPatch] = []

    def add_patch(self, patch: SurgicalPatch) -> None:
        self.patches.append(patch)

    def clear_patches(self) -> None:
        self.patches.clear()

    def score_delta(self, z_hat: torch.Tensor) -> torch.Tensor:
        """Exact perturbation Delta g(z_hat) induced by all surgical patches."""
        delta_g = torch.zeros(z_hat.size(0), self.num_cities, device=z_hat.device, dtype=z_hat.dtype)
        for p in self.patches:
            r = p.repeller.to(z_hat.device, z_hat.dtype)
            sim = torch.matmul(z_hat, r)  # (B,)
            # Hard ReLU ensures EXACT 0.000000 outside spherical cap <z, r> <= delta!
            veto = F.relu(sim - p.delta) * p.beta
            delta_g[:, p.city_idx] = delta_g[:, p.city_idx] - veto
        return delta_g

    def forward(self, z: torch.Tensor, update_bias: bool = False):
        out = self.base_router(z, update_bias=update_bias)
        if not self.patches:
            return out
        dg = self.score_delta(out.z_norm)
        new_scores = out.scores + dg
        k = self.base_router.top_k
        topk_idx = new_scores.topk(k, dim=-1).indices
        mask = torch.zeros_like(new_scores, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)
        if self.base_router.use_quarantine:
            quarantined = new_scores.max(dim=-1).values < self.base_router.quarantine_tau
            mask = mask & (~quarantined).unsqueeze(-1)
        else:
            quarantined = torch.zeros(z.size(0), dtype=torch.bool, device=z.device)
        w = F.softmax(new_scores.masked_fill(~mask, -1e9), dim=-1) * mask.float()
        w = w * (~quarantined).float().unsqueeze(-1)
        out.scores = new_scores
        out.weights = w
        out.mask = mask
        out.quarantined = quarantined
        return out


def compute_surgical_patch(
    patched_router: PatchedNSARRouter,
    z_bad: torch.Tensor,
    bad_wrong_city: int,
    z_clean_target: torch.Tensor,
    safety_margin: float = 0.02,
    min_delta: float = 0.15,
    max_delta: float = 0.96,
    override_margin: float = 0.5,
) -> SurgicalPatch:
    """Synthesize ONE exact-locality veto patch blocking `z_bad` from `bad_wrong_city`
    while guaranteeing ZERO collateral damage on `z_clean_target` (whenever separable).
    """
    t0 = time.perf_counter()
    with torch.no_grad():
        zb = _l2_normalize(z_bad)
        zc = _l2_normalize(z_clean_target)
        # Optimal repeller direction = normalized mean of offending failure cluster
        r = _l2_normalize(zb.mean(dim=0, keepdim=True)).squeeze(0)

        sim_bad = torch.matmul(zb, r)
        sim_clean = torch.matmul(zc, r)
        clean_max = float(sim_clean.max().item()) if sim_clean.numel() > 0 else -1.0

        # Choose delta strictly ABOVE clean_max (exact zero forgetting!) if possible,
        # while staying strictly BELOW bad cluster's minimum similarity
        bad_low = float(torch.quantile(sim_bad, 0.10).item())
        if clean_max + safety_margin < bad_low:
            # Strict exact-zero collateral damage possible!
            delta = clean_max + safety_margin
        else:
            # Pick tight high-precision cap inside clean tail (minimizes collateral impact)
            delta = max(min_delta, min(max_delta, float(torch.quantile(sim_clean, 0.99).item()) + safety_margin))
            if delta >= float(sim_bad.max().item()) - 0.02:
                delta = max(min_delta, float(sim_bad.median().item()) - 0.08)

        # Solve closed-form beta so veto pushes wrong City score below runner-up by override_margin
        base_out = patched_router(zb)
        s_wrong = base_out.scores[:, bad_wrong_city]
        other_mask = torch.ones(patched_router.num_cities, dtype=torch.bool, device=zb.device)
        other_mask[bad_wrong_city] = False
        s_second = base_out.scores[:, other_mask].max(dim=-1).values
        gap = (s_wrong - s_second + override_margin).clamp(min=0.0)
        pen = (sim_bad - delta).clamp(min=1e-3)
        needed_beta = float(torch.quantile(gap / pen, 0.90).item())
        beta = max(1.0, min(80.0, needed_beta))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SurgicalPatch(
        city_idx=bad_wrong_city,
        repeller=r.detach().clone(),
        delta=float(delta),
        beta=float(beta),
        patch_time_ms=float(elapsed_ms),
        clean_max_sim=clean_max,
    )


def compute_multicap_surgical_patches(
    patched_router: PatchedNSARRouter,
    z_bad: torch.Tensor,
    bad_wrong_city: int,
    z_clean_target: torch.Tensor,
    num_subcaps: int = 4,
    clean_quantile: float = 1.0,
    safety_margin: float = 0.02,
    min_delta: float = 0.15,
    max_delta: float = 0.97,
    override_margin: float = 0.5,
    kmeans_iters: int = 12,
    seed: int = 0,
) -> List[SurgicalPatch]:
    """Theorem 5: Synthesize a multi-cap hard-ReLU veto bank covering non-isotropic or
    multi-modal hijacking pockets on S^{d-1} while preserving exact zero-collateral
    invariance outside the UNION of active caps.

    - When ``clean_quantile == 1.0``, each sub-cap tries to set delta strictly above
      ``max(sim_clean) + safety_margin`` (exact zero collateral on clean target data).
    - Lower ``clean_quantile`` (e.g., 0.99, 0.97, 0.95, 0.90) traces the exact
      precision-recall Pareto frontier between hijack suppression and clean forgetting.
    """
    t0 = time.perf_counter()
    with torch.no_grad():
        zb = _l2_normalize(z_bad)
        zc = _l2_normalize(z_clean_target)
        n_bad = zb.size(0)
        k = max(1, min(num_subcaps, max(1, n_bad // 4)))

        if k == 1 or n_bad < 6:
            labels = torch.zeros(n_bad, dtype=torch.long, device=zb.device)
            k = 1
        else:
            # Deterministic farthest-point seeding on S^{d-1} for reproducible sub-caps
            g = torch.Generator(device=zb.device)
            g.manual_seed(seed)
            first = int(torch.randint(0, n_bad, (1,), generator=g, device=zb.device).item())
            centers = [zb[first]]
            for _ in range(1, k):
                cmat = torch.stack(centers, dim=0)  # (m, d)
                max_sim = torch.matmul(zb, cmat.T).max(dim=-1).values
                nxt = int(max_sim.argmin().item())
                centers.append(zb[nxt])
            C = _l2_normalize(torch.stack(centers, dim=0))
            for _ in range(kmeans_iters):
                sims = torch.matmul(zb, C.T)
                labels = sims.argmax(dim=-1)
                new_C = []
                for j in range(k):
                    m = labels == j
                    if m.any():
                        new_C.append(_l2_normalize(zb[m].mean(dim=0, keepdim=True)).squeeze(0))
                    else:
                        new_C.append(C[j])
                C = torch.stack(new_C, dim=0)
            labels = torch.matmul(zb, C.T).argmax(dim=-1)

        # Precompute base scores once; sequential delta accounts for already-added sub-caps
        base_scores = patched_router(zb).scores.clone()
        other_mask = torch.ones(patched_router.num_cities, dtype=torch.bool, device=zb.device)
        other_mask[bad_wrong_city] = False
        s_second = base_scores[:, other_mask].max(dim=-1).values

        patches: List[SurgicalPatch] = []
        for j in range(k):
            sub_idx = labels == j
            if sub_idx.sum().item() < 2:
                continue
            z_sub = zb[sub_idx]
            r = _l2_normalize(z_sub.mean(dim=0, keepdim=True)).squeeze(0)
            sim_sub = torch.matmul(z_sub, r)
            sim_clean = torch.matmul(zc, r)
            clean_max = float(sim_clean.max().item()) if sim_clean.numel() > 0 else -1.0

            if clean_quantile >= 1.0:
                bad_low = float(torch.quantile(sim_sub, 0.15).item())
                if clean_max + safety_margin < bad_low:
                    delta = clean_max + safety_margin
                else:
                    delta = max(min_delta, min(max_delta, float(torch.quantile(sim_clean, 0.995).item()) + safety_margin))
                    if delta >= float(sim_sub.max().item()) - 0.01:
                        delta = max(min_delta, float(sim_sub.median().item()) - 0.06)
            else:
                q_val = float(torch.quantile(sim_clean, clean_quantile).item()) if sim_clean.numel() > 0 else min_delta
                delta = max(min_delta, min(max_delta, q_val + safety_margin))
                # Ensure sub-cap actually covers the sub-cluster core
                cap_hi = float(torch.quantile(sim_sub, 0.85).item()) - 0.01
                if delta > cap_hi:
                    delta = max(min_delta, cap_hi)

            # Solve closed-form beta for this sub-cap accounting for existing penalties
            s_wrong = base_scores[:, bad_wrong_city]
            for prev in patches:
                s_wrong = s_wrong - F.relu(torch.matmul(zb, prev.repeller.to(zb.device, zb.dtype)) - prev.delta) * prev.beta
            gap = (s_wrong[sub_idx] - s_second[sub_idx] + override_margin).clamp(min=0.0)
            if gap.max().item() <= 1e-6:
                continue
            pen = (sim_sub - delta).clamp(min=1e-3)
            needed_beta = float(torch.quantile(gap / pen, 0.90).item())
            beta = max(1.0, min(80.0, needed_beta))

            patches.append(SurgicalPatch(
                city_idx=bad_wrong_city,
                repeller=r.detach().clone(),
                delta=float(delta),
                beta=float(beta),
                patch_time_ms=0.0,
                clean_max_sim=clean_max,
            ))

    total_ms = (time.perf_counter() - t0) * 1000.0
    if patches:
        per_ms = total_ms / len(patches)
        for p in patches:
            p.patch_time_ms = float(per_ms)
    return patches


def certified_routing_radius(
    router: NSARRouter,
    z: torch.Tensor,
    patches: Optional[List[SurgicalPatch]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Theorem 3: Exact closed-form L2 certified routing-hijack radius R(z_hat) on S^{d-1}.

    Guarantees: For EVERY perturbed unit vector z' with ||z' - z_hat||_2 < R(z_hat),
        argmax_i g_i(z') == argmax_i g_i(z_hat).

    Returns: (pred_city (B,), certified_l2_radius (B,))
    """
    with torch.no_grad():
        z_hat = _l2_normalize(z)
        _, base_scores, _, _, _ = router.compute_scores(z_hat)
        scores = base_scores
        # Per-city global Lipschitz bound L_i = alpha_i + beta_i * M_r (+ patch betas)
        L = router.alpha + router.beta * router.num_repellers  # (N_C,)
        L = L.clone()
        if patches:
            for p in patches:
                r = p.repeller.to(z_hat.device, z_hat.dtype)
                veto = F.relu(torch.matmul(z_hat, r) - p.delta) * p.beta
                scores[:, p.city_idx] = scores[:, p.city_idx] - veto
                L[p.city_idx] = L[p.city_idx] + p.beta

        top2 = scores.topk(2, dim=-1)
        pred = top2.indices[:, 0]
        g_top1 = top2.values[:, 0]

        # Exact pairwise certified radius: min_{j != pred} (g_pred - g_j) / (L_pred + L_j)
        B, N = scores.shape
        radii = torch.full((B,), float("inf"), device=z_hat.device)
        L_pred = L[pred]
        g_pred = g_top1
        for j in range(N):
            is_other = pred != j
            r_j = (g_pred - scores[:, j]) / (L_pred + L[j] + 1e-12)
            radii = torch.where(is_other, torch.minimum(radii, r_j), radii)
        radii = radii.clamp(min=0.0)
        return pred, radii


def local_certified_routing_radius(
    router: NSARRouter,
    z: torch.Tensor,
    patches: Optional[List[SurgicalPatch]] = None,
    eps_candidates: Optional[List[float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Theorem 3b: Local Cap-Aware Certified Routing-Hijack Radius on S^{d-1}.

    Requires hard-ReLU veto cones (router.use_hard_relu=True) so inactive caps
    contribute EXACTLY zero Lipschitz slope inside ||z' - z_hat||_2 <= eps!

    By Cauchy-Schwarz, for every z' with ||z' - z_hat||_2 <= eps:
        <z', r_n> <= <z_hat, r_n> + eps.
    Therefore repeller n is IDENTICALLY INACTIVE on the entire eps-ball whenever
        <z_hat, r_n> + eps <= delta_n.
    Dropping inactive repellers gives a strictly tighter, provably sound local
    Lipschitz constant L_i^{loc}(z_hat, eps) <= L_i^{glob}.

    For each sample, returns the LARGEST certified eps in `eps_candidates`
    satisfying:
        min_{j != c*} [g_{c*}(z_hat) - g_j(z_hat)] / [L_{c*}^{loc}(z_hat, eps) + L_j^{loc}(z_hat, eps)] > eps,
    along with the global radius for direct tightness comparison.
    """
    assert router.use_hard_relu, "Theorem 3b exact inactive-cap pruning requires router.use_hard_relu=True!"
    if eps_candidates is None:
        eps_candidates = [
            0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06,
            0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40,
        ]
    eps_sorted = sorted(eps_candidates)

    with torch.no_grad():
        z_hat = _l2_normalize(z)
        _, base_scores, _, rep_sim, _ = router.compute_scores(z_hat)
        scores = base_scores.clone()
        if patches:
            for p in patches:
                r = p.repeller.to(z_hat.device, z_hat.dtype)
                scores[:, p.city_idx] -= F.relu(torch.matmul(z_hat, r) - p.delta) * p.beta

        B, N = scores.shape
        pred = scores.argmax(dim=-1)
        g_pred = scores.gather(1, pred.unsqueeze(1)).squeeze(1)

        # Global radius baseline
        _, r_glob = certified_routing_radius(router, z_hat, patches=patches)

        alpha = router.alpha    # (N,)
        beta = router.beta      # (N,)
        delta = router.delta    # (N, M_r)

        # Precompute patch similarities once
        patch_sims = []
        if patches:
            for p in patches:
                r = p.repeller.to(z_hat.device, z_hat.dtype)
                patch_sims.append((p, torch.matmul(z_hat, r)))  # (B,)

        best_loc_eps = r_glob.clone()
        for eps in eps_sorted:
            # Active repeller indicator: 1 iff <z_hat, r_{i,n}> + eps > delta_{i,n}
            active_mask = (rep_sim + eps > delta.unsqueeze(0)).float()  # (B, N, M_r)
            L_loc = alpha.unsqueeze(0) + beta.unsqueeze(0) * active_mask.sum(dim=-1)  # (B, N)
            if patch_sims:
                for p, psim in patch_sims:
                    p_act = (psim + eps > p.delta).float()
                    L_loc[:, p.city_idx] = L_loc[:, p.city_idx] + p.beta * p_act

            L_pred = L_loc.gather(1, pred.unsqueeze(1)).squeeze(1)
            # Check pairwise margin / (L_pred + L_j) > eps for ALL j != pred
            all_ok = torch.ones(B, dtype=torch.bool, device=z_hat.device)
            for j in range(N):
                is_other = pred != j
                rad_j = (g_pred - scores[:, j]) / (L_pred + L_loc[:, j] + 1e-12)
                all_ok = all_ok & (~is_other | (rad_j > eps))
            best_loc_eps = torch.where(all_ok, torch.maximum(best_loc_eps, torch.tensor(eps, device=z_hat.device)), best_loc_eps)

        return pred, best_loc_eps, r_glob


def pgd_routing_attack(
    router: NSARRouter,
    z: torch.Tensor,
    eps: float,
    steps: int = 12,
    patches: Optional[List[SurgicalPatch]] = None,
) -> torch.Tensor:
    """Spherical L2 PGD adversary attempting to flip top-1 City routing within ||z' - z_hat||_2 <= eps."""
    with torch.no_grad():
        z0 = _l2_normalize(z)
        _, s0, _, _, _ = router.compute_scores(z0)
        if patches:
            for p in patches:
                r = p.repeller.to(z0.device, z0.dtype)
                s0[:, p.city_idx] -= F.relu(torch.matmul(z0, r) - p.delta) * p.beta
        orig_city = s0.argmax(dim=-1)

    z_adv = z0.clone()
    step_size = max(eps / 3.0, 1e-4)
    for _ in range(steps):
        z_adv = z_adv.detach().requires_grad_(True)
        _, s, _, _, _ = router.compute_scores(z_adv)
        if patches:
            for p in patches:
                r = p.repeller.to(z_adv.device, z_adv.dtype)
                s = s.clone()
                s[:, p.city_idx] = s[:, p.city_idx] - F.relu(torch.matmul(z_adv, r) - p.delta) * p.beta
        # Maximize cross-entropy away from orig_city (hijack!)
        loss = F.cross_entropy(s, orig_city)
        grad = torch.autograd.grad(loss, z_adv)[0]
        g_norm = grad.norm(dim=-1, keepdim=True) + 1e-12
        z_new = z_adv.detach() + step_size * (grad / g_norm)
        # Project onto intersection of unit sphere and L2 ball around z0
        delta = z_new - z0
        d_norm = delta.norm(dim=-1, keepdim=True)
        delta = torch.where(d_norm > eps, delta * (eps / (d_norm + 1e-12)), delta)
        z_adv = _l2_normalize(z0 + delta)
    return z_adv
