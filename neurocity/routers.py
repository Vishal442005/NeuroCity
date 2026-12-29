"""Routing mechanisms for NeuroCity.

Includes:
- NSARRouter: Nonlinear Signed Attractor-Repeller routing (Theorem 1 solution).
- LinearDualPrototypeRouter: B7 control — mathematically reducible to 1 prototype.
- CosineAttractorRouter: B6 control — positive-only prototype cosine routing.
- SoftmaxRouter: Standard linear softmax MoE router (B3/B4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RouteOutput:
    """Standardized output container for all routers."""

    scores: torch.Tensor        # (B, N) raw unnormalized routing scores g_i(z)
    weights: torch.Tensor       # (B, N) dispatch weights (>=0; sum<=1 or 1 if accepted)
    mask: torch.Tensor          # (B, N) boolean active-unit mask
    quarantined: torch.Tensor   # (B,) boolean OOD/abstain flag
    z_norm: torch.Tensor        # (B, d) L2-normalized routing vector
    rep_penalty: Optional[torch.Tensor] = None   # (B, N, M_r) smooth veto activations
    attr_sim: Optional[torch.Tensor] = None      # (B, N, M_a) attractor cosine sims
    rep_sim: Optional[torch.Tensor] = None       # (B, N, M_r) repeller cosine sims


def _l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


class NSARRouter(nn.Module):
    """Nonlinear Signed Attractor-Repeller (NSAR) Router.

    Equation:
        g_i(z_hat) = alpha_i * LSE_{tau_a}(<z_hat, a_{i,m}>)
                   - beta_i  * sum_n softplus_gamma(<z_hat, r_{i,n}> - delta_{i,n})
                   + b_i^{MMU}

    Key properties:
    1. Non-collapsible: curved veto cones on S^{d-1} (Prop. 1).
    2. Lipschitz-bounded: ||grad_z g_i|| <= alpha_i + beta_i * M_r (Prop. 2).
    3. Native OOD quarantine: max_i g_i(z_hat) < tau_q (Prop. 3).
    4. Detached EMA bias balancing (aux-loss-free) when enabled.
    """

    def __init__(
        self,
        latent_dim: int,
        num_cities: int,
        num_attractors: int = 2,
        num_repellers: int = 4,
        top_k: int = 1,
        tau_a: float = 6.0,
        gamma: float = 12.0,
        init_delta: float = 0.25,
        init_alpha: float = 2.0,
        init_beta: float = 2.5,
        quarantine_tau: float = -0.25,
        multi_label: bool = False,
        use_hard_relu: bool = False,
        use_aux_free_bias: bool = True,
        bias_lr: float = 1e-3,
        use_quarantine: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_cities = num_cities
        self.num_attractors = num_attractors
        self.num_repellers = num_repellers
        self.top_k = min(top_k, num_cities)
        self.tau_a = tau_a
        self.gamma = gamma
        self.multi_label = multi_label
        self.use_hard_relu = use_hard_relu
        self.use_aux_free_bias = use_aux_free_bias
        self.bias_lr = bias_lr
        self.use_quarantine = use_quarantine

        # Learnable attractor and repeller prototype banks on S^{d-1}
        a_init = torch.randn(num_cities, num_attractors, latent_dim)
        r_init = torch.randn(num_cities, num_repellers, latent_dim)
        self.attractors = nn.Parameter(_l2_normalize(a_init))
        self.repellers = nn.Parameter(_l2_normalize(r_init))

        # Positive scales parameterized via inverse softplus
        self._alpha_raw = nn.Parameter(
            torch.full((num_cities,), math.log(math.expm1(init_alpha)))
        )
        self._beta_raw = nn.Parameter(
            torch.full((num_cities,), math.log(math.expm1(init_beta)))
        )

        # Veto cone thresholds delta_{i,n} in (0, 0.95) via sigmoid
        delta_logit = math.log(init_delta / (0.95 - init_delta))
        self._delta_raw = nn.Parameter(
            torch.full((num_cities, num_repellers), delta_logit)
        )

        # Quarantine threshold (buffer so it can be calibrated post-training on val)
        self.register_buffer("quarantine_tau", torch.tensor(float(quarantine_tau)))

        # Detached EMA load-balancing bias (DeepSeek-style aux-loss-free)
        self.register_buffer("bias", torch.zeros(num_cities))
        self.register_buffer("freq_ema", torch.full((num_cities,), self.top_k / num_cities))

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self._alpha_raw)

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self._beta_raw)

    @property
    def delta(self) -> torch.Tensor:
        return 0.95 * torch.sigmoid(self._delta_raw)

    def _phi(self, u: torch.Tensor) -> torch.Tensor:
        if self.use_hard_relu:
            return F.relu(u)
        return F.softplus(u, beta=self.gamma)

    def compute_scores(self, z: torch.Tensor):
        z_norm = _l2_normalize(z)
        a_norm = _l2_normalize(self.attractors)  # (N, M_a, d)
        r_norm = _l2_normalize(self.repellers)   # (N, M_r, d)

        # Cosine similarities
        attr_sim = torch.einsum("bd,nmd->bnm", z_norm, a_norm)  # (B, N, M_a)
        rep_sim = torch.einsum("bd,nmd->bnm", z_norm, r_norm)   # (B, N, M_r)

        # Smooth log-sum-exp max over attractors
        lse_attr = (
            torch.logsumexp(self.tau_a * attr_sim, dim=-1) - math.log(self.num_attractors)
        ) / self.tau_a  # (B, N)

        # Nonlinear thresholded veto cones over repellers
        rep_penalty = self._phi(rep_sim - self.delta.unsqueeze(0))  # (B, N, M_r)
        rep_sum = rep_penalty.sum(dim=-1)  # (B, N)

        scores = self.alpha.unsqueeze(0) * lse_attr - self.beta.unsqueeze(0) * rep_sum
        return z_norm, scores, attr_sim, rep_sim, rep_penalty

    def forward(self, z: torch.Tensor, update_bias: bool = True) -> RouteOutput:
        z_norm, raw_scores, attr_sim, rep_sim, rep_penalty = self.compute_scores(z)

        # Bias is used ONLY for discrete dispatch selection, never to corrupt raw OOD score
        sel_scores = raw_scores + (self.bias.unsqueeze(0) if self.use_aux_free_bias else 0.0)

        # OOD Quarantine check on unnormalized signed raw score
        max_raw = raw_scores.max(dim=-1).values  # (B,)
        if self.use_quarantine:
            quarantined = max_raw < self.quarantine_tau
        else:
            quarantined = torch.zeros_like(max_raw, dtype=torch.bool)

        if self.multi_label:
            mask = (raw_scores >= self.quarantine_tau)
            # Enforce at most top_k active cities
            if self.top_k < self.num_cities:
                topk_idx = sel_scores.topk(self.top_k, dim=-1).indices
                topk_mask = torch.zeros_like(mask)
                topk_mask.scatter_(-1, topk_idx, True)
                mask = mask & topk_mask
            weights = torch.sigmoid(3.0 * (raw_scores - self.quarantine_tau)) * mask.float()
            w_sum = weights.sum(dim=-1, keepdim=True)
            weights = torch.where(w_sum > 1e-8, weights / (w_sum + 1e-8), weights)
        else:
            topk_idx = sel_scores.topk(self.top_k, dim=-1).indices
            mask = torch.zeros_like(raw_scores, dtype=torch.bool)
            mask.scatter_(-1, topk_idx, True)
            if self.use_quarantine:
                mask = mask & (~quarantined).unsqueeze(-1)
            # Masked softmax strictly over selected active subset
            masked_logits = raw_scores.masked_fill(~mask, -1e9)
            weights = F.softmax(masked_logits, dim=-1) * mask.float()
            # Ensure quarantined rows have exact zero weight
            weights = weights * (~quarantined).float().unsqueeze(-1)

        # Update detached EMA load-balancing bias during training
        if self.training and update_bias and self.use_aux_free_bias:
            with torch.no_grad():
                batch_freq = mask.float().mean(dim=0)
                self.freq_ema.mul_(0.95).add_(0.05 * batch_freq)
                target = self.top_k / self.num_cities
                self.bias.add_(self.bias_lr * torch.sign(target - self.freq_ema))
                self.bias.clamp_(-1.5, 1.5)

        return RouteOutput(
            scores=raw_scores,
            weights=weights,
            mask=mask,
            quarantined=quarantined,
            z_norm=z_norm,
            rep_penalty=rep_penalty,
            attr_sim=attr_sim,
            rep_sim=rep_sim,
        )

    def orthogonality_loss(self, rho: float = 0.1, rho_r: float = 0.2) -> torch.Tensor:
        """Anti-collapse regularizer separating attractors from repellers & diversifying repellers."""
        a = _l2_normalize(self.attractors)  # (N, M_a, d)
        r = _l2_normalize(self.repellers)   # (N, M_r, d)

        # Inter-bank: keep repellers from canceling attractors
        ar = torch.einsum("nmd,nkd->nmk", a, r)
        loss_ar = F.relu(ar - rho).pow(2).mean()

        # Intra-bank repeller diversity
        if self.num_repellers > 1:
            rr = torch.einsum("nmd,nkd->nmk", r, r)
            eye = torch.eye(self.num_repellers, device=r.device).unsqueeze(0)
            off = rr * (1.0 - eye)
            loss_rr = F.relu(off - rho_r).pow(2).sum() / (
                self.num_cities * self.num_repellers * (self.num_repellers - 1)
            )
        else:
            loss_rr = torch.zeros((), device=r.device)

        return loss_ar + loss_rr

    def effective_repeller_rank(self) -> float:
        """Diagnostic: average effective rank (exp entropy of singular values) of repeller banks."""
        with torch.no_grad():
            r = _l2_normalize(self.repellers)
            ranks = []
            for i in range(self.num_cities):
                s = torch.linalg.svdvals(r[i])
                p = s / (s.sum() + 1e-8)
                ent = -(p * (p + 1e-12).log()).sum().item()
                ranks.append(math.exp(ent))
            return float(sum(ranks) / len(ranks))

    def hybrid_ood_score(self, route: RouteOutput, temp: float = 1.0, veto_eta: float = 1.0) -> torch.Tensor:
        """Upgraded H3 OOD Score: Attractor-Basin Energy minus Veto-Cone Repulsion.

        Fixes the pure-raw-score blind spot for far-field orthogonal OOD while preserving
        sharp near-manifold Trojan/hybrid veto rejection. Higher = MORE in-distribution.
        """
        energy = temp * torch.logsumexp(route.scores / temp, dim=-1)  # (B,)
        if route.rep_penalty is not None:
            # Minimum repulsion across Cities (if EVERY City vetoes, strongly OOD!)
            min_rep = route.rep_penalty.sum(dim=-1).min(dim=-1).values  # (B,)
            return energy - veto_eta * min_rep
        return energy


class LinearDualPrototypeRouter(nn.Module):
    """B7 Decisive Control: Naive linear signed cosine router from original draft.

    g_i(z) = alpha_i * cos(z, a_i) - beta_i * cos(z, r_i)

    By Theorem 1, this collapses identically to ||w_i|| * cos(z, w_i) where
    w_i = alpha_i * a_hat_i - beta_i * r_hat_i.
    """

    def __init__(
        self,
        latent_dim: int,
        num_cities: int,
        top_k: int = 1,
        init_alpha: float = 2.0,
        init_beta: float = 2.0,
        beta_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.num_cities = num_cities
        self.top_k = min(top_k, num_cities)
        self.beta_enabled = beta_enabled

        self.attractors = nn.Parameter(_l2_normalize(torch.randn(num_cities, latent_dim)))
        self.repellers = nn.Parameter(_l2_normalize(torch.randn(num_cities, latent_dim)))
        self._alpha_raw = nn.Parameter(
            torch.full((num_cities,), math.log(math.expm1(init_alpha)))
        )
        self._beta_raw = nn.Parameter(
            torch.full((num_cities,), math.log(math.expm1(init_beta)))
        )

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self._alpha_raw)

    @property
    def beta(self) -> torch.Tensor:
        if not self.beta_enabled:
            return torch.zeros_like(self._alpha_raw)
        return F.softplus(self._beta_raw)

    def equivalent_single_vector(self) -> torch.Tensor:
        """Exact closed-form w_i from Theorem 1."""
        return (
            self.alpha.unsqueeze(-1) * _l2_normalize(self.attractors)
            - self.beta.unsqueeze(-1) * _l2_normalize(self.repellers)
        )

    def forward(self, z: torch.Tensor, update_bias: bool = True) -> RouteOutput:
        z_norm = _l2_normalize(z)
        a_norm = _l2_normalize(self.attractors)
        r_norm = _l2_normalize(self.repellers)

        cos_a = torch.matmul(z_norm, a_norm.T)
        cos_r = torch.matmul(z_norm, r_norm.T)
        scores = self.alpha.unsqueeze(0) * cos_a - self.beta.unsqueeze(0) * cos_r

        topk_idx = scores.topk(self.top_k, dim=-1).indices
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)
        masked_logits = scores.masked_fill(~mask, -1e9)
        weights = F.softmax(masked_logits, dim=-1) * mask.float()

        return RouteOutput(
            scores=scores,
            weights=weights,
            mask=mask,
            quarantined=torch.zeros(z.size(0), dtype=torch.bool, device=z.device),
            z_norm=z_norm,
            attr_sim=cos_a.unsqueeze(-1),
            rep_sim=cos_r.unsqueeze(-1),
        )


class CosineAttractorRouter(LinearDualPrototypeRouter):
    """B6 Control: Positive-only cosine prototype router (beta = 0)."""

    def __init__(self, latent_dim: int, num_cities: int, top_k: int = 1, init_alpha: float = 2.0):
        super().__init__(
            latent_dim=latent_dim,
            num_cities=num_cities,
            top_k=top_k,
            init_alpha=init_alpha,
            init_beta=0.01,
            beta_enabled=False,
        )


class SoftmaxRouter(nn.Module):
    """Standard linear top-k softmax router (used in B3 Flat MoE, B4 H-MoE, B8 Aux-Free Flat MoE)."""

    def __init__(
        self,
        latent_dim: int,
        num_units: int,
        top_k: int = 1,
        use_aux_free_bias: bool = False,
        bias_lr: float = 1e-3,
    ) -> None:
        super().__init__()
        self.num_units = num_units
        self.top_k = min(top_k, num_units)
        self.use_aux_free_bias = use_aux_free_bias
        self.bias_lr = bias_lr
        self.gate = nn.Linear(latent_dim, num_units, bias=True)
        self.register_buffer("bias", torch.zeros(num_units))
        self.register_buffer("freq_ema", torch.full((num_units,), self.top_k / num_units))

    def forward(self, z: torch.Tensor, update_bias: bool = True) -> RouteOutput:
        raw_scores = self.gate(z)
        sel_scores = raw_scores + (self.bias.unsqueeze(0) if self.use_aux_free_bias else 0.0)

        topk_idx = sel_scores.topk(self.top_k, dim=-1).indices
        mask = torch.zeros_like(raw_scores, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)

        masked_logits = raw_scores.masked_fill(~mask, -1e9)
        weights = F.softmax(masked_logits, dim=-1) * mask.float()

        if self.training and update_bias and self.use_aux_free_bias:
            with torch.no_grad():
                batch_freq = mask.float().mean(dim=0)
                self.freq_ema.mul_(0.95).add_(0.05 * batch_freq)
                target = self.top_k / self.num_units
                self.bias.add_(self.bias_lr * torch.sign(target - self.freq_ema))
                self.bias.clamp_(-1.5, 1.5)

        return RouteOutput(
            scores=raw_scores,
            weights=weights,
            mask=mask,
            quarantined=torch.zeros(z.size(0), dtype=torch.bool, device=z.device),
            z_norm=_l2_normalize(z),
        )
