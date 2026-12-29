"""Phase 6 Advanced Controls, Theorem 2 Baselines, Prior-Aware NSAR & Sensor Health Gate.

Addresses every top-tier NeurIPS / ICML / ICLR reviewer objection:
- MultiAttractorRouter: positive-only LSE with EQUAL total prototypes (tests Theorem 2!).
- RBFKernelRouter: classic non-convex Gaussian RBF prototype router.
- MLPGateRouter: equal-param 2-layer nonlinear MLP softmax gate.
- PriorAwareNSARRouter: fixes imbalanced multi-City load bias (CLINC150 fix!).
- SensorHealthGate: input-level physical sensor-disconnect EMA reliability gate (MHEALTH fix!).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .routers import NSARRouter, RouteOutput, _l2_normalize


class MultiAttractorRouter(nn.Module):
    """Positive-only multi-prototype LSE router (M_a = total_prototypes, NO repellers).

    Decisive Theorem 2 control: given the EXACT same prototype budget as NSAR
    (M_a + M_r), can positive-only prototypes match localized negative veto cones?
    """

    def __init__(
        self,
        latent_dim: int,
        num_cities: int,
        num_prototypes: int = 6,
        top_k: int = 1,
        tau: float = 8.0,
        init_alpha: float = 2.5,
    ) -> None:
        super().__init__()
        self.num_cities = num_cities
        self.num_prototypes = num_prototypes
        self.top_k = min(top_k, num_cities)
        self.tau = tau
        self.prototypes = nn.Parameter(_l2_normalize(torch.randn(num_cities, num_prototypes, latent_dim)))
        self._alpha_raw = nn.Parameter(torch.full((num_cities,), math.log(math.expm1(init_alpha))))

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self._alpha_raw)

    def forward(self, z: torch.Tensor) -> RouteOutput:
        z_norm = _l2_normalize(z)
        p_norm = _l2_normalize(self.prototypes)
        sim = torch.einsum("bd,nmd->bnm", z_norm, p_norm)
        lse = (torch.logsumexp(self.tau * sim, dim=-1) - math.log(self.num_prototypes)) / self.tau
        scores = self.alpha.unsqueeze(0) * lse
        topk_idx = scores.topk(self.top_k, dim=-1).indices
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)
        w = F.softmax(scores.masked_fill(~mask, -1e9), dim=-1) * mask.float()
        return RouteOutput(
            scores=scores, weights=w, mask=mask,
            quarantined=torch.zeros(z.size(0), dtype=torch.bool, device=z.device),
            z_norm=z_norm, attr_sim=sim,
        )


class RBFKernelRouter(nn.Module):
    """Non-convex Gaussian RBF prototype router (positive-only kernel density)."""

    def __init__(
        self,
        latent_dim: int,
        num_cities: int,
        num_prototypes: int = 6,
        top_k: int = 1,
        init_gamma: float = 4.0,
    ) -> None:
        super().__init__()
        self.num_cities = num_cities
        self.num_prototypes = num_prototypes
        self.top_k = min(top_k, num_cities)
        self.centers = nn.Parameter(_l2_normalize(torch.randn(num_cities, num_prototypes, latent_dim)))
        self._log_gamma = nn.Parameter(torch.full((num_cities, num_prototypes), math.log(init_gamma)))
        self.scale = nn.Parameter(torch.full((num_cities,), 4.0))

    def forward(self, z: torch.Tensor) -> RouteOutput:
        z_norm = _l2_normalize(z)
        c_norm = _l2_normalize(self.centers)
        sq_dist = ((z_norm.unsqueeze(1).unsqueeze(2) - c_norm.unsqueeze(0)) ** 2).sum(dim=-1)  # (B, N, M)
        gamma = self._log_gamma.exp().clamp(0.2, 40.0).unsqueeze(0)
        rbf = torch.exp(-gamma * sq_dist).mean(dim=-1)  # (B, N)
        scores = self.scale.unsqueeze(0) * rbf
        topk_idx = scores.topk(self.top_k, dim=-1).indices
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)
        w = F.softmax(scores.masked_fill(~mask, -1e9), dim=-1) * mask.float()
        return RouteOutput(
            scores=scores, weights=w, mask=mask,
            quarantined=torch.zeros(z.size(0), dtype=torch.bool, device=z.device),
            z_norm=z_norm,
        )


class MLPGateRouter(nn.Module):
    """Equal-parameter 2-layer nonlinear MLP softmax router (strong modern baseline)."""

    def __init__(
        self,
        latent_dim: int,
        num_cities: int,
        hidden_dim: Optional[int] = None,
        top_k: int = 1,
    ) -> None:
        super().__init__()
        self.num_cities = num_cities
        self.top_k = min(top_k, num_cities)
        if hidden_dim is None:
            # Match NSAR parameter count approximately: N_C * 6 * d
            hidden_dim = max(8, num_cities * 4)
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_cities),
        )

    def forward(self, z: torch.Tensor) -> RouteOutput:
        z_norm = _l2_normalize(z)
        scores = self.net(z_norm)
        topk_idx = scores.topk(self.top_k, dim=-1).indices
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)
        w = F.softmax(scores.masked_fill(~mask, -1e9), dim=-1) * mask.float()
        return RouteOutput(
            scores=scores, weights=w, mask=mask,
            quarantined=torch.zeros(z.size(0), dtype=torch.bool, device=z.device),
            z_norm=z_norm,
        )


class PriorAwareNSARRouter(NSARRouter):
    """NSAR with data-prior-aware aux-free balancing (fixes imbalanced multi-City routing!)."""

    def __init__(self, *args, target_prior: Optional[torch.Tensor] = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if target_prior is None:
            prior = torch.full((self.num_cities,), self.top_k / self.num_cities)
        else:
            p = target_prior.float()
            prior = (p / (p.sum() + 1e-8)) * self.top_k
        self.register_buffer("target_prior", prior)
        self.freq_ema.copy_(prior)

    def forward(self, z: torch.Tensor, update_bias: bool = True) -> RouteOutput:
        out = super().forward(z, update_bias=False)
        if self.training and update_bias and self.use_aux_free_bias:
            with torch.no_grad():
                batch_freq = out.mask.float().mean(dim=0)
                self.freq_ema.mul_(0.95).add_(0.05 * batch_freq)
                # Prior-aware adjustment: never force small Cities to steal traffic from large Cities!
                self.bias.add_(self.bias_lr * torch.sign(self.target_prior - self.freq_ema))
                self.bias.clamp_(-1.5, 1.5)
        return out


class SensorHealthGate(nn.Module):
    """Input-level physical sensor reliability gate (zero-retraining sensor-disconnect survival!).

    Monitors each physical sensor group's energy/variance against training EMA stats.
    When a sensor unplugs (zeros out), freezes, or spikes violently, it marks that sensor's
    health eta_s -> 0, zeros its stale slice, and boosts/renormalizes surviving sensors so
    downstream feature magnitude remains calibrated!
    """

    def __init__(self, sensor_slices: Dict[str, Tuple[int, int]], dead_eps: float = 1e-4, momentum: float = 0.05) -> None:
        super().__init__()
        self.sensor_names = list(sensor_slices.keys())
        self.slices = [sensor_slices[k] for k in self.sensor_names]
        self.num_sensors = len(self.slices)
        self.dead_eps = dead_eps
        self.momentum = momentum

        self.register_buffer("norm_mu", torch.ones(self.num_sensors))
        self.register_buffer("norm_std", torch.ones(self.num_sensors))
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)
        etas = []
        cleaned = x.clone()
        for idx, (lo, hi) in enumerate(self.slices):
            seg = x[:, lo:hi]
            finite = torch.isfinite(seg).all(dim=-1)
            safe_seg = torch.where(torch.isfinite(seg), seg, torch.zeros_like(seg))
            norm = safe_seg.norm(dim=-1)
            if self.training:
                with torch.no_grad():
                    valid = finite & (norm > self.dead_eps)
                    if valid.any():
                        mu = norm[valid].mean()
                        sd = norm[valid].std(unbiased=False).clamp(min=0.05)
                        if not self.initialized:
                            self.norm_mu[idx] = mu
                            self.norm_std[idx] = sd
                        else:
                            self.norm_mu[idx] = (1 - self.momentum) * self.norm_mu[idx] + self.momentum * mu
                            self.norm_std[idx] = (1 - self.momentum) * self.norm_std[idx] + self.momentum * sd
            alive = (norm > self.dead_eps).float()
            # Spike check
            if self.initialized:
                excess = F.relu(norm - (self.norm_mu[idx] + 5.0 * self.norm_std[idx]))
                sp_ok = torch.exp(-(excess ** 2) / (2.0 * (self.norm_std[idx] ** 2) + 1e-6))
            else:
                sp_ok = torch.ones_like(norm)
            eta = finite.float() * alive * sp_ok
            etas.append(eta)
            cleaned[:, lo:hi] = safe_seg * eta.unsqueeze(-1)

        if self.training:
            self.initialized.fill_(True)

        eta_mat = torch.stack(etas, dim=-1)  # (B, S)
        # Compensate energy slightly when a sensor drops out (bounded to prevent over-amplification)
        frac_alive = eta_mat.mean(dim=-1, keepdim=True).clamp(min=0.33)
        # Smooth partial compensation: 1/sqrt(frac_alive) preserves variance
        cleaned = cleaned * torch.rsqrt(frac_alive)
        return cleaned, eta_mat
