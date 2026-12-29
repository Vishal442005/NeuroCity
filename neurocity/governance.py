"""Stateful Management-Compute Governance: BMU, MMU, and Quarantine Unit.

Provides:
1. BMU: Block Management Unit with online EMA health/reliability gating
   (zero-retraining failover) and detached EMA aux-loss-free load-balancing bias.
2. MMU: Major Management Unit coordinating cross-block residual exchange and
   Block-level health failover inside a City.
3. QuarantineUnit: Lightweight O(d) fallback/abstention module for OOD inputs.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BMU(nn.Module):
    """Block Management Unit (Tier 2 Governance).

    Manages N_H Houses inside a Block:
    - Computes local gating weights over Houses.
    - Tracks running activation-norm EMA statistics (mu_k, sigma_k) during training.
    - At inference, scores each House's health eta_k in [0, 1] (catching dead/zeroed,
      NaN/Inf, or extreme spike activations) and renormalizes weights over healthy Houses.
    - Supports detached EMA aux-loss-free load-balancing bias.
    """

    def __init__(
        self,
        feat_dim: int,
        num_houses: int,
        top_k: int = 2,
        mode: str = "full",  # "full" | "static" | "avg_pool"
        use_health_gating: bool = True,
        use_aux_free_bias: bool = True,
        bias_lr: float = 1e-3,
        dead_eps: float = 1e-5,
        spike_sigmas: float = 4.0,
        ema_momentum: float = 0.05,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_houses = num_houses
        self.top_k = min(top_k, num_houses)
        self.mode = mode
        self.use_health_gating = use_health_gating
        self.use_aux_free_bias = use_aux_free_bias
        self.bias_lr = bias_lr
        self.dead_eps = dead_eps
        self.spike_sigmas = spike_sigmas
        self.ema_momentum = ema_momentum

        if mode in ("full", "static"):
            self.gate = nn.Linear(feat_dim, num_houses)
            self.proj = nn.Linear(feat_dim, feat_dim)
            self.norm = nn.LayerNorm(feat_dim)
        else:
            self.gate = None
            self.proj = None
            self.norm = nn.LayerNorm(feat_dim)

        # Online health telemetry buffers (updated in training only)
        self.register_buffer("norm_mu", torch.ones(num_houses))
        self.register_buffer("norm_var", torch.ones(num_houses))
        self.register_buffer("health_initialized", torch.tensor(False))

        # Detached EMA load-balancing bias
        self.register_buffer("bias", torch.zeros(num_houses))
        self.register_buffer("freq_ema", torch.full((num_houses,), self.top_k / num_houses))

    def select_houses(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return raw gating weights (B, N_H) and boolean selection mask (B, N_H)."""
        B = u.size(0)
        if self.mode == "avg_pool":
            w = torch.full((B, self.num_houses), 1.0 / self.num_houses, device=u.device, dtype=u.dtype)
            m = torch.ones((B, self.num_houses), device=u.device, dtype=torch.bool)
            return w, m

        logits = self.gate(u)
        sel_logits = logits + (self.bias.unsqueeze(0) if (self.mode == "full" and self.use_aux_free_bias) else 0.0)
        topk_idx = sel_logits.topk(self.top_k, dim=-1).indices
        m = torch.zeros_like(logits, dtype=torch.bool)
        m.scatter_(-1, topk_idx, True)
        masked_logits = logits.masked_fill(~m, -1e9)
        w = F.softmax(masked_logits, dim=-1) * m.float()

        if self.training and self.mode == "full" and self.use_aux_free_bias:
            with torch.no_grad():
                freq = m.float().mean(dim=0)
                self.freq_ema.mul_(0.95).add_(0.05 * freq)
                target = self.top_k / self.num_houses
                self.bias.add_(self.bias_lr * torch.sign(target - self.freq_ema))
                self.bias.clamp_(-1.5, 1.5)

        return w, m

    def compute_health(self, house_outs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute per-sample, per-House health eta_{b,k} in [0, 1].

        house_outs: (B, N_H, D)
        """
        is_finite = torch.isfinite(house_outs).all(dim=-1)  # (B, N_H)
        safe_outs = torch.where(torch.isfinite(house_outs), house_outs, torch.zeros_like(house_outs))
        norms = safe_outs.norm(dim=-1)  # (B, N_H)

        # Update running EMA statistics during training on healthy active units
        if self.training:
            with torch.no_grad():
                for k in range(self.num_houses):
                    active = mask[:, k] & is_finite[:, k] & (norms[:, k] > self.dead_eps)
                    if active.any():
                        cur_mu = norms[active, k].mean()
                        cur_var = norms[active, k].var(unbiased=False).clamp(min=1e-4)
                        if not self.health_initialized:
                            self.norm_mu[k] = cur_mu
                            self.norm_var[k] = cur_var
                        else:
                            m = self.ema_momentum
                            self.norm_mu[k] = (1 - m) * self.norm_mu[k] + m * cur_mu
                            self.norm_var[k] = (1 - m) * self.norm_var[k] + m * cur_var
                if mask.any():
                    self.health_initialized.fill_(True)

        # Dead unit check (zeroed-out / failed node)
        is_alive = (norms > self.dead_eps).float()

        # Spike/drift check against EMA stats
        if self.health_initialized:
            sigma = self.norm_var.sqrt().clamp(min=1e-2).unsqueeze(0)
            excess = F.relu(norms - (self.norm_mu.unsqueeze(0) + self.spike_sigmas * sigma))
            spike_factor = torch.exp(-(excess.pow(2)) / (2.0 * sigma.pow(2) + 1e-6))
        else:
            spike_factor = torch.ones_like(norms)

        eta = is_finite.float() * is_alive * spike_factor
        return eta

    def aggregate(
        self,
        u: torch.Tensor,
        house_outs: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate House outputs using health-renormalized gating.

        Returns: (block_output (B, D), block_health (B,))
        """
        safe_outs = torch.where(torch.isfinite(house_outs), house_outs, torch.zeros_like(house_outs))
        eta = self.compute_health(house_outs, mask)

        if self.mode == "full" and self.use_health_gating:
            eff_w = weights * eta
            denom = eff_w.sum(dim=-1, keepdim=True)
            # If ALL selected houses died, fall back evenly to any healthy house
            all_selected_dead = denom < 1e-8
            if all_selected_dead.any():
                fallback_w = eta / (eta.sum(dim=-1, keepdim=True) + 1e-8)
                eff_w = torch.where(all_selected_dead, fallback_w, eff_w / (denom + 1e-8))
            else:
                eff_w = eff_w / (denom + 1e-8)
        else:
            eff_w = weights

        agg = torch.einsum("bk,bkd->bd", eff_w, safe_outs)
        if self.proj is not None:
            out = self.norm(u + self.proj(agg))
        else:
            out = self.norm(u + agg)

        # Block health = weighted health of selected houses (or mean over alive)
        block_health = (eta * mask.float()).sum(dim=-1) / (mask.float().sum(dim=-1) + 1e-8)
        return out, block_health


class MMU(nn.Module):
    """Major Management Unit (Tier 3 Governance inside a City).

    Coordinates N_B Blocks:
    - Selects top-k_B Blocks using detached EMA aux-loss-free load-balancing bias.
    - Performs lightweight cross-block residual exchange when >1 Block is active.
    - Re-weights Blocks using upward-propagated Block health telemetry (failover).
    """

    def __init__(
        self,
        feat_dim: int,
        num_blocks: int,
        top_k: int = 2,
        mode: str = "full",  # "full" | "static" | "avg_pool"
        use_health_gating: bool = True,
        use_aux_free_bias: bool = True,
        bias_lr: float = 1e-3,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_blocks = num_blocks
        self.top_k = min(top_k, num_blocks)
        self.mode = mode
        self.use_health_gating = use_health_gating
        self.use_aux_free_bias = use_aux_free_bias
        self.bias_lr = bias_lr

        if mode in ("full", "static"):
            self.gate = nn.Linear(feat_dim, num_blocks)
            self.cross_proj = nn.Linear(feat_dim, feat_dim)
            self.norm = nn.LayerNorm(feat_dim)
        else:
            self.gate = None
            self.cross_proj = None
            self.norm = nn.LayerNorm(feat_dim)

        self.register_buffer("bias", torch.zeros(num_blocks))
        self.register_buffer("freq_ema", torch.full((num_blocks,), self.top_k / num_blocks))

    def select_blocks(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = u.size(0)
        if self.mode == "avg_pool":
            w = torch.full((B, self.num_blocks), 1.0 / self.num_blocks, device=u.device, dtype=u.dtype)
            m = torch.ones((B, self.num_blocks), device=u.device, dtype=torch.bool)
            return w, m

        logits = self.gate(u)
        sel_logits = logits + (self.bias.unsqueeze(0) if (self.mode == "full" and self.use_aux_free_bias) else 0.0)
        topk_idx = sel_logits.topk(self.top_k, dim=-1).indices
        m = torch.zeros_like(logits, dtype=torch.bool)
        m.scatter_(-1, topk_idx, True)
        masked_logits = logits.masked_fill(~m, -1e9)
        w = F.softmax(masked_logits, dim=-1) * m.float()

        if self.training and self.mode == "full" and self.use_aux_free_bias:
            with torch.no_grad():
                freq = m.float().mean(dim=0)
                self.freq_ema.mul_(0.95).add_(0.05 * freq)
                target = self.top_k / self.num_blocks
                self.bias.add_(self.bias_lr * torch.sign(target - self.freq_ema))
                self.bias.clamp_(-1.5, 1.5)

        return w, m

    def aggregate(
        self,
        u: torch.Tensor,
        block_outs: torch.Tensor,
        block_health: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        safe_outs = torch.where(torch.isfinite(block_outs), block_outs, torch.zeros_like(block_outs))

        if self.mode == "full" and self.use_health_gating:
            eff_w = weights * block_health
            denom = eff_w.sum(dim=-1, keepdim=True)
            all_dead = denom < 1e-8
            if all_dead.any():
                fb = block_health / (block_health.sum(dim=-1, keepdim=True) + 1e-8)
                eff_w = torch.where(all_dead, fb, eff_w / (denom + 1e-8))
            else:
                eff_w = eff_w / (denom + 1e-8)
        else:
            eff_w = weights

        agg = torch.einsum("bj,bjd->bd", eff_w, safe_outs)
        if self.cross_proj is not None:
            out = self.norm(u + self.cross_proj(agg))
        else:
            out = self.norm(u + agg)

        city_health = (block_health * mask.float()).sum(dim=-1) / (mask.float().sum(dim=-1) + 1e-8)
        return out, city_health


class QuarantineUnit(nn.Module):
    """Lightweight O(d) Quarantine / Abstention fallback for repelled OOD inputs."""

    def __init__(self, feat_dim: int, num_classes: int) -> None:
        super().__init__()
        self.proj = nn.Linear(feat_dim, num_classes)
        # Initialize near-uniform low-confidence logits
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.proj(u)
