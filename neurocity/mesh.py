"""4-Tier Hierarchical Neural Mesh and Matched Baselines.

Tiers:
  Tier 4: Super Unit E_S(x)  -> capped shared encoder (<=15% params audit!)
  Tier 3: CityUnit C_i + MMU -> specialized domain cluster
  Tier 2: BlockUnit B_{i,j} + BMU -> sub-task neighborhood
  Tier 1: HouseUnit H_{i,j,k} -> atomic micro-unit (MLP-GLU)

Also includes matched baselines for rigorous comparison:
- DenseMonolithicNet (B1)
- FlatSparseMoENet (B3 / B8 aux-free)
- SoftMoENet (B5)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .governance import BMU, MMU, QuarantineUnit
from .routers import (
    CosineAttractorRouter,
    LinearDualPrototypeRouter,
    NSARRouter,
    RouteOutput,
    SoftmaxRouter,
)


class HouseUnit(nn.Module):
    """Tier 1: Atomic lightweight compute tile (MLP-GLU)."""

    def __init__(self, feat_dim: int, hidden_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim * 2),
        )
        self.out = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feat_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.net(x).chunk(2, dim=-1)
        return self.out(a * F.silu(b))


class BlockUnit(nn.Module):
    """Tier 2: Local neighborhood of Houses coordinated by a BMU."""

    def __init__(
        self,
        feat_dim: int,
        house_hidden: int,
        num_houses: int = 3,
        top_k_houses: int = 2,
        gov_mode: str = "full",
        use_health_gating: bool = True,
        use_aux_free_bias: bool = True,
    ) -> None:
        super().__init__()
        self.num_houses = num_houses
        self.houses = nn.ModuleList(
            [HouseUnit(feat_dim, house_hidden) for _ in range(num_houses)]
        )
        self.bmu = BMU(
            feat_dim=feat_dim,
            num_houses=num_houses,
            top_k=top_k_houses,
            mode=gov_mode,
            use_health_gating=use_health_gating,
            use_aux_free_bias=use_aux_free_bias,
        )

    def forward(
        self,
        u: torch.Tensor,
        drop_house_mask: Optional[torch.Tensor] = None,
        corrupt_house_spike: Optional[Tuple[int, float]] = None,
        sparse_dispatch: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns: (out (B,D), block_health (B,), house_mask (B, N_H))."""
        B, D = u.shape
        w, m = self.bmu.select_houses(u)

        if sparse_dispatch and not self.training:
            # TRUE sparse index-gather execution (skips unselected Houses!)
            outs = torch.zeros(B, self.num_houses, D, device=u.device, dtype=u.dtype)
            for k, house in enumerate(self.houses):
                idx = m[:, k].nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    continue
                if drop_house_mask is not None and drop_house_mask[k]:
                    continue
                h_out = house(u[idx])
                if corrupt_house_spike is not None and corrupt_house_spike[0] == k:
                    h_out = h_out * corrupt_house_spike[1]
                outs[idx, k] = h_out
        else:
            out_list = []
            for k, house in enumerate(self.houses):
                if drop_house_mask is not None and drop_house_mask[k]:
                    h_out = torch.zeros_like(u)
                else:
                    h_out = house(u)
                    if corrupt_house_spike is not None and corrupt_house_spike[0] == k:
                        h_out = h_out * corrupt_house_spike[1]
                out_list.append(h_out)
            outs = torch.stack(out_list, dim=1)

        out, b_health = self.bmu.aggregate(u, outs, w, m)
        return out, b_health, m


class CityUnit(nn.Module):
    """Tier 3: Domain City composed of Blocks coordinated by an MMU."""

    def __init__(
        self,
        feat_dim: int,
        house_hidden: int,
        num_blocks: int = 2,
        num_houses: int = 3,
        top_k_blocks: int = 2,
        top_k_houses: int = 2,
        gov_mode: str = "full",
        use_health_gating: bool = True,
        use_aux_free_bias: bool = True,
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.blocks = nn.ModuleList(
            [
                BlockUnit(
                    feat_dim=feat_dim,
                    house_hidden=house_hidden,
                    num_houses=num_houses,
                    top_k_houses=top_k_houses,
                    gov_mode=gov_mode,
                    use_health_gating=use_health_gating,
                    use_aux_free_bias=use_aux_free_bias,
                )
                for _ in range(num_blocks)
            ]
        )
        self.mmu = MMU(
            feat_dim=feat_dim,
            num_blocks=num_blocks,
            top_k=top_k_blocks,
            mode=gov_mode,
            use_health_gating=use_health_gating,
            use_aux_free_bias=use_aux_free_bias,
        )

    def forward(
        self,
        u: torch.Tensor,
        fault_cfg: Optional[Dict] = None,
        sparse_dispatch: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, D = u.shape
        w, m = self.mmu.select_blocks(u)

        drop_blocks = fault_cfg.get("drop_blocks", set()) if fault_cfg else set()
        drop_house_prob_map = fault_cfg.get("drop_house_masks", {}) if fault_cfg else {}
        spike_map = fault_cfg.get("spike_houses", {}) if fault_cfg else {}

        if sparse_dispatch and not self.training:
            b_outs = torch.zeros(B, self.num_blocks, D, device=u.device, dtype=u.dtype)
            b_health = torch.zeros(B, self.num_blocks, device=u.device, dtype=u.dtype)
            for j, block in enumerate(self.blocks):
                idx = m[:, j].nonzero(as_tuple=True)[0]
                if idx.numel() == 0 or j in drop_blocks:
                    continue
                bo, bh, _ = block(
                    u[idx],
                    drop_house_mask=drop_house_prob_map.get(j),
                    corrupt_house_spike=spike_map.get(j),
                    sparse_dispatch=True,
                )
                b_outs[idx, j] = bo
                b_health[idx, j] = bh
        else:
            b_out_list, b_health_list = [], []
            for j, block in enumerate(self.blocks):
                if j in drop_blocks:
                    b_out_list.append(torch.zeros_like(u))
                    b_health_list.append(torch.zeros(B, device=u.device, dtype=u.dtype))
                else:
                    bo, bh, _ = block(
                        u,
                        drop_house_mask=drop_house_prob_map.get(j),
                        corrupt_house_spike=spike_map.get(j),
                        sparse_dispatch=False,
                    )
                    b_out_list.append(bo)
                    b_health_list.append(bh)
            b_outs = torch.stack(b_out_list, dim=1)
            b_health = torch.stack(b_health_list, dim=1)

        out, c_health = self.mmu.aggregate(u, b_outs, b_health, w, m)
        return out, c_health


class SuperUnit(nn.Module):
    """Tier 4: Budgeted shared input encoder (audited via linear probe!)."""

    def __init__(self, input_dim: int, feat_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )
        self.route_head = nn.Linear(feat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = self.proj(x)
        z = self.route_head(u)
        return u, z


class HierarchicalMeshNet(nn.Module):
    """Full 4-Tier NeuroCity Mesh supporting NSAR & all router/governance ablations."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_cities: int = 3,
        num_blocks: int = 2,
        num_houses: int = 3,
        feat_dim: int = 64,
        latent_dim: int = 32,
        house_hidden: int = 48,
        top_k_cities: int = 1,
        top_k_blocks: int = 2,
        top_k_houses: int = 2,
        router_type: str = "nsar",  # "nsar" | "nsar_relu" | "linear_dual" | "cosine" | "softmax" | "softmax_auxfree"
        num_attractors: int = 2,
        num_repellers: int = 4,
        gov_mode: str = "full",     # "full" | "static" | "avg_pool"
        use_health_gating: bool = True,
        use_aux_free_bias: bool = True,
        use_quarantine: bool = True,
        multi_label_routing: bool = False,
        shared_head: bool = True,
    ) -> None:
        super().__init__()
        self.num_cities = num_cities
        self.router_type = router_type
        self.shared_head = shared_head
        self.super_unit = SuperUnit(input_dim, feat_dim, latent_dim)

        if router_type == "nsar":
            self.router = NSARRouter(
                latent_dim, num_cities, num_attractors, num_repellers,
                top_k=top_k_cities, multi_label=multi_label_routing,
                use_hard_relu=False, use_aux_free_bias=use_aux_free_bias,
                use_quarantine=use_quarantine,
            )
        elif router_type == "nsar_relu":
            self.router = NSARRouter(
                latent_dim, num_cities, num_attractors, num_repellers,
                top_k=top_k_cities, multi_label=multi_label_routing,
                use_hard_relu=True, use_aux_free_bias=use_aux_free_bias,
                use_quarantine=use_quarantine,
            )
        elif router_type == "linear_dual":
            self.router = LinearDualPrototypeRouter(latent_dim, num_cities, top_k=top_k_cities)
        elif router_type == "cosine":
            self.router = CosineAttractorRouter(latent_dim, num_cities, top_k=top_k_cities)
        elif router_type == "softmax":
            self.router = SoftmaxRouter(latent_dim, num_cities, top_k=top_k_cities, use_aux_free_bias=False)
        elif router_type == "softmax_auxfree":
            self.router = SoftmaxRouter(latent_dim, num_cities, top_k=top_k_cities, use_aux_free_bias=True)
        else:
            raise ValueError(f"Unknown router_type: {router_type}")

        self.cities = nn.ModuleList(
            [
                CityUnit(
                    feat_dim=feat_dim,
                    house_hidden=house_hidden,
                    num_blocks=num_blocks,
                    num_houses=num_houses,
                    top_k_blocks=top_k_blocks,
                    top_k_houses=top_k_houses,
                    gov_mode=gov_mode,
                    use_health_gating=use_health_gating,
                    use_aux_free_bias=use_aux_free_bias,
                )
                for _ in range(num_cities)
            ]
        )

        self.quarantine = QuarantineUnit(feat_dim, num_classes)
        self.readout = nn.Linear(feat_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        fault_cfg: Optional[Dict] = None,
        sparse_dispatch: bool = False,
        return_route: bool = True,
    ):
        u, z = self.super_unit(x)
        route = self.router(z)
        B, D = u.shape

        city_faults = fault_cfg.get("cities", {}) if fault_cfg else {}

        if sparse_dispatch and not self.training:
            # TRUE sparse index-gather dispatch: only runs active Cities for active samples!
            fused = torch.zeros(B, D, device=x.device, dtype=u.dtype)
            for i, city in enumerate(self.cities):
                idx = route.mask[:, i].nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    continue
                co, _ = city(u[idx], fault_cfg=city_faults.get(i), sparse_dispatch=True)
                w_i = route.weights[idx, i].unsqueeze(-1)
                fused[idx] = fused[idx] + w_i * co
        else:
            city_outs = []
            for i, city in enumerate(self.cities):
                co, _ = city(u, fault_cfg=city_faults.get(i), sparse_dispatch=False)
                city_outs.append(co)
            stacked = torch.stack(city_outs, dim=1)  # (B, N_C, D)
            fused = torch.einsum("bn,bnd->bd", route.weights, stacked)

        logits = self.readout(fused)
        if route.quarantined.any():
            q_logits = self.quarantine(u[route.quarantined])
            logits = logits.clone()
            logits[route.quarantined] = q_logits

        if return_route:
            return logits, route
        return logits

    def ortho_loss(self) -> torch.Tensor:
        if hasattr(self.router, "orthogonality_loss"):
            return self.router.orthogonality_loss()
        return torch.zeros((), device=next(self.parameters()).device)

    def super_unit_param_ratio(self) -> float:
        total = sum(p.numel() for p in self.parameters())
        su = sum(p.numel() for p in self.super_unit.parameters())
        return su / max(1, total)


class DenseMonolithicNet(nn.Module):
    """B1 Baseline: Parameter-matched Dense Monolithic Network."""

    def __init__(self, input_dim: int, num_classes: int, feat_dim: int = 64, latent_dim: int = 32, hidden_dim: int = 256, depth: int = 3) -> None:
        super().__init__()
        self.super_unit = SuperUnit(input_dim, feat_dim, latent_dim)
        layers: List[nn.Module] = []
        d_in = feat_dim
        for _ in range(depth):
            layers.extend([nn.Linear(d_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()])
            d_in = hidden_dim
        layers.append(nn.Linear(d_in, feat_dim))
        self.body = nn.Sequential(*layers)
        self.readout = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor, return_route: bool = True, **_):
        u, z = self.super_unit(x)
        h = u + self.body(u)
        logits = self.readout(h)
        if not return_route:
            return logits
        # Dummy uniform route for unified metric API
        B = x.size(0)
        dummy = RouteOutput(
            scores=torch.zeros(B, 1, device=x.device),
            weights=torch.ones(B, 1, device=x.device),
            mask=torch.ones(B, 1, dtype=torch.bool, device=x.device),
            quarantined=torch.zeros(B, dtype=torch.bool, device=x.device),
            z_norm=F.normalize(z, dim=-1),
        )
        return logits, dummy


class FlatSparseMoENet(nn.Module):
    """B3 / B8 Baseline: Flat Top-k Sparse MoE (with optional DeepSeek-style aux-free bias)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_experts: int = 18,
        top_k: int = 4,
        feat_dim: int = 64,
        latent_dim: int = 32,
        expert_hidden: int = 48,
        use_aux_free_bias: bool = False,
    ) -> None:
        super().__init__()
        self.super_unit = SuperUnit(input_dim, feat_dim, latent_dim)
        self.router = SoftmaxRouter(latent_dim, num_experts, top_k=top_k, use_aux_free_bias=use_aux_free_bias)
        self.experts = nn.ModuleList([HouseUnit(feat_dim, expert_hidden) for _ in range(num_experts)])
        self.norm = nn.LayerNorm(feat_dim)
        self.readout = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor, return_route: bool = True, **_):
        u, z = self.super_unit(x)
        route = self.router(z)
        outs = torch.stack([e(u) for e in self.experts], dim=1)
        agg = torch.einsum("bn,bnd->bd", route.weights, outs)
        logits = self.readout(self.norm(u + agg))
        if return_route:
            return logits, route
        return logits


class SoftMoENet(nn.Module):
    """B5 Baseline: Differentiable Soft MoE (Puigcerver et al., 2023 style slot dispatch)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_experts: int = 12,
        feat_dim: int = 64,
        latent_dim: int = 32,
        expert_hidden: int = 48,
    ) -> None:
        super().__init__()
        self.super_unit = SuperUnit(input_dim, feat_dim, latent_dim)
        self.slot_keys = nn.Parameter(torch.randn(num_experts, latent_dim) * 0.1)
        self.experts = nn.ModuleList([HouseUnit(feat_dim, expert_hidden) for _ in range(num_experts)])
        self.norm = nn.LayerNorm(feat_dim)
        self.readout = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor, return_route: bool = True, **_):
        u, z = self.super_unit(x)
        # Soft dispatch weights over all experts (sum = 1, fully differentiable)
        logits_r = torch.matmul(F.normalize(z, dim=-1), F.normalize(self.slot_keys, dim=-1).T) * 4.0
        w = F.softmax(logits_r, dim=-1)
        outs = torch.stack([e(u) for e in self.experts], dim=1)
        agg = torch.einsum("bn,bnd->bd", w, outs)
        logits = self.readout(self.norm(u + agg))
        if not return_route:
            return logits
        route = RouteOutput(
            scores=logits_r,
            weights=w,
            mask=torch.ones_like(w, dtype=torch.bool),
            quarantined=torch.zeros(x.size(0), dtype=torch.bool, device=x.device),
            z_norm=F.normalize(z, dim=-1),
        )
        return logits, route
