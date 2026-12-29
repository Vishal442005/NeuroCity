"""Composite training objective for NeuroCity NSAR & baselines."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .routers import RouteOutput


class NSARLoss(nn.Module):
    """Composite loss:

    L_total = L_task + lam_sep * L_rep_margin + lam_ortho * L_ortho + lam_sparse * L_sparse + lam_bal * L_bal

    Notes:
    - For NSAR with aux-loss-free balancing, set lam_bal = 0.0.
    - For classic Switch/MoE auxiliary-loss comparison (A5), set lam_bal > 0.0.
    """

    def __init__(
        self,
        lam_sep: float = 0.4,
        lam_ortho: float = 0.25,
        lam_sparse: float = 0.02,
        lam_bal: float = 0.0,
        margin: float = 1.0,
        quiet_weight: float = 0.5,
        target_active_ratio: float = 0.35,
    ) -> None:
        super().__init__()
        self.lam_sep = lam_sep
        self.lam_ortho = lam_ortho
        self.lam_sparse = lam_sparse
        self.lam_bal = lam_bal
        self.margin = margin
        self.quiet_weight = quiet_weight
        self.target_active_ratio = target_active_ratio

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        route: RouteOutput,
        city_labels: Optional[torch.Tensor] = None,
        ortho_loss: Optional[torch.Tensor] = None,
        task_fn=None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if task_fn is None:
            l_task = F.cross_entropy(logits, targets)
        else:
            l_task = task_fn(logits, targets)

        l_sep = torch.zeros((), device=logits.device)
        if self.lam_sep > 0 and city_labels is not None:
            scores = route.scores  # (B, N_C)
            B, N = scores.shape
            c_idx = city_labels.long()
            pos_score = scores.gather(1, c_idx.unsqueeze(1))  # (B, 1)

            # Margin between true City score and every wrong City score
            diff = self.margin - (pos_score - scores)  # (B, N_C)
            neg_mask = ~F.one_hot(c_idx, num_classes=N).bool()
            hinge = F.relu(diff) * neg_mask.float()
            l_margin = hinge.sum(dim=-1).mean() / max(1, N - 1)

            # Keep true City's own repellers quiet on genuine in-domain samples
            l_quiet = torch.zeros((), device=logits.device)
            if route.rep_penalty is not None:
                gather_idx = c_idx.view(B, 1, 1).expand(B, 1, route.rep_penalty.size(-1))
                true_rep = route.rep_penalty.gather(1, gather_idx).squeeze(1)  # (B, M_r)
                l_quiet = true_rep.sum(dim=-1).mean()

            l_sep = l_margin + self.quiet_weight * l_quiet

        l_ortho = ortho_loss if (ortho_loss is not None and self.lam_ortho > 0) else torch.zeros((), device=logits.device)

        l_sparse = torch.zeros((), device=logits.device)
        if self.lam_sparse > 0:
            active_ratio = route.mask.float().mean()
            l_sparse = F.relu(active_ratio - self.target_active_ratio)

        l_bal = torch.zeros((), device=logits.device)
        if self.lam_bal > 0:
            # Classic Switch-style load balancing auxiliary loss
            probs = F.softmax(route.scores, dim=-1)
            f_i = route.mask.float().mean(dim=0)
            p_i = probs.mean(dim=0)
            N = route.scores.size(-1)
            l_bal = N * (f_i * p_i).sum()

        total = (
            l_task
            + self.lam_sep * l_sep
            + self.lam_ortho * l_ortho
            + self.lam_sparse * l_sparse
            + self.lam_bal * l_bal
        )
        info = {
            "total": float(total.detach().item()),
            "task": float(l_task.detach().item()),
            "sep": float(l_sep.detach().item()),
            "ortho": float(l_ortho.detach().item()),
            "sparse": float(l_sparse.detach().item()),
            "bal": float(l_bal.detach().item()),
        }
        return total, info


from typing import Tuple  # noqa: E402
