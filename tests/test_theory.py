"""Formal numerical verification of Theorem 1, Propositions 1-4,
BMU/MMU health failover, and True Sparse Dispatch equivalence.
"""

import torch
import torch.nn.functional as F

from neurocity.routers import LinearDualPrototypeRouter, NSARRouter
from neurocity.mesh import HierarchicalMeshNet


def test_theorem1_linear_repeller_collapse():
    """Theorem 1: LinearDualPrototypeRouter collapses identically to 1-vector cosine."""
    torch.manual_seed(0)
    router = LinearDualPrototypeRouter(latent_dim=16, num_cities=4, top_k=1)
    z = torch.randn(128, 16)
    out = router(z)

    z_hat = F.normalize(z, dim=-1)
    w = router.equivalent_single_vector()  # (4, 16)
    collapsed_scores = torch.matmul(z_hat, w.T)

    max_err = (out.scores - collapsed_scores).abs().max().item()
    assert max_err < 1e-5, f"Theorem 1 violated! max_err={max_err}"


def test_prop1_nsar_non_collapsible():
    """Proposition 1: NSAR cannot be matched by ANY linear single-vector router on S^{d-1}."""
    torch.manual_seed(1)
    router = NSARRouter(
        latent_dim=3, num_cities=2, num_attractors=1, num_repellers=1,
        gamma=20.0, init_delta=0.45, init_alpha=2.0, init_beta=4.0,
    )
    z = F.normalize(torch.randn(500, 3), dim=-1)
    with torch.no_grad():
        g0 = router(z).scores[:, 0]
        # Best least-squares linear fit z @ w
        w_lstsq = torch.linalg.lstsq(z, g0.unsqueeze(1)).solution.squeeze(1)
        residual = (g0 - z @ w_lstsq).abs().mean().item()
    assert residual > 0.05, f"NSAR unexpectedly linear! residual={residual}"


def test_prop2_nsar_lipschitz_bound():
    """Proposition 2: ||grad_{z_hat} g_i|| <= alpha_i + beta_i * M_r everywhere."""
    torch.manual_seed(2)
    router = NSARRouter(latent_dim=12, num_cities=3, num_attractors=2, num_repellers=4)
    z = F.normalize(torch.randn(64, 12), dim=-1).requires_grad_(True)
    _, scores, _, _, _ = router.compute_scores(z)

    bound = (router.alpha + router.beta * router.num_repellers).detach()
    for i in range(router.num_cities):
        grad = torch.autograd.grad(scores[:, i].sum(), z, retain_graph=True)[0]
        max_gnorm = grad.norm(dim=-1).max().item()
        assert max_gnorm <= bound[i].item() + 1e-4, (
            f"Lipschitz bound exceeded on city {i}: {max_gnorm} > {bound[i].item()}"
        )


def test_prop3_ood_quarantine_blocks_all_cities():
    """Proposition 3: When an input triggers strong repulsion across all Cities, it is quarantined."""
    torch.manual_seed(3)
    router = NSARRouter(
        latent_dim=8, num_cities=2, num_attractors=1, num_repellers=1,
        init_alpha=1.0, init_beta=5.0, init_delta=0.1, quarantine_tau=-0.2, use_quarantine=True,
    )
    # Force an OOD vector straight into BOTH cities' repellers & orthogonal to attractors
    with torch.no_grad():
        v = F.normalize(torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]]), dim=-1)
        a = F.normalize(torch.tensor([[0, 1.0, 0, 0, 0, 0, 0, 0]]), dim=-1)
        router.attractors.copy_(a.unsqueeze(0).expand(2, 1, 8))
        router.repellers.copy_(v.unsqueeze(0).expand(2, 1, 8))
        out = router(v)
    assert out.quarantined.all(), "Expected OOD vector to be quarantined!"
    assert out.weights.abs().sum().item() == 0.0, "Quarantined sample leaked weight!"


def test_sparse_dispatch_matches_masked_dense():
    """True index-gather sparse dispatch must equal masked-dense forward pass."""
    torch.manual_seed(4)
    net = HierarchicalMeshNet(
        input_dim=24, num_classes=6, num_cities=3, num_blocks=2, num_houses=3,
        feat_dim=32, latent_dim=16, house_hidden=24,
        top_k_cities=1, top_k_blocks=2, top_k_houses=2,
        router_type="nsar",
    )
    net.eval()
    x = torch.randn(32, 24)
    with torch.no_grad():
        l_dense, r_dense = net(x, sparse_dispatch=False)
        l_sparse, r_sparse = net(x, sparse_dispatch=True)
    max_diff = (l_dense - l_sparse).abs().max().item()
    assert max_diff < 1e-4, f"Sparse != dense! max_diff={max_diff}"
    assert torch.equal(r_dense.mask, r_sparse.mask)


def test_bmu_health_failover_handles_dead_and_spike_houses():
    """Zero-retraining health gating catches zeroed and exploding/NaN Houses."""
    torch.manual_seed(5)
    net = HierarchicalMeshNet(
        input_dim=24, num_classes=6, num_cities=3, num_blocks=2, num_houses=3,
        feat_dim=32, latent_dim=16, house_hidden=24,
        top_k_cities=1, top_k_blocks=2, top_k_houses=2,
        gov_mode="full", use_health_gating=True,
    )
    # Warm up EMA health stats
    net.train()
    for _ in range(10):
        net(torch.randn(32, 24))
    net.eval()

    x = torch.randn(16, 24)
    # Kill House 0 in Block 0 AND spike House 1 by 1000x in City 0
    drop_mask = torch.tensor([True, False, False])
    fault_cfg = {
        "cities": {
            0: {
                "drop_house_masks": {0: drop_mask},
                "spike_houses": {0: (1, 1000.0)},
            }
        }
    }
    with torch.no_grad():
        logits, _ = net(x, fault_cfg=fault_cfg)
    assert torch.isfinite(logits).all(), "Health failover produced non-finite output!"


def test_bmu_static_fails_under_spike_while_full_survives():
    """Without health gating, a 1000x House spike explodes logits; with BMU health gating it stays bounded."""
    torch.manual_seed(6)
    x_train = torch.randn(32, 24)
    x_test = torch.randn(16, 24)
    fault_cfg = {"cities": {i: {"spike_houses": {0: (0, 1000.0)}} for i in range(3)}}

    full_net = HierarchicalMeshNet(
        input_dim=24, num_classes=6, num_cities=3, num_blocks=2, num_houses=3,
        feat_dim=32, latent_dim=16, house_hidden=24, gov_mode="full", use_health_gating=True,
    )
    static_net = HierarchicalMeshNet(
        input_dim=24, num_classes=6, num_cities=3, num_blocks=2, num_houses=3,
        feat_dim=32, latent_dim=16, house_hidden=24, gov_mode="static", use_health_gating=False,
    )
    static_net.load_state_dict(full_net.state_dict(), strict=False)

    full_net.train()
    for _ in range(15):
        full_net(x_train)
    full_net.eval()
    static_net.eval()

    with torch.no_grad():
        clean_out = full_net(x_test)[0]
        full_fault = full_net(x_test, fault_cfg=fault_cfg)[0]
        static_fault = static_net(x_test, fault_cfg=fault_cfg)[0]

    full_drift = (full_fault - clean_out).norm().item()
    static_drift = (static_fault - clean_out).norm().item()
    assert full_drift < static_drift, f"Health gating did not suppress spike: full={full_drift}, static={static_drift}"


def test_prop3_detached_ema_bias_bounded_zero_conflict():
    """Proposition 3: Detached prior-aware EMA bias stays inside [-1.5, 1.5], injects zero
    gradient into task prototypes, and leaves raw OOD/patch scores strictly invariant."""
    from neurocity.advanced import PriorAwareNSARRouter

    torch.manual_seed(13)
    prior = torch.tensor([0.70, 0.15, 0.10, 0.05])
    router = PriorAwareNSARRouter(
        latent_dim=8, num_cities=4, num_attractors=1, num_repellers=2,
        top_k=1, target_prior=prior, bias_lr=0.25,
        use_aux_free_bias=True, use_quarantine=False, use_hard_relu=True,
    )
    # Check bias stays strictly bounded even under extreme imbalance (100% traffic to City 0)
    router.train()
    z_skew = torch.zeros(32, 8)
    z_skew[:, 0] = 1.0
    for _ in range(40):
        router(z_skew, update_bias=True)
    assert router.bias.abs().max().item() <= 1.5 + 1e-6, f"Bias escaped clamp! max={router.bias.abs().max().item()}"
    assert not router.bias.requires_grad, "Detached bias must not require gradients!"

    # Verify zero gradient path from bias into attractors/repellers & raw scores invariance
    router.eval()
    z = F.normalize(torch.randn(16, 8), dim=-1)
    b_saved = router.bias.clone()
    out_with = router(z, update_bias=False)
    router.bias.zero_()
    out_zero = router(z, update_bias=False)
    router.bias.copy_(b_saved)
    assert (out_with.scores - out_zero.scores).abs().max().item() == 0.0, "Bias corrupted raw scores!"

    # Changing bias_lr / running bias update inside autograd cannot leak grad
    router.train()
    router.zero_grad()
    loss = router(z, update_bias=True).scores.sum()
    loss.backward()
    assert router.bias.grad is None, "Detached bias accumulated gradient!"
    assert router.attractors.grad is not None and torch.isfinite(router.attractors.grad).all()
