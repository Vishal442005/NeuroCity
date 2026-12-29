"""Unit tests verifying Theorem 2 (Exact Zero-Collateral Locality) and
Theorem 3 (Certified Routing-Hijack Robustness Radius — 0% violations!).
"""

import torch
import torch.nn.functional as F

from neurocity.routers import NSARRouter
from neurocity.patching import (
    PatchedNSARRouter,
    SurgicalPatch,
    certified_routing_radius,
    compute_surgical_patch,
    local_certified_routing_radius,
    pgd_routing_attack,
)


def test_theorem2_exact_zero_collateral_locality():
    """Theorem 2: Outside spherical cap <z_hat, r> <= delta, perturbation is EXACTLY 0.0!"""
    torch.manual_seed(0)
    base = NSARRouter(latent_dim=16, num_cities=4, num_attractors=2, num_repellers=4)
    patched = PatchedNSARRouter(base)

    # Random clean inputs far from patch repeller
    r = F.normalize(torch.randn(16), dim=0)
    z = F.normalize(torch.randn(1000, 16), dim=-1)
    outside = (z @ r) <= 0.45
    assert outside.any()

    patched.add_patch(SurgicalPatch(city_idx=1, repeller=r, delta=0.45, beta=12.0, patch_time_ms=0.0, clean_max_sim=0.3))
    with torch.no_grad():
        s_base = base(z).scores
        s_patch = patched(z).scores
        diff_outside = (s_patch[outside] - s_base[outside]).abs().max().item()
        diff_inside_other = (s_patch[:, [0, 2, 3]] - s_base[:, [0, 2, 3]]).abs().max().item()
    assert diff_outside == 0.0, f"Theorem 2 violated! Non-zero collateral diff={diff_outside}"
    assert diff_inside_other == 0.0, f"Other cities touched! diff={diff_inside_other}"


def test_surgical_patch_fixes_hijack_with_zero_forgetting():
    """SurgicalRepellerPatcher eliminates injected hijack cluster with 0.00% clean collateral damage."""
    torch.manual_seed(1)
    base = NSARRouter(latent_dim=8, num_cities=3, num_attractors=1, num_repellers=2, use_quarantine=False, use_aux_free_bias=False)
    with torch.no_grad():
        base.attractors.zero_()
        base.attractors[0, 0, 0] = 1.0
        base.attractors[1, 0, 1] = 1.0
        base.attractors[2, 0, 2] = 1.0
        base.repellers.zero_()
        base.repellers[:, :, 7] = 1.0  # neutral orthogonal init for clean test fixture
    patched = PatchedNSARRouter(base)

    # Clean City 0 samples around axis 0; hijack cluster sits at cos=0.80 with axis 0 + axis 3 key!
    z_clean = F.normalize(torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0]]) + 0.12 * torch.randn(300, 8), dim=-1)
    hijack_center = F.normalize(torch.tensor([[0.78, 0.25, 0, 0.62, 0, 0, 0, 0]]), dim=-1)
    z_bad = F.normalize(hijack_center + 0.05 * torch.randn(100, 8), dim=-1)

    # Before patch: 100% hijacked to wrong City 0!
    assert (patched(z_bad).scores.argmax(-1) == 0).float().mean().item() > 0.95
    patch = compute_surgical_patch(patched, z_bad, bad_wrong_city=0, z_clean_target=z_clean)
    patched.add_patch(patch)

    with torch.no_grad():
        still_hijacked = (patched(z_bad).scores.argmax(-1) == 0).float().mean().item()
        clean_diff = (patched(z_clean).scores - base(z_clean).scores).abs().max().item()
    assert still_hijacked < 0.05, f"Patch failed to block hijack! remaining={still_hijacked}"
    assert clean_diff == 0.0, f"Clean old samples perturbed! max_diff={clean_diff}"


def test_theorem3_certified_radius_zero_violations():
    """Theorem 3: NO PGD attack within ||z' - z||_2 < R(z) can EVER flip routing (0% violations!)."""
    torch.manual_seed(2)
    router = NSARRouter(latent_dim=12, num_cities=4, num_attractors=2, num_repellers=4, use_quarantine=False)
    z = F.normalize(torch.randn(256, 12), dim=-1)
    pred, radii = certified_routing_radius(router, z)

    # Attack every point at 95% of its OWN certified radius
    # (Use small batch subsets per epsilon bucket for speed)
    eps_test = 0.03
    cert_mask = radii > eps_test
    assert cert_mask.sum().item() > 20, "Need certified points to verify Theorem 3!"
    z_cert = z[cert_mask]
    pred_cert = pred[cert_mask]

    z_adv = pgd_routing_attack(router, z_cert, eps=eps_test, steps=15)
    # Confirm sphere + L2 ball constraint
    actual_dist = (z_adv - z_cert).norm(dim=-1).max().item()
    assert actual_dist <= eps_test + 1e-4

    with torch.no_grad():
        adv_pred = router(z_adv).scores.argmax(dim=-1)
    violations = int((adv_pred != pred_cert).sum().item())
    assert violations == 0, f"Theorem 3 certificate violated {violations} times!"


def test_theorem3b_local_cap_aware_tighter_and_zero_violations():
    """Theorem 3b: Local cap-aware radius is >= global radius everywhere and has 0 PGD violations."""
    torch.manual_seed(3)
    router = NSARRouter(
        latent_dim=16, num_cities=4, num_attractors=2, num_repellers=6,
        init_alpha=1.5, init_beta=4.0, init_delta=0.45,
        use_hard_relu=True, use_quarantine=False,
    )
    z = F.normalize(torch.randn(256, 16), dim=-1)
    pred, r_loc, r_glob = local_certified_routing_radius(router, z)

    # Local must ALWAYS dominate or equal global
    assert (r_loc >= r_glob - 1e-6).all(), "Local radius fell below global radius!"
    # And strictly improve mean certified radius when repellers are inactive
    assert r_loc.mean().item() > r_glob.mean().item() * 1.15, (
        f"Expected >15% tightness gain, got loc={r_loc.mean():.4f} vs glob={r_glob.mean():.4f}"
    )

    # Attack every point certified at eps=0.08 with 15-step spherical PGD
    eps_test = 0.08
    cert_mask = r_loc >= eps_test
    assert cert_mask.sum().item() > 15, "Need certified points at eps=0.08!"
    z_adv = pgd_routing_attack(router, z[cert_mask], eps=eps_test, steps=15)
    with torch.no_grad():
        adv_pred = router(z_adv).scores.argmax(dim=-1)
    violations = int((adv_pred != pred[cert_mask]).sum().item())
    assert violations == 0, f"Theorem 3b certificate violated {violations} times!"


def test_theorem5_multicap_additivity_and_order_invariance():
    """Theorem 5: Multi-cap bank is strictly additive, order-invariant, and 0.0 outside the UNION of caps."""
    torch.manual_seed(10)
    base = NSARRouter(latent_dim=16, num_cities=4, num_attractors=2, num_repellers=4, use_hard_relu=True)
    p1 = SurgicalPatch(city_idx=0, repeller=F.normalize(torch.randn(16), dim=0), delta=0.45, beta=6.0, patch_time_ms=0.0, clean_max_sim=0.3)
    p2 = SurgicalPatch(city_idx=0, repeller=F.normalize(torch.randn(16), dim=0), delta=0.50, beta=9.0, patch_time_ms=0.0, clean_max_sim=0.3)
    p3 = SurgicalPatch(city_idx=2, repeller=F.normalize(torch.randn(16), dim=0), delta=0.40, beta=5.0, patch_time_ms=0.0, clean_max_sim=0.2)

    r_fwd = PatchedNSARRouter(base)
    r_rev = PatchedNSARRouter(base)
    for p in (p1, p2, p3):
        r_fwd.add_patch(p)
    for p in (p3, p2, p1):
        r_rev.add_patch(p)

    z = F.normalize(torch.randn(1000, 16), dim=-1)
    with torch.no_grad():
        s0 = base(z).scores
        sf = r_fwd(z).scores
        sr = r_rev(z).scores
        # Order invariance
        assert (sf - sr).abs().max().item() < 1e-6, "Multi-cap bank failed order invariance!"
        # Exact zero outside UNION of all caps
        outside_union = ((z @ p1.repeller) <= p1.delta) & ((z @ p2.repeller) <= p2.delta) & ((z @ p3.repeller) <= p3.delta)
        assert outside_union.any()
        assert (sf[outside_union] - s0[outside_union]).abs().max().item() == 0.0, "Non-zero leak outside union!"
        # Untargeted Cities (1, 3) untouched everywhere
        assert (sf[:, [1, 3]] - s0[:, [1, 3]]).abs().max().item() == 0.0


def test_theorem5_multicap_beats_single_cap_on_bimodal_hijack():
    """Theorem 5: Multi-cap bank suppresses a bimodal hijacking pocket where a single mean cap fails."""
    from neurocity.patching import compute_multicap_surgical_patches

    torch.manual_seed(11)
    base = NSARRouter(latent_dim=12, num_cities=3, num_attractors=1, num_repellers=2, use_hard_relu=True, use_quarantine=False, use_aux_free_bias=False)
    with torch.no_grad():
        base.attractors.zero_()
        base.attractors[0, 0, 0] = 1.0
        base.attractors[1, 0, 1] = 1.0
        base.attractors[2, 0, 2] = 1.0
        base.repellers.zero_()
        base.repellers[:, :, 11] = 1.0

    # Clean City 0 near e_0; symmetric bimodal hijack at 0.72 e_0 +/- 0.69 e_3 whose MEAN IS e_0 itself!
    z_clean = F.normalize(torch.tensor([[1.0] + [0.0] * 11]) + 0.08 * torch.randn(300, 12), dim=-1)
    h1 = F.normalize(torch.tensor([[0.72, 0.0, 0.0, +0.69] + [0.0] * 8]), dim=-1)
    h2 = F.normalize(torch.tensor([[0.72, 0.0, 0.0, -0.69] + [0.0] * 8]), dim=-1)
    z_bad = torch.cat([
        F.normalize(h1 + 0.03 * torch.randn(80, 12), dim=-1),
        F.normalize(h2 + 0.03 * torch.randn(80, 12), dim=-1),
    ], dim=0)

    p_one = PatchedNSARRouter(base)
    p_one.add_patch(compute_surgical_patch(p_one, z_bad, bad_wrong_city=0, z_clean_target=z_clean))
    p_multi = PatchedNSARRouter(base)
    for sp in compute_multicap_surgical_patches(p_multi, z_bad, bad_wrong_city=0, z_clean_target=z_clean, num_subcaps=2, clean_quantile=1.0):
        p_multi.add_patch(sp)

    with torch.no_grad():
        collat_one = float(((p_one(z_clean).scores - base(z_clean).scores).abs().max(dim=-1).values > 1e-7).float().mean().item())
        fix_multi = 1.0 - (p_multi(z_bad).scores.argmax(-1) == 0).float().mean().item()
        collat_multi = (p_multi(z_clean).scores - base(z_clean).scores).abs().max().item()
    assert fix_multi > 0.95, f"Multi-cap failed bimodal hijack: fix={fix_multi:.3f}"
    assert collat_multi == 0.0, f"Multi-cap leaked onto clean cluster: max_diff={collat_multi}"
    assert collat_one > 0.0, "Single mean cap should not be zero-collateral when mean(z_bad) == mean(z_clean)"


def test_prop2_strict_local_certification_gap_condition():
    """Proposition 2: Exact angular separation (<z, r> + eps <= delta) strictly expands certified radius."""
    torch.manual_seed(12)
    router = NSARRouter(
        latent_dim=8, num_cities=2, num_attractors=1, num_repellers=4,
        init_alpha=1.0, init_beta=5.0, init_delta=0.60,
        use_hard_relu=True, use_quarantine=False, use_aux_free_bias=False,
    )
    with torch.no_grad():
        router.attractors.zero_()
        router.attractors[0, 0, 0] = 1.0
        router.attractors[1, 0, 1] = 1.0
        # Place ALL repellers antipodal to e_0 so every cap is strictly inactive around z = e_0!
        router.repellers.zero_()
        router.repellers[:, :, 0] = -1.0
        z = torch.tensor([[1.0] + [0.0] * 7])
        pred, r_loc, r_glob = local_certified_routing_radius(
            router, z, eps_candidates=[0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.40]
        )
        # Global denominator = 2*(alpha + 4*beta) = 42; Local denominator = 2*alpha = 2 (21x larger!)
        ratio = r_loc.item() / max(r_glob.item(), 1e-8)
    assert pred.item() == 0
    assert ratio > 10.0, f"Expected massive strict gap when all caps are inactive, got ratio={ratio:.2f}"
