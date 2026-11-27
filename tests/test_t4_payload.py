"""A-T4-0: pure payload math (TASK_T4.md v0.9.1 §4.3, §6). Pure torch; no simulator.

The arm statics tests use the pinned arm chain (data/kinematics.json) with synthetic masses, so they test the
Jacobian / gravity algebra, not the asset's inertial values (those are checked against PhysX in A-T4-2).
"""

import importlib
import math

import pytest

import test_t3 as base

torch = base.torch
PL = importlib.import_module("_t3m.walk_reach.payload")
D = torch.float64


def eye_pose(x=0.0):
    return [[1.0, 0, 0, x], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]


def synthetic_model(seed=3):
    g = torch.Generator().manual_seed(seed)
    return dict(bodies=list(PL.ARM_BODIES), mass=(0.2 + torch.rand(8, generator=g, dtype=D)).tolist(),
                com=(0.1 * torch.randn(8, 3, generator=g, dtype=D)).tolist(),
                joints=dict(gripperStator=dict(local0=eye_pose(0.051), local1=eye_pose()),
                            jointGripper=dict(local0=eye_pose(0.049), local1=eye_pose(), axis="Y")),
                gripper_q=0.3, payload_point=[0.171, 0.0, 0.0])


def random_spd(n, g):
    A = torch.randn(n, 3, 3, generator=g, dtype=D)
    return 1e-3 * (A @ A.transpose(1, 2) + 0.1 * torch.eye(3, dtype=D))


def test_hand_computed_composite():
    mass, com, inertia = PL.composite(torch.tensor([1.0], dtype=D), torch.zeros(1, 3, dtype=D),
                                      torch.diag(torch.tensor([0.01, 0.02, 0.03], dtype=D))[None],
                                      torch.tensor([1.0], dtype=D), torch.tensor([[0.2, 0, 0]], dtype=D), 0.04)
    assert float(mass[0]) == 2.0
    assert com[0].tolist() == pytest.approx([0.1, 0.0, 0.0], abs=1e-15)
    # I_b + 1 S((-0.1,0,0)) + 0.4 r^2 1 + 1 S((0.1,0,0)) = diag(0.01, 0.04, 0.05) + 0.00064 1
    expected = torch.diag(torch.tensor([0.01064, 0.04064, 0.05064], dtype=D))
    assert torch.allclose(inertia[0], expected, atol=1e-15, rtol=0)


def test_rotated_frame_covariance_and_spd():
    g = torch.Generator().manual_seed(7)
    n = 64
    mb, cb, Ib = 0.1 + torch.rand(n, generator=g, dtype=D), 0.1 * torch.randn(n, 3, generator=g, dtype=D), random_spd(n, g)
    m, p = 2.5 * torch.rand(n, generator=g, dtype=D), 0.2 * torch.randn(n, 3, generator=g, dtype=D)
    R = torch.linalg.qr(torch.randn(n, 3, 3, generator=g, dtype=D)).Q
    R = R * torch.linalg.det(R)[:, None, None]                     # proper rotations
    mass, com, inertia = PL.composite(mb, cb, Ib, m, p, 0.04)
    rot = lambda v: (R @ v[..., None])[..., 0]                      # noqa: E731
    mass_r, com_r, inertia_r = PL.composite(mb, rot(cb), R @ Ib @ R.transpose(1, 2), m, rot(p), 0.04)
    assert torch.allclose(mass_r, mass, atol=0, rtol=0)
    assert torch.allclose(com_r, rot(com), atol=1e-14)
    assert torch.allclose(inertia_r, R @ inertia @ R.transpose(1, 2), atol=1e-14)
    assert torch.allclose(inertia, inertia.transpose(1, 2), atol=0)
    assert bool((torch.linalg.eigvalsh(inertia) > 0).all())


def test_zero_mass_is_exact_identity():
    g = torch.Generator().manual_seed(11)
    n = 32
    mb = (0.1 + torch.rand(n, generator=g)).float()
    cb, Ib = (0.1 * torch.randn(n, 3, generator=g)).float(), random_spd(n, g).float()
    m = torch.zeros(n)
    m[::2] = 1.3
    mass, com, inertia = PL.composite(mb, cb, Ib, m, torch.tensor([[0.171, 0, 0]]).repeat(n, 1), 0.04)
    zero = m == 0
    assert torch.equal(mass[zero], mb[zero]) and torch.equal(com[zero], cb[zero]) and torch.equal(inertia[zero], Ib[zero])
    assert mass.dtype == com.dtype == inertia.dtype == torch.float32
    assert not torch.equal(mass[~zero], mb[~zero])


def potential(statics, g):
    """V(q) = sum_i m_i g_0 z_i (arm) and g_0 z_p (per kg at the payload point); tau_hold = dV/dq."""
    _, _, c, p = statics.frames(g[:, :6], g[:, 6:])
    return (statics.mass * c[..., 2]).sum(dim=1) * PL.GRAVITY_M_S2, p[:, 2] * PL.GRAVITY_M_S2


def test_gravity_torques_match_finite_differences():
    statics = PL.ArmStatics(synthetic_model())
    gen = torch.Generator().manual_seed(5)
    n = 16
    g = torch.cat([torch.rand(n, 6, generator=gen, dtype=D) * 2 - 1,
                   torch.stack([0.1 * torch.randn(n, generator=gen, dtype=D), 0.3 * torch.randn(n, generator=gen, dtype=D),
                                0.2 * torch.randn(n, generator=gen, dtype=D)], 1)], 1)
    a, u = statics.torques(g)
    h = 1e-6
    for j in range(6):
        e = torch.zeros(9, dtype=D)
        e[j] = h
        (va_p, vu_p), (va_m, vu_m) = potential(statics, g + e), potential(statics, g - e)
        assert torch.allclose(a[:, j], (va_p - va_m) / (2 * h), atol=1e-7), j
        assert torch.allclose(u[:, j], (vu_p - vu_m) / (2 * h), atol=1e-7), j


def test_payload_point_is_the_tcp():
    statics = PL.ArmStatics(synthetic_model())
    gen = torch.Generator().manual_seed(9)
    g = torch.cat([torch.rand(8, 6, generator=gen, dtype=D) - 0.5, 0.1 * torch.randn(8, 3, generator=gen, dtype=D)], 1)
    tcp, _ = statics.fk.tcp_pose(g[:, :6], g[:, 6:])
    assert torch.allclose(statics.frames(g[:, :6], g[:, 6:])[3], tcp, atol=1e-12)


def test_m_max_closed_form_matches_scan():
    statics = PL.ArmStatics(synthetic_model())
    gen = torch.Generator().manual_seed(13)
    g = torch.cat([2 * torch.rand(400, 6, generator=gen, dtype=D) - 1, 0.1 * torch.randn(400, 3, generator=gen, dtype=D)], 1)
    a, u = statics.torques(g)
    tau_max = a.abs().quantile(0.97, dim=0) / 0.8          # per joint: a mix of feasible / infeasible postures
    m_max = statics.m_max(g, tau_max)
    grid = torch.linspace(0, PL.M_CAP_KG, 2501, dtype=D)
    ok = ((a[:, None] + grid[None, :, None] * u[:, None]).abs() <= 0.8 * tau_max).all(dim=2)   # (N, M)
    prefix = ok.cumprod(dim=1).bool()
    scan = torch.where(prefix.any(dim=1), grid[(prefix.sum(dim=1) - 1).clamp(min=0)], torch.full((400,), -1.0, dtype=D))
    assert bool((m_max == -1).any()) and bool((m_max > 0).any())
    assert torch.equal(m_max == -1, scan == -1)
    feasible = m_max >= 0
    assert torch.allclose(m_max[feasible], scan[feasible], atol=PL.M_CAP_KG / 2500 + 1e-12)


def test_segment_m_max_is_min_over_ten_points():
    statics = PL.ArmStatics(synthetic_model())
    gen = torch.Generator().manual_seed(17)
    g0, g1 = (torch.cat([2 * torch.rand(5, 6, generator=gen, dtype=D) - 1, torch.zeros(5, 3, dtype=D)], 1) for _ in range(2))
    tau_max = torch.full((6,), 100.0, dtype=D)
    seg = statics.segment_m_max(g0, g1, tau_max)
    for i in range(5):
        pts = torch.stack([g0[i] + s * (g1[i] - g0[i]) for s in torch.linspace(0, 1, 10, dtype=D)])
        assert float(seg[i]) == float(statics.m_max(pts, tau_max).min())


def test_mass_sampling_distribution_and_own_generator():
    state = torch.random.get_rng_state()
    gen = torch.Generator().manual_seed(4101)
    m = PL.sample_mass(200_000, gen, 0.2, (0.0, 2.0), "cpu")
    assert torch.equal(torch.random.get_rng_state(), state)        # global stream untouched
    zero = (m == 0).float().mean()
    assert abs(float(zero) - 0.2) < 0.005
    rest = m[m > 0]
    assert float(rest.min()) >= 0 and float(rest.max()) <= 2.0
    assert abs(float(rest.mean()) - 1.0) < 0.01
    again = PL.sample_mass(200_000, torch.Generator().manual_seed(4101), 0.2, (0.0, 2.0), "cpu")
    assert torch.equal(m, again)
    assert PL.mass_bin(torch.tensor([0.0, 0.49, 0.5, 1.99, 2.0, 2.5])).tolist() == [0, 0, 1, 3, 3, 4]


# ---------------------------------------------------------------- A-T4-8 sampler filter / fallback (synthetic pool)

V12 = importlib.import_module("test_t3_v12")
G = base.GOALS
Fallback = importlib.import_module("_t3m.walk_reach.fallback").EligibleFallback


class SegmentStatics:
    """Stub: segment m_max = min of the endpoint goal m_max, looked up by the first joint value."""
    dtype, device = torch.float64, "cpu"

    def __init__(self, table):
        self.table = table          # {q0 value: m_max}

    def segment_m_max(self, g_from, g_to, tau_max):
        look = lambda g: torch.tensor([self.table[round(float(v), 3)] for v in g[:, 0]], dtype=D)  # noqa: E731
        return torch.minimum(look(g_from), look(g_to))


def payload_filter(goal_m_max, mass, bins=(0, 1, 2, 3)):
    table = {0.0: goal_m_max[0], 1.0: goal_m_max[1], -1.0: goal_m_max[2]}
    return PL.GoalFilter(SegmentStatics(table), [1.0] * 6, goal_m_max, torch.tensor([mass]), bins)


def test_filter_rejects_infeasible_goal_and_counts():
    # home (q0 = 0) m_max 2.5, goal 1 (q0 = 1) 2.5, goal 2 (q0 = -1) 0.3; env mass 1.0 -> goal 2 never drawn
    f = payload_filter([2.5, 2.5, 0.3], 1.0)
    s = G.GoalSampler(V12.pool(), 1, fk=V12.HeightFK(), generator=torch.Generator().manual_seed(3),
                      mode_weights=(0.5, 0.5, 0), payload_filter=f)
    for _ in range(50):
        s.reset(torch.tensor([0]))
        s.draw(torch.tensor([0]))
        assert int(s.goal_node[0]) == 1
    assert s.counts["payload_rejected"] > 0 and s.counts["payload_checked"] >= s.counts["payload_rejected"]


def test_filter_absent_keeps_legacy_counters():
    s = G.GoalSampler(V12.pool(), 1, fk=V12.HeightFK(), generator=torch.Generator().manual_seed(3))
    assert "payload_rejected" not in s.counts and s.payload_filter is None


def test_empty_payload_eligible_set_fails_at_load():
    # The only M1 goal (node 1) has m_max 0.4 < 0.5 (upper edge of bin [0, 0.5)): no eligible M1 goal -> load error
    with pytest.raises(ValueError, match="payload bin"):
        Fallback(V12.pool(), V12.HeightFK(), torch.Generator().manual_seed(1), (1, 0, 0), 0.30,
                 clearance=lambda *a: True, payload_filter=payload_filter([2.5, 0.4, 2.5], 1.0, bins=(0, 1)))


def test_payload_fallback_route_respects_mass():
    f = Fallback(V12.pool(), V12.HeightFK(), torch.Generator().manual_seed(1), (1, 0, 0), 0.30,
                 clearance=lambda *a: True, payload_filter=payload_filter([2.5, 2.5, 2.5], 1.0))
    route = f.route(f.pool.g[0], 1, False, False, 0, torch.tensor([1.0]))
    assert route == [(1, False)]
    f.payload_filter.goal_m_max[1] = 0.6           # now goal 1 is below the env's 1.0 kg
    with pytest.raises(RuntimeError, match="No certified fallback route"):
        f.route(f.pool.g[0], 1, False, False, 0, torch.tensor([1.0]))
