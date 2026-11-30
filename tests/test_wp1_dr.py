"""WP1 DR stage 1 CPU tests (WP1_DR_TEACHER_STUDENT.md v0.4 §3, §4, §9). Pure torch; no simulator.

Covers: §4 scaling ranges, CoM wrapper non-accumulation, own-generator determinism, TS-A4 history layout (against
Isaac Lab's CircularBuffer source), DR-A6 payload write logic with a mocked PhysX view, latency selection and the
pinned DR-ml body list against the recorded runtime masses.
"""

import importlib
import importlib.util
import json

import pytest

import test_t3 as base

torch = base.torch
DR = importlib.import_module("_t3m.walk_reach.dr")
PL = importlib.import_module("_t3m.walk_reach.payload")
ROOT = base.ROOT
CIRCULAR_BUFFER = ROOT / "repos/IsaacLab/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py"
INERTIA_PROBE = base.LOGS / "t3/diag-t4-inertia-probe-20261126T184219Z-734e9c01/artifacts/inertia_probe.json"


# ---------------------------------------------------------------- §4 scaling

def privileged_at(**overrides):
    n = 2
    args = dict(payload_mass=torch.zeros(n), friction=torch.ones(n), base_mass_scale=torch.ones(n),
                base_com_offset=torch.zeros(n, 3), link_mass_scales=torch.ones(n, DR.N_LINKS),
                motor_strength=torch.ones(n, DR.N_ACTION), latency=torch.zeros(n, dtype=torch.long),
                wheel_forces_b=torch.zeros(n, 4, 3), tcp_lin_b=torch.zeros(n, 3), tcp_ang_b=torch.zeros(n, 3))
    args.update(overrides)
    return DR.privileged(**args)


def slices():
    out, i = {}, 0
    for name, d in DR.PRIVILEGED_LAYOUT:
        out[name] = slice(i, i + d)
        i += d
    return out


def test_privileged_layout_is_73():
    assert DR.N_LINKS == 26 and DR.PRIVILEGED_DIM == 73
    assert privileged_at().shape == (2, 73)


def test_scaling_maps_every_dr_range_to_unit_interval():
    s = slices()
    low_k, high_k = DR.strength_low_high()
    cases = [("payload_mass", dict(payload_mass=torch.tensor([0.0, 2.0]))),
             ("friction", dict(friction=torch.tensor(DR.FRICTION_RANGE))),
             ("base_mass_scale", dict(base_mass_scale=torch.tensor(DR.BASE_MASS_SCALE_RANGE))),
             ("base_com_offset", dict(base_com_offset=torch.tensor(DR.BASE_COM_RANGE_M)[:, None].repeat(1, 3))),
             ("link_mass_scales", dict(link_mass_scales=torch.tensor(DR.LINK_MASS_SCALE_RANGE)[:, None].repeat(1, 26))),
             ("motor_strength", dict(motor_strength=torch.stack([low_k, high_k]))),
             ("latency", dict(latency=torch.tensor(DR.LATENCY_SUBSTEPS)))]
    for name, kw in cases:
        v = privileged_at(**kw)[:, s[name]]
        assert torch.allclose(v[0], torch.full_like(v[0], -1.0), atol=1e-6), name
        assert torch.allclose(v[1], torch.full_like(v[1], 1.0), atol=1e-6), name
    # strength groups: legs/wheels +-10 %, arm +-20 %
    assert low_k[:16].tolist() == pytest.approx([0.9] * 16) and low_k[16:].tolist() == pytest.approx([0.8] * 6)


def test_physical_signal_scaling_and_clip():
    s = slices()
    f = torch.zeros(2, 4, 3)
    f[0, 0, 2] = 215.0
    f[1, 3, 0] = -1e5
    v = privileged_at(wheel_forces_b=f, tcp_lin_b=torch.tensor([[1.0, 0, 0], [0, 0, 0]]),
                      tcp_ang_b=torch.tensor([[0, 0, 3.0], [0, 0, 0]]))
    w = v[:, s["wheel_forces"]].reshape(2, 4, 3)
    assert float(w[0, 0, 2]) == pytest.approx(1.0) and float(w[1, 3, 0]) == -5.0
    assert v[0, s["tcp_twist"]].tolist() == pytest.approx([1, 0, 0, 0, 0, 1])


# ---------------------------------------------------------------- startup body DR / CoM wrapper

def nominal_buffers(n=3, b=36, seed=0):
    g = torch.Generator().manual_seed(seed)
    masses = 0.1 + torch.rand(n, b, generator=g)
    coms = torch.cat([0.1 * torch.randn(n, b, 3, generator=g), torch.tensor([0, 0, 0, 1.0]).repeat(n, b, 1)], dim=2)
    A = torch.randn(n, b, 3, 3, generator=g)
    inertias = (1e-3 * (A @ A.transpose(-1, -2) + 0.1 * torch.eye(3))).reshape(n, b, 9)
    return masses, coms, inertias


def test_com_wrapper_does_not_accumulate():
    nom = nominal_buffers()
    base_id, links = 0, list(range(1, 27))
    g = torch.Generator().manual_seed(1)
    first = DR.sample_startup(g, 3)
    second = DR.sample_startup(g, 3)
    once = DR.apply_body_dr(*nom, base_id, links, second)
    twice = DR.apply_body_dr(*nom, base_id, links, second)      # from nominal again, not from `once`
    for a, b in zip(once, twice):
        assert torch.equal(a, b)
    _ = DR.apply_body_dr(*nom, base_id, links, first)
    masses, coms, inertias = once
    assert torch.equal(coms[:, base_id, :3], nom[1][:, base_id, :3] + second["base_com_offset"])
    assert torch.equal(coms[:, base_id, 3:], nom[1][:, base_id, 3:])                     # CoM quaternion kept
    assert torch.equal(coms[:, 1:], nom[1][:, 1:])                                       # only the base CoM moves
    assert torch.equal(masses[:, base_id], nom[0][:, base_id] * second["base_mass_scale"])
    assert torch.equal(masses[:, links], nom[0][:, links] * second["link_mass_scales"])
    assert torch.equal(masses[:, 27:], nom[0][:, 27:]) and torch.equal(inertias[:, 27:], nom[2][:, 27:])
    ratio = inertias[:, links] / nom[2][:, links]
    assert torch.allclose(ratio, second["link_mass_scales"][..., None].expand_as(ratio), rtol=1e-6)


def test_link_body_list_matches_recorded_runtime_masses():
    if not INERTIA_PROBE.exists():
        pytest.skip("inertia probe artifact not available")
    probe = json.loads(INERTIA_PROBE.read_text())
    selected = DR.select_link_bodies(probe["body_names"], probe["physx"]["mass"])
    assert sorted(selected) == sorted(DR.LINK_BODIES) and len(selected) == 26


# ---------------------------------------------------------------- generators

def test_own_generators_are_deterministic_and_leave_global_rng():
    state = torch.random.get_rng_state()
    draws = []
    for _ in range(2):
        g = torch.Generator().manual_seed(5101)
        draws.append((DR.sample_startup(g, 64), DR.sample_strength(g, 64), DR.sample_latency(g, 64)))
    assert torch.equal(torch.random.get_rng_state(), state)
    (s1, k1, l1), (s2, k2, l2) = draws
    assert all(torch.equal(s1[k], s2[k]) for k in s1) and torch.equal(k1, k2) and torch.equal(l1, l2)
    other = DR.sample_startup(torch.Generator().manual_seed(5102), 64)
    assert not torch.equal(other["friction"], s1["friction"])
    g = torch.Generator().manual_seed(7)
    big = DR.sample_startup(g, 20000)
    for key, (lo, hi) in (("friction", DR.FRICTION_RANGE), ("base_mass_scale", DR.BASE_MASS_SCALE_RANGE),
                          ("link_mass_scales", DR.LINK_MASS_SCALE_RANGE), ("base_com_offset", DR.BASE_COM_RANGE_M)):
        v = big[key]
        assert float(v.min()) >= lo and float(v.max()) <= hi
        assert abs(float(v.mean()) - (lo + hi) / 2) < 0.01 * (hi - lo), key
    lat = DR.sample_latency(g, 20000)
    assert set(lat.unique().tolist()) == {0, 1, 2, 3, 4}
    k = DR.sample_strength(g, 20000)
    low, high = DR.strength_low_high()
    assert bool((k >= low).all() and (k <= high).all())


# ---------------------------------------------------------------- latency

def test_latency_keeps_previous_target_for_first_k_substeps():
    prev, cur = torch.zeros(5, 22), torch.ones(5, 22)
    k = torch.tensor([0, 1, 2, 3, 4])
    applied = torch.stack([DR.delayed_targets(prev, cur, s, k)[:, 0] for s in range(DR.DECIMATION)], dim=1)
    assert applied.tolist() == [[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]]


def test_strength_factor_maps_action_joints_only():
    k = torch.full((2, 22), 1.1)
    ids = list(range(1, 23))                     # e.g. one extra joint (gripper) at index 0
    kf = DR.scale_to_k(k, ids, 23)
    assert kf[:, 0].tolist() == [1.0, 1.0] and torch.equal(kf[:, 1:], k)


# ---------------------------------------------------------------- TS-A4 history layout

def load_circular_buffer():
    if not CIRCULAR_BUFFER.exists():
        pytest.skip("Isaac Lab checkout not available")
    spec = importlib.util.spec_from_file_location("_il_circular_buffer", CIRCULAR_BUFFER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CircularBuffer


def test_history_layout_term_major_and_reset_fill():
    """Replicates ObservationManager: one CircularBuffer per term, flattened per term (observation_manager.py
    :423-424), then concatenated in term order. Our helper must give the same tensor (TS-A4)."""
    CircularBuffer = load_circular_buffer()
    n, h = 3, 10
    dims = dict(joint_pos=22, joint_vel=22, base_ang_vel=3, projected_gravity=3, previous_action=22)
    g = torch.Generator().manual_seed(2)
    buffers = {t: CircularBuffer(max_len=h, batch_size=n, device="cpu") for t in dims}
    frames = []
    for _ in range(13):                                          # more than h: wrap-around
        frame = {t: torch.randn(n, d, generator=g) for t, d in dims.items()}
        frames.append(frame)
        for t in dims:
            buffers[t].append(frame[t])
    manager = torch.cat([buffers[t].buffer.reshape(n, -1) for t in dims], dim=1)
    assert manager.shape == (n, 720)
    assert torch.equal(manager, DR.history_term_major(frames[-h:]))
    frame_major = torch.cat([torch.cat([f[t] for t in dims], dim=1) for f in frames[-h:]], dim=1)
    assert not torch.equal(manager, frame_major)
    # reset env 1: zeroed, then the first post-reset frame fills all h slots
    for t in dims:
        buffers[t].reset(batch_ids=[1])
    post = {t: torch.randn(n, d, generator=g) for t, d in dims.items()}
    for t in dims:
        buffers[t].append(post[t])
    after = torch.cat([buffers[t].buffer.reshape(n, -1) for t in dims], dim=1)
    assert torch.equal(after[1], DR.history_term_major([{t: post[t][1:2] for t in dims}] * h)[0])
    assert torch.equal(after[0], DR.history_term_major(frames[-h + 1:] + [post])[0])


# ---------------------------------------------------------------- DR-A6 payload write logic (mocked view)

class MockView:
    """Tensor-API stand-in: get_* return copies; set_*(buffer, ids) store rows ids. Exact unless `rediag`:
    then every inertia write stores buffer * (1 + 1e-7), a non-idempotent round trip like PhysX's float32
    re-diagonalization (GPU check DR-A6: drift when a read-back inertia is written back)."""

    def __init__(self, masses, coms, inertias, rediag=False):
        self.m, self.c, self.i = masses.clone(), coms.clone(), inertias.clone()
        self.rediag = rediag
        self.writes = 0

    def get_masses(self):
        return self.m.clone()

    def get_coms(self):
        return self.c.clone()

    def get_inertias(self):
        return self.i.clone()

    def set_masses(self, buf, ids):
        self.m[ids] = buf[ids]
        self.writes += 1

    def set_coms(self, buf, ids):
        self.c[ids] = buf[ids]

    def set_inertias(self, buf, ids):
        self.i[ids] = (buf[ids].double() * (1 + 1e-7)).float() if self.rediag else buf[ids]


LINK06 = 33
POINT = torch.tensor([[0.171, 0.0, 0.0]])


def startup_view(n=8, seed=3, rediag=False):
    nom = nominal_buffers(n, 36, seed)
    view = MockView(*nom, rediag=rediag)
    samples = DR.sample_startup(torch.Generator().manual_seed(seed), n)
    links = [i for i in range(1, 30) if i != LINK06][:26]
    dr = DR.apply_body_dr(*nom, 0, links, samples)
    view.set_masses(dr[0], torch.arange(n))
    view.set_coms(dr[1], torch.arange(n))
    view.set_inertias(dr[2], torch.arange(n))
    return nom, view, (view.m.clone(), view.c.clone(), view.i.clone())        # startup state as read back


def payload_resets(view, nom, schedule, buffers=None, cache=True):
    """buffers: fixed snapshot (T4 mode); else live (WP1 mode) with the per-env inertia cache (or, cache=False,
    writing back the fresh read-back inertia: the drifting variant)."""
    n = nom[0].shape[0]
    point = POINT.repeat(n, 1)
    inertia_cache, cached = torch.zeros_like(view.i), torch.zeros(n, dtype=torch.bool)
    for ids, m in schedule:
        if buffers is not None:
            bufs = buffers
        elif cache:
            bufs = PL.live_buffers(view, ids, inertia_cache, cached)
        else:
            bufs = (view.get_masses(), view.get_coms(), view.get_inertias())
        PL.write_link06(view, LINK06, ids, m, nom[0][:, LINK06], nom[1][:, LINK06], nom[2][:, LINK06], point, 0.04,
                        bufs)


def schedule(n, steps, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        ids = torch.randperm(n, generator=g)[: int(torch.randint(1, n + 1, (1,), generator=g))]
        out.append((ids, PL.sample_mass(len(ids), g, 0.2, (0.0, 2.0), "cpu")))
    return out


def final_mass(n, sched):
    m = torch.zeros(n)
    for ids, mm in sched:
        m[ids] = mm
    return m


def check_dr_a6(view, nom, dr, m_final):
    other = [b for b in range(36) if b != LINK06]
    assert torch.equal(view.m[:, other], dr[0][:, other])
    assert torch.equal(view.c[:, other, :3], dr[1][:, other, :3])
    assert inertia_tensor_rel(view.i[:, other], dr[2][:, other]) <= 1e-6
    mass, com, inertia = PL.composite(nom[0][:, LINK06], nom[1][:, LINK06, :3], nom[2][:, LINK06].reshape(-1, 3, 3),
                                      m_final, POINT.repeat(len(m_final), 1), 0.04)
    assert torch.equal(view.m[:, LINK06], mass) and torch.equal(view.c[:, LINK06, :3], com)
    assert inertia_tensor_rel(view.i[:, LINK06], inertia.reshape(-1, 9)) <= 1e-6


def inertia_tensor_rel(a, b):
    return float(((a.double() - b.double()).norm(dim=-1) / b.double().norm(dim=-1)).max())


def test_dr_a6_payload_resets_keep_startup_dr_independent_of_order():
    n = 8
    nom, view_a, dr = startup_view(n)
    sched = schedule(n, 200, seed=11)
    payload_resets(view_a, nom, sched)
    check_dr_a6(view_a, nom, dr, final_mass(n, sched))
    # Other event order: same final payload per env, reached through a different sequence of resets.
    _, view_b, _ = startup_view(n)
    m_final = final_mass(n, sched)
    sched_b = schedule(n, 57, seed=12) + [(torch.arange(n).flip(0), m_final.flip(0))]
    payload_resets(view_b, nom, sched_b)
    check_dr_a6(view_b, nom, dr, m_final)
    for x, y in ((view_a.m, view_b.m), (view_a.c, view_b.c), (view_a.i, view_b.i)):
        assert torch.equal(x, y)


def test_dr_a6_inertia_cache_prevents_round_trip_drift():
    """With a non-idempotent inertia write, writing back the read-back inertia drifts with the number of writes;
    the per-env cache keeps the input constant, so the error stays at one round trip."""
    n = 8
    sched = schedule(n, 1000, seed=13)
    nom, view, dr = startup_view(n, rediag=True)
    payload_resets(view, nom, sched)
    check_dr_a6(view, nom, dr, final_mass(n, sched))
    other = [b for b in range(36) if b != LINK06]
    assert inertia_tensor_rel(view.i[:, other], dr[2][:, other]) <= 1.5e-7
    nom, drifting, dr = startup_view(n, rediag=True)
    payload_resets(drifting, nom, sched, cache=False)
    assert inertia_tensor_rel(drifting.i[:, other], dr[2][:, other]) > 1e-5


def test_snapshot_mode_would_erase_startup_dr():
    """Why live_read exists: the T4 snapshot write (buffers = startup snapshot) restores nominal on other bodies."""
    n = 4
    nom, view, dr = startup_view(n)
    snapshot = tuple(t.clone() for t in nom)
    payload_resets(view, nom, [(torch.arange(n), torch.ones(n))], buffers=snapshot)
    assert torch.equal(view.m[:, 0], nom[0][:, 0]) and not torch.equal(view.m[:, 0], dr[0][:, 0])


def test_snapshot_mode_equals_previous_payload_event_write():
    """T4 presets unchanged: write_link06 with buffers reproduces the former inline PayloadEvent.apply exactly."""
    n = 6
    nom = nominal_buffers(n, 36, 5)
    ids, m = torch.tensor([0, 2, 5]), torch.tensor([0.0, 1.25, 2.0])
    point = POINT.repeat(n, 1)
    ref = [t.clone() for t in nom]                               # former code path, inline
    mass, com, inertia = PL.composite(nom[0][:, LINK06][ids], nom[1][:, LINK06][ids, :3],
                                      nom[2][:, LINK06][ids].reshape(-1, 3, 3), m, point[ids], 0.04)
    ref[0][ids, LINK06] = mass
    ref[1][ids, LINK06] = torch.cat([com, nom[1][:, LINK06][ids, 3:]], dim=1)
    ref[2][ids, LINK06] = inertia.reshape(-1, 9)
    view = MockView(*nom)
    bufs = [t.clone() for t in nom]
    PL.write_link06(view, LINK06, ids, m, nom[0][:, LINK06], nom[1][:, LINK06], nom[2][:, LINK06], point, 0.04, bufs)
    for a, b, v in zip(ref, bufs, (view.m, view.c, view.i)):
        assert torch.equal(a, b) and torch.equal(a, v)
