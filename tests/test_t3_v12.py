"""D46–D48: moving floor, exhausted draws and a certified home detour.

Synthetic FK below tests sampler mechanics, not physical collision feasibility. The runtime and
evaluation builder use the actual existing clearance checker as their fallback certificate.
"""

import importlib

import numpy as np
import pytest

import test_t3 as base

torch, P, G = base.torch, base.P, base.GOALS
Fallback = importlib.import_module("_t3m.walk_reach.fallback").EligibleFallback


class HeightFK:
    def tcp_pose(self, q, b):
        z = q[:, :2].square().sum(dim=1)
        p = torch.stack([torch.full_like(z, 3), torch.full_like(z, 3), z - P.H_T_M], dim=1)
        quat = torch.zeros(len(q), 4, device=q.device)
        quat[:, 0] = 1
        return p, quat


def pool():
    # Home (0,2); goal (1,0); start (-1,0). Direct start -> goal dips below the moving floor,
    # while both legs through home stay above it.
    q = np.zeros((3, 6), dtype=np.float32)
    q[:, :2] = [[0, 2], [1, 0], [-1, 0]]
    return G.GoalPool(dict(q_arm=q, b=np.zeros((3, 3)), mode=[0, 1, 2],
                           successors=np.array([[1, 2], [1, 2], [1, 2]])))


def sampler():
    return G.GoalSampler(pool(), 1, fk=HeightFK(), generator=torch.Generator().manual_seed(1),
                         mode_weights=(1, 0, 0), moving_min_height_m=0.30, guaranteed_fallback=True,
                         fallback_clearance=lambda *args: True)


def test_moving_floor_boundary_and_outside_band():
    wheels = torch.tensor(P.WHEEL_CONTACT_T_XY)
    z = torch.tensor([0.299, 0.30, 0.80, 1.10, 1.50], dtype=torch.float64)
    p = torch.stack([torch.full_like(z, 3), torch.full_like(z, 3), z - P.H_T_M], dim=1)
    assert G.moving_ok_positions(p, wheels, min_height_m=0.30).tolist() == [False, True, True, True, True]
    assert G.moving_ok_positions(p, wheels).all()  # legacy guard retained for unchanged presets


def test_exhaustion_takes_home_detour(monkeypatch):
    s = sampler()
    s.reset(torch.tensor([0]))
    s.start_node[0] = s.goal_node[0] = s.draw_from[0] = 2
    s.g_start[0] = s.g_goal[0] = s.pool.g[2]
    s.moving[0] = True
    monkeypatch.setattr(P, "MAX_TRIES", 0)
    s.draw(torch.tensor([0]))
    assert int(s.goal_node[0]) == 0 and s.counts["fallback_home"] == 1
    assert s.counts["draw_exhausted"] == 1 and s.counts["kept_goal"] == 0
    s.t[:] = s.T_traj + s.hold
    s.update(0, torch.tensor([True]))
    assert int(s.goal_node[0]) == 1 and not s.fallback_routes
    assert s.counts["fallback_transitions"] == 2


def test_invalid_current_goal_switch_is_immediate_step(monkeypatch):
    s = sampler()
    s.reset(torch.tensor([0]))
    # A standing reference at height 0.1 m becomes invalid when the command starts moving.
    s.g_start[0, :2] = s.g_goal[0, :2] = torch.tensor([0.0, 0.1 ** 0.5])
    s.pending[0] = False
    s.hold[0] = 10
    monkeypatch.setattr(P, "MAX_TRIES", 0)
    s.update(P.CONTROL_DT_S, torch.tensor([True]))
    assert float(s.T_traj[0]) == 0 and int(s.goal_node[0]) == 1
    assert float(s.target()[0][0, 2] + P.H_T_M) >= 0.30
    assert s.counts["kept_goal"] == 0 and s.counts["rule_recheck_forced_step"] == 1


def test_empty_condition_fails_at_load():
    with pytest.raises(ValueError, match="Empty fallback eligible set"):
        G.GoalSampler(pool(), 1, fk=HeightFK(), mode_weights=(1, 0, 0),
                       moving_min_height_m=5, guaranteed_fallback=True)


def test_interpolated_fallback_requires_clearance():
    f = Fallback(pool(), HeightFK(), torch.Generator().manual_seed(1), (1, 0, 0), 0.30)
    with pytest.raises(RuntimeError, match="clearance certificate"):
        f.route(f.pool.g[0], 1, True, False, 0)


def test_no_certified_route_fails_instead_of_retaining_goal():
    f = Fallback(pool(), HeightFK(), torch.Generator().manual_seed(1), (1, 0, 0), 0.30,
                 clearance=lambda *args: False)
    with pytest.raises(RuntimeError, match="No certified fallback route"):
        f.route(f.pool.g[0], 1, True, False, 0)


@base.needs(base.EVAL_SET, base.POOL_EVAL)
def test_v6_cells_and_v0_unchanged():
    with np.load(base.EVAL_SET, allow_pickle=False) as new:
        meta = base.json.loads(str(new["metadata"]))
        assert meta["version"] == "t3_eval_set_v6"
        old_path = base.LOGS / "t3/diag-eval-set-v5-20261124T073730Z-cf80791b/artifacts/t3_eval_set_v5.npz"
        with np.load(old_path, allow_pickle=False) as old:
            for name in old.files:
                if name == "metadata":
                    continue
                a, b = old[name][old["cell_V"] == "V0"], new[name][new["cell_V"] == "V0"]
                assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), name
        for profile in (*P.PROFILES, *P.STRESS_PROFILES):
            rows = (new["cell_V"] == profile) & (new["cell_S"] == "S3")
            expected = (0, 2) if profile == "V0" else (1, 2)
            assert [(new["band"][rows] == b).sum() for b in expected] == [32, 32]
        moving = new["cell_V"] != "V0"
        points = new["target_T"][moving, :, :3]
        z = points[..., 2] + P.H_T_M
        assert np.all(z[np.isfinite(z)] >= 0.30)
        pool_arrays, _ = base.POOL.load(base.POOL_EVAL, P.EVAL_POOL_SHA256)
        g = torch.tensor(np.c_[pool_arrays["q_arm"], pool_arrays["b"]], dtype=torch.float32)
        fk, wheels = base.KIN.ArmFK(), torch.tensor(P.WHEEL_CONTACT_T_XY)
        for row in np.flatnonzero(moving & (new["cell_S"] == "S4")):
            previous = 0
            for node, duration in zip(new["s4_nodes"][row], new["s4_T_traj"][row]):
                if node < 0:
                    break
                pts = (g[node:node + 1] if duration == 0 else base.KIN.interpolate(
                    g[previous][None], g[node][None], torch.linspace(0, 1, P.SEGMENT_SAMPLES)))
                assert G.moving_reason(fk, pts, wheels, min_height_m=0.30).all()
                previous = node
