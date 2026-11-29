"""B-1: hand-computed suite reward values and shaping invariants. Pure torch, no simulator."""

import importlib
import math

import pytest

import test_t3 as base

torch = base.torch
R = importlib.import_module("_t3m.walk_reach.baseline_math")
D = torch.float64


def state(n=1):
    z = lambda *shape: torch.zeros(*shape, dtype=D)
    quat = z(n, 4)
    quat[:, 0] = 1
    return dict(position=z(n, 3), quaternion=quat, goal_position=z(n, 3), goal_quaternion=quat.clone(),
                previous_position=z(n, 3), previous_quaternion=quat.clone(),
                history_valid=torch.ones(n, dtype=torch.bool), omega_xy=z(n, 2), vertical_velocity=z(n),
                q_nonwheel=z(n, 18), joint_limits=torch.tensor([-1, 1], dtype=D).expand(n, 18, 2),
                velocity_heading=z(n, 3), velocity_command=z(n, 3),
                all_ground_contact=torch.ones(n, dtype=torch.bool), action=z(n, 22),
                previous_action=z(n, 22), action_two_steps_ago=z(n, 22), torque=z(n, 22),
                previous_torque=z(n, 22), joint_velocity=z(n, 22), effort_limits=torch.full((n, 22), 10.0, dtype=D),
                velocity_limits=torch.full((n, 22), 5.0, dtype=D),
                terminated=torch.zeros(n, dtype=torch.bool))


def test_perfect_standing_reward():
    r = R.components(R.BaselineRewardCfg(), **state())
    expected = dict(r_ep=1, r_eo=1, r_ep_star=2, r_eo_star=2, r_reg=1, r_bv=1,
                    r_ac=1, r_pb=0, rfm_core=7, action_rate=0, action_smoothness=0,
                    alive=1, power=0, torque=0, torque_rate=0, termination=0, total=9)
    for key, value in expected.items():
        assert float(r[key][0]) == pytest.approx(value, abs=1e-12), key


def test_hand_computed_nonzero_terms():
    s = state()
    s["position"][0] = torch.tensor([0.03, 0.04, 0], dtype=D)
    s["previous_position"][0] = torch.tensor([0.06, 0.08, 0], dtype=D)
    s["quaternion"][0] = torch.tensor([math.sqrt(0.5), 0, 0, math.sqrt(0.5)], dtype=D)
    s["previous_quaternion"] = s["quaternion"].clone()
    s["omega_xy"][:] = 0.5
    s["vertical_velocity"][:] = 0.25
    s["q_nonwheel"][0, :2] = torch.tensor([1.05, -1.10], dtype=D)
    s["velocity_command"][0] = torch.tensor([1, -0.5, 0.2], dtype=D)
    s["velocity_heading"][0] = torch.tensor([0.5, 0.5, -0.2], dtype=D)
    s["action"][0, 0], s["previous_action"][0, 0], s["action_two_steps_ago"][0, 0] = 0.2, 0.1, -0.1
    s["torque"][0, :2] = torch.tensor([2, -4], dtype=D)
    s["previous_torque"][0, :2] = torch.tensor([1, -1], dtype=D)
    s["joint_velocity"][0, :2] = torch.tensor([3, -2], dtype=D)
    s["effort_limits"][0, 1] = 20
    s["velocity_limits"][0, 0] = 2
    s["terminated"][:] = True
    r = R.components(R.BaselineRewardCfg(), **s)
    ep, eo = math.exp(-0.2), math.exp(-math.pi)
    reg, bv = math.exp(-3.25), 0.5 * (math.exp(-5) + math.exp(-0.64))
    core = reg * (1 + ep + ep ** 10 + ep * (eo + eo ** 10)) + reg * bv + 1
    expected = dict(r_ep=ep, r_eo=eo, r_ep_star=ep + ep ** 10, r_eo_star=eo + eo ** 10,
                    r_reg=reg, r_bv=bv, r_ac=0, r_pb=1, rfm_core=core, action_rate=0.01,
                    action_smoothness=0.01, alive=0, power=0.38, torque=0.08, torque_rate=0.25, termination=1,
                    total=core - 0.003 * 0.01 - 0.001 * 0.01 - 3.3e-4 * 0.38 - 4e-5 * 0.08 - 0.1 * 0.25 - 150)
    for key, value in expected.items():
        assert float(r[key][0]) == pytest.approx(value, abs=1e-12), key


def test_stationary_tcp_zero_shaping_across_goal_advance():
    s = state(2)
    s["goal_position"][:] = torch.tensor([[1, 2, 3], [-2, 0, 0]], dtype=D)
    s["goal_quaternion"][:] = torch.tensor([math.sqrt(0.5), 0, math.sqrt(0.5), 0], dtype=D)
    r = R.components(R.BaselineRewardCfg(), **s)
    assert torch.equal(r["r_pb"], torch.zeros(2, dtype=D))


def test_reset_mask_and_contact_gating():
    s = state(3)
    s["position"][:, 0] = 0.05
    s["previous_position"][:, 0] = 0.10
    s["history_valid"][0] = False
    s["velocity_command"][1, 2] = 1e-12  # exactly zero, not a deadband
    s["all_ground_contact"][2] = False
    r = R.components(R.BaselineRewardCfg(), **s)
    assert r["r_pb"].tolist() == pytest.approx([0, 1, 1])
    assert r["r_ac"].tolist() == [1, 0, 0]


def test_reward_pose_errors_match_evaluation_definitions():
    gen = torch.Generator().manual_seed(8)
    p, target = torch.randn(128, 3, generator=gen, dtype=D), torch.randn(128, 3, generator=gen, dtype=D)
    q, goal = torch.randn(128, 4, generator=gen, dtype=D), torch.randn(128, 4, generator=gen, dtype=D)
    dp, do = R.pose_errors(p, q, target, goal)
    assert dp.numpy() == pytest.approx(base.MET.position_error(p.numpy(), target.numpy()), abs=1e-12)
    assert do.numpy() == pytest.approx(base.MET.geodesic(q.numpy(), goal.numpy()), abs=1e-12)


def test_twist_swing_split_about_tool_axis():
    """Diagnostic split: pure rotations about the goal's local x (twist) and y (swing); sign-invariant."""
    from scipy.spatial.transform import Rotation
    gen = torch.Generator().manual_seed(9)
    goal = torch.nn.functional.normalize(torch.randn(64, 4, generator=gen, dtype=D), dim=1)
    g = Rotation.from_quat(goal[:, [1, 2, 3, 0]].numpy())
    angles = torch.linspace(0.0, 3.1, 64, dtype=D).numpy()
    # twist (atan2) 1e-9; swing = 2 acos(.) near 1 has a float64 floor of 2 sqrt(2 eps) ~ 3e-8 rad at zero swing
    tol = (1e-9, 1e-7)
    for axis, which in (([1, 0, 0], 0), ([0, 1, 0], 1)):
        q = (g * Rotation.from_rotvec(angles[:, None] * [axis])).as_quat()[:, [3, 0, 1, 2]]
        for sign in (1, -1):
            twist, swing = R.twist_swing(torch.tensor(sign * q), goal)
            split = (twist, swing)
            assert split[which].numpy() == pytest.approx(angles, abs=tol[which])
            assert split[1 - which].numpy() == pytest.approx(0, abs=tol[1 - which])
    q = (g * Rotation.from_rotvec([[0.0, 0.4, 0.0]]) * Rotation.from_rotvec([[0.7, 0.0, 0.0]])).as_quat()[:, [3, 0, 1, 2]]
    twist, swing = R.twist_swing(torch.tensor(q), goal)
    assert twist.numpy() == pytest.approx(0.7, abs=1e-9) and swing.numpy() == pytest.approx(0.4, abs=1e-9)


@pytest.mark.parametrize("flag", ["use_cumulative_penalty", "use_fusion"])
def test_unapproved_switches_fail_closed(flag):
    with pytest.raises(ValueError, match="separately approved"):
        R.components(R.BaselineRewardCfg(**{flag: True}), **state())


def test_omega_normalization_at_limits_and_termination_term():
    """B-D8: every joint at its torque and velocity limit contributes exactly 1 to each term. B-D9: the
    termination component is the non-timeout termination flag (time-outs are not in `terminated`)."""
    s = state(2)
    s["effort_limits"][:] = torch.linspace(5, 320, 22, dtype=D)
    s["velocity_limits"][:] = torch.linspace(3, 50, 22, dtype=D)
    s["torque"][:] = s["effort_limits"]
    s["joint_velocity"][:] = -s["velocity_limits"]
    s["terminated"][1] = True
    r = R.components(R.BaselineRewardCfg(), **s)
    assert r["torque"].tolist() == pytest.approx([22, 22], abs=1e-12)
    assert r["power"].tolist() == pytest.approx([22, 22], abs=1e-12)
    assert r["termination"].tolist() == [0, 1]
    assert R.BASIC_WEIGHTS["termination"] * 0.02 == pytest.approx(-3.0)
