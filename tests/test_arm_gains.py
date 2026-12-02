"""Arm gain presets and the K2 nominal gravity feedforward (standing_ee/arm_gains.py). Pure torch; no simulator.

The feedforward takes simulated link frames; here they come from the pinned arm chain (data/kinematics.json) with the
gripper asset's authored masses / CoMs (USD SDK). Reference: walk_reach.payload.ArmStatics.torques (its own FK) and a
hand formula. Payload invariance: the feedforward has no mass input, so a 2 kg payload (which changes the physically
needed torque by 2 u) leaves it unchanged. Run: evaluation/diagnostics/run_pytest_arm_gains.py (Isaac image).
"""

import importlib
import os
from pathlib import Path

import pytest

import test_t3 as base

torch = base.torch
PL = importlib.import_module("_t3m.walk_reach.payload")
FR = importlib.import_module("_t3m.walk_reach.frames")
AG = importlib.import_module("_t3m.standing_ee.arm_gains")
D = torch.float64
ASSET = Path(os.environ.get("B2W_Z1_GRIPPER_USD", str(base.ROOT / "robots_usd/b2w_z1_gripper.usd")))
GRIPPER_Q = -0.0785   # jointGripper held closed (clamped to its 90 % soft limit; standing_ee/env_cfg.py)
# (q_arm, b = (dh, pitch, roll)); poses 0 and 1 have q1 = 0 and a level base (hand formula applies)
POSES = [((0.0, 1.0, -1.3, 0.3, 0.0, 0.0), (0.0, 0.0, 0.0)),
         ((0.0, 1.5, -0.5, 0.0, 0.5, 1.0), (0.0, 0.0, 0.0)),
         ((0.7, 0.8, -1.0, -0.5, 1.0, -1.2), (0.0, 0.1, -0.08))]
# Official Z1 link masses (unitree z1 description); link06 in our gripper asset also carries the D405 + holder.
OFFICIAL_MASS = dict(link01=0.6733, link02=1.1913, link03=0.8394, link04=0.5640, link05=0.3894,
                     gripperStator=0.5260, gripperMover=0.2762)


@pytest.fixture(scope="module")
def model():
    if base.Usd is None or not ASSET.exists():
        pytest.skip("USD SDK or gripper asset not available")
    stage = base.Usd.Stage.Open(str(ASSET))
    m = PL.usd_arm_inertia(stage, "/Unitree_B2W")
    return dict(m, gripper_q=GRIPPER_Q, payload_point=[0.171, 0.0, 0.0])


def link_frames(statics, q, b):
    """Body transforms (N, 8, 4, 4) of AG.BODIES in F_T: the 'simulated' link frames (same chain as ArmStatics.frames)."""
    n, j, links = len(q), 0, []
    T = statics.fk.base(b)
    for local0, axis, local1_inv in statics.fk.steps:
        T = T @ local0
        if axis is not None:
            R = torch.eye(4, dtype=D).repeat(n, 1, 1)
            R[:, :3, :3] = PL._axis_angle_matrix(axis, q[:, j])
            T = T @ R
            j += 1
        T = T @ local1_inv
        if axis is not None:
            links.append(T)
    stator = links[-1] @ statics.T_stator
    Rg = torch.eye(4, dtype=D).repeat(n, 1, 1)
    Rg[:, :3, :3] = PL._axis_angle_matrix(statics.mover_axis, torch.full((n,), statics.gripper_q, dtype=D))
    return torch.stack([*links, stator, stator @ statics.T_mover0 @ Rg @ statics.T_mover1_inv], dim=1)


def quats(T):
    """wxyz quaternions (N, 8, 4) of body transforms (N, 8, 4, 4)."""
    return FR.matrix_to_quat(T[..., :3, :3].reshape(-1, 3, 3)).reshape(*T.shape[:2], 4)


def poses():
    return torch.tensor([p[0] for p in POSES], dtype=D), torch.tensor([p[1] for p in POSES], dtype=D)


def test_presets():
    assert AG.PRESETS["K0"] == dict(stiffness=100.0, damping=4.0, feedforward=False)
    for k in ("K1", "K2"):
        assert [AG.PRESETS[k]["stiffness"][j] for j in AG.ARM] == [512.0, 768.0, 768.0, 512.0, 384.0, 256.0]
        assert AG.PRESETS[k]["damping"] == 25.6
    assert (AG.PRESETS["K1"]["feedforward"], AG.PRESETS["K2"]["feedforward"]) == (False, True)


def test_joint_frames_are_link_frames():
    """Premise of the feedforward: each joint frame is its child link frame and AXES are the pinned joint axes."""
    steps = [s for s in base.P.KINEMATICS["steps"] if s["axis"] is not None]
    assert [tuple(s["axis"]) for s in steps] == list(AG.AXES)
    for s in steps:
        assert torch.equal(torch.tensor(s["local1_inv"], dtype=D), torch.eye(4, dtype=D))
        assert torch.equal(torch.tensor(s["local0"], dtype=D)[:3, :3], torch.eye(3, dtype=D))
    assert AG.BODIES == PL.ARM_BODIES


def test_usd_masses_are_official(model):
    mass = dict(zip(model["bodies"], model["mass"]))
    for name, m in OFFICIAL_MASS.items():
        assert mass[name] == pytest.approx(m, abs=1e-4), name
    assert mass["link06"] == pytest.approx(0.4043, abs=1e-4)      # 0.2888 + D405 and holder (tools/wrist_d405.py)


@pytest.mark.parametrize("payload_kg", [0.0, 2.0])
@pytest.mark.parametrize("dtype", [torch.float32, D])
def test_feedforward_matches_statics(model, payload_kg, dtype):
    statics = PL.ArmStatics(model, dtype=D)
    q, b = poses()
    T = link_frames(statics, q, b)
    ff = AG.ArmGravityFeedforward(model["mass"], model["com"], dtype=dtype)
    tau = ff(T[..., :3, 3].to(dtype), quats(T).to(dtype)).double()
    a, u = statics.torques(torch.cat([q, b], dim=1))
    # Nominal model only: the payload (simulated, not modelled) never enters the feedforward.
    assert (tau - a).abs().max() < 1e-3, (tau, a)
    if payload_kg:
        assert (payload_kg * u).abs().max() > 0.5        # the payload does change the torque actually needed
        assert (tau - (a + payload_kg * u)).abs().max() > 0.5


def test_feedforward_hand_formula(model):
    """Level base, q1 = 0: joints 2-4 rotate about +y in F_T, so tau_j = -g sum_i m_i (c_i,x - o_j,x); joint 1
    (vertical axis) needs no torque."""
    statics = PL.ArmStatics(model, dtype=D)
    q, b = poses()
    q, b = q[:2], b[:2]
    T = link_frames(statics, q, b)
    tau = AG.ArmGravityFeedforward(model["mass"], model["com"], dtype=D)(T[..., :3, 3], quats(T))
    mass, com = torch.tensor(model["mass"], dtype=D), torch.tensor(model["com"], dtype=D)
    c = T[..., :3, 3] + (T[..., :3, :3] @ com[..., None])[..., 0]
    for n in range(len(q)):
        assert abs(float(tau[n, 0])) < 1e-9
        for j in (1, 2, 3):
            hand = -9.81 * sum(float(mass[i]) * (float(c[n, i, 0]) - float(T[n, j, 0, 3])) for i in range(j, 8))
            assert float(tau[n, j]) == pytest.approx(hand, abs=1e-3)
