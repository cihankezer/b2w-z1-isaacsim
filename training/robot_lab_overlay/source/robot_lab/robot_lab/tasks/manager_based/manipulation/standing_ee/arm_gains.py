"""Z1 arm gain presets for T1 (StandingEnvCfg.arm_gains) and the K2 nominal gravity feedforward. Pure torch.

  K0  current gains: Kp 100 N*m/rad, Kd 4 N*m*s/rad on joint1..6, no feedforward (default; nothing changes)
  K1  official Z1 gains (z1_sdk setControlGain, tau = kp*25.6*dq + kd*0.0128*dqdot):
      Kp = 512, 768, 768, 512, 384, 256 N*m/rad, Kd = 25.6 N*m*s/rad, no feedforward
  K2  K1 + gravity feedforward torque on joint1..6 (effort target next to the PD position target)

Feedforward (K2): tau_j = -sum_i m_i (z_j x (c_i - o_j)) . g over the bodies i distal to joint j (link0j..link06,
gripperStator, gripperMover). m_i and the body-frame CoMs are the NOMINAL authored USD values (read once at start,
so the DR / payload mass writes through PhysX never enter); c_i, o_j and z_j come from the current simulated link
frames. A Z1 joint frame is its child link frame (data/kinematics.json: local1 = I, local0 rotation = I), so
o_j = position of link0j and z_j = R(link0j) axis_j. Same algebra as walk_reach.payload.ArmStatics.torques (a term),
which builds the frames by FK instead; tests/test_arm_gains.py checks one against the other.
"""

import torch

ARM = [f"joint{i}" for i in range(1, 7)]
BODIES = ("link01", "link02", "link03", "link04", "link05", "link06", "gripperStator", "gripperMover")
AXES = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
GRAVITY_M_S2 = 9.81
OFFICIAL_KP = dict(zip(ARM, (512.0, 768.0, 768.0, 512.0, 384.0, 256.0)))
OFFICIAL_KD = 25.6
PRESETS = {
    "K0": dict(stiffness=100.0, damping=4.0, feedforward=False),
    "K1": dict(stiffness=OFFICIAL_KP, damping=OFFICIAL_KD, feedforward=False),
    "K2": dict(stiffness=OFFICIAL_KP, damping=OFFICIAL_KD, feedforward=True),
}


def apply_arm_gains(cfg):
    """Apply cfg.arm_gains / cfg.arm_friction to the arm actuator and the action term. K0 without a friction
    override leaves the config untouched."""
    preset = PRESETS[cfg.arm_gains]
    if cfg.arm_gains == "K0" and cfg.arm_friction is None:
        return
    from .runtime import StandingActionCfg
    if preset["feedforward"] and type(cfg.actions.joints) is not StandingActionCfg:
        raise ValueError(f"Arm feedforward is applied by StandingAction only, not {type(cfg.actions.joints).__name__}")
    robot = cfg.scene.robot
    arm = robot.actuators["arm"].replace(stiffness=preset["stiffness"], damping=preset["damping"])
    if cfg.arm_friction is not None:
        arm = arm.replace(friction=float(cfg.arm_friction))
    cfg.scene.robot = robot.replace(actuators={**robot.actuators, "arm": arm})
    cfg.actions.joints.arm_feedforward = preset["feedforward"]


def quat_matrix(q):
    """Rotation matrices (..., 3, 3) of unit quaternions wxyz (..., 4)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


class ArmGravityFeedforward:
    """Nominal holding torques (N, 6) of joint1..6 from the link frames (N, 8, 3) / (N, 8, 4) wxyz of BODIES."""

    def __init__(self, mass, com, device="cpu", dtype=torch.float32):
        t = lambda x: torch.as_tensor(x, dtype=dtype, device=device)  # noqa: E731
        self.mass, self.com, self.axes = t(mass), t(com), t(AXES)      # (8,), (8, 3) body frames, (6, 3)
        self.g = t([0.0, 0.0, -GRAVITY_M_S2])
        self.distal = torch.ones(6, 8, dtype=torch.bool, device=device)
        for joint in range(6):
            self.distal[joint, :joint] = False                           # link0k is distal to joints 1..k

    def __call__(self, pos_w, quat_w):
        pos_w, R = pos_w.to(self.mass.dtype), quat_matrix(quat_w.to(self.mass.dtype))
        c = pos_w + (R @ self.com[..., None])[..., 0]                                     # (N, 8, 3) CoMs in W
        o, z = pos_w[:, :6], (R[:, :6] @ self.axes[..., None])[..., 0]                    # (N, 6, 3)
        moment = torch.cross(z[:, :, None].expand(-1, -1, 8, -1), c[:, None] - o[:, :, None], dim=-1)
        return -((moment @ self.g) * self.mass * self.distal).sum(dim=-1)
