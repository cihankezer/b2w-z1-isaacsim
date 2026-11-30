"""T4 payload model (TASK_T4.md v0.9.1 §4, §6). Pure torch; no simulator import (pxr only lazily, offline).

Composite rigid body (§4.3), in the body (actor) frame B of link06, inertia about the CoM in B's axes:
  m_new = m_b + m,  c_new = (m_b c_b + m p) / m_new
  I_new = I_b + m_b S(c_b - c_new) + I_p + m S(p - c_new),  S(d) = (d.d) 1 - d d^T,  I_p = 0.4 m r^2 1
m = 0 returns the nominal tensors themselves (no arithmetic, exact restore).

Static arm-torque screen (§6). Frames are F_T (z up, gravity (0, 0, -g)), so g_B(theta) is implicit in the
base rotation of the goal's base offset b. For a goal posture g = (q_arm, b):
  tau_hold(g, m) = a(g) + m u(g),  a_j = -sum_i m_i (z_j x (c_i - o_j)) . g,  u_j = -(z_j x (p - o_j)) . g
over the bodies i distal to joint j (link01..link06, gripperStator, gripperMover). u = -J_p^T g is the holding
torque per kg at the payload point p. Feasible at m: |tau_j| <= 0.8 tau_max_j for all 6 arm joints; tau is
affine in m, so m_max (all m' in [0, m] feasible) has a closed form; m_max = -1 if infeasible at m = 0.
"""

import torch

from .kinematics import ArmFK, _axis_angle_matrix, interpolate

GRAVITY_M_S2 = 9.81
ARM_BODIES = ("link01", "link02", "link03", "link04", "link05", "link06", "gripperStator", "gripperMover")
SEGMENT_POINTS = 10          # §6 item 3: 10 evenly spaced points including both ends
FEASIBLE_FRACTION = 0.8      # |tau| <= 0.8 tau_max
M_CAP_KG = 2.5               # m_max is searched in [0, 2.5]
MASS_BINS_KG = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
# Pinned feasibility artifacts by arm strength k (screen |tau| <= 0.8 k tau_max), built by
# evaluation/build_payload_feasibility.py (A-T4-8, 2026-11-29), copied to the shared t3 root at merge. Paths relative to the repository root; binaries
# outside git, hashes also in data/artifacts_manifest.json (payload_feasibility_k1.0 / _k0.8).
FEASIBILITY = {
    1.0: dict(file="repos/robot_lab/logs/t3/t4-a8-k1.0-20261129T132733Z-4d196d09/artifacts/payload_feasibility.npz",
              sha256="7edfe1e014e395892c99595df447038ee5c6f299ee0af00d8a84fa6133d1adda",
              arrays_sha256="44fde1323029e6197d91244ff3a095aaef581a3a7c4c231587f6f81dbc1c34a6"),
    0.8: dict(file="repos/robot_lab/logs/t3/t4-a8-k0.8-20261129T132845Z-ff6cb64b/artifacts/payload_feasibility.npz",
              sha256="a1c964e27578ae59506d0e49d72dbb284dd9f3a1f4ddd0c65370f9989f8fb8a9",
              arrays_sha256="8fbe638d6a44c1e37c06c46964f0febe62b960b6039cc4d9e4260a8402c60a23"),
}


def S(d):
    """(d.d) 1 - d d^T for d (..., 3)."""
    eye = torch.eye(3, dtype=d.dtype, device=d.device).expand(*d.shape[:-1], 3, 3)
    return (d * d).sum(-1)[..., None, None] * eye - d[..., :, None] * d[..., None, :]


def composite(mass_b, com_b, inertia_b, m, p, radius):
    """Composite link body. mass_b (N,), com_b (N, 3), inertia_b (N, 3, 3) nominal (any float dtype);
    m (N,) payload mass, p (N, 3) payload point in B. Computed in float64, returned in the nominal dtype.
    Rows with m == 0 return the nominal values exactly."""
    dt = mass_b.dtype
    mb, cb, Ib = mass_b.double(), com_b.double(), inertia_b.double()
    m, p = m.double(), p.double()
    mass = mb + m
    com = (mb[:, None] * cb + m[:, None] * p) / mass[:, None]
    eye = torch.eye(3, dtype=torch.float64, device=mb.device)
    I_p = (0.4 * m * radius ** 2)[:, None, None] * eye
    inertia = Ib + mb[:, None, None] * S(cb - com) + I_p + m[:, None, None] * S(p - com)
    zero = m == 0
    mass = torch.where(zero, mass_b, mass.to(dt))
    com = torch.where(zero[:, None], com_b, com.to(dt))
    inertia = torch.where(zero[:, None, None], inertia_b, inertia.to(dt))
    return mass, com, inertia


def live_buffers(view, ids, inertia_cache, cached):
    """WP1 DR presets (WP1 §3 Interaction 3): full buffers for a payload write of env rows ids (CPU long).

    Mass and CoM are read from the view right before the write (they round-trip exactly). The inertia of every
    body is the value read at the env's first payload write (cached per env): PhysX re-diagonalizes each written
    inertia in float32 without a fixed point, so writing back a fresh read-back drifts (GPU check DR-A6:
    6e-5 relative after 1000 resets); a constant input keeps the error at one round trip.
    """
    masses, coms, inertias = view.get_masses(), view.get_coms(), view.get_inertias()
    new = ids[~cached[ids]]
    if len(new):
        inertia_cache[new] = inertias[new]
        cached[new] = True
    inertias[ids] = inertia_cache[ids]
    return masses, coms, inertias


def write_link06(view, body, ids, m, nominal_mass, nominal_com, nominal_inertia, point, radius, buffers):
    """Write the composite payload body for env rows ids (CPU long) with masses m (CPU float32) through `view`.

    buffers = (masses, coms, inertias): the full tensor-API buffers to modify in place and write (T4 presets: the
    startup snapshot; WP1 DR presets: live_buffers). Only column `body` of the rows ids is changed; it is always
    composed from the nominal link06 values.
    """
    masses, coms, inertias = buffers
    mass, com, inertia = composite(nominal_mass[ids], nominal_com[ids, :3], nominal_inertia[ids].reshape(-1, 3, 3),
                                   m, point[ids], radius)
    masses[ids, body] = mass
    coms[ids, body] = torch.cat([com, nominal_com[ids, 3:]], dim=1)
    inertias[ids, body] = inertia.reshape(-1, 9)
    view.set_masses(masses, ids)
    view.set_coms(coms, ids)
    view.set_inertias(inertias, ids)
    return masses, coms, inertias


def sample_mass(n, generator, zero_probability, mass_range, device):
    """§4.1: m = 0 with probability zero_probability, else U[mass_range]. Always two draws per env from the
    payload's own generator (fixed consumption, independent of the command/goal stream)."""
    u = torch.rand(n, 2, device=device, generator=generator)
    lo, hi = mass_range
    return torch.where(u[:, 0] < zero_probability, torch.zeros_like(u[:, 1]), lo + (hi - lo) * u[:, 1])


def mass_bin(m, bins=MASS_BINS_KG):
    """Diagnostic mass bin: [0, .5), [.5, 1), [1, 1.5), [1.5, 2] (§7, closed at the training maximum 2 kg),
    then (2, 2.5] for the simulation-only OOD condition."""
    edges = torch.tensor(bins[1:-1], dtype=m.dtype, device=m.device)
    return torch.bucketize(m, edges, right=True) - (m == bins[-2]).long()


def usd_arm_inertia(stage, root_path):
    """Authored USD MassAPI values of the distal arm bodies and the gripper joint frames (offline provenance).
    Returns a plain dict (lists) for the feasibility artifact. Requires the USD SDK."""
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(root_path)
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)))
    bodies = {p.GetName(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    mass, com, paths = [], [], []
    for name in ARM_BODIES:
        prim = bodies[name]
        api = UsdPhysics.MassAPI(prim)
        if not (prim.HasAPI(UsdPhysics.MassAPI) and api.GetMassAttr().HasAuthoredValue()
                and api.GetCenterOfMassAttr().HasAuthoredValue()):
            raise ValueError(f"Expected authored mass and CoM on {name}")
        if any(c != prim and c.HasAPI(UsdPhysics.MassAPI) for c in Usd.PrimRange(prim)):
            raise ValueError(f"Unexpected child MassAPI under {name}")
        mass.append(float(api.GetMassAttr().Get()))
        com.append([float(x) for x in api.GetCenterOfMassAttr().Get()])
        paths.append(str(prim.GetPath()))
    joints = {}
    for p in prims:
        if p.IsA(UsdPhysics.Joint) and p.GetName() in ("gripperStator", "jointGripper"):
            j = UsdPhysics.Joint(p)
            q0, q1 = j.GetLocalRot0Attr().Get(), j.GetLocalRot1Attr().Get()
            joints[p.GetName()] = dict(
                parent=str(j.GetBody0Rel().GetTargets()[0]).split("/")[-1],
                child=str(j.GetBody1Rel().GetTargets()[0]).split("/")[-1],
                local0=_pose(j.GetLocalPos0Attr().Get(), [q0.GetReal(), *q0.GetImaginary()]),
                local1=_pose(j.GetLocalPos1Attr().Get(), [q1.GetReal(), *q1.GetImaginary()]),
                axis=(UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get()
                      if p.IsA(UsdPhysics.RevoluteJoint) else None))
    if (joints["gripperStator"]["parent"], joints["gripperStator"]["child"]) != ("link06", "gripperStator") or \
            (joints["jointGripper"]["parent"], joints["jointGripper"]["child"]) != ("gripperStator", "gripperMover"):
        raise ValueError("Unexpected gripper joint topology")
    return dict(bodies=list(ARM_BODIES), prim_paths=paths, mass=mass, com=com, joints=joints)


def _pose(pos, quat_wxyz):
    w, x, y, z = (float(v) for v in quat_wxyz)
    R = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    return [R[0] + [float(pos[0])], R[1] + [float(pos[1])], R[2] + [float(pos[2])], [0.0, 0.0, 0.0, 1.0]]


class ArmStatics:
    """Batched static holding torques of the 6 Z1 arm joints for goal postures g = (q_arm, b) in F_T.

    model: usd_arm_inertia() output plus gripper_q (rad, held closed) and payload_point (link06 frame,
    TCP offset + CoM offset c). The base_link -> link06 chain is ArmFK's (pinned data/kinematics.json).
    """

    def __init__(self, model, device="cpu", dtype=torch.float64, fk=None):
        t = lambda x: torch.as_tensor(x, dtype=dtype, device=device)  # noqa: E731
        self.fk = fk or ArmFK(device, dtype)
        if [s[1] is None for s in self.fk.steps] != [True, True] + [False] * 6:
            raise ValueError("Expected base_link -> world -> link00 fixed steps followed by joint1..joint6")
        if list(model["bodies"]) != list(ARM_BODIES):
            raise ValueError("Arm inertial model body order differs")
        self.mass = t(model["mass"])                                     # (8,)
        self.com = t(model["com"])                                       # (8, 3) in each body frame
        j_s, j_g = model["joints"]["gripperStator"], model["joints"]["jointGripper"]
        self.T_stator = t(j_s["local0"]) @ torch.linalg.inv(t(j_s["local1"]))
        self.T_mover0, self.T_mover1_inv = t(j_g["local0"]), torch.linalg.inv(t(j_g["local1"]))
        self.mover_axis = [float(v) for v in torch.eye(3)["XYZ".index(j_g["axis"])]]
        self.gripper_q = float(model["gripper_q"])
        self.p = t(model["payload_point"])                               # (3,) in link06
        self.g = t([0.0, 0.0, -GRAVITY_M_S2])
        self.dtype, self.device = dtype, device

    def frames(self, q, b):
        """Joint origins o (N, 6, 3), axes z (N, 6, 3), body CoMs c (N, 8, 3), payload point (N, 3), all in F_T."""
        q, b = q.to(self.dtype), b.to(self.dtype)
        n = len(q)
        T, j = self.fk.base(b), 0
        origins, axes, links = [], [], []
        for local0, axis, local1_inv in self.fk.steps:
            T = T @ local0
            if axis is not None:
                origins.append(T[:, :3, 3])
                axes.append(T[:, :3, :3] @ torch.as_tensor(axis, dtype=self.dtype, device=self.device))
                R = torch.zeros(n, 4, 4, dtype=self.dtype, device=self.device)
                R[:, :3, :3] = _axis_angle_matrix(axis, q[:, j])
                R[:, 3, 3] = 1.0
                T = T @ R
                j += 1
            T = T @ local1_inv
            if axis is not None:
                links.append(T)
        stator = links[-1] @ self.T_stator
        Rg = torch.eye(4, dtype=self.dtype, device=self.device).repeat(n, 1, 1)
        Rg[:, :3, :3] = _axis_angle_matrix(self.mover_axis, torch.full((n,), self.gripper_q, dtype=self.dtype,
                                                                       device=self.device))
        mover = stator @ self.T_mover0 @ Rg @ self.T_mover1_inv
        bodies = torch.stack([*links, stator, mover], dim=1)            # (N, 8, 4, 4)
        com = (bodies[..., :3, :3] @ self.com[None, :, :, None])[..., 0] + bodies[..., :3, 3]
        point = (links[-1][:, :3, :3] @ self.p) + links[-1][:, :3, 3]
        return torch.stack(origins, 1), torch.stack(axes, 1), com, point

    def torques(self, g):
        """(a, u): holding torque (N, 6) of the arm's own weight and per kg of payload, for postures g (N, 9)."""
        o, z, c, p = self.frames(g[:, :6], g[:, 6:])
        distal = torch.ones(6, 8, dtype=torch.bool, device=self.device)
        for joint in range(6):
            distal[joint, :joint] = False                                 # link0k is distal to joints 1..k
        moment = torch.cross(z[:, :, None].expand(-1, -1, 8, -1), c[:, None] - o[:, :, None], dim=-1)
        a = -((moment @ self.g) * self.mass * distal).sum(dim=-1)
        u = -(torch.cross(z, p[:, None] - o, dim=-1) @ self.g)
        return a, u

    def m_max(self, g, tau_max, fraction=FEASIBLE_FRACTION, cap=M_CAP_KG):
        """Largest m in [0, cap] with every m' in [0, m] feasible; -1 if infeasible at m = 0. g (N, 9)."""
        a, u = self.torques(g)
        limit = fraction * torch.as_tensor(tau_max, dtype=self.dtype, device=self.device)
        bound = torch.where(u > 0, (limit - a) / u, torch.where(u < 0, (-limit - a) / u, torch.full_like(a, cap)))
        out = bound.min(dim=1).values.clamp(max=cap)
        return torch.where((a.abs() <= limit).all(dim=1), out, torch.full_like(out, -1.0))

    def segment_m_max(self, g_from, g_to, tau_max, points=SEGMENT_POINTS):
        """min over `points` evenly spaced joint-space points (both ends included), as the sampler interpolates."""
        s = torch.linspace(0, 1, points, dtype=g_from.dtype, device=g_from.device)
        n = len(g_from)
        pts = interpolate(g_from[:, None].expand(-1, points, -1), g_to[:, None].expand(-1, points, -1),
                          s[None].expand(n, -1))
        return self.m_max(pts.reshape(-1, 9), tau_max).reshape(n, points).min(dim=1).values


# ---------------------------------------------------------------- feasibility artifact and sampler filter (§6)

def arrays_digest(arrays):
    """Digest over sorted array names and raw bytes (same scheme as the T2/T3 artifacts)."""
    import hashlib

    import numpy as np
    h = hashlib.sha256()
    for key in sorted(arrays):
        h.update(key.encode())
        h.update(np.ascontiguousarray(arrays[key]).tobytes())
    return h.hexdigest()


def load_feasibility(path, file_sha256, arrays_sha256):
    """Checked loader: any digest mismatch is a hard error. Returns (arrays, metadata)."""
    import hashlib
    import json
    from pathlib import Path

    import numpy as np
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != file_sha256:
        raise ValueError(f"Payload feasibility file digest differs from the pin: {path}")
    with np.load(path, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files if k != "metadata"}
        meta = json.loads(str(d["metadata"]))
    if arrays_digest(arrays) != arrays_sha256 or meta.get("arrays_sha256") != arrays_sha256:
        raise ValueError("Payload feasibility arrays differ from the pin")
    return arrays, meta


class GoalFilter:
    """§6 sampler terms for T4: a draw (env, goal node, segment) is valid only if m_max(goal) >= m and
    m_max(segment) >= m, with m the env's current payload. `mass` is the payload term's live tensor."""

    def __init__(self, statics, tau_max, goal_m_max, mass, mass_bins_needed):
        self.statics, self.mass = statics, mass
        self.tau_max = torch.as_tensor(tau_max, dtype=statics.dtype, device=statics.device)
        self.goal_m_max = torch.as_tensor(goal_m_max, dtype=torch.float32, device=mass.device)
        self.bins = tuple(mass_bins_needed)

    def ok(self, env_ids, nodes, g_from, g_to, mass=None):
        m = self.mass[env_ids] if mass is None else mass
        seg = self.statics.segment_m_max(g_from.to(self.statics.dtype), g_to.to(self.statics.dtype), self.tau_max)
        return (self.goal_m_max[nodes] >= m) & (seg.to(m.dtype) >= m)
