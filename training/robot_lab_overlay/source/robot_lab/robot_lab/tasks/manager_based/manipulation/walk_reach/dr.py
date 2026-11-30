"""WP1 domain randomization and privileged observation (WP1_DR_TEACHER_STUDENT.md v0.4 §3, §4, §11).

Pure torch; no simulator import. The Isaac Lab terms are in dr_runtime.py; everything they compute lives here
so the CPU tests can check it.

Startup (once per env, own generator): friction, base mass scale, link mass scales, base CoM offset.
Reset (own generators): motor strength (dr_runtime.MotorStrengthEvent), action latency (DelayedStandingAction).
Payload (reset) stays in payload.py / payload_runtime.py.
"""

import torch

# §3 ranges (approved, §11 decision 1)
FRICTION_RANGE = (0.3, 1.5)                 # robot static = dynamic; ground multiply x 1.0 -> effective mu
BASE_MASS_SCALE_RANGE = (0.9, 1.15)
BASE_COM_RANGE_M = (-0.05, 0.05)            # per axis, base_link frame, from the nominal CoM
LINK_MASS_SCALE_RANGE = (0.9, 1.1)
STRENGTH_RANGE = dict(legs=(0.9, 1.1), wheels=(0.9, 1.1), arm=(0.8, 1.2))
LATENCY_SUBSTEPS = (0, 4)                   # k in U{0, ..., 4} physics substeps
DECIMATION = 4

# Action-joint order (standing_ee.runtime.JOINTS): 12 legs, 4 wheels, 6 arm.
N_LEGS, N_WHEELS, N_ARM = 12, 4, 6
N_ACTION = N_LEGS + N_WHEELS + N_ARM

# DR-ml bodies (§4 slice 5, §6.2 item 5): nominal mass >= 0.01 kg, not base_link, not link06. Fixed order.
LINK_MASS_THRESHOLD_KG = 0.01
LINK_EXCLUDE = ("base_link", "link06")
LINK_BODIES = (
    "FL_hip", "FR_hip", "RL_hip", "RR_hip",
    "FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh",
    "FL_calf", "FR_calf", "RL_calf", "RR_calf",
    "FL_foot", "FR_foot", "RL_foot", "RR_foot",
    "head_Link", "tail_link",
    "link00", "link01", "link02", "link03", "link04", "link05",
    "gripperStator", "gripperMover",
)
N_LINKS = len(LINK_BODIES)                  # 26
WHEEL_BODIES = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")

# §4 scaling constants
PAYLOAD_CENTER_KG, PAYLOAD_HALF_KG = 1.0, 1.0
FRICTION_CENTER, FRICTION_HALF = 0.9, 0.6
BASE_MASS_CENTER, BASE_MASS_HALF = 1.025, 0.125
BASE_COM_HALF_M = 0.05
LINK_MASS_HALF = 0.1
STRENGTH_HALF = dict(legs=0.1, wheels=0.1, arm=0.2)
WHEEL_FORCE_N = 215.0
WHEEL_FORCE_CLIP = 5.0
TCP_LIN_M_S, TCP_ANG_RAD_S = 1.0, 3.0

# (name, dims) in §4 order; total 73
PRIVILEGED_LAYOUT = (("payload_mass", 1), ("friction", 1), ("base_mass_scale", 1), ("base_com_offset", 3),
                     ("link_mass_scales", N_LINKS), ("motor_strength", N_ACTION), ("latency", 1),
                     ("wheel_forces", 3 * len(WHEEL_BODIES)), ("tcp_twist", 6))
PRIVILEGED_DIM = sum(d for _, d in PRIVILEGED_LAYOUT)


def uniform(generator, shape, low, high):
    """U[low, high] from the given generator (CPU); never touches the global RNG."""
    return low + (high - low) * torch.rand(shape, generator=generator, dtype=torch.float32)


def strength_low_high():
    """Per action joint (22,) lower and upper bounds of the motor strength factor."""
    groups = (("legs", N_LEGS), ("wheels", N_WHEELS), ("arm", N_ARM))
    low = torch.cat([torch.full((n,), STRENGTH_RANGE[g][0]) for g, n in groups])
    high = torch.cat([torch.full((n,), STRENGTH_RANGE[g][1]) for g, n in groups])
    return low, high


def sample_startup(generator, n):
    """Startup DR for n envs, in a fixed draw order (determinism): friction, base mass, links, base CoM."""
    return dict(friction=uniform(generator, (n,), *FRICTION_RANGE),
                base_mass_scale=uniform(generator, (n,), *BASE_MASS_SCALE_RANGE),
                link_mass_scales=uniform(generator, (n, N_LINKS), *LINK_MASS_SCALE_RANGE),
                base_com_offset=uniform(generator, (n, 3), *BASE_COM_RANGE_M))


def nominal_startup(n):
    return dict(friction=torch.ones(n), base_mass_scale=torch.ones(n), link_mass_scales=torch.ones(n, N_LINKS),
                base_com_offset=torch.zeros(n, 3))


def sample_strength(generator, n):
    low, high = strength_low_high()
    return low + (high - low) * torch.rand((n, N_ACTION), generator=generator, dtype=torch.float32)


def sample_latency(generator, n):
    return torch.randint(LATENCY_SUBSTEPS[0], LATENCY_SUBSTEPS[1] + 1, (n,), generator=generator)


def select_link_bodies(names, masses, threshold=LINK_MASS_THRESHOLD_KG, exclude=LINK_EXCLUDE):
    """Body names with nominal mass >= threshold, not excluded (in the given body order)."""
    return [n for n, m in zip(names, masses) if float(m) >= threshold and n not in exclude]


def apply_body_dr(nominal_masses, nominal_coms, nominal_inertias, base, links, samples):
    """Full (N, B[, k]) buffers with startup DR applied from the nominal values (no accumulation).

    Masses and inertias of base and links are scaled (inertia by the mass ratio, uniform density); the base CoM
    position is nominal + offset (CoM quaternion kept). Rows of other bodies are returned unchanged.
    """
    masses, coms, inertias = nominal_masses.clone(), nominal_coms.clone(), nominal_inertias.clone()
    scale = torch.ones_like(masses)
    scale[:, base] = samples["base_mass_scale"]
    scale[:, list(links)] = samples["link_mass_scales"]
    masses = nominal_masses * scale
    inertias = nominal_inertias * scale[..., None]
    coms[:, base, :3] = nominal_coms[:, base, :3] + samples["base_com_offset"]
    return masses, coms, inertias


def scale_to_k(k_action, action_joint_ids, num_joints):
    """Per-articulation-joint strength factor (N, num_joints); joints outside the action space keep 1."""
    k = torch.ones(k_action.shape[0], num_joints, dtype=k_action.dtype, device=k_action.device)
    k[:, list(action_joint_ids)] = k_action
    return k


def delayed_targets(previous, current, substep, latency):
    """Latency: substep < k keeps the previous policy step's target (per env); else the current one."""
    keep = (substep < latency).view(-1, *([1] * (current.dim() - 1)))
    return torch.where(keep, previous, current)


def privileged(payload_mass, friction, base_mass_scale, base_com_offset, link_mass_scales, motor_strength, latency,
               wheel_forces_b, tcp_lin_b, tcp_ang_b):
    """§4 privileged group (N, 73) with the fixed affine scaling, in PRIVILEGED_LAYOUT order."""
    half = torch.cat([torch.full((N_LEGS,), STRENGTH_HALF["legs"]), torch.full((N_WHEELS,), STRENGTH_HALF["wheels"]),
                      torch.full((N_ARM,), STRENGTH_HALF["arm"])]).to(motor_strength)
    parts = [((payload_mass - PAYLOAD_CENTER_KG) / PAYLOAD_HALF_KG)[:, None],
             ((friction - FRICTION_CENTER) / FRICTION_HALF)[:, None],
             ((base_mass_scale - BASE_MASS_CENTER) / BASE_MASS_HALF)[:, None],
             base_com_offset / BASE_COM_HALF_M,
             (link_mass_scales - 1.0) / LINK_MASS_HALF,
             (motor_strength - 1.0) / half,
             (latency.to(payload_mass.dtype) / 2.0 - 1.0)[:, None],
             (wheel_forces_b.reshape(wheel_forces_b.shape[0], -1) / WHEEL_FORCE_N).clamp(-WHEEL_FORCE_CLIP, WHEEL_FORCE_CLIP),
             tcp_lin_b / TCP_LIN_M_S,
             tcp_ang_b / TCP_ANG_RAD_S]
    out = torch.cat([p.to(payload_mass.dtype) for p in parts], dim=1)
    if out.shape[1] != PRIVILEGED_DIM:
        raise ValueError(f"privileged group has {out.shape[1]} dims, expected {PRIVILEGED_DIM}")
    return out


def history_term_major(frames):
    """Flattened history as Isaac Lab builds it for a group with history_length = len(frames).

    frames: list (oldest -> newest) of dicts {term: (N, d_term)} with the group's term order. Each term's history
    is flattened on its own (oldest first) and the terms are concatenated (WP1 §6.2 item 4: term-major).
    """
    terms = list(frames[0])
    return torch.cat([torch.stack([f[t] for f in frames], dim=1).reshape(frames[0][t].shape[0], -1) for t in terms],
                     dim=1)


# §6 student history: the proprioceptive terms of the 95-dim policy observation (obs_95[0:72], this order)
PROPRIO_TERMS = (("joint_pos", N_ACTION), ("joint_vel", N_ACTION), ("base_ang_vel", 3), ("projected_gravity", 3),
                 ("previous_action", N_ACTION))
HISTORY_LENGTH = 10


def nominal_privileged(wheel_forces_b, tcp_lin_b, tcp_ang_b):
    """§4 privileged group with DR off (evaluation on the nominal env): payload 0 kg, friction 1, mass / link /
    strength scales 1, CoM offset 0, latency 0; wheel forces and TCP twist are the measured ones."""
    n, kw = tcp_lin_b.shape[0], dict(dtype=tcp_lin_b.dtype, device=tcp_lin_b.device)
    one, zero = torch.ones(n, **kw), torch.zeros(n, **kw)
    return privileged(zero, one, one, torch.zeros(n, 3, **kw), torch.ones(n, N_LINKS, **kw),
                      torch.ones(n, N_ACTION, **kw), torch.zeros(n, dtype=torch.long, device=kw["device"]),
                      wheel_forces_b, tcp_lin_b, tcp_ang_b)


class ProprioHistory:
    """Evaluation-side `proprio_history` group from the 95-dim policy observation: the same tensor as Isaac Lab's
    per-term CircularBuffer (HISTORY_LENGTH frames, oldest first, flattened per term, terms concatenated); an env
    whose `reset` flag is set has all its frames filled with the current one, as CircularBuffer does after reset."""

    def __init__(self, n, device="cpu"):
        self.frames = torch.zeros(n, HISTORY_LENGTH, sum(d for _, d in PROPRIO_TERMS), device=device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)

    def push(self, obs95, reset):
        current = obs95[:, :self.frames.shape[-1]]
        fill = reset.to(self.fresh.device) | self.fresh
        self.frames = torch.where(fill[:, None, None], current[:, None].expand_as(self.frames),
                                  torch.cat([self.frames[:, 1:], current[:, None]], dim=1))
        self.fresh[:] = False
        n, parts, i = self.frames.shape[0], [], 0
        for _, d in PROPRIO_TERMS:
            parts.append(self.frames[:, :, i:i + d].reshape(n, -1))
            i += d
        return torch.cat(parts, dim=1)
