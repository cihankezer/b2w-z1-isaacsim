"""Isaac Lab side of the T4 payload (TASK_T4.md v0.9.1 §4.4, §7). Registered only by the T4 and WP1 DR presets.

PayloadEvent      reset event (mode "reset"): samples m from its own generator (or the fixed condition) and
                  writes the composite link06 mass / CoM / inertia through the PhysX view for the resetting
                  env ids only. Also the application function of the evaluation-only switch hook.
PayloadDiagnostics recorder term (no dataset export): TensorBoard scalars of m, e_pos / e_ori per mass bin,
                  the arm-only torque saturation fraction (|tau| >= 0.95 tau_max over the 6 arm joints) and
                  the feasibility filter rates. Nothing enters an observation or a dataset (D-T4-6).

PhysX boundary (verified at runtime by evaluation/diagnostics/payload_inertia_probe.py): get_coms() returns the
CoM position in the link (actor) frame plus the principal-axes quaternion (xyzw); get_inertias() returns the full
3x3 inertia about the CoM in the actor axes. The CoM quaternion is left as read; the inertia is written in the
same actor-axes convention. Measured round-trip limits (payload_physics_checks.py a5): PhysX re-diagonalizes a
written inertia (readback differs by float32 rounding, ~1e-7, and degenerate bodies change their principal-axes
quaternion), and an arbitrary written mass can read back 1 ulp off. The written values themselves follow the
exact identity path at m = 0; mass and CoM position of the nominal state read back exactly.
"""

import os

import torch

from isaaclab.managers import ManagerTermBase, RecorderTerm, RecorderTermCfg
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg
from isaaclab.utils import configclass

from .baseline_math import pose_errors
from . import payload as PL
from .payload import MASS_BINS_KG, live_buffers, mass_bin, sample_mass, write_link06

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
SATURATION_FRACTION = 0.95
DIAGNOSTIC_WINDOW = 1000      # completed episodes per mass bin in the running e_pos / e_ori means


def payload_term(env):
    return env.event_manager.get_term_cfg("payload").func


def goal_filter(env, payload, pool_sha256, device):
    """§6 sampler filter from the pinned feasibility artifact (checked loader; every mismatch is a hard error)."""
    from .runtime import LOGS
    k = float(payload.feasibility_arm_strength)
    pin = PL.FEASIBILITY.get(k)
    if pin is None:
        raise ValueError(f"No pinned payload feasibility artifact for arm strength {k} (pinned: {sorted(PL.FEASIBILITY)})")
    path = payload.feasibility_path or os.environ.get("T4_PAYLOAD_FEASIBILITY", "") or str(LOGS.parents[3] / pin["file"])
    arrays, meta = PL.load_feasibility(path, payload.feasibility_sha256 or pin["sha256"],
                                       payload.feasibility_arrays_sha256 or pin["arrays_sha256"])
    if meta["config"].get("arm_strength", 1.0) != k:
        raise ValueError(f"Feasibility artifact arm strength {meta['config'].get('arm_strength', 1.0)} != {k}")
    if meta["inputs"]["train_pool_sha256"] != pool_sha256:
        raise ValueError("Feasibility artifact was built for a different training pool")
    cfg = meta["config"]
    if list(cfg["payload_point"]) != [float(v) for v in payload.tcp_offset_m] or cfg["com_offset"] != [0.0, 0.0, 0.0]:
        raise ValueError("Feasibility artifact payload point / CoM offset differs from PayloadCfg")
    robot = env.scene["robot"]
    arm = robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
    resolved = robot.data.joint_effort_limits[0, arm].double().cpu()
    if not torch.equal(resolved, torch.as_tensor(arrays.get("tau_max_resolved", arrays["tau_max"]), dtype=torch.float64)) \
            or not torch.equal(k * resolved, torch.as_tensor(arrays["tau_max"], dtype=torch.float64)):
        raise ValueError(f"Resolved arm effort limits {resolved.tolist()} (k = {k}) differ from the artifact")
    masses = [float(m) for m in payload.fixed] or [0.0, float(payload.mass_range_kg[1])]
    top = max(masses)
    if float(arrays["home_m_max"][0]) < top:
        raise ValueError(f"Home m_max {float(arrays['home_m_max'][0])} kg < configured payload {top} kg")
    needed = sorted({int(b) for b in mass_bin(torch.tensor(masses))} |
                    (set(range(int(mass_bin(torch.tensor([top]))[0]) + 1)) if not payload.fixed else set()))
    statics = PL.ArmStatics(meta["model"], device=device)
    return PL.GoalFilter(statics, arrays["tau_max"], arrays["train_m_max"], payload_term(env).mass, needed)


class PayloadEvent(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = env.cfg.payload
        if not p.enabled:
            raise ValueError("PayloadEvent registered while env.cfg.payload.enabled is False")
        if any(abs(v) > 0 for corner in p.com_box for v in corner):
            raise ValueError("com_box must stay zero in v1 (Q2); enabling it needs a regenerated feasibility artifact")
        if p.curriculum_m_max:
            raise ValueError("Payload curriculum requires the user's approval")
        if not 0 <= p.zero_probability <= 1 or not 0 <= p.mass_range_kg[0] <= p.mass_range_kg[1]:
            raise ValueError("Invalid payload mass distribution")
        self.p = p
        self.robot = env.scene["robot"]
        ids, names = self.robot.find_bodies([p.body_name])
        if names != [p.body_name] or len(ids) != 1:
            raise ValueError(f"Payload body {p.body_name} must resolve to exactly one body, got {names}")
        self.body = ids[0]
        view = self.robot.root_physx_view
        # Full CPU buffers of the tensor API; only rows of resetting envs, column `body`, are ever modified.
        self.masses = view.get_masses().clone()
        self.coms = view.get_coms().clone()
        self.inertias = view.get_inertias().clone()
        self.startup_masses, self.startup_coms, self.startup_inertias = (
            self.masses.clone(), self.coms.clone(), self.inertias.clone())
        # Nominal snapshot, taken once at startup; every write composes from these values (§4.3).
        self.nominal_mass = self.masses[:, self.body].clone()
        self.nominal_com = self.coms[:, self.body].clone()
        self.nominal_inertia = self.inertias[:, self.body].clone()
        self.point = torch.tensor(p.tcp_offset_m, dtype=torch.float32).repeat(self.num_envs, 1)   # c = 0 (v1)
        self.mass = torch.zeros(self.num_envs, device=self.device)        # current payload mass per env
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(p.seed)
        self.fixed = torch.tensor(p.fixed, dtype=torch.float32, device=self.device) if len(p.fixed) else None
        self.setter_s, self.setter_calls = 0.0, 0
        self.inertia_cache = torch.zeros_like(self.inertias)            # live_read only (payload.live_buffers)
        self.inertia_cached = torch.zeros(self.num_envs, dtype=torch.bool)

    def __call__(self, env, env_ids):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else \
            torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if self.fixed is not None:
            m = self.fixed[ids % len(self.fixed)]
        else:
            m = sample_mass(len(ids), self.generator, self.p.zero_probability, self.p.mass_range_kg, self.device)
        self.apply(ids, m)

    def apply(self, env_ids, m):
        """Write the composite link06 body for env_ids (long) with masses m (kg); m = 0 restores nominal exactly."""
        import time
        t0 = time.perf_counter()
        ids = torch.as_tensor(env_ids, dtype=torch.long).cpu()
        m_cpu = torch.as_tensor(m, dtype=torch.float32).cpu()
        # Envs whose mass does not change are not written: each PhysX write re-diagonalizes the inertia of every
        # body of the written env (float32 rounding, no fixed point), so unchanged envs stay bitwise untouched.
        changed = m_cpu != self.mass[ids.to(self.device)].cpu()
        ids, m_cpu = ids[changed], m_cpu[changed]
        if not len(ids):
            return
        # T4 presets write their startup snapshot; WP1 DR presets (live_read) read mass/CoM live and keep the inertia
        # read at each env's first write, so the startup DR of every other body survives (WP1 §3 Interaction 3, DR-A6).
        buffers = live_buffers(self.robot.root_physx_view, ids, self.inertia_cache, self.inertia_cached) \
            if self.p.live_read else (self.masses, self.coms, self.inertias)
        write_link06(self.robot.root_physx_view, self.body, ids, m_cpu, self.nominal_mass, self.nominal_com,
                     self.nominal_inertia, self.point, self.p.sphere_radius_m, buffers)
        self.mass[ids.to(self.device)] = m_cpu.to(self.device)
        self.setter_s += time.perf_counter() - t0
        self.setter_calls += 1

    def switch(self, env_ids, m):
        """Evaluation-only runtime switch (§8.4): same application function, at a step chosen by the caller."""
        if not self.p.switch_enabled:
            raise RuntimeError("Payload switch hook is evaluation-only (env.cfg.payload.switch_enabled)")
        self.apply(env_ids, m)


class PayloadDiagnostics(RecorderTerm):
    """Per-step accumulation of T4 diagnostics; writes env.extras['log'] after each reset. Records no data."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self.robot = env.scene["robot"]
        self.arm = self.robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
        self.tau_max = self.robot.data.joint_effort_limits[:, self.arm]
        self.sum_pos, self.sum_ori, self.sum_sat = (torch.zeros(n, device=dev) for _ in range(3))
        self.count = torch.zeros(n, device=dev)
        self.n_bins = len(MASS_BINS_KG) - 1
        self.window = torch.zeros(self.n_bins, 3, DIAGNOSTIC_WINDOW, device=dev)   # e_pos, e_ori, saturation
        self.filled = torch.zeros(self.n_bins, dtype=torch.long, device=dev)
        self.cursor = torch.zeros(self.n_bins, dtype=torch.long, device=dev)
        self.pending = {}

    def record_post_step(self):
        command = self._env.command_manager.get_term("tcp_target")
        position, quaternion = command.tcp_pose_w()
        e_pos, e_ori = pose_errors(position, quaternion, command.position_w, command.quat_w)
        tau = self.robot.data.applied_torque[:, self.arm].abs()
        self.sum_pos += e_pos
        self.sum_ori += e_ori
        self.sum_sat += (tau >= SATURATION_FRACTION * self.tau_max).float().mean(dim=1)
        self.count += 1
        return None, None

    def record_pre_reset(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._env.device)
        c = self.count[ids].clamp(min=1)
        episode = torch.stack([self.sum_pos[ids] / c, self.sum_ori[ids] / c, self.sum_sat[ids] / c], dim=1)
        bins = mass_bin(payload_term(self._env).mass[ids])
        for k in range(self.n_bins):
            rows = episode[bins == k]
            for row in rows[-DIAGNOSTIC_WINDOW:]:
                self.window[k, :, self.cursor[k]] = row
                self.cursor[k] = (self.cursor[k] + 1) % DIAGNOSTIC_WINDOW
            self.filled[k] = (self.filled[k] + len(rows)).clamp(max=DIAGNOSTIC_WINDOW)
        self.pending = {"Payload/arm_saturation_fraction": episode[:, 2].mean()}
        for k in range(self.n_bins):
            label = f"{MASS_BINS_KG[k]:.1f}-{MASS_BINS_KG[k + 1]:.1f}"
            filled = int(self.filled[k])
            mean = self.window[k, :, :filled].mean(dim=1) if filled else torch.zeros(3, device=self._env.device)
            self.pending[f"Payload/e_pos_m{label}"] = mean[0]
            self.pending[f"Payload/e_ori_m{label}"] = mean[1]
        self.sum_pos[ids] = 0
        self.sum_ori[ids] = 0
        self.sum_sat[ids] = 0
        self.count[ids] = 0
        return None, None

    def record_post_reset(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._env.device)
        m = payload_term(self._env).mass[ids]
        log = self._env.extras.setdefault("log", {})
        log.update(self.pending)
        log["Payload/mass_mean"] = m.mean()
        log["Payload/zero_fraction"] = (m == 0).float().mean()
        hist = torch.bincount(mass_bin(m), minlength=self.n_bins).float() / max(len(m), 1)
        for k in range(self.n_bins):
            log[f"Payload/mass_hist_m{MASS_BINS_KG[k]:.1f}-{MASS_BINS_KG[k + 1]:.1f}"] = hist[k]
        sampler = self._env.command_manager.get_term("tcp_target").sampler
        counts = sampler.counts
        transitions = max(counts["transitions"], 1)
        log["Payload/feasibility_reject_per_transition"] = torch.tensor(
            counts.get("payload_rejected", 0) / transitions, device=self._env.device)
        log["Payload/fallback_exhaustion_count"] = torch.tensor(float(counts.get("fallback_exhaustion", 0)),
                                                                device=self._env.device)
        return None, None


@configclass
class PayloadRecordersCfg(RecorderManagerBaseCfg):
    dataset_export_mode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset = False
    payload = RecorderTermCfg(class_type=PayloadDiagnostics)
