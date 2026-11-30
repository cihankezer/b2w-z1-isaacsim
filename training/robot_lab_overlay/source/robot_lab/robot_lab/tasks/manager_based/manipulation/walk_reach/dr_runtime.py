"""Isaac Lab side of the WP1 DR presets (WP1_DR_TEACHER_STUDENT.md v0.4 §3, §4). Registered only by DR presets.

StartupDREvent        startup event: friction (all robot shapes, one value per env), base and link mass scales
                      (inertia scaled with the mass), base CoM offset from the nominal CoM. One write for all envs.
MotorStrengthEvent    reset event: PD stiffness, damping and effort limit scaled by k per env and joint. The PhysX
                      max forces are written directly; robot.data.joint_effort_limits stays nominal, because the
                      reward (B-D8) and the payload feasibility check read it (§3: reward unchanged).
DelayedStandingAction StandingAction with per-env latency k substeps (sampled at reset).
PrivilegedObs         §4 privileged group (73 dims); measured_signals: its measured slices (also used by eval_t1.py).
All sampling uses own CPU generators seeded from env.cfg.dr.seed; the global torch RNG is never used.
"""

import torch

from isaaclab.managers import ManagerTermBase, ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from ..standing_ee.protocol import TCP_OFFSET_M
from ..standing_ee.runtime import JOINTS, StandingAction, StandingActionCfg
from . import dr as DR
from .payload_runtime import payload_term


def _generator(seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def dr_term(env, name):
    return env.event_manager.get_term_cfg(name).func


class StartupDREvent(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        view = self.robot.root_physx_view
        # Nominal snapshot: taken when the term is built (simulation play), before any startup event.
        self.nominal = (view.get_masses().clone(), view.get_coms().clone(), view.get_inertias().clone())
        names = self.robot.body_names
        selected = DR.select_link_bodies(names, self.nominal[0][0].tolist())
        if sorted(selected) != sorted(DR.LINK_BODIES):
            raise ValueError(f"DR-ml bodies by the 0.01 kg rule {selected} differ from the pinned list {DR.LINK_BODIES}")
        self.base = names.index("base_link")
        self.links = [names.index(n) for n in DR.LINK_BODIES]
        self.generator = _generator(env.cfg.dr.seed)
        self.samples = {k: v.to(self.device) for k, v in DR.nominal_startup(self.num_envs).items()}

    def __call__(self, env, env_ids):
        if env_ids is not None and len(env_ids) != self.num_envs:
            raise RuntimeError("StartupDREvent samples all envs once (mode 'startup')")
        samples = DR.sample_startup(self.generator, self.num_envs)
        view = self.robot.root_physx_view
        all_ids = torch.arange(self.num_envs, dtype=torch.long)
        masses, coms, inertias = DR.apply_body_dr(*self.nominal, self.base, self.links, samples)
        view.set_masses(masses, all_ids)
        view.set_coms(coms, all_ids)
        view.set_inertias(inertias, all_ids)
        materials = view.get_material_properties()          # (N, shapes, 3): static, dynamic, restitution
        materials[:, :, 0] = samples["friction"][:, None]
        materials[:, :, 1] = samples["friction"][:, None]
        view.set_material_properties(materials, all_ids)
        self.samples = {k: v.to(self.device) for k, v in samples.items()}


class MotorStrengthEvent(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.joint_ids, names = self.robot.find_joints(JOINTS, preserve_order=True)
        if names != JOINTS:
            raise ValueError(f"Motor strength needs the 22 action joints in order, got {names}")
        d = self.robot.data
        self.stiffness, self.damping = d.default_joint_stiffness.clone(), d.default_joint_damping.clone()
        self.max_forces = self.robot.root_physx_view.get_dof_max_forces().clone()      # nominal, CPU
        self.sim_forces = self.max_forces.clone()
        self.actuators = {name: (a.stiffness.clone(), a.damping.clone(), a.effort_limit.clone())
                          for name, a in self.robot.actuators.items()}
        self.generator = _generator(env.cfg.dr.seed + 1)
        self.k = torch.ones(self.num_envs, DR.N_ACTION, device=self.device)

    def __call__(self, env, env_ids):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else \
            torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        k = DR.sample_strength(self.generator, len(ids)).to(self.device)
        self.k[ids] = k
        kf = DR.scale_to_k(k, self.joint_ids, self.robot.num_joints)
        self.robot.write_joint_stiffness_to_sim(self.stiffness[ids] * kf, env_ids=ids)
        self.robot.write_joint_damping_to_sim(self.damping[ids] * kf, env_ids=ids)
        for name, actuator in self.robot.actuators.items():
            s, dmp, e = self.actuators[name]
            ka = kf[:, actuator.joint_indices]
            actuator.stiffness[ids] = s[ids] * ka
            actuator.damping[ids] = dmp[ids] * ka
            actuator.effort_limit[ids] = e[ids] * ka
        ids_cpu = ids.cpu()
        self.sim_forces[ids_cpu] = self.max_forces[ids_cpu] * kf.cpu()
        self.robot.root_physx_view.set_dof_max_forces(self.sim_forces, ids_cpu)


class DelayedStandingAction(StandingAction):
    """For the first k (per env) of the DECIMATION substeps of a policy step, apply the previous step's target."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = self._processed.clone()
        self.latency = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.substep = DR.DECIMATION            # no pending step: apply the current target
        self.generator = _generator(env.cfg.dr.seed + 2)

    def process_actions(self, actions):
        self.previous[:] = self._processed
        super().process_actions(actions)
        self.substep = 0

    def apply_actions(self):
        targets = DR.delayed_targets(self.previous, self._processed, self.substep, self.latency)
        self._asset.set_joint_position_target(torch.cat([targets[:, :12], targets[:, 16:]], dim=1),
                                              joint_ids=self.position_ids)
        self._asset.set_joint_velocity_target(targets[:, 12:16], joint_ids=self.wheel_ids)
        self.substep += 1

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else \
            torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.previous[ids] = self._processed[ids]
        self.latency[ids] = DR.sample_latency(self.generator, len(ids)).to(self.device)


@configclass
class DelayedStandingActionCfg(StandingActionCfg):
    class_type: type = DelayedStandingAction


def measured_signals(robot, contacts, wheels, link06, tcp_offset):
    """§4 measured slices in the base frame: wheel contact forces (N, 4, 3), TCP linear and angular velocity (N, 3)."""
    d = robot.data
    q_root = d.root_quat_w
    forces = contacts.data.net_forces_w[:, wheels]
    forces_b = quat_apply_inverse(q_root[:, None].expand(-1, len(wheels), -1), forces)
    w = d.body_link_ang_vel_w[:, link06]
    v = d.body_link_lin_vel_w[:, link06] + torch.cross(w, quat_apply(d.body_quat_w[:, link06], tcp_offset), dim=1)
    return forces_b, quat_apply_inverse(q_root, v), quat_apply_inverse(q_root, w)


class PrivilegedObs(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.sensor = env.scene["contacts"]
        self.wheels = [self.sensor.body_names.index(n) for n in DR.WHEEL_BODIES]
        self.link06 = self.robot.body_names.index("link06")
        self.offset = torch.tensor(TCP_OFFSET_M, device=env.device).repeat(env.num_envs, 1)

    def __call__(self, env):
        startup = dr_term(env, "dr_startup").samples
        return DR.privileged(payload_term(env).mass, startup["friction"], startup["base_mass_scale"],
                             startup["base_com_offset"], startup["link_mass_scales"], dr_term(env, "dr_strength").k,
                             env.action_manager.get_term("joints").latency,
                             *measured_signals(self.robot, self.sensor, self.wheels, self.link06, self.offset))


@configclass
class PrivilegedCfg(ObservationGroupCfg):
    """§4: 73 dims, no corruption; teacher encoder and critic input."""

    dr = ObservationTermCfg(func=PrivilegedObs)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False
