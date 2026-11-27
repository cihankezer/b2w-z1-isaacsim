"""Isaac Lab reward adapter. Histories and diagnostics never enter either network's observation."""

import isaaclab.envs.mdp as mdp
import numpy as np
import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg
from isaaclab.utils import configclass

from ..standing_ee.terminations import CONTACT_N, TERRAIN_BAND_M
from .baseline_math import BASIC_WEIGHTS, BaselineRewardCfg, components, twist_swing
from .frames import heading_velocity, quat_apply


class SuiteReward(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        action = env.action_manager.get_term("joints")
        self.joints, self.nonwheel = action.joint_ids, action.position_ids
        n, dev = self.num_envs, self.device
        self.previous_position = torch.zeros(n, 3, device=dev)
        self.previous_quaternion = torch.zeros(n, 4, device=dev)
        self.previous_quaternion[:, 0] = 1
        self.previous_action = torch.zeros(n, 22, device=dev)
        self.action_two_steps_ago = torch.zeros_like(self.previous_action)
        self.previous_torque = torch.zeros_like(self.previous_action)
        self.valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.count = torch.zeros(n, device=dev)
        self.values = {}
        # RSL-RL iterates the first episode-info dictionary's keys. Keep the schema present even
        # on the initial reset, before any episode has accumulated samples (mean = 0 there).
        names = ("r_ep", "r_eo", "r_ep_star", "r_eo_star", "r_reg", "r_bv", "r_ac", "r_pb",
                 "rfm_core", *BASIC_WEIGHTS, "total", "d_p", "d_theta", "reg_omega", "reg_vz", "reg_lim")
        self.sums = {name: torch.zeros(n, device=dev) for name in names}
        # Step-weighted pose errors (B-5): sums over all env-steps since the previous reset call (one per step
        # with resets), published at each reset; the value before the first step is 0. Order: d_p, d_theta and
        # (diagnostic only) the twist/swing split of d_theta about the tool axis.
        self.step_sum = torch.zeros(4, device=dev)
        self.step_count = 0
        self.step_mean = torch.zeros(4, device=dev)
        self.wheel_names = [f"{leg}_foot" for leg in ("FR", "FL", "RR", "RL")]
        self.wheels = [self.robot.body_names.index(name) for name in self.wheel_names]
        self.sensor_wheels = [env.scene["contacts"].body_names.index(name) for name in self.wheel_names]
        self.wheel_points = None
        for name in ("joint_effort_limits", "joint_vel_limits"):
            limits = getattr(self.robot.data, name)[:, self.joints]
            if not bool((torch.isfinite(limits) & (limits > 0)).all()):
                raise ValueError(f"Suite rewards require finite positive resolved {name} for all 22 joints")

    def _ground_contact(self, env):
        """Net force plus physical collider support height, using the established geometry model.

        Wheel mesh surfaces use the protocol's recorded USD collider hull approximation. No visual
        geometry or radius substitute is introduced. Keep this computation on the GPU.
        """
        if self.wheel_points is None:
            model = env.termination_manager.get_term_cfg("ground_clearance").func.model
            points = []
            for name in self.wheel_names:
                shapes = model.shapes[name]
                if not shapes or any(shape["kind"] != "polytope" for shape in shapes):
                    raise ValueError(f"Expected the pinned asset's polytope wheel collider: {name}")
                points.append(torch.tensor(np.concatenate([s["vertices"] for s in shapes]),
                                           dtype=torch.float32, device=self.device))
            self.wheel_points = points
        d = self.robot.data
        lowest = []
        for body, points in zip(self.wheels, self.wheel_points):
            q = d.body_quat_w[:, body, None].expand(-1, len(points), -1)
            z = quat_apply(q, points[None].expand(self.num_envs, -1, -1))[..., 2]
            lowest.append(z.min(dim=1).values + d.body_pos_w[:, body, 2])
        near_ground = torch.stack(lowest, dim=1) - env.scene.env_origins[:, 2:3] <= TERRAIN_BAND_M
        forces = env.scene["contacts"].data.net_forces_w[:, self.sensor_wheels].norm(dim=-1) > CONTACT_N
        return (near_ground & forces).all(dim=1)

    def __call__(self, env, parameters):
        command = env.command_manager.get_term("tcp_target")
        position, quaternion = command.tcp_pose_w()
        d = self.robot.data
        # Isaac Lab computes rewards after physics, against the command active in that interval;
        # the next command update follows rewards/reset. Do not advance the command/RNG here.
        vx, vy, wz = heading_velocity(d.root_quat_w, d.root_lin_vel_w, d.root_ang_vel_w)
        torque = d.applied_torque[:, self.joints]
        self.values = components(parameters, position=position, quaternion=quaternion,
            goal_position=command.position_w, goal_quaternion=command.quat_w,
            previous_position=self.previous_position, previous_quaternion=self.previous_quaternion,
            history_valid=self.valid, omega_xy=d.root_ang_vel_b[:, :2], vertical_velocity=d.root_lin_vel_w[:, 2],
            q_nonwheel=d.joint_pos[:, self.nonwheel], joint_limits=d.joint_pos_limits[:, self.nonwheel],
            velocity_heading=torch.stack([vx, vy, wz], dim=1),
            velocity_command=env.command_manager.get_command("base_velocity"),
            all_ground_contact=self._ground_contact(env), action=env.action_manager.action,
            previous_action=self.previous_action, action_two_steps_ago=self.action_two_steps_ago,
            torque=torque, previous_torque=self.previous_torque, joint_velocity=d.joint_vel[:, self.joints],
            effort_limits=d.joint_effort_limits[:, self.joints], velocity_limits=d.joint_vel_limits[:, self.joints],
            terminated=env.reset_terminated)
        for name, value in self.values.items():
            self.sums[name] += value * BASIC_WEIGHTS.get(name, 1.0)
        twist, swing = twist_swing(quaternion, command.quat_w)
        self.step_sum += torch.stack([self.values["d_p"].sum(), self.values["d_theta"].sum(), twist.sum(), swing.sum()])
        self.step_count += self.num_envs
        self.count += 1
        self.previous_position.copy_(position)
        self.previous_quaternion.copy_(quaternion)
        self.action_two_steps_ago.copy_(self.previous_action)
        self.previous_action.copy_(env.action_manager.action)
        self.previous_torque.copy_(torque)
        self.valid[:] = True
        return self.values["rfm_core"]

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        # RewardManager ignores a term reset's return value. Publish component means explicitly.
        log = self._env.extras.setdefault("log", {})
        for name, total in self.sums.items():
            log[f"SuiteReward/{name}"] = (total[ids] / self.count[ids].clamp(min=1)).mean()
            total[ids] = 0
        if self.step_count:
            self.step_mean = self.step_sum / self.step_count
            self.step_sum.zero_()
            self.step_count = 0
        log["SuiteReward/d_p_step"], log["SuiteReward/d_theta_step"] = self.step_mean[0], self.step_mean[1]
        log["SuiteReward/d_twist_step"], log["SuiteReward/d_swing_step"] = self.step_mean[2], self.step_mean[3]
        self.count[ids] = 0
        self.valid[ids] = False
        self.previous_action[ids] = 0
        self.action_two_steps_ago[ids] = 0
        self.previous_torque[ids] = 0


def basic_component(env, name):
    return env.reward_manager.get_term_cfg("rfm_core").func.values[name]


@configclass
class SuiteRewardsCfg:
    rfm_core = RewardTermCfg(func=SuiteReward, weight=1.0, params={"parameters": BaselineRewardCfg()})
    action_rate = RewardTermCfg(func=basic_component, weight=BASIC_WEIGHTS["action_rate"], params={"name": "action_rate"})
    action_smoothness = RewardTermCfg(func=basic_component, weight=BASIC_WEIGHTS["action_smoothness"], params={"name": "action_smoothness"})
    alive = RewardTermCfg(func=basic_component, weight=BASIC_WEIGHTS["alive"], params={"name": "alive"})
    power = RewardTermCfg(func=basic_component, weight=BASIC_WEIGHTS["power"], params={"name": "power"})
    torque = RewardTermCfg(func=basic_component, weight=BASIC_WEIGHTS["torque"], params={"name": "torque"})
    torque_rate = RewardTermCfg(func=basic_component, weight=BASIC_WEIGHTS["torque_rate"], params={"name": "torque_rate"})
    # B-D9: Isaac Lab is_terminated = reset_buf & ~time_outs (the same set as `termination` in the component log)
    termination = RewardTermCfg(func=mdp.is_terminated, weight=BASIC_WEIGHTS["termination"])
