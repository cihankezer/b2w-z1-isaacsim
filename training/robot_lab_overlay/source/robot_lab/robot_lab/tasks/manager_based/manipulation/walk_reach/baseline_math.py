"""Shared suite reward, BASELINE_REWARD_PPO.md. Pure batched torch; no simulator imports.

Returns unweighted basic terms so Isaac Lab applies their weights and dt exactly once.
"""

from dataclasses import dataclass

import torch


@dataclass
class BaselineRewardCfg:
    sigma_p: float = 0.25
    sigma_o: float = 0.5
    micro_power: int = 10
    s_omega: float = 1.0
    s_vertical: float = 0.25
    s_limit: float = 0.1
    sigma_velocity: float = 0.25
    use_cumulative_penalty: bool = False
    use_fusion: bool = False


BASIC_WEIGHTS = dict(action_rate=-0.003, action_smoothness=-0.001, alive=2.0,
                     power=-3.3e-4, torque=-4e-5, torque_rate=-0.1, termination=-150.0)
# B-D8: power and torque use per-joint Omega with the resolved limits (Omega_tau = 1/tau_lim^2,
# Omega_p = 1/(tau_lim qd_lim)); RFM weights unchanged. B-D9: non-timeout termination penalty
# weight -150 (x dt 0.02 = -3 per termination); time-outs excluded.


def pose_errors(position, quaternion, goal_position, goal_quaternion):
    """Same Euclidean position and normalized quaternion geodesic definitions as suite metrics.

    Evaluate the quaternion dot product in float64 to avoid float32 acos cancellation near zero.
    """
    q, g = quaternion.double(), goal_quaternion.double()
    dot = (q * g).sum(dim=-1).abs() / (q.norm(dim=-1) * g.norm(dim=-1))
    angle = (2 * torch.acos(dot.clamp(0, 1))).to(position.dtype)
    return (position - goal_position).norm(dim=-1), angle


def twist_swing(quaternion, goal_quaternion):
    """Diagnostic only: split of the TCP orientation error R_goal^T R_tcp into the twist angle about the tool
    axis (link06 +x) and the swing angle of that axis, both in [0, pi] (float64 internally)."""
    q, g = quaternion.double(), goal_quaternion.double()
    q, g = q / q.norm(dim=-1, keepdim=True), g / g.norm(dim=-1, keepdim=True)
    gw, gv = g[..., :1], -g[..., 1:]                       # conj(g) * q
    qw, qv = q[..., :1], q[..., 1:]
    w = (gw * qw - (gv * qv).sum(dim=-1, keepdim=True)).squeeze(-1)
    v = gw * qv + qw * gv + torch.cross(gv, qv, dim=-1)
    w, x = w * torch.where(w < 0, -1.0, 1.0).to(w.dtype), v[..., 0].abs()
    twist = 2 * torch.atan2(x, w)
    swing = 2 * torch.atan2(v[..., 1:].norm(dim=-1), torch.sqrt(w.square() + x.square()))   # atan2: no acos cancellation
    return twist.to(quaternion.dtype), swing.to(quaternion.dtype)


def components(cfg, *, position, quaternion, goal_position, goal_quaternion, previous_position,
               previous_quaternion, history_valid, omega_xy, vertical_velocity, q_nonwheel,
               joint_limits, velocity_heading, velocity_command, all_ground_contact, action,
               previous_action, action_two_steps_ago, torque, previous_torque, joint_velocity,
               effort_limits, velocity_limits, terminated):
    if cfg.use_cumulative_penalty or cfg.use_fusion:
        raise ValueError("Cumulative penalty/fusion require a separately approved design; keep both disabled")
    dp, do = pose_errors(position, quaternion, goal_position, goal_quaternion)
    old_dp, old_do = pose_errors(previous_position, previous_quaternion, goal_position, goal_quaternion)
    ep, eo = torch.exp(-dp / cfg.sigma_p), torch.exp(-do / cfg.sigma_o)
    ep_star, eo_star = ep + ep ** cfg.micro_power, eo + eo ** cfg.micro_power
    centre = joint_limits.mean(dim=-1)
    half = 0.475 * (joint_limits[..., 1] - joint_limits[..., 0])
    n_lim = ((q_nonwheel - centre - half).clamp(min=0)
             + (centre - half - q_nonwheel).clamp(min=0)).sum(dim=-1)
    reg_omega = omega_xy.square().sum(dim=-1) / cfg.s_omega
    reg_vz, reg_lim = vertical_velocity.square() / cfg.s_vertical, n_lim / cfg.s_limit
    reg = torch.exp(-(reg_omega + reg_vz + reg_lim))
    error = velocity_command - velocity_heading
    bv = 0.5 * (torch.exp(-error[:, :2].square().sum(dim=-1) / cfg.sigma_velocity)
                + torch.exp(-error[:, 2].square() / cfg.sigma_velocity))
    ac = (all_ground_contact & (velocity_command == 0).all(dim=-1)).to(position.dtype)
    pb = torch.where(history_valid, (old_dp - dp) / 0.05 + (old_do - do) / 0.1,
                     torch.zeros_like(dp))
    core = reg * (1 + ep_star + ep * eo_star) + reg * bv + ac + pb
    out = dict(r_ep=ep, r_eo=eo, r_ep_star=ep_star, r_eo_star=eo_star, r_reg=reg,
               r_bv=bv, r_ac=ac, r_pb=pb, rfm_core=core,
               action_rate=(action - previous_action).square().sum(dim=-1),
               action_smoothness=(action - 2 * previous_action + action_two_steps_ago).square().sum(dim=-1),
               alive=(~terminated).to(position.dtype),
               power=((torque * joint_velocity).abs() / (effort_limits * velocity_limits)).sum(dim=-1),
               torque=(torque / effort_limits).square().sum(dim=-1),
               torque_rate=((torque - previous_torque).abs() / effort_limits).sum(dim=-1),
               termination=terminated.to(position.dtype))
    # Diagnostics only (not reward terms): pose errors and the r_reg exponent split.
    out.update(d_p=dp, d_theta=do, reg_omega=reg_omega, reg_vz=reg_vz, reg_lim=reg_lim)
    out["total"] = core + sum(BASIC_WEIGHTS[name] * out[name] for name in BASIC_WEIGHTS)
    return out
