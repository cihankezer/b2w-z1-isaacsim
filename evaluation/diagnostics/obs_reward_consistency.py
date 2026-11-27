"""Diagnostic only: does a known goal rotation appear identically in the 95-dim observation, the reward's
d_theta and the T1 evaluation metric?

train-t1 env, one env per case. After a few zero-action steps, each env's goal is overwritten with
goal_B = delta_i * tcp_B (delta_i: known axis a_i in B and angle theta_i) plus a known position offset.
Then the real observation manager ("policy" group), the real reward manager (SuiteReward d_p/d_theta) and
standing_ee.geometry.pose_error (T1 eval metric) are evaluated on the same state. Expected:
obs[75:82] = goal in B, obs[89:92] = position offset, obs[92:95] = theta_i a_i, d_theta = eval angle = theta_i.
Case "negated" repeats case 3 with -goal_B (same rotation, opposite quaternion sign).
"""

import argparse
import json
import math
from pathlib import Path

CASES = [(0.05, (1, 0, 0)), (0.5, (0, 1, 0)), (1.5, (0, 0, 1)), (2.5, (1, 1, 0)), (3.0, (1, -1, 1)),
         (3.1, (0, 1, 1)), (1.0, (1, 0, 0))]   # last: rotation about the base x axis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
    env, result = None, dict(status="started")
    try:
        import gymnasium as gym
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation
        import robot_lab.tasks  # noqa: F401
        from isaaclab.utils.math import combine_frame_transforms, quat_from_angle_axis, quat_mul, subtract_frame_transforms
        from robot_lab.tasks.manager_based.manipulation.standing_ee.geometry import pose_error
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import PRESETS

        n = len(CASES) + 1
        cfg = PRESETS["train-t1"]()
        cfg.scene.num_envs = n
        cfg.sim.device = args.device
        env = gym.make("RobotLab-Isaac-Suite-Train-T1-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        env.reset()
        for _ in range(5):
            env.step(torch.zeros(n, env.action_manager.total_action_dim, device=env.device))
        dev, d = env.device, env.scene["robot"].data
        cmd = env.command_manager.get_term("tcp_target")
        p_w, q_w = cmd.tcp_pose_w()
        p_b, q_b = subtract_frame_transforms(d.root_pos_w, d.root_quat_w, p_w, q_w)
        cases = CASES + [CASES[3]]
        angle = torch.tensor([c[0] for c in cases], device=dev)
        axis = torch.nn.functional.normalize(torch.tensor([c[1] for c in cases], dtype=torch.float32, device=dev), dim=1)
        offset = torch.tensor([0.03, -0.02, 0.01], device=dev).expand(n, 3)
        goal_q_b = quat_mul(quat_from_angle_axis(angle, axis), q_b)
        goal_q_b[-1] = -goal_q_b[-1]                       # negated quaternion, same rotation as case 3
        goal_p_b = p_b + offset
        goal_p_w, goal_q_w = combine_frame_transforms(d.root_pos_w, d.root_quat_w, goal_p_b, goal_q_b)
        cmd.position_w[:], cmd.quat_w[:] = goal_p_w, goal_q_w
        cmd.command[:] = torch.cat([goal_p_b, goal_q_b], dim=1)

        obs = env.observation_manager.compute_group("policy")
        names = env.observation_manager.active_terms["policy"]
        dims = env.observation_manager.group_obs_term_dim["policy"]
        start = {}
        k = 0
        for name, dim in zip(names, dims):
            start[name] = (k, k + dim[0])
            k += dim[0]
        g0, g1 = start["tcp_goal_body"]
        e0, e1 = start["tcp_pose_error_body"]
        env.reward_manager.compute(dt=env.step_dt)
        values = env.reward_manager.get_term_cfg("rfm_core").func.values

        def matrix(p, q):
            m = np.eye(4)
            m[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            m[:3, 3] = p
            return m

        rows = []
        for i in range(n):
            rotvec = obs[i, e0 + 3:e1].double().cpu().numpy()
            expected = (angle[i] * axis[i]).double().cpu().numpy()
            dp_eval, dth_eval, _ = pose_error(matrix(p_w[i].double().cpu().numpy(), q_w[i].double().cpu().numpy()),
                                              matrix(goal_p_w[i].double().cpu().numpy(), goal_q_w[i].double().cpu().numpy()))
            rows.append(dict(case=i, label="negated case 3" if i == n - 1 else "known rotation",
                             theta=float(angle[i]), axis_B=axis[i].tolist(),
                             obs_goal_slice_max_abs_diff=float((obs[i, g0:g1] - cmd.command[i]).abs().max()),
                             obs_goal_quat_wxyz=obs[i, g0 + 3:g1].tolist(),
                             obs_position_error=obs[i, e0:e0 + 3].tolist(),
                             obs_rotvec=rotvec.tolist(), obs_rotvec_norm=float(np.linalg.norm(rotvec)),
                             obs_rotvec_minus_expected_max_abs=float(np.abs(rotvec - expected).max()),
                             reward_d_theta=float(values["d_theta"][i]), reward_d_p=float(values["d_p"][i]),
                             eval_d_theta=float(dth_eval), eval_d_p=float(dp_eval)))
        result = dict(status="finished", obs_dim=int(obs.shape[1]), term_slices=start, num_envs=n, rows=rows,
                      max_abs={k: max(abs(r[a] - r[b]) for r in rows) for k, (a, b) in dict(
                          obs_norm_vs_theta=("obs_rotvec_norm", "theta"), reward_vs_theta=("reward_d_theta", "theta"),
                          eval_vs_theta=("eval_d_theta", "theta"), reward_vs_eval=("reward_d_theta", "eval_d_theta"),
                          reward_dp_vs_eval_dp=("reward_d_p", "eval_d_p")).items()},
                      offset_norm=math.sqrt(0.03**2 + 0.02**2 + 0.01**2))
    except Exception as exc:
        import traceback
        result.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
    finally:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "obs_reward_consistency.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
        for r in result.get("rows", []):
            print(json.dumps(r))
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
