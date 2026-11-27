"""T3 benchmark (walk with a base-velocity command while tracking a 6D TCP target), protocol v0.6.

Pure modules (importable without Isaac Lab): protocol, frames, kinematics, pool, goals, metrics, eval_set.
Isaac Lab terms: runtime; environment configs: env_cfg (training and evaluation).
"""

import gymnasium as gym

from .agents.rsl_rl_ppo_cfg import SuiteBaselinePPORunnerCfg

gym.register(
    id="RobotLab-Isaac-T3-WalkReach-Unitree-B2W-Z1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:T3WalkReachEnvCfg"},
)

gym.register(
    id="RobotLab-Isaac-T3-WalkReach-Eval-Unitree-B2W-Z1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:T3WalkReachEvalEnvCfg"},
)

# Training presets of the suite (D42): one training environment (T3), three command distributions;
# T4 (TASK_T4.md §7): train-t4s / train-t4 = train-t1t2 / train-t3 + payload.
for _id, _cfg in (("T1", "TrainT1EnvCfg"), ("T1T2", "TrainT1T2EnvCfg"), ("T3", "TrainT3EnvCfg"),
                  ("T4S", "TrainT4SEnvCfg"), ("T4", "TrainT4EnvCfg")):
    gym.register(
        id=f"RobotLab-Isaac-Suite-Train-{_id}-Unitree-B2W-Z1-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{_cfg}",
                "rsl_rl_cfg_entry_point": SuiteBaselinePPORunnerCfg(
                    experiment_name={"T1": "train-t1", "T1T2": "train-t1t2", "T3": "train-t3",
                                     "T4S": "train-t4s", "T4": "train-t4"}[_id])},
    )
