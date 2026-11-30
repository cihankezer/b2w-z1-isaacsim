"""T3 walk-and-reach environment (protocol v0.6), derived from the T2 environment.

Diff from T2 (T2ReachEnvCfg): commands base_velocity (§6.1) and tcp_target (F_T, goal pool, §6.2-6.3);
the policy observation keeps T2's layout and order (95 dims) with the 3-dim velocity-goal slot filled by the
velocity command (no T3-only dims); contact terminations report F1 / S1 / S2 (D21); standing drift only while
the velocity command is zero (D6). Same robot, scene, sensors, 22-dim action, physics and control rates as
T1/T2. No rewards, critic group, domain randomisation or PPO runner (WP1).

T3WalkReachEnvCfg      training: 4096 envs, T2 training reset, 20 s episodes (= preset train-t3)
T3WalkReachEvalEnvCfg  benchmark: deterministic T1 nominal reset, settle 2 s + test 10 s (§7.4)

Training presets (D42). The T3 environment is the single training environment of the suite; the T1 and T2
environments are evaluation-only. All presets share the action, the 95-dim observation and the termination set;
they differ only in the standing fraction of the velocity command and the goal-mode weights:
  TrainT1EnvCfg    train-t1    standing fraction 1.0, goal modes M2 only; step from goals without an M2 successor (D43)
  TrainT1T2EnvCfg  train-t1t2  standing fraction 1.0, goal modes M1 + M2 + M3 (protocol weights)
  TrainT3EnvCfg    train-t3    full T3 distribution (protocol standing fraction and weights)

T4 payload presets (TASK_T4.md v0.9.1 §7): identical to their base preset plus the payload reset event, the payload
terms of the goal filter and the payload diagnostics recorder (no observation, reward, PPO or termination change):
  TrainT4SEnvCfg   train-t4s   train-t1t2 + payload
  TrainT4EnvCfg    train-t4    train-t3 (v1.2) + payload

WP1 DR presets (WP1_DR_TEACHER_STUDENT.md v0.4 §3, §4, §7): base preset + payload (k = 0.8 feasibility artifact, live
mass/CoM/inertia read), startup DR (friction, base/link mass, base CoM), reset DR (motor strength, latency), ground
friction combine mode "multiply" (DR presets only) and the 73-dim `privileged` observation group; no recorders
(no Payload/* diagnostics scalars, no second observation pass per step):
  TrainT1DRTeacherEnvCfg  train-t1-dr-teacher  train-t1 + DR
  TrainT1DRStudentEnvCfg  train-t1-dr-student  train-t1-dr-teacher + `proprio_history` (10 frames, term-major, §6)
"""

import isaaclab.envs.mdp as mdp
from isaaclab.managers import (EventTermCfg, ObservationTermCfg, RecorderManagerBaseCfg, SceneEntityCfg,
                               TerminationTermCfg)
from isaaclab.utils import configclass

from ..reach_height.env_cfg import ObservationsCfg as T2ObservationsCfg
from ..reach_height.env_cfg import T2ReachEnvCfg
from ..reach_height.env_cfg import TerminationsCfg as T2TerminationsCfg
from ..reach_height.env_cfg import TrainingEventsCfg
from ..standing_ee.env_cfg import EventsCfg as T1EventsCfg
from ..standing_ee.env_cfg import SceneCfg
from ..standing_ee.observations import SuitePolicyCfg
from ..standing_ee.terminations import StandingDrift
from . import protocol as P
from .baseline_runtime import SuiteRewardsCfg
from .dr_cfg import DRCfg
from .dr_runtime import DelayedStandingActionCfg, MotorStrengthEvent, PrivilegedCfg, StartupDREvent
from .payload_cfg import PayloadCfg
from .payload_runtime import PayloadEvent, PayloadRecordersCfg
from .runtime import VELOCITY, ClassifiedContact, WalkReachTargetCommandCfg, WalkVelocityCommandCfg


@configclass
class CommandsCfg:
    base_velocity = WalkVelocityCommandCfg()      # computed before tcp_target (moving flag for §6.3 check 3)
    tcp_target = WalkReachTargetCommandCfg()


@configclass
class ObservationsCfg(T2ObservationsCfg):
    @configclass
    class PolicyCfg(T2ObservationsCfg.PolicyCfg):
        # Same slot and position as T1/T2 (zero there): (vx*, vy*, wz*) of the velocity command.
        base_velocity_goal = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": VELOCITY})

    policy = PolicyCfg()


@configclass
class TerminationsCfg(T2TerminationsCfg):
    body_contact = TerminationTermCfg(func=ClassifiedContact, params={
        "threshold": 1.0, "sensor_cfg": SceneEntityCfg("contacts", body_names="(?!.*_foot$).*")})
    arm_contact = TerminationTermCfg(func=ClassifiedContact, params={
        "threshold": 1.0, "sensor_cfg": SceneEntityCfg("arm_contacts", body_names=".*")})
    walk_away = TerminationTermCfg(func=StandingDrift, params={"limit_m": P.DRIFT_M, "velocity_command": VELOCITY})


@configclass
class T3WalkReachEnvCfg(T2ReachEnvCfg):
    commands = CommandsCfg()
    observations = ObservationsCfg()
    terminations = TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = P.TRAIN_EPISODE_S


@configclass
class T3WalkReachEvalEnvCfg(T3WalkReachEnvCfg):
    scene = SceneCfg(num_envs=16, env_spacing=3.0)
    events = T1EventsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Settle + test = 12 s = 600 steps. Two spare steps keep the time-out from resetting the 600th state
        # before it is recorded; the evaluation runner stops after 600 steps.
        self.episode_length_s = P.SETTLE_S + P.TEST_S + 2 * P.CONTROL_DT_S


def _preset(cfg, standing_fraction, mode_weights):
    cfg.commands.base_velocity.rel_standing_envs = standing_fraction
    cfg.commands.tcp_target.mode_weights = tuple(mode_weights)
    cfg.rewards = SuiteRewardsCfg()


@configclass
class TrainT1EnvCfg(T3WalkReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _preset(self, 1.0, (0.0, 1.0, 0.0))
        self.commands.tcp_target.fallback_step = True     # D43: no M2 goal lost to masking


@configclass
class TrainT1T2EnvCfg(T3WalkReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _preset(self, 1.0, P.MODE_WEIGHTS)


@configclass
class TrainT3EnvCfg(T3WalkReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _preset(self, P.STANDING_FRACTION, P.MODE_WEIGHTS)
        self.commands.tcp_target.moving_min_height_m = P.Z_MIN_MOVING_V12_M
        self.commands.tcp_target.guaranteed_fallback = True


@configclass
class PayloadEventsCfg(TrainingEventsCfg):
    # After the root/joint reset events; before the command reset, so the goal filter sees this episode's m.
    payload = EventTermCfg(func=PayloadEvent, mode="reset")


@configclass
class TrainT4SEnvCfg(TrainT1T2EnvCfg):
    payload = PayloadCfg(enabled=True, feasibility_arm_strength=0.8)   # training: k = 0.8 screen; nominal eval 1.0
    events = PayloadEventsCfg()
    recorders = PayloadRecordersCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.tcp_target.guaranteed_fallback = True   # §6: exhaustion -> guaranteed-valid fallback (§6.1)


@configclass
class TrainT4EnvCfg(TrainT3EnvCfg):
    payload = PayloadCfg(enabled=True, feasibility_arm_strength=0.8)   # training: k = 0.8 screen; nominal eval 1.0
    events = PayloadEventsCfg()
    recorders = PayloadRecordersCfg()


@configclass
class DREventsCfg(PayloadEventsCfg):
    nominal_material = None                                            # replaced by the startup friction DR
    dr_startup = EventTermCfg(func=StartupDREvent, mode="startup")
    # Reset order: root, joints, payload, motor strength; latency is sampled by the action term's reset.
    dr_strength = EventTermCfg(func=MotorStrengthEvent, mode="reset")


@configclass
class DRActionsCfg:
    joints = DelayedStandingActionCfg()


@configclass
class DRObservationsCfg(ObservationsCfg):
    privileged = PrivilegedCfg()


@configclass
class TrainT1DRTeacherEnvCfg(TrainT1EnvCfg):
    payload = PayloadCfg(enabled=True, feasibility_arm_strength=0.8, live_read=True)
    dr = DRCfg()
    events = DREventsCfg()
    actions = DRActionsCfg()
    observations = DRObservationsCfg()
    # No recorders: any active recorder makes Isaac Lab compute every observation group a second time per step
    # (pre-reset, manager_based_rl_env.py:210-213); the Payload/* diagnostics scalars are not logged in DR presets.
    recorders = RecorderManagerBaseCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.tcp_target.guaranteed_fallback = True   # as train-t4s: payload exhaustion -> fallback (T4 §6.1)
        # Effective friction = robot sample (WP1 §11 decision 1). New config objects: nominal presets keep "average".
        ground = self.scene.ground
        material = ground.spawn.physics_material.replace(friction_combine_mode="multiply")
        self.scene = self.scene.replace(ground=ground.replace(spawn=ground.spawn.replace(physics_material=material)))


@configclass
class ProprioHistoryCfg(SuitePolicyCfg):
    """§6: the proprioceptive terms of the policy group (obs_95[0:72], same term configs), 10 frames each,
    flattened per term (oldest first) and concatenated: 720 dims, term-major (§6.2 item 4, TS-A4)."""

    base_velocity_goal = None
    tcp_goal_body = None
    tcp_pose_body = None
    tcp_pose_error_body = None

    def __post_init__(self):
        super().__post_init__()
        self.history_length = 10
        self.flatten_history_dim = True


@configclass
class DRStudentObservationsCfg(DRObservationsCfg):
    proprio_history = ProprioHistoryCfg()


@configclass
class TrainT1DRStudentEnvCfg(TrainT1DRTeacherEnvCfg):
    observations = DRStudentObservationsCfg()


PRESETS = {"train-t1": TrainT1EnvCfg, "train-t1t2": TrainT1T2EnvCfg, "train-t3": TrainT3EnvCfg,
           "train-t4s": TrainT4SEnvCfg, "train-t4": TrainT4EnvCfg, "train-t1-dr-teacher": TrainT1DRTeacherEnvCfg,
           "train-t1-dr-student": TrainT1DRStudentEnvCfg}
