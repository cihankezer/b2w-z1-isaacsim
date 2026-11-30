"""WP1 teacher / student runner configs (WP1_DR_TEACHER_STUDENT.md v0.4 §5, §6, §8). PPO settings = v0.9 (B-D13)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from .rsl_rl_ppo_cfg import SuiteBaselinePPORunnerCfg


@configclass
class WP1TeacherPolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "ActorCriticPrivEncoder"
    encoder_hidden_dims: list = [256, 128]
    latent_dim: int = 32
    privileged_group: str = "privileged"


@configclass
class WP1StudentPolicyCfg(WP1TeacherPolicyCfg):
    class_name: str = "ActorCriticStudent"
    history_hidden_dims: list = [512, 256]
    history_group: str = "proprio_history"
    teacher_checkpoint: str = ""          # required: agent.policy.teacher_checkpoint=<teacher model_*.pt>


@configclass
class WP1EstimatorAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "PPOWithEstimator"
    estimator_learning_rate: float = 1e-3


def _policy(cls):
    return cls(init_noise_std=0.25, actor_obs_normalization=True, critic_obs_normalization=True,
               actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu")


@configclass
class WP1TeacherRunnerCfg(SuiteBaselinePPORunnerCfg):
    max_iterations = 7000
    experiment_name = "train-t1-dr-teacher"
    obs_groups = {"policy": ["policy"], "critic": ["policy", "privileged"]}
    policy = _policy(WP1TeacherPolicyCfg)


@configclass
class WP1StudentRunnerCfg(WP1TeacherRunnerCfg):
    max_iterations = 4000
    experiment_name = "train-t1-dr-student"
    policy = _policy(WP1StudentPolicyCfg)
    algorithm = WP1EstimatorAlgorithmCfg(   # same values as SuiteBaselinePPORunnerCfg.algorithm (v0.9, B-D11)
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.0,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)
