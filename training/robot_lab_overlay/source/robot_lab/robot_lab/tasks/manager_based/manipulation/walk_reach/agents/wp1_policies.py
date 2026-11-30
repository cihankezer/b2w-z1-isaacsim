"""WP1 teacher / student modules for rsl_rl 3.1.2 (WP1_DR_TEACHER_STUDENT.md v0.4 §5, §6, §6.1, §11 decisions 4-5).

ActorCriticPrivEncoder  teacher: z = E(privileged) (MLP [256, 128] -> 32, ELU); actor MLP on [normalized policy obs, z];
                        asymmetric critic on policy + privileged (stock ActorCritic critic, obs_groups["critic"]).
                        E is trained with the actor by the PPO surrogate loss.
ActorCriticStudent      student: z_hat = S(proprio_history) (MLP [512, 256] -> 32); actor on [policy obs, z_hat.detach()];
                        E is the teacher's encoder, frozen, used only for the estimator target. Warm start from
                        `teacher_checkpoint` at construction (actor, std, critic, normalizers, E); S is new.
PPOWithEstimator        PPO plus L_est = mean ||z_hat - sg[E(priv)]||^2 with its own optimizer for S, on the same
                        rollout batch (same epochs x mini-batches); S never enters the PPO loss or its grad clipping.
                        Checkpoints carry both optimizer states (JointOptimizerState), so a student resume restores
                        the estimator's Adam state too.
load_policy()           teacher / student module from a checkpoint for evaluation (eval_t1.py).
register()              puts the classes into rsl_rl.runners.on_policy_runner's namespace, where OnPolicyRunner
                        resolves `class_name` with eval (rsl_rl files unmodified).
Pure torch + rsl_rl; no simulator import.
"""

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.networks import MLP

STUDENT_ONLY_PREFIXES = ("history_encoder.",)


class ActorCriticPrivEncoder(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, encoder_hidden_dims=(256, 128), latent_dim=32,
                 privileged_group="privileged", **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        if self.state_dependent_std:
            raise ValueError("ActorCriticPrivEncoder supports state-independent std only")
        self.privileged_group, self.latent_dim = privileged_group, latent_dim
        n_policy = sum(obs[g].shape[-1] for g in obs_groups["policy"])
        activation = kwargs.get("activation", "elu")
        self.encoder = MLP(obs[privileged_group].shape[-1], latent_dim, list(encoder_hidden_dims), activation)
        # Replace the stock actor (input n_policy) by one on [policy obs, latent].
        self.actor = MLP(n_policy + latent_dim, num_actions, list(kwargs.get("actor_hidden_dims", [256, 256, 256])),
                         activation)
        print(f"Privileged encoder: {self.encoder}\nActor (policy + latent): {self.actor}")

    def latent(self, obs):
        return self.encoder(obs[self.privileged_group])

    def _actor_input(self, obs):
        return torch.cat([self.actor_obs_normalizer(self.get_actor_obs(obs)), self.latent(obs)], dim=-1)

    def act(self, obs, **kwargs):
        self._update_distribution(self._actor_input(obs))
        return self.distribution.sample()

    def act_inference(self, obs):
        return self.actor(self._actor_input(obs))


class ActorCriticStudent(ActorCriticPrivEncoder):
    def __init__(self, obs, obs_groups, num_actions, history_hidden_dims=(512, 256), history_group="proprio_history",
                 teacher_checkpoint="", **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        self.history_group = history_group
        self.history_encoder = MLP(obs[history_group].shape[-1], self.latent_dim, list(history_hidden_dims),
                                   kwargs.get("activation", "elu"))
        for p in self.encoder.parameters():                 # teacher encoder: frozen target only
            p.requires_grad_(False)
        self.teacher_checkpoint = teacher_checkpoint
        if teacher_checkpoint:
            state = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
            self.load_teacher(state)
        print(f"History encoder: {self.history_encoder}")

    def load_teacher(self, teacher_state):
        """Warm start: every teacher tensor (actor, std, critic, normalizers, encoder) into the student; S stays new."""
        missing, unexpected = nn.Module.load_state_dict(self, teacher_state, strict=False)
        bad_missing = [k for k in missing if not k.startswith(STUDENT_ONLY_PREFIXES)]
        if bad_missing or unexpected:
            raise ValueError(f"Teacher checkpoint does not fit the student: missing {bad_missing}, unexpected {unexpected}")
        return missing

    def estimate(self, obs):
        return self.history_encoder(obs[self.history_group])

    def _actor_input(self, obs):
        z_hat = self.estimate(obs).detach()                 # §6: z_hat detached from the policy loss (v0.1)
        return torch.cat([self.actor_obs_normalizer(self.get_actor_obs(obs)), z_hat], dim=-1)

    def estimator_loss(self, obs):
        with torch.no_grad():
            target = self.encoder(obs[self.privileged_group])
        return (self.estimate(obs) - target).square().sum(dim=-1).mean()

    def ppo_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith(("encoder.", "history_encoder."))]

    def load_state_dict(self, state_dict, strict=True):
        """Resume a student checkpoint (all keys) -> True; a teacher checkpoint -> warm start, not a resume -> False."""
        if any(k.startswith(STUDENT_ONLY_PREFIXES) for k in state_dict):
            nn.Module.load_state_dict(self, state_dict, strict=strict)
            return True
        self.load_teacher(state_dict)
        return False


class JointOptimizerState:
    """`alg.optimizer` of PPOWithEstimator. PPO's update uses zero_grad / step / param_groups (adaptive LR): these act
    on the PPO optimizer only. OnPolicyRunner.save / load call state_dict / load_state_dict: these carry both the
    PPO and the estimator optimizer, so checkpoints restore the estimator state on resume."""

    def __init__(self, ppo, estimator):
        self.ppo, self.estimator = ppo, estimator

    @property
    def param_groups(self):
        return self.ppo.param_groups

    def zero_grad(self, *args, **kwargs):
        self.ppo.zero_grad(*args, **kwargs)

    def step(self, *args, **kwargs):
        return self.ppo.step(*args, **kwargs)

    def state_dict(self):
        return {"ppo": self.ppo.state_dict(), "estimator": self.estimator.state_dict()}

    def load_state_dict(self, state):
        self.ppo.load_state_dict(state["ppo"])
        self.estimator.load_state_dict(state["estimator"])


class PPOWithEstimator(PPO):
    def __init__(self, policy, estimator_learning_rate=1e-3, **kwargs):
        super().__init__(policy, **kwargs)
        if not isinstance(policy, ActorCriticStudent):
            raise TypeError("PPOWithEstimator needs ActorCriticStudent")
        # PPO optimizer without E (frozen) and S (estimator optimizer): S's gradients never mix into PPO's clipping.
        self.estimator_optimizer = torch.optim.Adam(policy.history_encoder.parameters(), lr=estimator_learning_rate)
        self.optimizer = JointOptimizerState(torch.optim.Adam(policy.ppo_parameters(), lr=self.learning_rate),
                                             self.estimator_optimizer)

    def update_estimator(self):
        total, n = 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            loss = self.policy.estimator_loss(batch[0])
            self.estimator_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.history_encoder.parameters(), self.max_grad_norm)
            self.estimator_optimizer.step()
            total, n = total + loss.item(), n + 1
        return total / max(n, 1)

    def update(self):
        estimator = self.update_estimator()      # before PPO.update, which clears the storage
        loss_dict = super().update()
        loss_dict["estimator"] = estimator
        return loss_dict


def load_policy(path, device="cpu"):
    """Teacher or student module from an RSL-RL checkpoint for inference -> (module in eval mode, kind, group dims).

    Architecture from the state dict (MLP widths, normalizers, std parameter); activation ELU as in rsl_rl_wp1_cfg.
    Raises ValueError for a checkpoint without the WP1 privileged encoder (e.g. a v0.9 baseline policy).
    """
    from tensordict import TensorDict
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    if "encoder.0.weight" not in state:
        raise ValueError(f"{path} is not a WP1 teacher / student checkpoint (no privileged encoder)")
    kind = "student" if "history_encoder.0.weight" in state else "teacher"

    def widths(prefix):                                     # (in_features, [out_features of every Linear])
        layers = sorted((int(k[len(prefix):].split(".")[0]), v.shape) for k, v in state.items()
                        if k.startswith(prefix) and k.endswith(".weight"))
        return layers[0][1][1], [shape[0] for _, shape in layers]

    n_priv, enc = widths("encoder.")
    n_actor_in, actor = widths("actor.")
    _, critic = widths("critic.")
    dims = {"policy": n_actor_in - enc[-1], "privileged": n_priv}
    kwargs = dict(encoder_hidden_dims=enc[:-1], latent_dim=enc[-1], actor_hidden_dims=actor[:-1],
                  critic_hidden_dims=critic[:-1], activation="elu",
                  actor_obs_normalization=any(k.startswith("actor_obs_normalizer.") for k in state),
                  critic_obs_normalization=any(k.startswith("critic_obs_normalizer.") for k in state),
                  noise_std_type="log" if "log_std" in state else "scalar")
    cls = ActorCriticPrivEncoder
    if kind == "student":
        dims["proprio_history"], hist = widths("history_encoder.")
        kwargs["history_hidden_dims"], cls = hist[:-1], ActorCriticStudent
    obs = TensorDict({k: torch.zeros(1, d) for k, d in dims.items()}, batch_size=[1])
    module = cls(obs, {"policy": ["policy"], "critic": ["policy", "privileged"]}, actor[-1], **kwargs)
    nn.Module.load_state_dict(module, state, strict=True)
    return module.to(device).eval(), kind, dims


def register():
    """Make the classes resolvable by OnPolicyRunner (eval of class_name in its module namespace)."""
    import rsl_rl.runners.on_policy_runner as runner_module
    for cls in (ActorCriticPrivEncoder, ActorCriticStudent, PPOWithEstimator):
        setattr(runner_module, cls.__name__, cls)
