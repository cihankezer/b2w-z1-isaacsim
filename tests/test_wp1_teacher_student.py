"""WP1 stage 2 CPU tests (WP1_DR_TEACHER_STUDENT.md v0.4 §5, §6, §6.1, TS-A1). Needs torch + rsl_rl (Isaac image)."""

import importlib

import pytest

import test_t3 as base

torch = base.torch
pytest.importorskip("rsl_rl")
from tensordict import TensorDict  # noqa: E402

W = importlib.import_module("_t3m.walk_reach.agents.wp1_policies")
N, A = 16, 22
DIMS = dict(policy=95, privileged=73, proprio_history=720)
GROUPS = {"policy": ["policy"], "critic": ["policy", "privileged"]}
POLICY = dict(init_noise_std=0.25, actor_obs_normalization=True, critic_obs_normalization=True,
              actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu")


def obs(n=N, seed=0):
    g = torch.Generator().manual_seed(seed)
    return TensorDict({k: torch.randn(n, d, generator=g) for k, d in DIMS.items()}, batch_size=[n])


def teacher(seed=1):
    torch.manual_seed(seed)
    return W.ActorCriticPrivEncoder(obs(), GROUPS, A, **POLICY)


def student(tmp_path, t=None):
    t = t or teacher()
    path = tmp_path / "teacher.pt"
    torch.save({"model_state_dict": t.state_dict()}, path)
    torch.manual_seed(2)
    return W.ActorCriticStudent(obs(), GROUPS, A, teacher_checkpoint=str(path), **POLICY), t


def test_shapes():
    t, o = teacher(), obs()
    assert t.latent(o).shape == (N, 32)
    assert t.act(o).shape == (N, A) and t.act_inference(o).shape == (N, A) and t.evaluate(o).shape == (N, 1)
    assert t.actor[0].in_features == 95 + 32 and t.critic[0].in_features == 95 + 73
    assert t.encoder[0].in_features == 73 and [m.out_features for m in t.encoder if hasattr(m, "out_features")] == [256, 128, 32]


def test_student_shapes_and_warm_start_copies_teacher(tmp_path):
    s, t = student(tmp_path)
    assert s.history_encoder[0].in_features == 720
    assert [m.out_features for m in s.history_encoder if hasattr(m, "out_features")] == [512, 256, 32]
    ts, ss = t.state_dict(), s.state_dict()
    for k, v in ts.items():                                 # actor, std, critic, normalizers, encoder
        assert torch.equal(ss[k], v), k
    assert {k for k in ss if k not in ts} == {k for k in ss if k.startswith("history_encoder.")}
    # with z_hat := z the student acts exactly like the teacher (TS-A1)
    o = obs(seed=5)
    s.estimate = lambda x: t.latent(x)
    assert torch.equal(s.act_inference(o), t.act_inference(o))


def test_student_resume_vs_warm_start(tmp_path):
    s, t = student(tmp_path)
    assert s.load_state_dict(t.state_dict()) is False                  # teacher checkpoint: warm start
    assert s.load_state_dict(s.state_dict()) is True                   # own checkpoint: resume
    bad = dict(t.state_dict())
    bad.pop("critic.0.weight")
    with pytest.raises(ValueError, match="does not fit"):
        s.load_teacher(bad)


def test_teacher_encoder_trained_by_policy_loss():
    t, o = teacher(), obs()
    t.act(o)
    (-t.get_actions_log_prob(torch.zeros(N, A))).mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in t.encoder.parameters())


def test_student_encoder_frozen_and_z_hat_detached(tmp_path):
    s, _ = student(tmp_path)
    assert not any(p.requires_grad for p in s.encoder.parameters())
    o = obs()
    s.act(o)
    loss = (-s.get_actions_log_prob(torch.zeros(N, A))).mean() + s.evaluate(o).mean()
    loss.backward()
    assert all(p.grad is None for p in s.history_encoder.parameters())       # policy loss never reaches S
    assert all(p.grad is None for p in s.encoder.parameters())
    assert any(p.grad is not None for p in s.actor.parameters())
    s.zero_grad()
    s.estimator_loss(o).backward()
    assert all(p.grad is not None for p in s.history_encoder.parameters())
    assert all(p.grad is None for n, p in s.named_parameters() if not n.startswith("history_encoder."))
    names = {id(p) for p in s.ppo_parameters()}
    assert not any(id(p) in names for p in list(s.encoder.parameters()) + list(s.history_encoder.parameters()))


def test_estimator_loss_decreases_on_toy_batch(tmp_path):
    s, _ = student(tmp_path)
    o = obs(n=256, seed=9)
    opt = torch.optim.Adam(s.history_encoder.parameters(), lr=1e-3)
    first = float(s.estimator_loss(o))
    for _ in range(200):
        opt.zero_grad()
        loss = s.estimator_loss(o)
        loss.backward()
        opt.step()
    assert float(s.estimator_loss(o)) < 0.1 * first


class DummyEnv:
    """Minimal rsl_rl VecEnv with the three WP1 observation groups (CPU)."""

    def __init__(self, n=8):
        self.num_envs, self.num_actions, self.max_episode_length, self.device, self.cfg = n, A, 50, "cpu", {}
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.g = torch.Generator().manual_seed(3)

    def get_observations(self):
        return TensorDict({k: torch.randn(self.num_envs, d, generator=self.g) for k, d in DIMS.items()},
                          batch_size=[self.num_envs])

    def step(self, actions):
        self.episode_length_buf += 1
        dones = (self.episode_length_buf >= self.max_episode_length).long()
        self.episode_length_buf[dones.bool()] = 0
        return self.get_observations(), -actions.square().mean(dim=1), dones, {}


def runner_cfg(policy_class, algorithm_class, **policy_extra):
    return dict(num_steps_per_env=8, save_interval=100, obs_groups=dict(GROUPS),
                policy=dict(class_name=policy_class, **POLICY, **policy_extra),
                algorithm=dict(class_name=algorithm_class, value_loss_coef=1.0, use_clipped_value_loss=True,
                               clip_param=0.2, entropy_coef=0.0, num_learning_epochs=2, num_mini_batches=2,
                               learning_rate=1e-3, schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01,
                               max_grad_norm=1.0))


def test_runner_resolves_registered_classes_and_trains(tmp_path):
    from rsl_rl.runners import OnPolicyRunner
    W.register()
    r = OnPolicyRunner(DummyEnv(), runner_cfg("ActorCriticPrivEncoder", "PPO"), log_dir=str(tmp_path / "t"),
                       device="cpu")
    assert type(r.alg.policy) is W.ActorCriticPrivEncoder
    r.learn(2)
    path = tmp_path / "teacher.pt"
    r.save(str(path))
    cfg = runner_cfg("ActorCriticStudent", "PPOWithEstimator", teacher_checkpoint=str(path))
    cfg["algorithm"]["estimator_learning_rate"] = 1e-3
    s = OnPolicyRunner(DummyEnv(), cfg, log_dir=str(tmp_path / "s"), device="cpu")
    assert type(s.alg.policy) is W.ActorCriticStudent and type(s.alg) is W.PPOWithEstimator
    frozen = [p.clone() for p in s.alg.policy.encoder.parameters()]
    enc_before = [p.clone() for p in s.alg.policy.history_encoder.parameters()]
    s.learn(2)
    assert all(torch.equal(a, b) for a, b in zip(frozen, s.alg.policy.encoder.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(enc_before, s.alg.policy.history_encoder.parameters()))


def test_student_resume_restores_estimator_optimizer(tmp_path):
    from rsl_rl.runners import OnPolicyRunner
    W.register()
    t = OnPolicyRunner(DummyEnv(), runner_cfg("ActorCriticPrivEncoder", "PPO"), log_dir=str(tmp_path / "t"),
                       device="cpu")
    t.learn(1)                                   # save needs the logger set up by learn
    t.save(str(tmp_path / "teacher.pt"))

    def make(name):
        cfg = runner_cfg("ActorCriticStudent", "PPOWithEstimator", teacher_checkpoint=str(tmp_path / "teacher.pt"))
        cfg["algorithm"]["estimator_learning_rate"] = 1e-3
        return OnPolicyRunner(DummyEnv(), cfg, log_dir=str(tmp_path / name), device="cpu")
    a = make("a")
    a.learn(3)
    a.save(str(tmp_path / "student.pt"))
    saved = torch.load(tmp_path / "student.pt", weights_only=False)["optimizer_state_dict"]
    assert set(saved) == {"ppo", "estimator"} and saved["estimator"]["state"]     # Adam moments present
    b = make("b")
    b.load(str(tmp_path / "student.pt"))
    assert b.current_learning_iteration == a.current_learning_iteration
    for opt in ("ppo", "estimator"):
        sa, sb = a.alg.optimizer.state_dict()[opt], b.alg.optimizer.state_dict()[opt]
        assert sa["param_groups"] == sb["param_groups"]
        for k in sa["state"]:
            for name, v in sa["state"][k].items():
                assert torch.equal(v, sb["state"][k][name]), (opt, k, name)
    for x, y in zip(a.alg.policy.state_dict().values(), b.alg.policy.state_dict().values()):
        assert torch.equal(x, y)
    assert b.alg.optimizer.param_groups is b.alg.optimizer.ppo.param_groups       # adaptive LR acts on PPO only
