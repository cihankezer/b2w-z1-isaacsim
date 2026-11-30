"""WP1 stage 3 CPU tests: evaluation support for teacher / student checkpoints (eval_t1.py --controller teacher|student).

load_policy round trip, the evaluation-side proprioceptive history (TS-A4: same tensor as Isaac Lab's per-term
CircularBuffer layout, including the reset fill), and the nominal privileged vector (§4, DR off).
"""

import importlib

import pytest

import test_t3 as base
import test_wp1_dr as dr_tests
import test_wp1_teacher_student as ts

torch = base.torch
pytest.importorskip("rsl_rl")
DR = importlib.import_module("_t3m.walk_reach.dr")
W = ts.W


@pytest.mark.parametrize("kind", ["teacher", "student"])
def test_load_policy_round_trip(tmp_path, kind):
    module = ts.teacher() if kind == "teacher" else ts.student(tmp_path)[0]
    o = ts.obs(seed=11)
    module.update_normalization(o)                     # non-trivial normalizer statistics
    path = tmp_path / f"{kind}.pt"
    torch.save({"model_state_dict": module.state_dict()}, path)
    loaded, got_kind, dims = W.load_policy(str(path))
    assert got_kind == kind and not loaded.training
    assert dims == ({"policy": 95, "privileged": 73} | ({"proprio_history": 720} if kind == "student" else {}))
    assert type(loaded) is type(module)
    module.eval()
    assert torch.equal(loaded.act_inference(o), module.act_inference(o))


def test_load_policy_rejects_baseline_checkpoint(tmp_path):
    from rsl_rl.modules import ActorCritic
    ac = ActorCritic(ts.obs(), {"policy": ["policy"], "critic": ["policy"]}, 22, **ts.POLICY)
    torch.save({"model_state_dict": ac.state_dict()}, tmp_path / "v09.pt")
    with pytest.raises(ValueError, match="not a WP1"):
        W.load_policy(str(tmp_path / "v09.pt"))


def test_eval_history_matches_isaac_lab_buffers():
    """TS-A4 (evaluation controller): ProprioHistory on the 95-dim policy observation equals the training group
    (one CircularBuffer per term, flattened per term, concatenated), across wrap-around and a mid-run reset."""
    CircularBuffer = dr_tests.load_circular_buffer()
    n = 4
    g = torch.Generator().manual_seed(21)
    buffers = {t: CircularBuffer(max_len=DR.HISTORY_LENGTH, batch_size=n, device="cpu") for t, _ in DR.PROPRIO_TERMS}
    hist = DR.ProprioHistory(n)
    for step in range(25):
        obs95 = torch.randn(n, 95, generator=g)
        reset = torch.zeros(n, dtype=torch.bool)
        if step == 0:
            reset[:] = True
        if step == 13:
            reset[2] = True
            for t, _ in DR.PROPRIO_TERMS:
                buffers[t].reset(batch_ids=[2])
        i = 0
        for t, d in DR.PROPRIO_TERMS:
            buffers[t].append(obs95[:, i:i + d])
            i += d
        ours = hist.push(obs95, reset)
        training = torch.cat([buffers[t].buffer.reshape(n, -1) for t, _ in DR.PROPRIO_TERMS], dim=1)
        assert torch.equal(ours, training), step
    assert ours.shape == (n, 720)


def test_nominal_privileged_vector():
    n = 3
    f, v, w = torch.randn(n, 4, 3), torch.randn(n, 3), torch.randn(n, 3)
    p = DR.nominal_privileged(f, v, w)
    s = {}
    i = 0
    for name, d in DR.PRIVILEGED_LAYOUT:
        s[name] = p[:, i:i + d]
        i += d
    expect = dict(payload_mass=-1.0, friction=(1.0 - 0.9) / 0.6, base_mass_scale=(1.0 - 1.025) / 0.125,
                  base_com_offset=0.0, link_mass_scales=0.0, motor_strength=0.0, latency=-1.0)
    for name, value in expect.items():
        assert torch.allclose(s[name], torch.full_like(s[name], value), atol=1e-6), name
    assert torch.equal(s["wheel_forces"], (f.reshape(n, -1) / DR.WHEEL_FORCE_N).clamp(-5, 5))
    assert torch.allclose(s["tcp_twist"], torch.cat([v / DR.TCP_LIN_M_S, w / DR.TCP_ANG_RAD_S], dim=1))
