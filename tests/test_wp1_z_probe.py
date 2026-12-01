"""WP1 teacher latent probe (evaluation/diagnostics/wp1_z_probe.py): fit / R² / gate logic on synthetic data (CPU)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "wp1_z_probe", Path(__file__).resolve().parents[1] / "evaluation/diagnostics/wp1_z_probe.py")
ZP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ZP)

NAMES = np.array(["payload_mass", "friction", "noise", "constant"])


def synthetic(seed, n=4000, d=32, friction_signal=2.0):
    """z (n, d); payload linear in z (+ small noise); friction = friction_signal * linear + noise; pure noise; constant."""
    g = np.random.default_rng(seed)
    w = np.random.default_rng(0).normal(size=(d, 2))           # same true map for every set
    z = g.normal(size=(n, d)).astype(np.float32)
    lin = z @ w
    y = np.stack([lin[:, 0] + 0.01 * g.normal(size=n) + 3.0,
                  friction_signal * lin[:, 1] + g.normal(size=n) * np.std(lin[:, 1]),
                  g.normal(size=n), np.full(n, 0.5)], axis=1).astype(np.float32)
    return dict(z=z, y=y, names=NAMES, seed=np.array(seed))


def test_fit_recovers_exact_linear_map():
    g = np.random.default_rng(1)
    z = g.normal(size=(500, 6))
    w = g.normal(size=(7, 3))
    y = np.hstack([z, np.ones((500, 1))]) @ w
    assert np.allclose(ZP.fit_probe(z, y), w, atol=1e-10)
    assert ZP.r2(w, z, y) == pytest.approx([1.0, 1.0, 1.0])


def test_probe_r2_and_gate_pass():
    res = ZP.probe(synthetic(9101), synthetic(9201))
    t = res["targets"]
    assert t["payload_mass"]["r2_test"] > 0.99
    assert 0.75 < t["friction"]["r2_test"] < 0.85                  # signal var 4 x noise var: R² = 0.8
    assert abs(t["noise"]["r2_test"]) < 0.05 and t["noise"]["r2_fit"] > t["noise"]["r2_test"]   # no held-out gain
    assert t["constant"]["r2_test"] is None
    assert res["n_fit"] == res["n_test"] == 4000 and res["seeds"] == dict(fit=9101, test=9201)
    assert res["gate"]["targets"] == ["payload_mass", "friction"]
    assert res["status"] == "passed"


def test_probe_gate_fails_when_friction_not_decodable():
    res = ZP.probe(synthetic(9101, friction_signal=0.3), synthetic(9201, friction_signal=0.3))
    assert res["gate"]["r2"]["payload_mass"] > 0.99 and res["gate"]["r2"]["friction"] < 0.5
    assert res["status"] == "failed"


def test_probe_r2_is_invariant_to_affine_target_scaling():
    """Targets are the scaled privileged slices; R² equals that of the raw parameter."""
    fit, test = synthetic(9101), synthetic(9201)
    scaled = [dict(d, y=d["y"] * np.float32(0.6) + np.float32(0.9)) for d in (fit, test)]
    a, b = ZP.probe(fit, test)["targets"], ZP.probe(*scaled)["targets"]
    for name in ("payload_mass", "friction", "noise"):
        assert a[name]["r2_test"] == pytest.approx(b[name]["r2_test"], abs=1e-5)


def test_probe_rejects_same_seed_and_name_mismatch():
    with pytest.raises(ValueError, match="same seed"):
        ZP.probe(synthetic(9101), synthetic(9101))
    other = dict(synthetic(9201), names=NAMES[::-1])
    with pytest.raises(ValueError, match="target names"):
        ZP.probe(synthetic(9101), other)


def test_sample_mask_skips_50_then_every_10():
    k = np.arange(0, 131)
    assert k[ZP.sample_mask(k, 50, 10)].tolist() == [50, 60, 70, 80, 90, 100, 110, 120, 130]


def test_target_names_follow_privileged_layout():
    layout = (("payload_mass", 1), ("friction", 1), ("base_mass_scale", 1), ("base_com_offset", 3),
              ("link_mass_scales", 2), ("motor_strength", 2), ("latency", 1), ("wheel_forces", 12), ("tcp_twist", 6))
    assert ZP.target_names(layout, ("a", "b"), ("j1", "j2")) == [
        "payload_mass", "friction", "base_mass_scale", "base_com_offset/0", "base_com_offset/1", "base_com_offset/2",
        "link_mass_scales/a", "link_mass_scales/b", "motor_strength/j1", "motor_strength/j2", "latency"]


def test_fit_mode_round_trip_through_npz(tmp_path, monkeypatch):
    for name, seed in (("fit", 9101), ("test", 9201)):
        d = synthetic(seed, friction_signal=3.0)
        np.savez(tmp_path / f"{name}.npz", **d)
    monkeypatch.setattr("sys.argv", ["wp1_z_probe.py", "fit", "--fit", str(tmp_path / "fit.npz"),
                                     "--test", str(tmp_path / "test.npz"), "--out", str(tmp_path / "out")])
    ZP.main()                                                 # passes: no SystemExit
    import json
    res = json.loads((tmp_path / "out/z_probe.json").read_text())
    assert res["status"] == "passed" and res["gate"]["r2"]["friction"] > 0.85
