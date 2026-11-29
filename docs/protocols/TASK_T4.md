# TASK T4 — Payload Carry (development spec + protocol)

Target path in repo: `docs/protocols/TASK_T4.md`. This version **replaces** the untracked draft currently in the repo.
Protocol version: **v0.9.1 (draft)** · Code version: **0.9.0**. Becomes 1.0 / 1.0.0 after the acceptance tests in §11 pass.
Release: ships in `benchmark-suite-v1.2`, together with the T3 v1.2 changes and the suite baseline reward/PPO (`BASELINE_REWARD_PPO.md`).

T3 decision references: preserve the existing D44 (shared T1 observation). The v1.2 decisions are D45 (wheel yaw closure), D46 (moving-height rule), D47 (invalid-goal handling at a command switch), and D48 (evaluation set v6). These replace the D44–D47 labels in the original implementation request; phase order and gates are unchanged.

Changes from v0.9:
- TCP axis corrected (tool axis = link06 +x).
- CoM randomization disabled in v1.
- Feasibility defined as a static screen with segment and home checks.
- Matched-target evaluation; P3c removed.
- Switch cells fully defined.
- DWBC attribution corrected.
- Rewards and PPO now come from the baseline document.

---

## 1. Task definition

From the thesis plan:

| Item | Thesis text |
|---|---|
| Task | T4: carry an unknown payload, 0–2 kg (Z1 Air rating) |
| Metrics | EE error vs. minutes of new data; adaptation time |
| Used in | WP4 (adaptation, with T5), WP5 (hardware with 0, 0.5, 1, 2 kg) |
| Evaluation | EE position/orientation error, falls, base deviation, time to recover accuracy after a payload change |

**T4 in this suite:** the robot tracks the same EE targets (and, when moving, the same base-velocity commands) as T1–T3, while an unknown payload of mass m is attached at the TCP. m is constant within an episode during training. In evaluation it may also change once inside an episode (switch cells, §8.4).

T4 is a **new robust-PPO benchmark informed by DWBC**, not a reproduction of it (§2).

The payload is **domain randomization only**:
- Neither the actor nor the critic observes it.
- It is not written into any dataset.
- This closes suite open item 4 for v1.2.

The WP4 metric "EE error vs. minutes of new data" needs the later adaptation pipeline. The environment only provides payload conditions (random, fixed or switched). Switch recovery (§8.4) measures closed-loop recovery of a fixed policy; it is not adaptation.

---

## 2. Relation to Deep Whole-Body Control (DWBC)

Sources: the CoRL 2022 paper and the public upstream repository `MarkFzp/Deep-Whole-Body-Control`.
- **Inspected upstream commit:** [`8159e4ed8695b2d3f62a40d2ab8d88205ac5021a`](https://github.com/MarkFzp/Deep-Whole-Body-Control/commit/8159e4ed8695b2d3f62a40d2ab8d88205ac5021a), re-inspected 2026-11-26. Statements about upstream code hold only for that revision. The earlier main-branch inspection did not record a commit; this pinned re-inspection supplies its provenance.
- At that commit, [`widowGo1.py`](https://github.com/MarkFzp/Deep-Whole-Body-Control/blob/8159e4ed8695b2d3f62a40d2ab8d88205ac5021a/legged_gym/legged_gym/envs/widowGo1/widowGo1.py) applies `_process_rigid_body_props` during actor creation and adds mass to `wx250s/ee_gripper_link`; [`ppo.py`](https://github.com/MarkFzp/Deep-Whole-Body-Control/blob/8159e4ed8695b2d3f62a40d2ab8d88205ac5021a/rsl_rl/rsl_rl/algorithms/ppo.py) computes an increasing cross-advantage mixing ratio. These support the attribution below, not an equivalence between T4 and DWBC.
- The supplied repo dump lacks `envs/widowGo1/widowGo1.py`. The upstream repository has it.

| Item | DWBC |
|---|---|
| EE payload | Train [0, 0.1] kg, test [0.2, 0.3] kg. Upstream adds gripper mass **when the actor is created** and requests inertia recomputation, so each env keeps one payload for the whole run |
| Base payload, CoM, friction, motor strength | Randomized (train ranges + OOD test ranges in the paper, Table 3) |
| Privileged extrinsics + history adaptation | Regularized Online Adaptation (encoder → 20-d latent, adaptation module from 10 history steps) |
| Advantage mixing | Cross-advantage coefficient β increases **0 → 1** (paper §2.1 and upstream PPO). Interpret schedule arrays only together with the consuming code and resume settings |

| DWBC element | T4 decision | Reason |
|---|---|---|
| OOD payload above the train range | **Adopt** | P4-OOD cell (2.5 kg, sim only) |
| EE payload as mass on the gripper body | **Adopt, adapted** | Composite mass/CoM/inertia computed explicitly (§4.3) |
| Payload scale | **Adapt** | 0–2 kg on Z1 (100 % of rating) instead of 0–0.1 kg on WidowX |
| One payload per env for the whole run | **Do not adopt** | Resampled at every reset; switch cells need runtime changes |
| Privileged extrinsics, adaptation module, advantage mixing | **Do not adopt** | T4 is robust PPO with identical actor/critic inputs |
| Other DR, pushes | **Not in T4** | E-DR (open item 3) and T5 |

---

## 3. Shared interface (unchanged)

- **Action:** 22-d (18 position targets + 4 wheel velocities, scale 10 rad/s, τ_w = K_d(a·s_w − q̇)).
- **Observation:** shared 95-d `policy` group, used by **both** actor and critic.
- **TCP convention (from `standing_ee/protocol.py`):**
  - TCP orientation = link06 orientation;
  - tool axis = link06 **+x**;
  - TCP offset = (0.171, 0, 0) m in link06.
  - All payload coordinates in this document use this TCP frame.
- **Errors and target:** ≤ 5 cm and ≤ 0.1 rad at the TCP.
- **Terminations:** F1–F3, S1–S4 and D, with 5-step debounce and geometric contact classification. Keep the established semantics.
- **Simulation:** dt 0.005, decimation 4, flat ground, friction 1.0, no DR other than the payload, no pushes.
- **Rewards and PPO:** exactly as in `BASELINE_REWARD_PPO.md`, identical to the base presets.
- **Target frame and pools:** F_T and the pinned pools are unchanged.

---

## 4. Payload model

### 4.1 Parameters

| Parameter | v1 value | Notes |
|---|---|---|
| m | P(m = 0) = 0.2; otherwise U[0, 2.0] kg | Sampled at reset |
| c (CoM offset in the TCP frame) | **0** (disabled) | `PayloadCfg.com_box` exists, defaults to zeros, axes in the TCP frame (x = tool axis). It is enabled only after the supervisor confirms the range (Q2). Enabling it requires regenerating the feasibility artifact and the eval sets under new hashes |
| Payload inertia | Solid sphere, r_p = 0.04 m, I_p = 0.4·m·r_p²·𝟙 | Fixed approximation; inertia only, no collider |

- All values live in `PayloadCfg` (proposed modules: `walk_reach/payload_cfg.py` and `walk_reach/payload.py`).
- Payload sampling uses its **own random generator**, so enabling the payload does not change the baseline command/goal random stream.

### 4.2 Attachment

- Attach the payload to **link06**, the TCP parent defined in the source. Resolve the body **by name**.
- Verify its body index in the composed articulation and record it.
- There is no collider and no slip. S1–S4 and the 5 mm clearance check are unaffected.

### 4.3 Composite rigid body

Do not use Isaac Lab's `recompute_inertia` scaling. In link06's body frame B, with p = TCP offset + c:

```
m_new = m_b + m
c_new = (m_b·c_b + m·p) / m_new
I_new = I_b + m_b·S(c_b − c_new) + I_p + m·S(p − c_new)
S(d)  = (dᵀd)·𝟙 − d·dᵀ
```

- Isaac Lab documents the inertia as being about the CoM, expressed in the link actor axes. **Verify and preserve the CoM pose/quaternion convention at the PhysX boundary.**
- Snapshot the nominal (m_b, c_b, I_b) once at startup and always compose from the nominal values.
- m = 0 must restore the nominal values **exactly** (identity path, no float round-trip).

### 4.4 Application

- **Reset:** an `EventTerm(mode="reset")` that is registered **only** when the payload is enabled.
  - Sample m before command/goal selection.
  - Write mass, CoM and inertia through the PhysX view for the resetting env_ids only.
- **Fixed conditions:** `payload.fixed = {m: …}` or a list, from config or CLI, with no code change.
- **Switch hook:** uses the same application function and is called at a given step. It is enabled only by evaluation, never in training (`p_switch = 0`).
- **Physics validation:** the GPU simulation must respond physically to the change (torque response, §11). Read-back alone is not enough.
- **Cost:** measure the setter cost per reset. If train-t4 throughput falls below 90 % of train-t3, report with numbers. **Do not** replace it with an external-wrench approximation on your own.

---

## 5. Observations

No change. Actor and critic use the shared `policy` group, exactly as in the base presets. There is no payload group, no asymmetric critic and no payload annotation in any dataset.

---

## 6. Payload feasibility: a conservative static arm-torque screen

**Purpose:** do not ask the policy to hold postures that the Z1 arm motors cannot hold statically with the episode's payload.

This is a **sampling filter for reference postures**:
- It does **not** claim dynamic or trajectory feasibility, since acceleration torques are ignored.
- It does **not** define the true task boundary, since the policy may reach the same TCP pose with a different base posture.
- State this in the protocol.

**Torque model.** For a reference posture x = (q_arm, Δh, θ):

```
τ(x, m) = τ_arm(x) + m·τ_unit(x)
τ_unit  = J_p(q_arm, p)ᵀ · g_B(θ)          # position Jacobian of the payload point; gravity in the arm-base frame
```

- Use an offline inertial model of the arm, built from the asset with recorded provenance, and an **independent** gravity calculation.
- Cross-check it against the PhysX runtime (A-T4-2). `eval_t2.static_torques` is a useful runtime cross-check, not the implementation.

**Feasibility.**
- A posture is feasible at m if |τ_j(x, m)| ≤ 0.8·τ_max,j for all 6 arm joints.
- τ_max are the **resolved effective effort limits** of the composed articulation, not the URDF values. Record them in the artifact.

**m_max definition.**
- m_max(x) = the largest m ∈ [0, 2.5] such that **every** m' ∈ [0, m] is feasible.
- If x is infeasible already at m = 0, then m_max(x) = −1 (invalid).

**What is checked:**
1. Each stored goal posture, for the T3 train pool, T3 eval pool, T1 targets and T2 targets.
2. The **home/settling posture**. If home has m_max < 2.0, **stop and report**.
3. **Segments:** the joint-space interpolation from the active goal to a candidate goal, at 10 evenly spaced points including both ends (q_arm, Δh and θ interpolated as in the sampler).
   - m_max(segment) = min over the points.
   - Segment checks run at draw time with the **same batched torch implementation** used offline.
   - Evaluation-set builders apply the same check offline.

**Artifact.**
- `walk_reach/data/payload_feasibility.npz` contains goal ids, m_max per goal, home m_max, τ_max, model provenance and the config.
- Pin both the file digest and the array digests in `artifacts_manifest.json`. The binary stays outside git.
- Use a checked loader: hash mismatch → hard error.

**Coverage report.** Report the fraction of goals with m_max ≥ {0.5, 1.0, 1.5, 2.0, 2.5} kg, by mode (M1/M2/M3) and by height band. If coverage at 2.0 kg is below 50 % in any band, **stop and report**; do not shrink the range.

**Sampler (T4 presets).** A goal draw is valid if:
- the existing rules hold (including the T3 v1.2 moving-height rule),
- m_max(goal) ≥ m, and
- m_max(segment) ≥ m.

Draw up to 20 times. On exhaustion, use the **guaranteed-valid fallback** (§6.1). Count rule fire rate per transition and fallbacks; > 1 % fire rate or any exhaustion → report.

### 6.1 Guaranteed-valid fallback (also used by T3 v1.2)

- The current `GoalSampler.draw` keeps the old goal after 20 failed draws. That is **not allowed** anymore when the old goal or its segment is invalid.
- On exhaustion, draw uniformly from a precomputed **eligible set** for the current conditions (mode, moving/standing, payload bin), restricted to goals whose segment from the active goal passes.
- If that is still empty, use a two-segment path through the home posture.
- If the eligible set for any configured condition is empty at load time → **hard error**.
- Keep the existing D43 fallback (missing successors of the drawn mode) as it is; it handles a different case.

---

## 7. Training presets

| Preset | Base | Payload | Gym ID |
|---|---|---|---|
| `train-t4s` | `train-t1t2` | §4.1 | `RobotLab-Isaac-Suite-Train-T4S-Unitree-B2W-Z1-v0` |
| `train-t4` | `train-t3` v1.2 | §4.1 | `RobotLab-Isaac-Suite-Train-T4-Unitree-B2W-Z1-v0` |

- Observations, rewards, terminations, episode length and PPO configuration are identical to the base preset. The only differences are the payload event and the payload terms of the goal filter.
- No payload curriculum. A `curriculum_m_max` switch may exist but stays off and needs user approval.
- **TensorBoard diagnostics** (not a data product):
  - mean and histogram of m;
  - e_pos and e_ori per mass bin [0, 0.5), [0.5, 1), [1, 1.5), [1.5, 2];
  - **arm-only** torque saturation fraction (|τ| ≥ 0.95·τ_max over the 6 arm joints). This is a new metric, separate from the existing saturation metric;
  - feasibility fire rate and fallback count.

---

## 8. Evaluation

### 8.1 Rules

The suite rules apply: own process per evaluation, pinned sets, Wilson CIs, reporting by height band. The T3 v1.2 height rule applies in moving cells (V1–V7, X1–X3): targets with height **z ≥ 0.30 m** only, for S1, S3 and S4. V0 is unchanged.

T3 D48 band allocation (researcher decision, 2026-11-26): moving S3 cells use 32 mid + 32 high episodes; V0 retains 32 low + 32 high. T4 inherits this allocation before applying its matched-payload feasibility restrictions.

Checkpoint inference has to be added to the evaluation scripts. The existing scripted `carry` controller validates target consistency only; it says nothing about learned payload carrying.

### 8.2 T4 evaluation set v1 (`t4_eval_set_v1`)

Cells: 8 velocity profiles V0–V7 × 3 scenarios (S1, S3, S4) × payload cells × 64 episodes.

| Payload cell | m [kg] | Target set |
|---|---|---|
| P0, P1, P2, P3 | 0, 0.5, 1.0, 2.0 | **Matched:** one schedule set per (V, S) cell, built from targets and segments feasible at 2.0 kg. The **same** schedules are used for P0–P3 |
| P4-OOD / P0′ | 2.5 / 0 | Matched schedules feasible at 2.5 kg. P0′ is the paired zero-payload reference for P4-OOD. Sim only |

- The unfiltered zero-payload result is the T3 eval v6 result and is reported separately.
- If a (V, S) cell has fewer eligible distinct targets than needed, sample schedules **with replacement** to keep 64 episodes. Report the number of distinct targets per cell.
- Size: 24 (V, S) cells × (4 + 2) payload cells × 64 = 9216 episodes. Report the wall time.
- Pin the hash and make generation deterministic (same seed → same file).

### 8.3 Metrics

- Everything from T3 per payload cell: e_pos, e_ori; e_vx, e_vy, e_ω (heading frame); termination rates by class with Wilson CI; height-band table.
- Arm-only saturation fraction.
- Base deviation in V0.
- **Payload sensitivity:** paired Δe_pos(Pk) = e_pos(Pk) − e_pos(P0) on the same schedules, per cell, with a paired CI. The same for e_ori and the termination rate.

### 8.4 Switch cells

| Item | Definition |
|---|---|
| Cells | Directions 0 → 1.0, 0 → 2.0, 2.0 → 0 × velocity profiles V0, V2 × scenario S4 × 64 episodes = **384 episodes** |
| Switch time | t_s ~ U[3, 6] s from episode start, rounded to the nearest control step. If the env has a settling phase, t_s counts from its end |
| Target | One goal is held from t_s − 1.0 s until the episode ends. The goal and its incoming segment must be feasible at **both** masses |
| Pre-switch check | If e_pos ≤ 5 cm and e_ori ≤ 0.1 rad do not both hold over the 25 steps before t_s, the episode is a **pre-switch failure**. It is counted and excluded from t_rec statistics |
| Recovery time | t_rec = (first step k ≥ t_s at which a 25-step window [k, k+24] satisfies both thresholds) − t_s |
| Censoring | Termination after t_s → censored (termination). Window not reached before the episode end → censored (time-out). Report both counts separately |
| Also report | Peak e_pos after t_s; terminations after t_s by class |

The switch cells do not block training and may be built after the smoke runs.

---

## 9. Fixed payload conditions

The environment accepts fixed payloads from config or CLI with no code change. Evaluation uses this, and WP4 "pseudo-real" conditions can use it later.

Held-out conditions for WP2/WP4 are an open question (Q3). Note that **an interior mass inside the training range 0–2 kg is not held out**. Do not hard-code any held-out split.

---

## 10. Decision log

| ID | Decision |
|---|---|
| D-T4-1 | T4 = T1–T3 tracking under an unobserved payload mass m at the TCP; constant per episode in training |
| D-T4-2 | m: P(0) = 0.2, else U[0, 2] kg. CoM offset c = 0 in v1; `com_box` in the TCP frame (x = tool axis), off until Q2 is answered |
| D-T4-3 | Attached to link06 (resolved by name); no collider; no slip |
| D-T4-4 | Composite mass/CoM/inertia from nominal values; exact nominal restore at m = 0 |
| D-T4-5 | Reset event registered only when enabled; separate RNG; switch hook evaluation-only |
| D-T4-6 | Payload is DR only: no observation group, no asymmetric critic, no dataset annotation. Closes open item 4 |
| D-T4-7 | Feasibility = conservative static arm-torque screen at 0.8·τ_max: goal, segment (10 points) and home; m_max = −1 for nominally infeasible; resolved effort limits |
| D-T4-8 | Guaranteed-valid fallback replaces "keep old goal" when the old goal is invalid |
| D-T4-9 | Presets `train-t4s`, `train-t4`; rewards/PPO from `BASELINE_REWARD_PPO.md`, identical to the base presets |
| D-T4-10 | Eval: matched schedules for P0–P3; P4-OOD paired with P0′; paired deltas; P3c removed |
| D-T4-11 | Switch cells as in §8.4 |
| D-T4-12 | No other DR, no pushes, no curriculum |

---

## 11. Acceptance tests

GPU rules apply: own named tmux session, check that the GPU is free first, logs in `logs/t4/<job>/` (worktree; moved to `repos/robot_lab/logs/t4/` on 2026-11-29), never touch other users' sessions.

| ID | Test | Pass criterion |
|---|---|---|
| A-T4-0 | Pure math | Hand-computed composite body; rotated-frame case; I_new symmetric positive definite; m = 0 identity; analytic Jacobian/gravity vs. finite differences |
| A-T4-1 | Regression, payload disabled | Event absent; no extra RNG draws. T1, T2, train-t1, train-t1t2: byte-identical to the references in a fresh process. train-t3: against the post-Part-A reference |
| A-T4-2 | Static physics | 5 held arm configurations, m ∈ {0, 1, 2} kg. Steady-state Δτ (arm joints) vs. analytic m·τ_unit at the **measured** configuration (avoids PD-sag confounds): error ≤ 3 % or ≤ 0.2 N·m. **Accepted PASS 2026-11-27** (researcher): config 2 error up to 0.142 N·m (0.8 %), due to settling; not rerun |
| A-T4-3 | Per-env independence | 8 envs with 8 different m: each env's torque response matches its own m; untouched envs are unchanged |
| A-T4-4 | Runtime switch | Change at step k on the GPU pipeline: physical Δτ response within 5 steps; setter latency reported; other envs unchanged |
| A-T4-5 | Nominal restore | 1000 resets with random m, then m = 0 (**amended 2026-11-27 and 2026-11-29**, see §14 close-out): nominal path bit-exact; mass and CoM position bit-exact; for **all bodies** the body-frame inertia tensor about the CoM, I = R·diag(d)·Rᵀ (as returned by `get_inertias()`), within rel. error ≤ 1e-6, i.e. max \|ΔI_ij\| ≤ 1e-6 · max(trace I_nominal, 1e-12 kg·m²); no drift over 1000 resets. The CoM principal-axes orientation is reported but not checked: PhysX re-diagonalises every written inertia (all bodies of a written env, see §14), and near-degenerate principal moments make the axes ill-defined |
| A-T4-6 | Throughput | train-t4 and train-t4s at 4096 envs, reset-inclusive, ≥ 90 % of train-t3 / train-t1t2. Report the numbers. **Deferred 2026-11-29** (researcher): checked during the first full DR training on a reserved GPU; does not block T4 |
| A-T4-7 | Zero-action stance | 4096 envs, zero action, m = 2.0 kg, 10 s: no F/S terminations attributable to the payload; base pitch change reported |
| A-T4-8 | Feasibility | Artifact pinned; home check; coverage report; sampler fire/fallback rates; empty-eligible-set error path tested |
| A-T4-9 | Observation layout | Actor and critic: same groups, dimensions, term order and values (at m = 0) as the base presets |
| A-T4-10 | Smoke PPO | train-t4s and train-t4, 200 iterations each, with the criteria of B-5 (`BASELINE_REWARD_PPO.md`), plus: m histogram matches §4.1 (zero atom 0.20 ± 0.02). **Then stop** |

---

## 12. Limitations (keep in the protocol)

- No payload collider or slip; the gripper is not commanded.
- The payload inertia is a fixed sphere approximation.
- CoM offset is disabled in v1.
- Feasibility is a static screen, not a dynamic guarantee.
- 2.5 kg is a simulation-only stress condition above the Z1 rating.
- Switch recovery measures closed-loop recovery of a fixed policy, not adaptation from new data.
- **Open item for WP1 DR (not fixed in T4):** `PayloadEvent.apply()` writes the full PhysX mass/CoM/inertia buffers of each written env, i.e. it rewrites **all bodies** from the snapshot taken at `PayloadEvent.__init__`. If link mass/CoM domain randomization runs at startup, that snapshot must be taken after all startup events (or the buffers read live before each write); otherwise payload resets erase the link DR. The DR acceptance tests must check this (link DR values survive payload resets).

---

## 13. Open questions (supervisor, simple English)

- **Q2.** Is a payload CoM offset needed, and which range (in the TCP frame, x = tool axis)?
- **Q3.** For WP2/WP4, which payload conditions are held out? (A mass inside the 0–2 kg training range is not held out.)
- **Q4.** For IROS: is T4 part of the paper, or only T1/T2?

Answered: the WP1 baseline (`train-t1t2`, source of D1) stays payload-free.

---

## 14. Implementation order and verification status

This records the implementation request with corrected T3 decision numbers. Existing D44 is unchanged; Part A consists of D45–D48. Decisions and specifications are not runtime results.

| Phase | Work | Gate before continuing |
|---|---|---|
| 0 | Install the overlay for ordinary installed-package imports, without sys.path insertion | Fresh-process import check |
| 1 | T3 Part A: D45–D48 and new train-t3 reference | In-env counters reported; eval v6 pinned; T1/T2/train-t1/train-t1t2 regression |
| 2 | Shared baseline reward and SuiteBaselinePPORunnerCfg | B-1 to B-4 pass |
| 3 | train-t1/train-t1t2/train-t3, 200 iterations each | B-5 passes; failure means stop/report, no tuning |
| 4 | Payload math, reset, fixed conditions and switch hook | A-T4-0, A-T4-1, A-T4-5 |
| 5 | Physics checks | A-T4-2, A-T4-3, A-T4-4, A-T4-7; mismatched torque response means stop/report |
| 6 | Feasibility artifact and sampler filter | A-T4-8; stop/report if home m_max < 2 kg or coverage at 2 kg < 50 % in any band |
| 7 | T4 presets, Gym IDs and diagnostics | A-T4-9, A-T4-6 |
| 8 | train-t4s/train-t4, 200 iterations each | A-T4-10; then stop, no long runs |
| 9 | T4 eval v1, switches, inference and paired deltas; may be deferred | Hashes pinned; deterministic regeneration |
| 10 | Suite summary, baseline, artifacts and open-item updates | Researcher review; no agent tag or push |

### Phase 0 result (2026-11-26, verified at runtime)

- Branch: `suite-v1.2`, based on `f6302ae`; no commit/tag/push performed.
- `python3 training/install_overlay.py`: 16 existing links, 32 new links. Subsequent `--check`: 48 installed, 0 missing.
- A fresh Isaac process imported `robot_lab.tasks` normally and resolved the Train-T1, Train-T1T2 and Train-T3 registrations and config classes (4096 envs each). No sys.path insertion, environment creation or physics stepping. This is Phase 0 only, not B-4's training check.
- Evidence: `repos/robot_lab/logs/t3/diag-phase0-import-20261126T101256Z-a2cb07c7/artifacts/import_check.json`, plus `manifest.json`, `stdout.log`, and `host_result.json`. Exit code 0, wall time 7.3 s; image `sha256:b52a521085e561319e84e79e157b8cd8846e1a5089fb946d8e3909f4a6c0f8f4`.
- No B-1–B-5 or A-T4-0–A-T4-10 result is implied by Phase 0 alone. Subsequent status is recorded below.

### Gate status after Phase 3 (2026-11-26)

**Stopped: B-5 failed for all three presets.** All completed 200 iterations at 4096 envs, with finite scalar logs and finite final checkpoints. Mean episode lengths (iterations 1–20 → 181–200): train-t1 5.2375 → 2.0435, train-t1t2 5.1225 → 2.0480, train-t3 5.2235 → 2.0380. Position tracking reward increased in all three. See [baseline verification](BASELINE_REWARD_PPO.md#b-5-results-2026-11-26-stop-gate) for reward/throughput curves, wall times and checkpoint paths. The performance gate was explicitly lifted for these correctness smokes. No tuning or payload work followed.

| Gate | Status | Evidence / limit |
|---|---|---|
| B-1 | Pass | 7 reward tests; `diag-baseline-b1-20261126T111459Z-4f349585` |
| B-2 | Pass for executed logging checks | 16 finite component tags; `diag-baseline-b2-b3-train-t1-20261126T111630Z-1b265de7`; all smoke scalar tags finite |
| B-3 | Partial verification | 8 envs × 1200 zero-action reference traces before S3 optimization; S3 recorded-state equivalence 228672 env-steps; name-cache strict trace 4096 × 24 random-action steps. Full historical suites/post-optimization protected reference traces not rerun; T3 protocol §§11.2–11.4 |
| B-4 | Pass | Ordinary installed train.py completed all three 4096-env, 200-iteration runs; baseline report lists logs |
| B-5 | **Fail** | Episode length decreased in all three; tracking passed, finite logs/checkpoints passed; no tuning |
| A-T4-0 | Not run | Payload math not implemented; blocked by B-5 |
| A-T4-1 | Not run | Payload-zero restoration/regression not implemented; protected baseline checks above are not this test |
| A-T4-2 | Not run | Payload physics gate not reached |
| A-T4-3 | Not run | Payload physics gate not reached |
| A-T4-4 | Not run | Payload physics gate not reached |
| A-T4-5 | Not run | Payload reset/fixed/switch hook not implemented |
| A-T4-6 | Not run | T4 diagnostics gate not reached |
| A-T4-7 | Not run | Payload physics gate not reached |
| A-T4-8 | Not run | No feasibility artifact/home m_max/coverage result |
| A-T4-9 | Not run | T4 presets/registrations not implemented |
| A-T4-10 | Not run | No train-t4s/train-t4 smoke |

Resolved runtime metadata: link06 body index **33**; ordered effort limits FR/FL/RR/RL hip/thigh/calf = [200,200,320] N·m each, four wheels = [20,20,20,20] N·m, arm joints 1–6 = [30,60,30,30,30,30] N·m. All actuator groups are implicit; applied_torque is the clipped actuator estimate, as documented in the baseline protocol. Inspected DWBC upstream commit remains `8159e4ed8695b2d3f62a40d2ab8d88205ac5021a`.

No long-run commands are presented as ready/validated while B-5 is failing. No commit, tag or push performed; branch remains suite-v1.2 work in progress.

### Paused (2026-11-26, researcher instruction)

T4 paused after Phase 4/5 code and checks (A-T4-0 pass; A-T4-5 strict readback fail; A-T4-1/2/3/4/7 results in `logs/t3/diag-t4-*`, not yet reviewed; A-T4-1 must be rerun on final code; feasibility artifact not built). Resume only on instruction.

### T4 close-out step 2 (2026-11-27 – 2026-11-29, worktree `suite-v1.2-t4`, verified at runtime unless marked)

Code at `7b93624` plus this section's script changes; image `isaac-lab:2.3.2` (`sha256:b52a5210…`); logs in `repos/robot_lab/logs/t4/<job>-<stamp>/` (moved there from the worktree's `logs/t4/` on 2026-11-29; untracked worktree tooling in `t4/_wt-tooling/`) (manifest.json, launch.txt, stdout.log, artifacts/). The GPU was shared with another user's process for A-T4-5/8/9 (researcher OK, ≥ 6 GB free VRAM gate); A-T4-6 is deferred.

| Test | Result | Verdict |
|---|---|---|
| A-T4-1 | t1, t2, train-t1, train-t1t2, train-t3: byte-identical to their references, no payload event | Pass |
| A-T4-2 | Accepted by the researcher, not rerun: config 2 error up to 0.142 N·m (0.8 %), due to settling | Pass |
| A-T4-4 | Round 1 failed: 0.41 / 0.32 N·m on the 2 → 0 switch, caused by the check's expected value, not by the physics (see the diagnosis below). Researcher-approved fix: keep u from analytic(pre) in `a4` and `a4diag`. Rerun (`a4-20261129T142437Z-e4321ae9`): 6/6 cases pass, steady error ≤ 2.2e-4 N·m, 90 % response in 8 steps (0 → 2) and 5 steps (2 → 0), untouched envs ≤ 9.6e-4 N·m. `a4diag-20261129T142703Z-ad6bda3e`: criterion error at the end ≤ 8.9e-4 N·m in all 4 cases | Pass (after the check fix) |
| A-T4-5 | Round 1 failed: CoM orientation 9.3e-6 rad > 1e-6 on a non-link06 body. Cause: `apply()` writes full buffers, so all bodies are written, and PhysX re-diagonalizes each inertia. Criterion amended 2026-11-29 (§11): the body-frame inertia tensor is checked for all bodies instead of the CoM angle. Rerun (`a5-20261129T142936Z-2a38968c`): nominal path, mass and CoM position bit-exact; inertia tensor rel. ≤ 1e-6 for all bodies (link06 4.6e-8, degenerate bodies 2.2e-17); no drift over 1000 resets. CoM angle (reported only): max 9.3e-6 rad on FR_thigh / RL_thigh, whose principal moments 0.0623 and 0.0629 kg·m² are nearly equal, so the axes are poorly defined; inertia rel. there 5.6e-8 | Pass (amended criterion) |
| A-T4-6 | Not run; cancelled while waiting for an idle GPU. **Deferred**: checked during the first full DR training on a reserved GPU; does not block T4 | Deferred |
| A-T4-8 | Builds for arm strength k = 1.0 and 0.8 (`--arm-strength`; screen uses 0.8·k·τ_max). Both: no stop gate (home m_max 2.5 / 2.42 kg; coverage at 2.0 kg = 1.0 in every set and band). Both pinned: `payload.py` FEASIBILITY, file and array hashes in `artifacts_manifest.json`; the loader checks the hashes, k and τ_max. Training presets use k = 0.8; nominal eval uses 1.0 (`PayloadCfg` default). Sampler rates (`a8rates-*`, 512 envs, 1500 steps, filter on; train-t4s and train-t4 × k 1.0 / 0.8; about 61–62k transitions each): payload_rejected 0, draw_exhausted 0, fallback_exhaustion 0, fallback_home 0; counts identical for the two k values. Expected: m ≤ 2.0 kg and coverage at 2.0 kg is 1.0, so with v1 settings the filter never fires. Empty-eligible-set error path: CPU test `test_empty_payload_eligible_set_fails_at_load` passes (verified at runtime, CPU) | Pass |
| A-T4-9 | train-t4s vs. train-t1t2 and train-t4 vs. train-t3 at m = 0: byte-identical traces, same group/terms/dims (95); critic shares the `policy` group (verified in code). Run with the filter off (`a9-*`), then rerun with the filter on and the pinned k = 0.8 artifact (`a9f-train-t4s-20261129T161047Z-41f6518c`, `a9f-train-t4-20261129T161314Z-ef5c9e6c`): byte-identical, no array different, missing or new | Pass (filter off and on) |

**A-T4-4 diagnosis** (`payload_physics_checks.py --test a4diag`, 300 + 600 steps; `payload_a4_same_state.py`):
- Reset and the runtime switch share code: `PayloadEvent.switch` calls the same `apply` as the reset event.
- Mass properties are exactly nominal right after the 2 → 0 switch, before any physics step, and stay so (link06 mass/CoM position exact, CoM quaternion 3.7e-7, inertia 2.3e-10).
- No hysteresis: at its own current state, the measured arm torque matches a(q, b) + m·u(q, b) to ≤ 1e-3 N·m before the switch and from about step 200 after it. After 600 steps the 2 → 0 env matches the constant 0 kg env (torque ≤ 1e-4 N·m, arm joints ≤ 1e-6 rad, all joints 5e-5 rad, pitch 4e-6 rad, height 8e-7 m).
- Settling vs. the constant-mass env: 2 → 0 within 0.01 N·m after 103 steps; 0 → 2 after 197 steps.
- Cause of the failure (and of the 2 → 0 / 0 → 2 asymmetry): the check uses u(q_post) for the pre-switch payload term (`a0, _ = analytic(pre)`), so it is off by m_from·(u(q_pre) − u(q_post)). That is 0.41 N·m at joint 2 and 0.32 N·m at joint 4, matching the reported errors; it is zero for m_from = 0. With u(q_pre), the error is ≤ 9e-4 N·m. The same formula is in the `a4` test. Fixed in both tests after the researcher decided on 2026-11-29; see the A-T4-4 row for the rerun.
- t_rec: the arm PD hold (Kp 100, Kd 4, no policy) needs about 100–200 steps (2–4 s) to settle to 0.01 N·m; over the first 50 steps the arm joints stay within about 1e-2 rad of the constant-mass env (25-step window means). The switch adds no lag beyond the physical response.

**Artifacts at merge:** the researcher approved (2026-11-29) copying both pinned feasibility artifacts (k = 1.0 and 0.8) to the shared artifact folder at merge time. Done 2026-11-29: copied to `repos/robot_lab/logs/t3/t4-a8-k1.0-20261129T132733Z-4d196d09/` and `t4-a8-k0.8-20261129T132845Z-ff6cb64b/` (artifacts plus run manifest, launch, stdout); `payload.py` and `artifacts_manifest.json` repointed; file hashes unchanged.
