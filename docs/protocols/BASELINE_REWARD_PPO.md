# Suite Baseline — Reward and PPO Configuration

Target path in repo: `docs/protocols/BASELINE_REWARD_PPO.md`
Version: **v0.9 (draft)**. It becomes 1.0 when B-1 to B-5 (§7) pass and the tuning parameters (§5) are frozen.
Release: ships in `benchmark-suite-v1.2`.

## 1. Purpose and scope

The suite currently has no reward: `StandingEnvCfg` sets `rewards = {}` and no preset registers a PPO runner. This document defines **one reward and one PPO configuration**. They are shared **unchanged** by all training presets: `train-t1`, `train-t1t2`, `train-t3`, `train-t4s` and `train-t4`. The presets differ only in commands, goal sampling and payload.

**Source:** the Reward Fusion Module (RFM) of Jiang et al., *Learning Whole-Body Loco-Manipulation for Omni-Directional Task Space Pose Tracking with a Wheeled-Quadrupedal-Manipulator*, RA-L 2024 ("LimX W1"). The WP1 target (≤ 5 cm, ≤ 0.1 rad) comes from this paper, and the platform is the closest to ours: a wheeled quadruped with a 6-DoF arm and direct 6D EE tracking.

The older reaching/RFM configurations in the repo belong to different tasks. You may read them for implementation ideas. **Do not import their weights or σ values.** Every number used must come from this document.

## 2. What we take from RFM and what we change

| RFM element (paper) | Decision | Reason |
|---|---|---|
| Reward prioritization: r = r_ep + r_ep·r_eo (eq. 3) | **Adopt** | Orientation only counts once position is good; no weight tuning |
| Regularization gate: r_reg + r_reg·(…) (eq. 5) | **Adopt** | Tracking reward only counts when the motion is regular |
| Base-velocity extension: + r_reg^loco·r_bv (eq. 6) | **Adopt** | Our T3/T4 presets have a separate velocity command |
| Micro enhancement r* = r + r^M (eq. 7) | **Adopt** | Sharpens the gradient near zero error |
| Potential-based term r_pb | **Adopt, defined here** | The paper lists it but does not define Φ (§3.4) |
| All-contact term r_ac | **Adopt, gated to standing** | RFM uses it only in the manipulation phase. Our robot may step while moving (T3 open item 12) |
| Cumulative error penalty r_cb (eq. 8) | **Not in v1** | It makes the reward depend on history, and the paper says e_cb must then be given to the critic. That would break "actor and critic get the same observation". Kept behind a switch for later ablation |
| Loco-mani fusion D(ε_ref), r_dw, static-arm r_sa | **Do not adopt** | In RFM the base drives to a far EE goal. In our suite the target frame F_T moves with the base and the velocity is commanded directly, so there is no locomotion phase to fuse |
| Basic rewards (Table II) | **Adopt with the paper's weights**; collision term dropped | Our contacts already terminate the episode (F1–F3, S1–S4). Losing the alive bonus is the penalty |
| Teacher–student with privileged estimator | **Do not adopt** | Actor and critic both use the shared 95-d observation. Teacher–student is a WP5 sim-to-real option |
| PPO + SAC, decaying entropy, curricula | **Do not adopt** | We use plain rsl_rl PPO (§6). rsl_rl has no entropy schedule |

## 3. Reward definition

### 3.1 Notation

- d_p = ‖p* − p‖ in m, measured at the TCP. d_θ = geodesic angle between R* and R in rad. These are the **same error functions as the evaluation metrics**.

  Note: RFM uses ‖log(R*Rᵀ)‖_F = √2·angle. We use the angle itself and choose σ_o for it.
- ω_xy = base roll and pitch rate (body frame). v_z = base vertical velocity.
- c = (c_x, c_y, c_ω) = velocity command. v_xy and ω_z are measured in the **heading frame**, the same as e_vx, e_vy and e_ω.
- All values are computed per environment, at the 50 Hz policy step.

### 3.2 Tracking terms

```
r_ep  = exp(−d_p / σ_p)
r_eo  = exp(−d_θ / σ_o)
r*_ep = r_ep + r_ep^M
r*_eo = r_eo + r_eo^M
```

### 3.3 Regularization and velocity

```
r_reg = exp( −( ‖ω_xy‖²/s_ω + v_z²/s_v + n_lim/s_l ) )
n_lim = Σ over the 18 non-wheel joints of max(0, q − q_hi_soft) + max(0, q_lo_soft − q)
        soft limits = 95 % of the joint range around its centre
r_bv  = ½ · [ exp(−‖c_xy − v_xy‖²/σ_v) + exp(−(c_ω − ω_z)²/σ_v) ]
```

- RFM leaves "regularization" user-defined. We use **one** r_reg for both the manipulation and the locomotion gate.
- It does **not** penalize base height or pitch, because the base must bend to help the arm (RFM §IV-A).
- r_bv is active in **all** presets. In the standing presets the command is 0, so r_bv rewards standing still. This complements termination D.

### 3.4 Potential-based term

```
ε(s; g) = d_p(s; g)/0.05 + d_θ(s; g)/0.1          # normalized by the WP1 target; ε = 2 exactly at the target boundary
Φ(s; g) = −ε(s; g)
r_pb,t  = Φ(s_{t+1}; g_{t+1}) − Φ(s_t; g_{t+1})  # shaping discount = 1; both use the goal active at t+1
```

Both potentials use the same goal, so the goal moving forward along its interpolation is **not** rewarded or penalized. Store the previous TCP pose to compute Φ(s_t; g_{t+1}). At episode reset, r_pb = 0.

The shaping discount is 1, independently of PPO's discount γ_PPO = 0.99. A stationary TCP therefore receives exactly zero shaping reward, including across a goal advance. Using γ_PPO in this expression would give the stationary reward (1 − γ_PPO)·ε, rewarding large errors. This is **not the strict discounted potential-based form**; policy invariance is only approximate with γ_PPO = 0.99.

### 3.5 All-contact term

```
r_ac = 1 if all 4 wheels are in ground contact (geometric contact classification), else 0
       active only when the velocity command is exactly 0
```

### 3.6 Total reward

```
r_t = r_reg·(1 + r*_ep + r_ep·r*_eo)        # RFM eq. 5 with eq. 3 and 7
    + r_reg·r_bv                             # RFM eq. 6
    + r_ac·𝟙[c = 0] + r_pb                   # RFM r_mani terms, unweighted as in the paper ("/" in Table II)
    + r_basic
```

| Basic term | Expression | Weight (RFM Table II) |
|---|---|---|
| Action rate | ‖a_t − a_{t−1}‖² | −0.003 |
| Action smoothness | ‖a_t − 2a_{t−1} + a_{t−2}‖² | −0.001 |
| Alive | 1 if not terminated | +2.0 |
| Weighted power | Σ_j Ω_p,j·\|τ_j·q̇_j\|, Ω_p,j = 1/(τ_limit,j·q̇_limit,j) (B-D8) | −3.3·10⁻⁴ |
| Weighted torque | Σ_j Ω_τ,j·τ_j², Ω_τ,j = 1/τ_limit,j² (B-D8) | −4·10⁻⁵ |
| Relative torque rate | Σ_j \|τ_j,t − τ_j,t−1\| / τ_limit,j | −0.1 |
| Termination (not in RFM Table II; B-D9) | 1 at a non-timeout termination, else 0 (`mdp.is_terminated`) | −150 (× dt 0.02 = −3 per termination) |

- The torque terms cover all 22 joints and use the **applied** joint efforts after actuator clipping.
- Implementation field: `robot.data.applied_torque` in action-joint order. Isaac Lab's implicit actuators expose clipped PD **estimates**, not a direct measurement of PhysX drive effort (`ImplicitActuator.compute`). Retain the existing actuators and record this measurement limitation; do not describe these diagnostics as exact solver-measured motor torques.
- τ_limit means the **resolved** effort limits of the composed articulation, not the URDF values. Record them.
- q̇_limit means the **resolved** joint velocity limits (`robot.data.joint_vel_limits`): legs hip/thigh/calf 23/23/14 rad/s, wheels 50 rad/s, arm 3.1415 rad/s (measured 2026-11-26). Both limits must be finite and positive for all 22 joints (hard error otherwise).
- **Implementation:** the nonlinear first three lines of r_t (with r_ac and r_pb) form **one** reward-manager term, `rfm_core`, with weight 1.0. Each basic term is its own manager term. Log every component separately (r_ep, r_eo, r*_ep, r*_eo, r_reg, r_bv, r_ac, r_pb, each basic term) as an episode mean in TensorBoard.
- Isaac Lab multiplies reward terms by dt. Keep that convention. It scales every term equally and does not change the RFM structure.

## 4. Switches (all default off)

| Switch | Meaning |
|---|---|
| `use_cumulative_penalty` | RFM r_cb (eq. 8, clip 20, κ = 1), reset at each new goal segment. Needs e_cb as a critic-only input. **Requires a user decision before it is enabled** |
| `use_fusion` | Reserved. Not implemented |

## 5. Free parameters (initial values; tuned only on `train-t1`)

| Parameter | Initial value | Source |
|---|---|---|
| σ_p | 0.25 m | RFM Fig. 3 |
| σ_o | 0.5 rad | Not given in the paper; our choice |
| M | 10 | Not given in the paper; our choice. With σ_p = 0.25, the enhancement r_ep^M is 0.37 at 2.5 cm and 0.14 at 5 cm |
| s_ω | 1.0 (rad/s)² | Our choice |
| s_v | 0.25 (m/s)² | Our choice |
| s_l | 0.1 rad | Our choice |
| σ_v | 0.25 | Same as the Isaac Lab / RWM velocity tracking |

**Tuning rule:**
- Tuning happens only on `train-t1`.
- Every change gets a decision-log entry (B-x) with the evidence.
- Each tuning run needs the user's approval, because GPU time is shared.
- Once frozen, the same values are used in every preset.

## 6. PPO configuration (rsl_rl)

Use the Isaac Lab Go2 rsl_rl defaults unless stated otherwise:

| Item | Value |
|---|---|
| Actor / critic | MLP [512, 256, 128], ELU, **same input** (the shared 95-d `policy` group) |
| init_noise_std | 1.0 |
| Observation normalization | on (empirical), for actor and critic |
| num_steps_per_env | 24 |
| learning_rate | 1e-3, schedule adaptive, desired_kl 0.01 |
| clip_param | 0.2 |
| entropy_coef | 0.01 (constant) |
| gamma / lam | 0.99 / 0.95 |
| num_learning_epochs / num_mini_batches | 5 / 4 |
| max_grad_norm | 1.0 |
| num_envs | 4096 |
| max_iterations | 3000 (default; overridden from the CLI for smoke runs) |
| save_interval | 100 |

- Register one `SuiteBaselinePPORunnerCfg` as `rsl_rl_cfg_entry_point` for all five training Gym IDs.
- The experiment name is the preset name.

## 7. Acceptance tests

| ID | Test | Pass criterion |
|---|---|---|
| B-1 | Reward unit tests | Hand-computed values for each term match, including micro enhancement, r_ac gating and r_pb across a goal advance (must be 0 when the TCP does not move) |
| B-2 | Component logging | All components from §3.6 appear in TensorBoard with finite values |
| B-3 | Regression | Observations, actions, commands, terminations and state traces of T1, T2 and all presets are **byte-identical** to the v1.1 references. train-t3 uses the new reference frozen after Part A. Rewards are new outputs: freeze a reward reference after B-1 passes |
| B-4 | Ordinary entry point | `train.py --task <Train-T1 ID> --headless` works from a fresh shell with the installed overlay (no sys.path insertion) |
| B-5 | Smoke runs | `train-t1`, `train-t1t2`, `train-t3`: 200 iterations each. No NaN/Inf. Mean episode length over iterations 181–200 ≥ mean over 1–20. **Step-weighted** mean TCP position error d_p (`SuiteReward/d_p_step`) over 181–200 < mean over 1–20 (corrected 2026-11-26; the earlier episode-mean r_ep criterion is confounded with episode length). Step-weighted d_θ reported. Checkpoints saved |

## 8. Decision log (continue in this file)

| ID | Decision |
|---|---|
| B-D1 | Baseline reward = RFM (LimX W1), adapted as in §2. One reward and one PPO config for all training presets |
| B-D2 | r_cb not in v1; switch kept, needs a user decision |
| B-D3 | Fusion, r_dw and r_sa dropped: the target frame moves with the base and velocity is commanded |
| B-D4 | r_ac active only at zero velocity command |
| B-D5 | r_pb = Φ(s_{t+1}; g_{t+1}) − Φ(s_t; g_{t+1}), with Φ = −ε normalized by the WP1 target. Shaping discount = 1, so a stationary TCP receives zero reward even across goal advances (B-1 unchanged). Not the strict discounted potential-based form; policy invariance is only approximate with γ_PPO = 0.99. Researcher decision, 2026-11-26 |
| B-D6 | One r_reg (roll/pitch rate, vertical velocity, soft joint limits) for both gates; no height or pitch penalty |
| B-D7 | PPO = Isaac Lab Go2 rsl_rl defaults; actor and critic share the 95-d input; observation normalization on |
| B-D8 | Ω normalization of weighted power and weighted torque with the resolved limits: Ω_τ,j = 1/τ_limit,j², Ω_p,j = 1/(τ_limit,j·q̇_limit,j); RFM weights unchanged (the RFM table leaves Ω_p, Ω_τ as per-joint weights; v0.9 had set them to 1). Reason: with Ω = 1 the 200–320 N·m leg limits made the init policy's per-step reward −0.506 (torque −0.378, power −0.109), so PPO learned to end episodes (§9, B-5 diagnosis). Researcher decision, 2026-11-26 |
| B-D10 | PPO `init_noise_std` = 0.25 (was 1.0); entropy coefficient unchanged. Action scale (verified in code, `StandingAction`): legs and arm 1 rad per unit (nominal + a, clamped to the 90 % soft limits), wheels 10 rad/s per unit. Exploration 1σ: legs/arm 0.25 rad, wheels 2.5 rad/s, matching Isaac Lab Go2's joint-space exploration (scale 0.25 rad × std 1.0). Note: with leg stiffness 800 N·m/rad, 0.25 rad corresponds to 200 N·m (hip/thigh effort limit). Researcher decision, 2026-11-26 |
| B-D11 | PPO `entropy_coef` = 0.0 (was 0.01); std 0.25 (B-D10) and B-D8/B-D9 unchanged. Reason: in the third B-5 run the policy std grew 0.25 → 0.66 without converging. Researcher decision, 2026-11-26 |
| B-D12 | B-5 closed as **pipeline verified** (researcher decision, 2026-11-26): it caught the reward-scale problem (B-D8/B-D9); the remaining train-t1/train-t1t2 episode-length failure (standing drift D dominant) is a learning question, not a pipeline fault. B-5 is not counted as passed for those two presets |
| B-D9 | Non-timeout termination penalty P = 3 per termination: `is_terminated` term, weight −150 with dt = 0.02; time-outs excluded. `init_noise_std` stays 1.0. Researcher decision, 2026-11-26 |
| B-D13 | **Nominal baseline v0.9 frozen** (researcher decision, 2026-11-27): §3 reward with σ_p 0.25, σ_o 0.5, M 10, other §5 values unchanged; O1 = B-D8 (Ω-normalized power/torque), O3 = B-D9 (termination penalty −150); PPO §6 with init_noise_std 0.25 (B-D10) and entropy_coef 0.0 (B-D11). Reference checkpoint `diag-wp1-train-t1-3000-20261126T212025Z-aab6eeb6/…/model_2999.pt`. σ_o = 1.0 and entropy_coef = 0.005 tested and rejected (WP1 sweep, §9). Accuracy gap open as P-1 |

## 9. Implementation and verification (2026-11-26)

- Reward math: `walk_reach/baseline_math.py`; simulator histories and logging: `baseline_runtime.py`. One `SuiteRewardsCfg` is assigned only to training presets; T1/T2 evaluation configs stay unchanged.
- The reward manager evaluates the command active during the physics interval, before Isaac Lab advances commands. Reward evaluation does not advance commands or consume their random stream. Both shaping errors use that same active goal.
- Vertical velocity uses the gravity-aligned world/heading z component; roll/pitch angular rates use the body frame. The regularizer's joint-limit threshold is 95 % of the hard range, independently of the existing 90 % action clamp.
- All-contact classification combines the existing 1 N force threshold with the existing 1 cm terrain classification band, using physical wheel-collider support heights on the GPU. Wheel meshes retain the protocol's recorded collider-hull approximation.
- Component TensorBoard tags use `SuiteReward/r_ep_star` and `SuiteReward/r_eo_star` for r*_ep and r*_eo. Basic-component tags contain weighted contributions; `rfm_core` and `total` are also logged. All are episode means before the common dt scaling.
- B-1 **passed**, 7 tests: `repos/robot_lab/logs/t3/diag-baseline-b1-20261126T111459Z-4f349585/stdout.log` (0.97 s pytest, 1.7 s container).
- B-1 after B-D8/B-D9 **passed**, 8 tests (hand-computed case adapted to Ω-normalized power/torque and the termination term; new test: every joint at its torque and velocity limit contributes exactly 1, termination flag excludes time-outs, −150·0.02 = −3), plus 27 T3 tests: `diag-baseline-b1-v2-20261126T192909Z-ae78cb3d` (35 passed).
- B-2: 16 finite component tags written from actual reset logs in the trace diagnostic. B-3: 8 envs × 1200 zero-action steps for train-t1/train-t1t2/train-t3 matched the applicable references except new rewards; reward references frozen in artifacts_manifest.json. Evidence: `diag-baseline-b2-b3-train-t1-20261126T111630Z-1b265de7`, `diag-baseline-b3-train-t1t2-20261126T111720Z-2c779677`, `diag-baseline-b3-train-t3-20261126T111758Z-a52ee07c`. These precede the later S3 optimization; full historical suites and post-optimization B-3 traces remain unrun.
- B-4: ordinary installed train.py completed one iteration at 64 envs and saved model_0.pt (`diag-baseline-b4-ordinary-20261126T111848Z-b1e1188e`). Two 4096-env preflights were stopped before their first iteration completed. A subsequent logging-schema fix ensures initial reset dictionaries contain component tags; its ordinary PPO logging check is pending.
- The researcher subsequently lifted the performance gate for B-5. After the full-step profile and trace-equivalent immutable sensor-name cache (T3 protocol §11.4), all three ordinary 4096-env smokes completed. **B-5 failed**, as detailed below. No reward/PPO tuning was performed.

### B-5 results (2026-11-26; stop gate)

One tmux session (`suite-v12-b5-smokes`) ran train-t1, train-t1t2, then train-t3, each in a separate process/container using ordinary installed `train.py --headless --num_envs 4096 --max_iterations 200`. All training processes exited 0. The checker exited 1 intentionally because the numeric episode-length criterion failed, not because report generation failed. No missing iterations, no nonfinite scalar tags; the latest checkpoint of each run contains finite tensors. Each run collected 19660800 simulator environment steps (24 × 4096 × 200); no imagined samples.

Means compare iterations 1–20 → 181–200:

| Preset | Episode length, steps | r_ep | Total episode reward | Total env-steps/s (incl. PPO) | Training compute wall, s | B-5 |
|---|---|---|---|---|---|---|
| train-t1 | 5.2375 → 2.0435 | 0.501985 → 0.532918 | −2.67550 → −0.48509 | 60736 → 48654 | 420.02 | **Fail: length decreased** |
| train-t1t2 | 5.1225 → 2.0480 | 0.510554 → 0.541414 | −2.60624 → −0.49534 | 60038 → 51216 | 371.54 | **Fail: length decreased** |
| train-t3 | 5.2235 → 2.0380 | 0.514131 → 0.544847 | −2.66448 → −0.44866 | 53825 → 47849 | 408.15 | **Fail: length decreased** |

Container wall times including simulator startup/shutdown: train-t1 445.6 s, train-t1t2 396.9 s, train-t3 433.2 s. Collection-only env-steps/s means: train-t1 64009 → 50759; train-t1t2 63179 → 53490; train-t3 56346 → 49775. Throughput decreased rather than rising. These results do not establish why episodes shortened; no diagnosis or tuning is implied. The curves include the three required metrics plus total/collection throughput, and the CSV has all 200 iterations with collection/learning times.

Evidence under `repos/robot_lab/logs/t3/`:

| Preset | Training directory | JSON, CSV and PNG report directory |
|---|---|---|
| train-t1 | `diag-b5-train-t1-20261126T134833Z-4ccdbf7d` | `diag-b5-report-train-t1-20261126T135559Z-8dc75bda/artifacts/` |
| train-t1t2 | `diag-b5-train-t1t2-20261126T135602Z-b0be1c21` | `diag-b5-report-train-t1t2-20261126T140239Z-f1c4c66e/artifacts/` |
| train-t3 | `diag-b5-train-t3-20261126T140242Z-0b917691` | `diag-b5-report-train-t3-20261126T140955Z-c5b69663/artifacts/` |

Final checkpoints, relative to each training directory:

- train-t1: `logs/rsl_rl/train-t1/2026-11-26_13-48-39/model_199.pt`.
- train-t1t2: `logs/rsl_rl/train-t1t2/2026-11-26_13-56-08/model_199.pt`.
- train-t3: `logs/rsl_rl/train-t3/2026-11-26_14-02-48/model_199.pt`.

Earlier model_0.pt/model_100.pt checkpoints, TensorBoard events and resolved env/agent YAML configs are preserved alongside them; artifact hashes are recorded in artifacts_manifest.json. Stop as instructed: no baseline promotion to v1.0, tuning, payload implementation, or long training. The suite remains work in progress.

### B-5 failure diagnosis (2026-11-26, v0.9 reward with Ω = 1)

Probe `evaluation/diagnostics/suite_termination_probe.py`, train-t1, 4096 envs, 200 steps, no learning, each case its own process: zero actions `diag-termprobe3-zero-20261126T183739Z-9abfc380`, init policy (SuiteBaselinePPORunnerCfg actor at seed 42, std 1.0, normalizers frozen) `diag-termprobe3-policy-20261126T183808Z-4bd39e94` (reproduced exactly by `diag-termprobe2-*`).

Early termination is not a reset or debounce bug:

| | Zero actions | Init policy |
|---|---|---|
| Episodes ended in 200 steps | 0 | 68830 (mean 11.5 steps; B-5 iteration 0: 12.9) |
| Contact (F1/S4/S2 sensor) | 0 | 63193 (91.8 %); geometric sample of 1586: S4 86 %, S3 12 %, F1 7 %, F2 3.5 % |
| S3 / F2 / F3 / D / arm sensor | 0 | 8406 / 2300 (all ≥ step 8) / 0 / 1538 (≥ step 12) / 73 |
| Base height k = 0 … 5 | 0.604 → 0.588 m | min 0.474 m (never < 0.274 m) |
| Base tilt k = 5 | ≤ 0.04 rad | > 1.0 rad in 0.13 % |

With std 1.0 the actions average |a| ≈ 0.82 rad on every joint; leg/trunk self-contact (S4, immediate) ends episodes at steps 3–10. PPO then shortened episodes to ~2 steps (B-5 iteration 10: 3.5; 199: 2.06; body_contact = 1.00). The "5.2" mean of iterations 1–20 is the average during that collapse.

Per-step reward contributions after weights and dt (B-5 TensorBoard, episode-weighted; gated split = product of means, approximate):

| Component | t1 iter 1–20 | t1 iter 181–200 | t1t2 1–20 / 181–200 | t3 1–20 / 181–200 |
|---|---:|---:|---:|---:|
| r_reg·(1 + r*_ep + r_ep·r*_eo) + r_reg·r_bv (exact sum) | +0.00056 | 0.00000 | +0.00057 / 0 | +0.00056 / 0 |
| r_ac | +0.00010 | 0 | +0.00010 / 0 | +0.00002 / 0 |
| r_pb | −0.02956 | −0.03327 | −0.02806 / −0.03280 | −0.02731 / −0.03230 |
| rfm_core | −0.02890 | −0.03327 | −0.02738 / −0.03280 | −0.02673 / −0.03230 |
| alive | +0.02957 | +0.02029 | +0.02954 / +0.02030 | +0.02960 / +0.02025 |
| action rate / smoothness | −0.00235 / −0.00195 | −0.00276 / −0.00184 | −0.00236 / −0.00196 ; −0.00291 / −0.00196 | −0.00237 / −0.00197 ; −0.00260 / −0.00169 |
| weighted power (Ω = 1) | −0.10615 | −0.06013 | −0.10627 / −0.06119 | −0.10633 / −0.05596 |
| weighted torque (Ω = 1) | −0.37366 | −0.13652 | −0.37371 / −0.13982 | −0.37396 / −0.12468 |
| relative torque rate | −0.03618 | −0.02377 | −0.03620 / −0.02362 | −0.03622 / −0.02254 |
| **total** | **−0.51963** | −0.23800 | −0.51833 / −0.24199 | −0.51798 / −0.21951 |

Applied torque (|τ| mean over env-steps) vs. resolved limit:

| Group | τ_limit (N·m) | Init policy | ≥ 95 % of limit | Zero actions |
|---|---|---|---|---|
| Legs hip/thigh/calf | 200 / 200 / 320 | 157–159 / 168–170 / 203–207 (PD demand 318–577) | 59 % | 9–11 / 13–15 / 49–61 |
| Wheels | 20 | 5.4 | 20 % | 2.2 |
| Arm 1–6 | 30 / 60 / 30 / 30 / 30 / 30 | 25 / 45 / 26 / 23 / 24 / 23 | 66 % | 0.1 / 2.2 / 9.0 / 2.7 / 0.1 / 0.1 |

Per-step totals: init policy −0.506 vs. zero action (standing) +0.092. A terminal state worth 0 beats a stream of negative steps; this, not the termination set, caused the shortening.

After B-D8/B-D9 (`diag-termprobe-v2-policy-20261126T193040Z-84898964`, `diag-termprobe-v2-zero-20261126T193150Z-e99bf58e`; same seeds and episodes): init policy −0.018 per step before the penalty (torque −1·10⁻⁵, power −5·10⁻⁵; relative torque rate −0.037 is now the largest penalty, about equal to alive +0.037), and **−0.270 per step including the amortized termination penalty** (0.084 terminations per env-step × −3 = −0.252). Zero action (standing): +0.104 per step, no terminations.

### B-5 rerun after B-D8/B-D9 (2026-11-26; stop gate)

tmux `suite-b5-v2`, same runner (`evaluation/diagnostics/run_suite_b5.py`), ordinary `train.py --headless --num_envs 4096 --max_iterations 200`, `init_noise_std` 1.0. All training processes exited 0; no nonfinite tags or missing iterations; final checkpoints finite. Checker exit 1 = criteria failed. **B-5 failed: tracking criterion (mean r_ep 181–200 > 1–20) failed in all three; episode length passed.**

| Preset | Episode length | r_ep | Total episode reward | Total env-steps/s | Training dir / report dir (`logs/t3/`) |
|---|---|---|---|---|---|
| train-t1 | 24.92 → 47.49 | 0.3942 → 0.3629 | −3.194 → −1.543 | 71915 → 70341 | `diag-b5-train-t1-20261126T193238Z-2e90ad54` / `diag-b5-report-train-t1-20261126T193732Z-15fe39ca` |
| train-t1t2 | 25.39 → 45.59 | 0.3971 → 0.2282 | −3.185 → −1.487 | 73031 → 65608 | `diag-b5-train-t1t2-20261126T193735Z-89789e38` / `diag-b5-report-train-t1t2-20261126T194224Z-350a5c87` |
| train-t3 | 33.55 → 313.31 | 0.3805 → 0.2273 | −3.225 → +1.716 | 64405 → 69690 | `diag-b5-train-t3-20261126T194227Z-c2ff4900` / `diag-b5-report-train-t3-20261126T194736Z-f0b0870c` |

Logged observations (not a diagnosis): r_reg stays ≈ 0.01–0.02, so the gated tracking terms remain off; policy noise std rises 1.0 → 1.43; r_pb becomes the largest positive core term; the dominant termination in train-t1/train-t1t2 shifts from contact to standing drift D (≈ 0.82 of terminations at 181–200). Mean TCP position error falls in train-t1 (0.56 → 0.34 m) while episode-mean r_ep falls; r_ep is an episode mean and is confounded with episode length. No further change made.

### Changes for the third B-5 run (2026-11-26)

- B-D10 (std 0.25) and the corrected B-5 tracking criterion (step-weighted d_p). New diagnostic tags (not reward terms): `SuiteReward/d_p`, `d_theta`, `reg_omega` (‖ω_xy‖²/s_ω), `reg_vz` (v_z²/s_v), `reg_lim` (n_lim/s_l) as episode means, and `SuiteReward/d_p_step`, `d_theta_step`, step-weighted: sums over all env-steps since the previous reset call, published once per step with resets (the value before the first step is 0).
- Existing B-5 logs re-evaluated with the corrected criterion (`diag-b5-recheck-*`): **not evaluable**: neither run logged step-weighted d_p, and episode means cannot be re-weighted by step. Episode length: second run passes, first run fails. Proxy only (terminal-step d_p, `Metrics/tcp_target/position_error`, episode-weighted): second run train-t1 0.564 → 0.345 m, train-t1t2 0.543 → 0.434, train-t3 0.584 → 0.511; first run 0.424 → 0.171, 0.412 → 0.164, 0.402 → 0.153 (2-step episodes that end near the reset pose).
- Termination probe, init policy std 0.25 (`diag-termprobe-std025-policy-20261126T203017Z-b04c7aa4`, train-t1, 4096 envs × 200 steps): 13726 episodes ended (mean length 50.2), 0.0168 terminations per env-step: D 0.0123, contact (F1/S4/S2) 0.0035, S3 0.0016, F2 0.0005, arm sensor 1·10⁻⁶; F3 0. Geometric sample of 1548: D 1049, S4 336, S3 145, F1 84, F2 41. Mean r_reg 0.0755; mean exponent terms ‖ω_xy‖²/s_ω 10.56, v_z²/s_v 0.582, n_lim/s_l 1·10⁻⁵. Per step × dt: total −0.0366 including the amortized termination penalty (−0.0503), +0.0137 without it; relative torque rate −0.0265; alive +0.0393. Applied |τ| means: legs 108 N·m (20 % of joint-steps ≥ 95 % of limit), wheels 6.4 N·m, arm 14.5 N·m.

### B-5 third run (B-D8, B-D9, B-D10; corrected criterion; 2026-11-26; stop gate)

tmux `suite-b5-v3`, `evaluation/diagnostics/run_suite_b5.py`, ordinary `train.py --headless --num_envs 4096 --max_iterations 200`. All training processes exited 0; no nonfinite tags or missing iterations; final checkpoints finite. **Result: train-t3 passed; train-t1 and train-t1t2 failed the episode-length criterion** (tracking passed in all three). Means over iterations 1–20 → 181–200:

| | train-t1 | train-t1t2 | train-t3 |
|---|---|---|---|
| Episode length | 65.11 → 51.39 (**fail**) | 65.84 → 51.37 (**fail**) | 132.56 → 411.35 (pass) |
| Step-weighted d_p, m | 0.526 → 0.294 (pass) | 0.507 → 0.314 (pass) | 0.591 → 0.422 (pass) |
| Step-weighted d_θ, rad | 1.291 → 1.134 | 0.995 → 0.871 | 1.379 → 1.257 |
| Episode-mean r_ep | 0.355 → 0.420 | 0.373 → 0.407 | 0.296 → 0.278 |
| Total episode reward | −1.868 → −2.262 | −1.832 → −2.465 | −0.751 → +4.636 |
| Policy std | 0.263 → 0.658 | 0.263 → 0.661 | 0.260 → 0.441 |
| r_reg (‖ω_xy‖²/s_ω, v_z²/s_v, n_lim/s_l) | 0.082 (9.67, 0.588, 0.000) → 0.037 (17.56, 1.285, 0.001) | 0.082 (9.68, 0.569, 0.000) → 0.039 (17.26, 1.192, 0.000) | 0.079 (9.87, 0.710, 0.000) → 0.050 (14.50, 1.029, 0.001) |
| Termination shares (D / contact / S3 / F2 / arm / time-out) | 0.814 / 0.040 / 0.015 / 0.009 / 0.000 / 0.009 → 0.893 / 0.091 / 0.028 / 0.001 / 0.002 / 0.000 | 0.811 / 0.041 / 0.012 / 0.008 / 0.001 / 0.010 → 0.911 / 0.074 / 0.023 / 0.000 / 0.001 / 0.000 | 0.230 / 0.225 / 0.228 / 0.197 / 0.004 / 0.042 → 0.653 / 0.138 / 0.124 / 0.004 / 0.004 / 0.111 |
| Total env-steps/s | 78741 → 77035 | 78802 → 78807 | 71373 → 70834 |

Policy std at iterations 0/25/50/100/150/199: train-t1 0.251/0.283/0.325/0.425/0.547/0.686; train-t1t2 0.251/0.284/0.324/0.423/0.549/0.689; train-t3 0.251/0.274/0.292/0.339/0.394/0.453. Episode length at the same iterations: train-t1 20.1/72.4/68.8/61.2/57.2/52.3; train-t1t2 19.9/74.9/66.5/58.5/63.1/50.7; train-t3 19.5/275.6/516.2/405.4/398.0/367.6. Termination shares are Isaac Lab's `Episode_Termination/*` values (multi-label; F3 and invalid_state 0 throughout).

Evidence under `repos/robot_lab/logs/t3/`: training `diag-b5-train-t1-20261126T203113Z-ce07a97c`, `diag-b5-train-t1t2-20261126T203549Z-febd28d0`, `diag-b5-train-t3-20261126T204024Z-d3b34af4`; reports `diag-b5-report-train-t1-20261126T203546Z-af8d82bb`, `diag-b5-report-train-t1t2-20261126T204021Z-ad7fb3e2`, `diag-b5-report-train-t3-20261126T204526Z-f494c1fc`. Checkpoints `logs/rsl_rl/<preset>/<timestamp>/model_199.pt` in each training directory. Stopped; no further change.

### B-5 closure and nominal WP1 long run (2026-11-26)

B-5 is closed as "pipeline verified" (B-D12). Next: nominal baseline (no DR, no teacher), train-t1, 3000 iterations, 4096 envs, `entropy_coef` 0.0 (B-D11), std 0.25, B-D8/B-D9. tmux `wp1-train-t1-3000`, run `repos/robot_lab/logs/t3/diag-wp1-train-t1-3000-20261126T212025Z-aab6eeb6`. Evaluation of the final checkpoint: `evaluation/eval_t1.py --mode evaluate --controller policy --checkpoint <model>.pt` (T1 protocol, own process; new `policy` controller: deterministic actor on all 22 channels from the first step, 95-dim shared observation asserted equal in terms and order to train-t1). Controller check on the third B-5 train-t1 checkpoint, 2 fixed targets (flagged count override): pipeline ran, success 0/1 batch (expected at 200 iterations): `diag-t1eval-smoke-20261126T211959Z-5f8bf550`.

### Nominal WP1 long run: results (2026-11-27; stop gate)

**Training** (verified at runtime): `diag-wp1-train-t1-3000-20261126T212025Z-aab6eeb6`, exit 0, 3000 iterations, wall 3670 s (container), final checkpoint `logs/rsl_rl/train-t1/2026-11-26_21-20-31/model_2999.pt` (also `model_{0,1000,2000}.pt`, every 100). 50-iteration block means: `diag-wp1-t1-summary-20261127T074221Z-390966ea/artifacts/training_summary.{json,csv}` (`evaluation/diagnostics/summarize_training.py`). Selected blocks:

| Iterations | d_p step, m | d_θ step, rad | std | r_reg (ω, v_z, lim) | Ep. length | Shares D / time-out / arm / contact / S3 | env-steps/s |
|---|---|---|---|---|---|---|---|
| 1–50 | 0.464 | 1.422 | 0.237 | 0.104 (7.68, 0.49, 0.000) | 84 | 0.926 / 0.004 / 0.000 / 0.016 / 0.005 | 81 k |
| 251–300 | 0.393 | 1.544 | 0.163 | 0.391 (1.32, 0.17, 0.000) | 397 | 0.967 / 0.032 / 0.001 / 0.001 / 0.000 | 81 k |
| 501–550 | 0.228 | 1.223 | 0.109 | 0.819 (0.19, 0.027, 0.000) | 971 | 0.192 / 0.794 / 0.010 / 0.014 / 0.001 | 79 k |
| 951–1000 | 0.155 | 0.938 | 0.071 | 0.956 (0.034, 0.013, 0.001) | 980 | 0.043 / 0.926 / 0.019 / 0.018 / 0.001 | 80 k |
| 1951–2000 | 0.141 | 0.887 | 0.049 | 0.962 (0.029, 0.014, 0.003) | 974 | 0.091 / 0.879 / 0.023 / 0.011 / 0.002 | 83 k |
| 2951–3000 | 0.134 | 0.904 | 0.039 | 0.959 (0.033, 0.014, 0.003) | 956 | 0.100 / 0.844 / 0.029 / 0.023 / 0.016 | 81 k |

No NaN/Inf. Standing drift D was learned away by about iteration 600 (episode length ≈ the 1000-step limit). Tracking plateaus from about iteration 1000 (d_p 0.155 → 0.134 m; d_θ ≈ 0.88–0.90 rad, slightly rising after 2000). Policy std falls monotonically (entropy 0). After about 2000, D, arm-contact and S3 shares rise slowly. F2/F3/invalid_state stay 0.

**T1 evaluation** (verified at runtime): `diag-wp1-t1eval-3000-20261127T074239Z-81d28282`, `eval_t1.py --mode evaluate --controller policy --checkpoint …/model_2999.pt --seeds 1101,1102,1103 --num-envs 10` (protocol 2.1.0, protocol counts 50 fixed + 10 circles per seed; `--num-envs` is batch parallelism only), exit 0, wall 5061 s, 118 500 physics samples, 0 imagined. Mean ± std over seeds:

| Family | Survival success | Position, m | Orientation (geodesic), rad |
|---|---|---|---|
| Fixed | 0.913 ± 0.042 | steady 0.176 ± 0.030; tracking mean 0.191 ± 0.029 | steady 1.058 ± 0.097; tracking mean 1.122 ± 0.101 |
| Circle | 0.800 ± 0.000 | tracking mean 0.128 ± 0.020 | tracking mean 0.791 ± 0.061 |

Successful fixed targets meeting the thesis accuracy objective (steady mean ≤ 0.05 m / ≤ 0.10 rad): position 5/45, 7/48, 3/44; orientation 0/45, 0/48, 0/44; both **0** in all seeds. Median steady error per seed: 0.123/0.131/0.109 m, 0.84/0.92/0.70 rad. Failures (both families): mainly arm contact (11), plus contact (4) and standing drift (4).

**Result: the target ≤ 5 cm / ≤ 0.1 rad is not met** (by about 3× in position and about 10× in orientation). The policy stands stably (survival above the scripted DLS-IK controller's 0.787/0.733, TASK_T1.md), but orientation is essentially not tracked. Inferred, not tested: tracking plateaued while std collapsed (0.04), so the deficit points to the reward balance between r_ep (orientation term) and r_reg rather than to training length. No tuning was performed. Stopped; next step is the researcher's decision.

### Diagnosis of the nominal WP1 policy (2026-11-27; no training, no reward/PPO change; stop gate)

Tools (new, diagnostic only): `evaluation/diagnostics/t1_error_structure.py` (CPU; per fixed target over the steady window: d_p, d_θ, twist about link06 +x vs swing, soft-limit clamp occupancy, |q − q_sample|, height bands, Spearman correlations with target features), `obs_reward_consistency.py` (train-t1 env, real observation and reward managers), `physx_prim_probe.py`. Same targets in all T1 runs below (targets digests per seed identical; seed 1101 also identical to the 2.1.0 oracle regression run).

**1. Reachability** (verified at runtime). Steady-state means over successful fixed targets, mean ± std over seeds where 3 seeds:

| Controller | Run | Fixed success | Steady d_p, m | Steady d_θ, rad | Circle success | Circle d_p / d_θ | Targets meeting 5 cm and 0.1 rad |
|---|---|---|---|---|---|---|---|
| Oracle (commands the sampled joint configuration), seed 1101 only | `diag-reg-t1-v21-20261124T130420Z-949b131f` (evaluate_1) | 48/50 | 0.093 (median 0.077) | 0.137 (median 0.139) | 8/10 | 0.116 / 0.196 | 7/48 |
| DLS-IK (`--controller ik`), 3 seeds | `diag-t1eval-ik-v21-20261127T133015Z-739d076f` | 0.787 ± 0.031 | 0.157 ± 0.023 (median 0.111) | 0.453 ± 0.075 (median 0.191) | 0.733 ± 0.058 | 0.113 / 0.180 | 5/118 |
| Policy `model_2999.pt`, 3 seeds | `diag-wp1-t1eval-3000-20261127T074239Z-81d28282` | 0.913 ± 0.042 | 0.176 ± 0.030 (median 0.117) | 1.058 ± 0.097 (median 0.846) | 0.800 ± 0.000 | 0.128 / 0.791 | 0/137 |

The targets are kinematically reachable by construction (FK of joint samples inside the 90 % soft limits, clearance-checked; per TASK_T1.md §5.1, sampler code not re-inspected here). Oracle residual is PD sag under gravity: |q − q_sample| joint2 0.084, joint3 0.055, joint4 0.016 rad, joints 1/5/6 ≤ 0.005 rad; no oracle target clamps. A controller that commands the sampled joints exactly therefore does not reach 5 cm / 0.1 rad with arm kp 100 (inferred: a policy can offset its targets against sag, so this is not a bound for a learned policy). The DLS-IK controller settles away from the sampled configuration (median |q − q_sample| 0.08–0.14 rad, mean up to 1.0 rad for joint1, i.e. a different branch or a stall) and clamps at least one arm target on 66/119 targets (majority of the steady window: joint4 31, joint6 24, joint3 14, joint5 11, joint2 5).

Policy soft-limit clamp (applied arm target within 1e-4 rad of the 90 % soft bound, `StandingAction` clamp `standing_ee/runtime.py:57-59`): 16/137 fixed targets clamp at least one arm joint, 15 for most of the steady window (joint2 7, joint5 5, joint3 2, joint4 2, joint1/joint6 0). Measured position within 0.02 rad of the soft bound: joint5 5, joint2 3, joint4 1. Clamping is not the main cause for the policy.

**2. Observation vs. reward vs. eval** (verified in code and at runtime, `diag-obs-reward-consistency-20261127T133445Z-12aad38b`).
- Observation (`standing_ee/observations.py`): slices 75–82 `tcp_goal_body` = command = goal TCP pose in B, position + quaternion wxyz (`walk_reach/runtime.py:246-247`, `standing_ee/runtime.py:153-155`: `subtract_frame_transforms(root, goal_w)`); 82–89 measured TCP in B (link06 position + R·[0.171, 0, 0], link06 quaternion; `tcp_pose_w`, `walk_reach/runtime.py:135-138`); 89–95 `tcp_pose_error_body` = goal − TCP position in B and axis-angle of q_goal·q_tcp⁻¹ in B (`observations.py:28-32`, Isaac Lab `axis_angle_from_quat`, which flips q to w ≥ 0).
- Reward d_θ (`baseline_math.py:31-39`): 2·acos(|⟨q, g⟩|), float64, link06 quaternion vs goal quaternion in W. Eval d_θ (`standing_ee/geometry.py:25-29`): `Rotation.from_matrix(R_goalᵀ R_tcp).magnitude()`, TCP = link06 × TCP offset (identity rotation).
- Check: 7 known rotations in B (θ = 0.05 … 3.1 rad, several axes) + one negated goal quaternion, position offset 3.74 cm. Max |‖obs rotvec‖ − θ| 8.4e-7 rad, max |obs rotvec − θa| 6.0e-7; |reward d_θ − θ| 1.2e-7; |eval d_θ − θ| 1.4e-7; |reward d_p − eval d_p| 2.3e-9 m; goal slice equals the command exactly. **Consistent.** Two observation properties (verified, effect not tested): the raw goal/TCP quaternion slices are not sign-canonicalised (the negated case gives the opposite-sign quaternion in obs[78:82] with identical error terms), and the axis-angle error flips direction at θ = π.

**3. Error structure, policy, fixed targets** (verified at runtime, `diag-t1-errstruct-policy-v2-20261127T133434Z-199166f5`, 137 successful targets). Mean (median): d_θ 1.061 (0.846) rad; twist about the tool axis 0.695 (0.416) rad; swing 0.706 (0.573) rad. Twist-dominated (twist > 2·swing) 23, swing-dominated 51. Target rotation from the nominal TCP orientation 2.040 (2.126) rad; the policy rotates the TCP 1.495 (1.489) rad from nominal; median residual/initial ratio 0.47 for d_θ, 0.29 for d_p. The five worst targets (d_θ 2.77–2.98 rad) are near π, four of them twist-dominated. d_θ ≤ 0.5 rad on 27/137, ≤ 0.3 on 6, ≤ 0.1 on 0; d_p ≤ 5 cm on 15.

| Target TCP height band, m | n | d_p, m | d_θ, rad | twist / swing, rad |
|---|---|---|---|---|
| 0.6–0.8 | 8 | 0.400 | 1.678 | 1.309 / 1.028 |
| 0.8–1.0 | 22 | 0.257 | 1.152 | 0.700 / 0.841 |
| 1.0–1.2 | 26 | 0.196 | 0.983 | 0.539 / 0.780 |
| 1.2–2.0 | 80 | 0.124 | 0.980 | 0.659 / 0.611 |

Spearman ρ (all p < 0.03): d_θ vs target rotation from nominal 0.67, vs arm joint distance of the sample from nominal 0.49, vs position distance from nominal 0.48, vs height −0.19; d_p vs position distance from nominal 0.75, vs height −0.45. Error grows with the distance of the target from the nominal pose (and is highest for low targets), not with particular target IDs. Policy |q − q_sample| mean (median), joint1 1.13 (0.96), joint2 0.63 (0.41), joint3 0.51 (0.44), joint4 0.75 (0.59), joint5 0.62 (0.58), joint6 0.96 (0.77) rad (indicative; other IK branches exist).

**4. Reward sensitivity at the final policy's state** (computed from `baseline_math.components`; state = last-50-iteration means d_p 0.134 m, d_θ 0.904 rad, r_reg 0.959; dt 0.02). Steady-state per-step gain in rfm_core: −1 cm d_p → +0.0289 (×dt 5.8e-4 per step, 0.58 per 1000-step episode); −0.1 rad d_θ → +0.0204 (×dt 4.1e-4, 0.41 per episode). Slopes: 2.8 per m vs 0.18 per rad (0.1 rad ≈ 0.7 cm). Reason: orientation enters only as r_reg·r_ep·r_eo* with r_eo = exp(−0.904/0.5) = 0.16 on the flat part of the kernel. At the target state (5 cm / 0.1 rad) the same steps are worth 2.5e-3 and 1.6e-2 per step. Potential term r_pb gives one-off (not per-step) +0.004 (−1 cm) and +0.02 (−0.1 rad) after dt. Penalties at the final policy (weighted, ×dt, per step): torque_rate −3.1e-3, termination −7.5e-4, action_rate −9.9e-6, action_smoothness −8.6e-6, torque −3.4e-6, power −2.2e-6; alive +0.040; rfm_core +0.078; total +0.114. The orientation gain for −0.1 rad is about 13 % of the torque-rate penalty per step.

**5. PhysX "could not find USD prim or prim is not UsdGeomMesh"** (verified at runtime, `diag-physx-prim-probe-20261127T133626Z-fee47d89`). Source: `standing_ee/clearance.py:257`, the clearance model's `request_convex_collision_representation` on the 10 CollisionAPI prims that are Xforms: `{FL,FR,RL,RR}_calf/collisions/*/Scene`, `{FL,FR,RL,RR}_foot/collisions/*/Scene` (convexHull) and `z1/gripperStator|gripperMover/collisions/*/Scene` (convexDecomposition), each with one child `mesh`. One error per query, bracketed by log markers; the query on the child mesh returns `RESULT_ERROR_INVALID_PARSING` without the message. 10 errors per clearance-model build (training: once at start; T1 eval: twice). The simulation uses these colliders: the wheel bodies have no other collider and carry 852.8 N of the 860.9 N robot weight after settling. Effect: none on simulated contacts, contact sensors or the EE frame (link06 pose comes from the articulation; link06 has its own cylinder collider). Only the CPU clearance geometry (T1 target sampler filters, T3 pool certification, self-clearance monitor) uses `approx_hull` for these 10 prims, as already recorded (`approx_hull_colliders`, TASK_T1.md).

Stopped; no change chosen.

Correction (researcher, 2026-11-27): for exp(−d/σ) the slope e^(−d/σ)/σ is maximal at σ = d. At d_θ ≈ 0.9 rad a **wider** σ_o raises the orientation slope (σ_o 1.0: 0.41/rad × r_reg·r_ep, vs 0.33/rad at 0.5 for the bare kernel); a narrower one lowers it. The chat report's remark that narrower σ_o fits item 4 was wrong.

**Open items (recorded, no action now):**
- O-1 Observation: the raw goal and TCP quaternions (obs[75:82], obs[82:89]) are not sign-canonicalised, and the axis-angle error (obs[92:95]) flips direction at θ = π. Candidate fix later; it changes observation values (requires retraining and an observation-version change).
- O-2 Arm PD stiffness 100 N·m/rad gives 9 cm / 0.14 rad gravity sag for exact joint commands (oracle, item 1). Check against the real Z1 controller gains before WP5.

### WP1 comparison sweep (2026-11-27; finished; stop gate)

train-t1, 1000 iterations, 4096 envs, sequential in tmux `wp1-sweep` (`evaluation/diagnostics/run_sweep_t1.sh`). Each variant differs from the current baseline config in one item, set as a Hydra command-line override; code defaults are unchanged and no variant is a default. `agent.save_interval=50` (checkpoint cadence only) for per-joint std.

| Run | Override |
|---|---|
| A | `env.rewards.rfm_core.params.parameters.sigma_o=1.0` (M = 10 unchanged) |
| B | `agent.algorithm.entropy_coef=0.005` (constant) |
| C | A + B |
| Reference | existing 3000-iteration run (`diag-wp1-train-t1-3000-…aab6eeb6`) at iteration 1000 (`model_1000.pt`; checkpoints every 100, no twist/swing tags) |

Override check (verified at runtime, 3-iteration smoke `diag-sweep-smoke-C-20261127T144631Z-ec9142cc`): resolved `params/env.yaml` sigma_o 1.0 (dataclass kept, other fields unchanged), `params/agent.yaml` entropy_coef 0.005 and save_interval 50, Hydra `overrides.yaml` lists the three; episode-mean r_eo 0.40 at d_θ ≈ 1.2 rad (consistent with σ_o 1.0, not 0.5).

New diagnostics (not reward terms; no RNG use): `baseline_math.twist_swing` and step-weighted `SuiteReward/d_twist_step`, `d_swing_step` (twist about the tool axis link06 +x and swing, same convention as `t1_error_structure.py`); `summarize_training.py` reports them and per-joint action std from the checkpoints (legs mean, wheels mean, joint1–joint6). Test `test_twist_swing_split_about_tool_axis`; reward + T3 CPU tests 29 passed (`diag-baseline-b1-v3b-20261127T144428Z-f35050ed`).

Evaluation: T1 protocol 2.1.0, 3 seeds (1101–1103), `--num-envs 10`, one process per checkpoint (A, B, C final `model_999.pt`; reference `model_1000.pt`).

#### Sweep results (verified at runtime; GPU shared with another user's job, researcher-approved, so wall time and steps/s are not comparable)

Runs: A `diag-wp1-sweep-A-sigma-o-1-20261127T144747Z-bc7ae222`, B `diag-wp1-sweep-B-ent-0005-20261127T153435Z-ac9e3700`, C `diag-wp1-sweep-C-both-20261127T161915Z-ca4d6894`; all exit 0. Full 50-iteration tables: `diag-wp1-sweep-summary-{A-sigma-o-1,B-ent-0005,C-both,ref}-*/artifacts/training_summary.csv`. Training, iterations 951–1000 (reference: twist/swing not logged; std per joint from `model_1000.pt`):

| | d_p m | d_θ rad | twist / swing | std all | std j1…j6 | r_reg | ep. length | time-out / standing drift / body / arm |
|---|---|---|---|---|---|---|---|---|
| Ref | 0.155 | 0.938 | – | 0.071 | 0.09 0.09 0.11 0.11 0.11 0.12 | 0.956 | 980 | 0.93 / 0.04 / 0.02 / 0.02 |
| A | 0.157 | 1.227 | 0.84 / 0.80 | 0.070 | 0.09 0.10 0.11 0.10 0.11 0.11 | 0.949 | 989 | 0.95 / 0.05 / 0.00 / 0.00 |
| B | 0.450 | 1.462 | 0.84 / 1.18 | 1.144 | 1.83 1.60 1.71 1.61 1.32 1.53 | 0.023 | 69 | 0.00 / 0.91 / 0.08 / 0.00 |
| C | 0.398 | 1.363 | 0.69 / 1.15 | 1.153 | 1.72 1.62 1.78 1.74 1.41 1.55 | 0.026 | 67 | 0.00 / 0.91 / 0.08 / 0.00 |

- A tracks the reference in d_p, std, r_reg and survival; d_θ stalls at about 1.25 rad from iteration 550 on, while the reference keeps falling (1.18 → 0.94).
- B and C fail the training gate: policy std grows monotonically from 0.26 to 1.15 (arm joints 1.3–1.8), episode length stays at 60–84 steps for all 1000 iterations, and standing drift ends 91 % of episodes. The policies never learn to stand. Inferred cause: with stock rsl_rl 3.1.2 the entropy term −0.005·H over 22 action dimensions outweighs the std gradient from the normalized advantages at this reward scale; not tested further.

T1 evaluation (protocol 2.1.0, seeds 1101–1103, 150 fixed + 30 circle trials; per-target steady errors over surviving fixed targets via `t1_error_structure.py`, `diag-wp1-sweep-errstruct-*`):

| | fixed survival | circle survival | d_p mean / median m | d_θ mean / median rad | twist / swing median rad | ≤ 5 cm | ≤ 0.1 rad | both | circle tracking d_p / d_θ |
|---|---|---|---|---|---|---|---|---|---|
| Ref 1000 | 0.953 ± 0.064 | 1.00 | 0.187 / 0.150 | 1.309 / 1.107 | 0.91 / 0.60 | 11/143 | 1/143 | 1/143 | 0.159 / 1.116 |
| A | 0.987 ± 0.012 | 1.00 | 0.172 / 0.116 | 1.433 / 1.362 | 0.88 / 0.85 | 12/148 | 0/148 | 0/148 | 0.223 / 1.326 |
| B | 0.000 | 0.00 | – | – | – | 0 | 0 | 0 | – |
| C | 0.000 | 0.00 | – | – | – | 0 | 0 | 0 | – |

B and C fail on every trial (B 165/180 standing drift, median at 1.7 s; C 174/180, median 0.9 s). Eval runs `diag-wp1-sweep-t1eval-{ref1000,A-sigma-o-1,B-ent-0005,C-both}-*`. No variant made default; the decision is the researcher's.

### Nominal baseline v0.9: frozen (2026-11-27; B-D13)

The nominal-baseline step (WP1 step 1: no DR, no teacher) is closed. The frozen configuration is the code default on branch `suite-v1.2` at the time of the 3000-iteration run; no value was changed by the sweep.

| Item | Frozen value | Source |
|---|---|---|
| Reward | §3, `rfm_core` + basic terms; σ_p 0.25 m, σ_o 0.5 rad, M 10, s_ω 1.0, s_v 0.25, s_l 0.1, σ_v 0.25; r_cb and fusion off | §5, `baseline_math.BaselineRewardCfg` |
| O1 | Ω-normalized weighted power and torque with resolved limits | B-D8 |
| O3 | Non-timeout termination penalty, weight −150 (−3 per termination) | B-D9 |
| PPO | §6 with init_noise_std 0.25, entropy_coef 0.0; actor and critic share the 95-d `policy` group | B-D10, B-D11, `agents/rsl_rl_ppo_cfg.py` |
| Training | train-t1, 4096 envs, 3000 iterations | `diag-wp1-train-t1-3000-20261126T212025Z-aab6eeb6` |
| Reference checkpoint | `logs/rsl_rl/train-t1/2026-11-26_21-20-31/model_2999.pt` (also `model_1000.pt` for 1000-iteration comparisons) | same run |

**Negative results (keep):** σ_o = 1.0 (A) does not reduce d_θ: it stalls at about 1.25 rad in training vs 0.94 for the reference at 1000 iterations, and the T1 median d_θ is 1.36 vs 1.11 rad. entropy_coef = 0.005 (B, and C = A + B) diverges: std 0.26 → 1.15, the policies never learn to stand, and T1 survival is 0. Neither is a default.

**Open item P-1, accuracy gap (WP1 target not met).** T1 protocol 2.1.0, steady-state means over successful fixed targets (verified at runtime; details in the results and diagnosis sections above):

| Controller | Fixed survival | Steady d_p mean (median), m | Steady d_θ mean (median), rad | Targets meeting 5 cm and 0.1 rad |
|---|---|---|---|---|
| Policy `model_2999.pt`, 3 seeds | 0.913 ± 0.042 | 0.176 (0.117) | 1.058 (0.846) | 0/137 |
| Oracle (sampled joints commanded), seed 1101 | 48/50 | 0.093 (0.077) | 0.137 (0.139) | 7/48 |
| DLS-IK, 3 seeds | 0.787 ± 0.031 | 0.157 (0.111) | 0.453 (0.191) | 5/118 |

Circle family for the policy: survival 0.800, tracking 0.128 m / 0.791 rad. The gap is about 3× in position and 10× in orientation. The oracle shows that even exact joint commands miss the target by gravity sag at arm kp 100 (O-2).

**Open item P-2, DLS-IK Jacobian reference point (recorded 2026-11-30; fix and rerun later).** `evaluation/eval_t1.py:373` (`--controller ik`) multiplies the link06 rows of `root_physx_view.get_jacobians()` with a position error measured at the link06 **origin** (`body_pos_w`). The linear rows of the PhysX Jacobian give the velocity of the link **CoM** (verified at runtime 2026-11-30, WP1 DR-A3: the link-origin reading is 15 % off, the CoM reading exact; `repos/robot_lab/logs/wp1/diag-dr-a3-20261130T144138Z-ac82ce2e`). The controller therefore uses a Jacobian whose linear rows refer to a point offset by link06's CoM offset (lever arm ω × (p_origin − p_CoM) missing). Affected: the DLS-IK rows of P-1 and of the reachability table above (fixed survival 0.787 ± 0.031, steady 0.157 m / 0.453 rad, circle 0.733 / 0.113 m / 0.180 rad, 5/118 targets) and the T1 IK baseline in TASK_T1.md. Inferred, not tested: the controller accumulates steps until the error is zero, so its fixed point does not depend on the Jacobian; the wrong lever arm changes convergence and its interaction with the step / windup clamps, so the numbers may change. Not affected: oracle and policy rows (no Jacobian). Not changed now; `project/fetch_box.py` (separate fetch pipeline) has the same assumption and is out of scope.

**Later candidates (not scheduled; each needs a researcher decision):**
- RFM cumulative penalty r_cb (`use_cumulative_penalty`): needs a precise definition (error measure, clip, κ, reset rule at goal segments) and e_cb as a critic-only input, so it requires an asymmetric critic.
- Goal-quaternion sign canonicalization and the axis-angle flip at π (O-1): changes observation values, so it needs an observation-version change and retraining.
- Arm PD stiffness against the real Z1 controller gains (O-2): to be checked before WP5.
