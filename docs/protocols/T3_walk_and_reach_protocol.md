# T3 Protocol: Move with a Base-Velocity Command While Tracking an End-Effector Target

| Field | Value |
|---|---|
| Task ID | T3 (Benchmark Task Suite, WP1) |
| Document type | Implementation specification for the simulation environment |
| Version | v1.2 specification (decisions D1–D48; implementation and acceptance pending) |
| Status | **Final scientific decisions**; v1.2 implementation in progress. The validated code remains 0.9.0 from `benchmark-suite-v1.1` until the v1.2 gates pass. See `BENCHMARK_SUITE.md`. |
| Date | 2026-11-26 |
| Platform | Unitree B2W + Unitree Z1, Isaac Lab v2.3.2 on Isaac Sim 5.1 |
| Depends on | T1 (6D EE tracking while standing), T2 (low/high reach) |
| Reference protocols | Jiang et al., RA-L 2025 (LimX W1, wheeled quadruped manipulator); Deep Whole-Body Control (Fu et al., CoRL 2022), paper and code; Visual Whole-Body Control (Liu et al., CoRL 2024) |
| Code | `training/robot_lab_overlay/.../manipulation/walk_reach/` (constants in `protocol.py`, candidate `VERSION = "1.2.0"`; gate results recorded below) |

---

## 0. Decision record

These decisions are frozen. D1–D11 answer the questions of the first T3 plan; D12–D25 answer the review of v0.2; D26–D32 answer the review of v0.3. Where a later decision changes an earlier one, the later one applies (marked "superseded").

| ID | Topic | Decision | Section |
|---|---|---|---|
| D1 | Locomotion mode | B2W. The 4 wheel channels of the shared 22-dim action are **wheel velocity targets in T1, T2 and T3**. The forced 0 rad/s in `StandingAction.process_actions` is removed. Scripted oracles in T1/T2 send 0 to the wheels. | 4.1 |
| D2 | EE frame | T2's TCP point (`link06` + 0.171 m along the tool axis) for all tasks. | 3, 5.5 |
| D3 | Orientation of random targets (M1) | Joint-space sampling with forward kinematics (FK), extended with a base pose offset. | 6.2 |
| D4 | Reachability | No 6D grid and no IK bank. Goals are FK samples, reachable by construction. | 6.3 |
| D5 | T2 limits | Superseded by D26 (v0.3: lowest base height 0.274 m, h_fall = 0.224 m). Largest tilt 0.28 rad, θ_fall = 1.0 rad unchanged. | 3, 8.3 |
| D6 | Terminations | One shared termination set for T1, T2 and T3. Arm ground contact and self-collision are safety terminations. T2's 0.30 m rule becomes a standing-drift rule, active only while the velocity command is zero. | 4.3 |
| D7 | Minimum target height | 0.05 m above terrain. Historical moving minimum 0.10 m is superseded by D46's approved 0.30 m rule. | 6.3, 7.3 |
| D8 | Circle scenario | No circle in T3 core. A moving circle is extension T3-C with T1's circle parameters unchanged. | 7.3, 12 |
| D9 | Evaluation reset | Deterministic reset, as in T1/T2. | 7.4 |
| D10 | Domain randomization | E-DR deferred until WP1 defines a DR config. v0.3 evaluates E-nom only. | 7.1 |
| D11 | Primary reference | Jiang et al. for platform, action interface, metrics and failure definition. DeepWBC and VBC for the task structure and command ranges. | 2 |
| D12 | Base posture feasibility | M1 samples (Δh, θ) only from a precomputed **feasibility table**: the posture table of the frozen T2 map (T2 leg IK with the wheel centres fixed + T2 clearance check, every grid posture evaluated). A continuous (Δh, θ) is allowed if the four corner postures of its grid cell are all feasible. Roll is 0. | 3, 6.2 |
| D13 | Collision-checked sample pool | An offline pool of FK samples g = (q_arm, Δh, θ, roll). Every goal is checked for arm self-clearance, arm–body clearance, body–body clearance and ground clearance (margins per D28) and the TCP height check of Sec. 6.3. Every stored segment is checked at all 20 interpolation points. This is a **collision-checked FK pool, not the IK reachability bank excluded by D4**: no IK is solved; each target pose is the FK pose of its sample. | 6.2, 6.3 |
| D14 | One interpolation rule | Every training goal carries g = (q_arm, b). M1: sampled. M2 (T1 rule): the stored joint angles, b = nominal base pose. M3 (T2): the stored posture and arm pose of the voxel; the target pose is the FK pose of that stored posture (not the voxel centre). All training segments interpolate g linearly in joint space. | 6.2 |
| D15 | Evaluation schedule rule | Evaluation scenarios inherit the schedule of their source task; T3 only adds the velocity command. S1 = T1 schedule, S3 = T2 schedule. A10 compares only the first S1 point with T1. | 7.3 |
| D16 | Training transitions | All modes: T_traj ~ U[1, 3] s, hold ~ U[0.5, 2] s, except that 20 % of transitions are steps (T_traj = 0). | 6.2 |
| D17 | M2 content | T1 fixed points only (no circle segments). | 6.2 |
| D18 | Orientation error | Geodesic angle, threshold 0.1 rad, as in T1/T2 (both use the geodesic angle as primary). Jiang et al.'s Frobenius form (√2 × geodesic) is logged as secondary only. | 5.5, 8.1 |
| D19 | D2 scope | T1 observations and commands switch to the TCP frame (new T1 version). | 3, 4 |
| D20 | D6 scope | T1 moves to the shared termination set (new T1 version). T1's current height threshold 0.55 · h_nom ≈ 0.332 m already conflicts with T2's lowest base height 0.274 m. | 4.3 |
| D21 | Termination details | S2 includes arm-to-arm contact. S3 keeps the current T1/T2 scope (all non-wheel colliders). The F1/S2 split only affects the reported reason, not training (both terminate). Test A17 checks a ground-filtered contact sensor; if it does not work, the reason is classified by geometry. | 4.3, 11 |
| D22 | Wheel action scale | s_w = 10 rad/s. A15 is a regression test: with zero wheel action T1/T2 results must be reproduced exactly. | 4.1, 11 |
| D23 | Tests | A6 becomes a CPU kinematic test with synthetic states. A9 uses the extreme postures stored in the T2 map. | 11 |
| D24 | Measurements | Section 10 adds the nominal wheel positions in the body frame. | 10 |
| D25 | Open item "T1 orientation function" | Removed (answered by D18). | 13 |
| D26 | Lowest base height | The frozen map's deepest feasible posture is Δh = −0.28 m, so h_T2_min = 0.604 − 0.28 = **0.324 m**. With the existing rule h_fall = min(0.5 · h_nom, h_T2_min − 0.05) = min(0.302, 0.274) = **0.274 m**. θ_fall stays 1.0 rad. The T2 protocol notes that the map's effective lowering limit is −0.28 m. | 3, 4.3 |
| D27 | M3 height stratification | T2-derived goals are stratified by 0.10 m TCP-height bins within each band (equal count per bin, capped by availability), so the lowest T2 heights are represented (A5). | 6.2 |
| D28 | Inheritance rule (extends D15) | Evaluation scenarios inherit the **schedule, the success rule and the clearance margins** of their source task. S1 primary success = T1's rule; S3 primary success = T2's rule (every scored step within 5 cm, position only); T3's mean position + orientation hold success is secondary. M2 training goals (T1-derived) use T1's clearance margins (5 mm); M1 and M3 keep T2's margins. S1 uses T1's evaluation targets unfiltered except by the moving-cell rules; S3 uses T2's targets with the 0.05 m minimum and the moving-cell rules. | 6.2, 6.3, 7.3, 8.1 |
| D29 | Body box removed | The single AABB B_body is no longer a validity check. Pool goals and segments are checked with the real colliders at their own posture; S1/S3 targets are valid in their source task. No box pre-filter is needed anywhere in v0.4 (a 5-box trunk + legs model at the nominal state is the rule if one is added later). | 3, 6.3 |
| D30 | Pool size | Training pool ≈ 30 000 goals (15 000 M1, 7 500 M2, 7 500 M3), same stratification. | 6.2 |
| D31 | Moving minimum height | Historical 0.10 m moving guard; superseded by D46. Its original binding report remains below (T2 goals start at 0.129 m). | 6.3 |
| D32 | Target-stranding rules | The three online rules of Sec. 6.3 are approved. The training environment logs how often each fires per 1000 transitions. | 6.3 |
| D33 | T1 version for D19/D20 | T1 is bumped once, at the TCP switch (run-order step 4); the shared termination set (D20, step 3, A14) ships in the same new version. The T1 target file states its EE frame explicitly (`ee_frame: tcp`); target poses change by the 0.171 m TCP offset, the generating joint angles do not. The v1c target file stays archived. Step 4 cannot be byte-identical to v1c; regression check per step of every T1 trial: orientation error identical to v1c (the TCP is a rigid translation of link06) and \|e_pos_tcp − e_pos_flange\| ≤ 0.171 · θ_geo + 1e-6. The T1 v2 run becomes the new T1 reference. | 3, 4.3, 11 |
| D34 | Dead-end goals | Goals without a stored successor are excluded at sampling time by a mask (iterated until no goal's successors are all masked); the pool file is not rebuilt. Training pool v4: 51 goals without a stored successor (0.17 %); the iterated mask excludes 52 (40 M1, 12 M2; one more goal whose successors were all dead ends), verified by `t3_sampler_rollout.py`. | 6.2, 6.3 |
| D35 | Moving minimum is a guard | Historical non-binding 0.10 m guard (D31): 0 of 15 000 M1 pool-v4 goals were below it. Superseded by D46; the pools stay unchanged. | 6.3 |
| D36 | Per-height-band reporting | Evaluation outputs include a table per T2 height band (low 0–0.30, mid 0.30–0.80, high 0.80–1.10 m, target height above the terrain) plus an `outside` row (> 1.10 m): e_pos, e_ori and hold success. | 9 |
| D37 | T2 version | T2 is bumped to 1.1.0 for the wheel channel (D22) and the shared termination set (D6). Its A7/A3a results are byte-identical to 1.0.0 (A15, A14). | 4.3 |
| D38 | Evaluation set v5 | S1 is built from the T1 2.0.0 reference target file (`ee_frame: tcp`, SHA-256 `908f0ad6…3c3d`) instead of v1c, so A10 compares against the current T1 reference. The builder accepts only a T1 2.0.0 file. v5 must equal v4 except for float rounding in S1 (every S1 target within 1e-9 in position and quaternion; all other arrays identical). v4 stays listed as superseded. | 7.4, 11 |
| D39 | Body self-contact | New termination ID **S4 "body self-contact"** (class safety): contact > 1 N between trunk/leg bodies (leg–leg, leg–trunk), not with the terrain. S2 is arm contact only (arm–body, arm–arm). Labelling: the net-force sensors do not report contact partners, so at a contact termination each contacting body is classified by geometry (D21); an arm body in self-contact gives S2, and the trunk/leg bodies of that step are attributed to S2 as well; trunk/leg bodies in self-contact with no arm body in self-contact give S4. | 4.3, 8.3, 9.1 |
| D40 | Shared observation layout | T3 uses T2's policy observation unchanged (95 dims, same terms and order) with the 3-dim velocity-goal slot filled by the velocity command; no T3-only dims. The T3 TCP command is named `tcp_target` (as in T2) so T2's observation terms apply unchanged. | 6, 11 |
| D41 | Target consistency (A18) and throughput reporting | A18: at every step the target in the policy observation, the target used by the metrics and the debug marker are the same pose (1e-6), on all cells of V1, V5 and V7. Throughput is reported as env steps/s for T1, T2 and T3 at the same env count, with the time spent in the target generator. | 11 |
| D42 | Training presets | The T3 environment is the single training environment of the suite; the T1 and T2 environments are evaluation-only (T1's per-env Python loops therefore do not matter; T1 code unchanged). Three presets, each a config class with its own gym ID, sharing the action, the 95-dim observation and the termination set: `train-t1` (standing fraction 1.0, goal modes M2 only), `train-t1t2` (standing fraction 1.0, M1 + M2 + M3 with the §6.2 weights), `train-t3` (the full §6.1–6.2 distribution). The standing fraction (`base_velocity.rel_standing_envs`) and the mode weights (`tcp_target.mode_weights`) are config parameters; stored successors of modes with weight 0 are removed before the dead-end mask (D34). | 6, 11 |
| D43 | `train-t1` goals without an M2 successor | Masking the M2-only successor graph (D42) loses 31.5 % of the M2 goals (1 024 masked, 1 338 unreachable from home; 5 138 of 7 500 usable). Instead, `train-t1` keeps the full graph (only the D34 mask) and, when the current goal has no stored successor of the drawn mode, steps (T_traj = 0) to a random unmasked goal of that mode; a step needs no stored segment. Usable M2 goals: 7 488 of 7 500 (the 12 D34-masked). Fallback steps raise the step share of `train-t1` from 20 % to 26.5 % of transitions. Config `tcp_target.fallback_step` (on only in `train-t1`); the other presets are unchanged. **Effective accepted mode mix (M1 / M2 / M3, % of accepted transitions, 4 096 envs × 140 s):** `train-t1` 0 / 100 / 0; `train-t1t2` 52.5 / 24.4 / 23.1; `train-t3` 52.6 / 24.3 / 23.0 (draw weights 50 / 25 / 25; a draw whose mode has no stored successor at the current goal is redrawn). | 6.2, 11 |
| D44 | T1 observation (closes open item 14) | T1 2.1.0 uses the shared 95-dim suite observation (`standing_ee/observations.py`; the same code as T2/T3, velocity slot zero), so policies trained with any preset can be evaluated in the T1 environment without an adapter. Regression: T1 trials byte-identical to 2.0.0; T1 observation = T3 observation for the same state. | 11 |
| D45 | Wheel yaw authority (closes open item 12) | The original developer confirmed that wheel turning is physically possible in this asset; his RL controller did not learn it. This is a controller question, not an environment problem. T3 is final. The scripted open-loop skid test produced no yaw, so policies may learn turning by stepping; retain this sim-to-real limitation for WP5 and distinguish scripted validation from learned turning. No asset or wheel-physics change. | 11, 13 |
| D46 | Moving minimum height (supersedes D7/D31/D35 moving-height rules) | Supervisor decision: target height z ≥ 0.30 m above terrain, the T2 low/mid boundary, while the velocity command is non-zero. Targets above 1.10 m remain allowed. Apply at sampling time in train-t3 and its train-t4 derivative; low-band goals remain available while standing. Do not rebuild pools or change train-t1/train-t1t2. | 6.3 |
| D47 | Invalid goal at command switch | On zero → non-zero command, recheck the current goal and remaining segment against D46 and immediately transition to a valid goal if invalid. After 20 failed draws use the guaranteed-valid fallback in TASK_T4.md §6.1; never keep an invalid goal. Preserve D43's separate missing-mode-successor fallback. Report in-env rule fire rates per transition and fallback counts; > 1 % or any exhaustion must be reported. Freeze a new train-t3 regression reference after Part A. | 6.3, 11 |
| D48 | Evaluation set v6 | In moving cells V1–V7 and X1–X3, S1/S3/S4 targets must have z ≥ 0.30 m; V0 unchanged. Moving S3 cells alternate mid/high (32 each); V0 retains low/high (32 each), researcher decision 2026-11-26. Report the number of T1 points below 0.30 m. Generate and pin v6, retaining v5 as superseded once v6 is validated. | 7.3, 7.4, 11 |

### 0.1 Change log

| Version | Change |
|---|---|
| v1.2 specification | D45–D48: wheel yaw closure, 0.30 m moving floor, invalid-goal fallback, evaluation set v6. Existing D44 is preserved. Implementation, counters, v6 hash and regression reference are pending; no runtime result is implied. |
| v0.1 | First draft (B2/B2W open, spherical M1 sampling, IK reachability map, circle scenario, perturbed eval reset). |
| v0.2 | Decisions D1–D11. Removed S2 (circle), E-DR, spherical M1 sampling and the 6D reachability map. Added shared terminations, standing drift, wheel interface, nominal deviation metric. |
| v0.3 | Decisions D12–D25. Feasibility table and collision-checked FK goal pool; joint-space interpolation for all training goals; 20 % step transitions; M2 = T1 fixed points; S1/S3 inherit the T1/T2 schedules (S1: 2 points × 5 s, S3: 1 target × 10 s); geodesic orientation error; s_w = 10 rad/s; A6 CPU, A9 map postures, A15 regression, A17 contact filter; measured values of Section 10 filled in; online step rules of Sec. 6.3; new open items 6–10 (Section 13). |
| v0.5 | Decisions D33–D37: T1 version and step-4 regression rule (D33), dead-end mask (D34), moving minimum as a non-binding guard (D35), per-height-band table (D36), T2 1.1.0 (D37). Artifacts pinned: training pool `6e4a18f7…0c70`, evaluation pool `86b45c40…d911`, evaluation set v4 `779f76ff…7658`. A14 and A15 passed (Section 11). |
| v0.6 | D38: evaluation set v5 (S1 from T1 2.0.0), digest `0a7dd22d…4151`; v4 superseded. |
| v0.7 | D39 (S4 body self-contact; S2 arm only), D40 (shared observation layout), D41 (A18, throughput reporting). Step-5 environment (`walk_reach/runtime.py`, `env_cfg.py`). Open item 12 (wheel turning). |
| v0.8 | D42 (training presets). Status final except open item 12. Open items 13 (payload ξ with T4) and 14 (T1 observation layout). Code version 0.8.0. |
| v0.9 | D43 (`train-t1` fallback step, effective mode mixes), D44 (T1 2.1.0 shared observation; open item 14 closed). Code version 0.9.0. Released in `benchmark-suite-v1.1`. |
| v0.4 | Decisions D26–D32. Body box removed (D29); h_T2_min = 0.324 m, h_fall = 0.274 m (D26); M3 height stratification (D27); inheritance of success rule and clearance margins, M2 with T1 margins, S1 unfiltered (D28); training pool ≈ 30 000 goals (D30); stranding-rule logging (D32); evaluation set v4. Open items 6–11 closed or updated. |

---

## How to read this document

- **MUST** = required for a valid T3 implementation.
- **SHOULD** = default choice; change it only with a written reason.
- **[OPEN]** = still needs a decision or approval. Section 13 lists all of them.
- Values marked "measured" come from `evaluation/measure_t3.py`, run `diag-measure-20261123T121813Z-2df42c5d`, stored in `walk_reach/data/measurements.json` and pinned by hash in `walk_reach/protocol.py`.

---

## 1. Scope

### 1.1 What T3 measures

T3 measures how well a whole-body controller tracks a 6D end-effector (EE) target **while the base follows a velocity command**. It is the moving version of T1 and T2. The benchmark does not prescribe a gait: the policy may drive, step, or combine both.

Primary metrics:

1. EE position error and EE orientation error
2. Base velocity tracking error
3. Falls

### 1.2 What this document defines

- The T3 simulation environment: frames, command generators, resets, terminations.
- The training-time command distribution (used later for PPO in WP1).
- The fixed evaluation set and the metrics.
- Acceptance tests that the environment MUST pass before any policy is trained.
- Changes to T1 and T2 needed so that all three tasks share one interface (D1, D2, D6, D19, D20).

### 1.3 Out of scope

| Out of scope | Where it belongs |
|---|---|
| Policy observations, network, rewards | WP1 baseline design |
| Domain randomization, latency | WP1 (D10) |
| Unknown payloads | T4 |
| Pushes and perturbations | T5 |
| Rough terrain, lateral commands, moving circle | Extensions (Section 12) |

---

## 2. References and how T3 uses them

| Item | Jiang et al. (LimX W1) | DeepWBC (paper / code) | VBC | T3 |
|---|---|---|---|---|
| Robot class | Wheeled quadruped + 6-DoF arm | Go1 + WidowX (stepping) | B1 + Z1 (stepping) | B2W + Z1 (wheeled) |
| Action | 18 position targets + 4 wheel velocity targets, τ_w = K_d(a − q̇) | 18 joint position targets | 12 leg targets + IK for the arm | Shared 22-dim layout (D1) |
| Task command | 6D EE target fixed in the world; no base command | Base velocity + EE target in a height-invariant frame | Same as DeepWBC | Base velocity + 6D EE target in F_T |
| EE target sampling | "Randomly resampled around the robot" | Spherical ranges, body box, ground limit | Spherical ranges, collision check | Collision-checked FK pool (D3, D13) |
| Target interpolation | — | Spherical coordinates | Spherical coordinates | Joint space (D14), 20 % steps (D16) |
| Reachability check | None described | None (ranges and collision only) | None (ranges and collision only) | By construction (D4) |
| Position error | Euclidean distance (m) | Unitless L1 | m | cm, Euclidean |
| Orientation error | ‖log(R* Rᵀ)‖_F | not tracked in code | Euler-based (rad) | Geodesic angle (D18); Frobenius form secondary |
| Failure | Projected gravity z > −0.1, base height < 0.2 m, EE or base collision | Tilt > 0.2 rad toward a goal-dependent side, base z < 0.325 m | not reported | Shared termination set (D6) |
| Errors on failed trials | Excluded | Divided by a fixed 10 s (biased) | — | Averaged over alive steps only |
| Evaluation size | 1000 trials | 1000 episodes × 3 seeds | 100 episodes × 3 seeds | 64 episodes per cell × 3 policy seeds |

**Numerical reference.** No paper reports numbers for "velocity command + body-relative 6D EE target" on a wheeled robot. The closest numbers are VBC App. E Table 4 (walking: 2.9 cm, 0.33 rad; B1 + Z1, stepping, IK arm). The WP1 target (≤ 5 cm, ≤ 0.1 rad) comes from Jiang et al. (world-fixed targets). The thesis MUST state this.

**Documented deviations from DeepWBC/VBC:** joint-space instead of spherical interpolation (D14); FK pool instead of spherical sampling ranges (D3, D13); 20 % step transitions (D16); 6D orientation tracked; heading-frame velocity; physical fall definition; errors over alive steps; fixed evaluation file.

---

## 3. Platform parameters

| Symbol | Meaning | Value | Source |
|---|---|---|---|
| — | Robot | B2W + Z1 with gripper (`robots_usd/b2w_z1_gripper.usd`, asset tree SHA-256 `4e55713b…f1b4`) | D1 |
| h_nom | Base height above terrain at the T1 nominal state | 0.6039 m | T1 constants |
| h_T | Height of the Z1 base link `link00` origin above terrain at the nominal state | **0.6910 m** (measured) | Sec. 10 |
| TCP | EE frame: `link06` + 0.171 m along the tool axis | as in T2 | D2 |
| p_home | TCP pose in F_T at the nominal state | position (0.3489, 0.0088, 0.5168) m, quaternion (0.99997, −0.00730, 0.00005, 0.0000) (measured); TCP height 1.208 m | Sec. 10 |
| b_nom | Base pose offset of the T1 nominal state (Δh, θ, roll) | (0, 0.0001, −0.0146) rad (measured) | Sec. 10 |
| B_body | AABB of all non-arm colliders at the nominal state, in F_T, + 0.05 m per side. **Measured but not used as a check since v0.4 (D29).** | x ∈ [−0.720, 0.538], y ∈ [−0.339, 0.339], z ∈ [−0.792, 0.209] m | Sec. 10 |
| P_wheels | Wheel contact points in F_T (FR, FL, RR, RL) | (0.306, −0.193), (0.336, 0.191), (−0.351, −0.207), (−0.321, 0.177) m; z = −h_T (measured) | Sec. 10 |
| h_knee | Highest knee (calf joint) above terrain | 0.368 m (measured; per leg 0.368 / 0.352 / 0.368 / 0.350) | Sec. 10 |
| Feasibility table | (Δh, θ) grid postures of the frozen T2 map (Δh ∈ {−0.32, …, 0} m step 0.02; θ ∈ [−0.28, 0.28] rad step 0.04; roll 0), feasible or not | 188 of 255 feasible; deepest feasible Δh = −0.28 m (θ = 0 or +0.04 rad only) | D12, Sec. 10 |
| h_T2_min | Lowest base height = deepest feasible map posture | **0.324 m** (0.604 − 0.28) | D26 |
| θ_T2_max | Largest base tilt (map limit) | 0.28 rad | D5 |

**Rule:** T3 MUST use the same asset version, the same EE frame (TCP), the same 22-dim action interface and the same termination set as T1 and T2. T1 switches its observations and commands to the TCP frame in a new T1 version (D19).

---

## 4. Shared environment settings (T1, T2, T3)

### 4.1 Action interface (D1, D22)

- 22 dimensions: 18 non-wheel position targets (12 legs + 6 arm), 4 wheel velocity targets.
- Wheel torque: τ_w = K_d^w · (a_w · s_w − q̇_w), with **s_w = 10 rad/s** (D22). With the 0.108 m wheel radius (measured), 0.9 m/s needs about 8.3 rad/s, i.e. a_w ≈ 0.83.
- Wheel actuator (verified in code): stiffness 0, damping K_d^w = 20, effort limit 20 N·m.
- The wheel channels are active in all three tasks. They are no longer forced to 0 rad/s.
- Scripted oracles (T1/T2) send a_w = 0.

**Why:** Jiang et al. use this layout on a wheeled quadruped manipulator. One policy must see the same action meaning in every task.

**Consequence:** with a_w = 0 the applied wheel target is 0 rad/s with damping 20, which is exactly what T1/T2 apply today. Test A15 is therefore a regression test: T1/T2 oracle results MUST be reproduced exactly.

### 4.2 Simulation

| Setting | Value | Why |
|---|---|---|
| Physics dt | 0.005 s | T1 config; DeepWBC; Isaac Lab locomotion default |
| Decimation | 4 → 50 Hz | Same in T1/T2, DeepWBC, VBC |
| Terrain | Flat, friction 1.0 | T1 config; falls must come from the task |
| Training episode length | 20 s | Isaac Lab locomotion default |
| Evaluation episode length | 12 s | Section 7.4 |
| Pushes | Off | T5 |
| Payload | 0 kg | T4 |
| DR, latency | None in v0.3 | D10 |

### 4.3 Shared termination set (D6, D20, D21)

All three tasks use this set, in training and in evaluation. Each termination records its reason. T1 moves to this set in a new T1 version (D20).

| ID | Condition | Class | Already in T1/T2? |
|---|---|---|---|
| F1 | Contact force > 1 N between the terrain and any non-wheel body of trunk or legs | Fall | Partly: T1/T2 terminate on net force > 1 N on any non-wheel body, without separating terrain from self-contact |
| F2 | Tilt angle (base z-axis vs. world z) > 1.0 rad for ≥ 5 steps (0.1 s) | Fall | No, add (T1 today: 0.5 rad, no debounce) |
| F3 | Base height above terrain < 0.274 m for ≥ 5 steps (D26) | Fall | No, add (T1 today: < 0.55 · h ≈ 0.332 m, no debounce) |
| S1 | Contact force > 1 N between the terrain and any arm link or the gripper | Safety | Yes (arm contact sensor) |
| S2 | Arm or gripper contact with the robot's own trunk or legs, **or arm-to-arm contact** (D21); arm contact only (D39) | Safety | Yes (arm contact sensor) |
| S3 | Ground clearance of **any non-wheel collider** < 5 mm (T2 fast GPU check + exact CPU check), as in T1/T2 (D21) | Safety | Yes |
| S4 | Body self-contact: contact > 1 N between trunk/leg bodies (leg–leg, leg–trunk), not with the terrain and not attributed to an arm contact (D39) | Safety | Partly: T1/T2 terminate on it without a separate label |
| D | Standing drift: while the velocity command is zero, horizontal base displacement > 0.30 m from the position latched when the command became zero | Drift | Generalizes T2's 0.30 m rule; add to T1 |
| T | Time-out | — | Yes |

**Why each part:**

- **F1–F3** follow the failure definition of Jiang et al. (tilt, height, collision), with thresholds derived from B2W geometry. θ_fall = max(1.0, θ_T2_max + 0.2) = 1.0 rad and h_fall = min(0.5 · h_nom, h_T2_min − 0.05) = min(0.302, 0.274) = 0.274 m (D26), so they cannot trigger on T2 postures (test A9).
- **S1–S3** keep the existing T1/T2 rules. Jiang et al. also count EE collision as failure.
- **F1 versus S2 (D21):** both terminate, so the split only changes the reported reason. The reason uses a ground-filtered contact sensor (`ContactSensorCfg.filter_prim_paths_expr` = ground) if test A17 shows that it works with the multi-body sensor; otherwise the reason is classified by geometry (lowest collider point of the body within 5 mm of the terrain = terrain contact).
- **D** is identical to T2's rule when the command is always zero (T1, T2). In T3 it only acts during standing segments. The latch is kept when a zero command is resampled to zero.
- **T1 height conflict (D20):** T1's current height termination 0.55 · h_nom ≈ 0.332 m lies above T2's lowest base height 0.324 m (D26), so a shared policy could be terminated in T1 for a posture that is valid in T2. F3 (0.274 m) removes this conflict.

Isaac Lab building blocks: `illegal_contact` (F1, S1, S2), `bad_orientation` (F2), `root_height_below_minimum` (F3). The 5-step debounce and the drift rule are custom terms.

---

## 5. Frames and conventions

### 5.1 Target frame F_T

The EE target moves with the base in the horizontal plane and turns with the base yaw. It does not follow base height, roll or pitch.

- Origin: o_T = (x_b, y_b, z_terrain(x_b, y_b) + h_T), h_T = 0.6910 m
- Axes: x_T = heading (base yaw ψ), y_T = left, z_T = world up

p_world = o_T + R_z(ψ) · p_T,  q_world = q_z(ψ) ⊗ q_T

**Why:** DeepWBC (paper Sec. 2; code `widowGo1.py` lines 597 and 1353) and VBC (App. C.1) use this frame. T3 uses terrain height under the base instead of a fixed world height (identical on flat ground).

**Relation to T2:** T2's ground frame G is frozen at reset. At reset, F_T = G shifted up by h_T (same origin x/y, same yaw). F_T is updated every step.

### 5.2 Heading frame F_H (velocity)

- v_H = R_z(ψ)ᵀ · v_world (x and y components), ω_z = world yaw rate.
- Commands and measurements both use F_H.

### 5.3 Base pose offset

A base pose offset b = (Δh, θ, roll) means: base height h_nom + Δh, base orientation R_z(ψ) R_y(θ) R_x(roll), base x/y at the F_T origin, wheel centres fixed in place (T2 base model). In F_T the base is at (0, 0, h_nom + Δh − h_T). θ positive = nose down. Roll is 0 for M1 and M3; M2 uses b_nom.

### 5.4 Spherical coordinates (reporting and stratification only)

l = ‖p_T‖, pitch = atan2(z, √(x² + y²)) (positive up), yaw = atan2(y, x) (positive left).

### 5.5 Pose errors (D18)

- Position: e_pos = ‖p_tcp − p_target‖₂, reported in cm.
- Orientation (primary): geodesic angle e_ori = 2·arccos(|⟨q, q*⟩|) in rad, as in T1 and T2.
- Orientation (secondary): Jiang et al.'s d_θ = ‖log(R* Rᵀ)‖_F = √2 · e_ori, logged only.
- Thresholds: 5 cm and 0.1 rad (geodesic).

---

## 6. Command generators (training distribution)

Two command terms, resampled independently: `base_velocity` and `ee_target`.

### 6.1 Base velocity command `base_velocity`

Use Isaac Lab's stock uniform velocity command (it already resamples on every reset).

| Parameter | Value | Why |
|---|---|---|
| vx* | U[−0.6, 0.9] m/s | DeepWBC [0, 0.9] ∪ VBC backward [−0.6, 0]. Realistic for B2W on wheels. |
| vy* | 0 | Neither reference uses lateral commands |
| ω* | U[−1.0, 1.0] rad/s | DeepWBC and VBC |
| Standing fraction | 0.20 | DeepWBC code (implicit ~20 %); explicit here |
| Heading mode | Off | Direct yaw-rate command |
| Resampling period | 3.0 s | DeepWBC code |
| Resample on reset | All resets | Removes the DeepWBC artifact |

### 6.2 EE target command `ee_target`

The target is a sequence of goals from the **collision-checked FK goal pool** (D13). A goal is g = (q_arm, b) with q_arm the 6 Z1 joint angles and b the base pose offset (Sec. 5.3). Its target pose is the TCP pose FK(g) in F_T. At each new goal one mode is drawn:

| Mode | Probability | Goals in the pool |
|---|---|---|
| M1 random reach | 0.50 | q_arm uniform inside the Z1 joint limits with a 5 % margin at each limit (= Isaac Lab soft limits, factor 0.9); b uniform over the feasible cells of the feasibility table (D12); stratified (below) |
| M2 T1-structured | 0.25 | T1 fixed-point rule (TASK_T1 1.0.0 §5.1: q_arm uniform in the soft limits, T1 clearance filters, `link06` not below the base) with training seeds disjoint from T1's evaluation seed; b = b_nom (D14, D17). No circle segments. **T1 clearance margins (5 mm)** (D28). |
| M3 T2-structured | 0.25 | Voxels of the frozen T2 map's sampling set (largest connected region per band, centre azimuth ≤ 60°), equal count per band and, within a band, equal count per 0.10 m TCP-height bin (D27); g = stored arm pose and stored posture (Δh, θ, roll 0) of the voxel; target pose = FK(g), not the voxel centre (D14) |

**Stratification (M1).** Valid candidates are drawn in excess (4×) and selected round-robin over occupied (l, pitch, yaw) bins of the TCP position (bin size 0.1 m × 0.2 rad × 0.2 rad), so that target positions fill the reachable set evenly.

**Dead ends (D34).** A goal without a stored successor is never drawn: `GoalPool` masks every stored successor that points to such a goal, repeated until no goal is left whose successors are all masked. Training pool v4 has 51 goals without a stored successor (0.17 %; 29 689 goals have all 8).

**Pool sizes (v0.4, D30).** Training pool: home goal (nominal state) + 15 000 M1 + 7 500 M2 + 7 500 M3 goals, seed 3101, 8 stored successors per goal (up to 32 candidates drawn by the mode mixture). Evaluation pool (S4 only): home + 512 M1 goals, seed 3901. The pool files live outside git; their digests are pinned in `walk_reach/protocol.py` and listed with path, size and SHA-256 in `walk_reach/data/artifacts_manifest.json`.

**Trajectory between goals (D14, D16).** Interpolate g linearly in joint space: g(s) = (1 − s) · g_start + s · g_goal, s = t / T_traj, then apply FK. Every point of the trajectory is therefore reachable. Z1 joint ranges are below ±π, so the interpolation needs no angle wrapping.

| Parameter | Value | Why |
|---|---|---|
| Start of a segment | Current target (the previous goal) | DeepWBC code (continuous targets) |
| Transition type | 80 % interpolated, 20 % step (T_traj = 0) | D16; covers the step targets of the evaluation scenarios S1, S3 |
| T_traj | U[1, 3] s, per goal (interpolated transitions) | DeepWBC range, per goal |
| Hold time | U[0.5, 2.0] s, per goal | DeepWBC code range, per goal |
| Settle target | Home goal (p_home) at every reset | Same as the evaluation settle phase |

**Why joint-space interpolation:** with 6D targets, intermediate orientations of a spherical or Cartesian interpolation may be unreachable. Interpolating in joint space keeps every intermediate target reachable. This is a documented deviation from DeepWBC.

### 6.3 Validity checks

Checks per point (TCP position p_T and goal g):

1. (Removed in v0.4, D29: the body box. Points 2–4 keep their numbers.)
2. Target height ≥ z_terrain + 0.05 m (D7).
3. D46 (v1.2): in train-t3 and its train-t4 derivative, if the velocity command is non-zero, target height ≥ z_terrain + **0.30 m** (the T2 low/mid boundary; targets above 1.10 m allowed). The existing wheel-zone condition remains: horizontal distance ≥ 0.15 m from each wheel contact point in P_wheels for points below h_knee. Apply at sampling time without rebuilding the pools; train-t1/train-t1t2 are unaffected. D48 applies the same 0.30 m floor to S1/S3/S4 in moving evaluation cells. The previous 0.10 m guard (D31/D35) is superseded for these cases.
4. Feasible whole-body sample: legs by T2 leg IK with the wheel centres fixed (within soft limits), and clearance with the margins of the goal's source (D28): M1, M3 T2 per-class margins (ground 5 mm, arm–arm 5 mm, arm–body 2 cm, body–body 2 cm); M2 T1 margins (5 mm; body–body 2 cm because T1 has no moving legs); a segment uses T1 margins if either end is an M2 goal. Unresolved geometry fails.

**Offline (pool build).** Checks 2 and 4 for every goal and at all 20 points s = k/19 of every stored segment (D13).

**Online (command term).** Check 3, because it depends on the velocity command:

- An interpolated segment is valid if all 20 points pass. A step sends only its goal, so only the goal must pass.
- A new goal is a random stored successor of the current goal with the drawn mode. D47: after 20 failed draws, use the guaranteed-valid fallback in TASK_T4.md §6.1; never retain an invalid goal. Count and report every exhaustion. D43's missing-mode-successor fallback is a separate rule and is preserved.
- If the current target itself fails check 3 (the command became non-zero while at a low target), the next transition is a forced step.
- When the velocity command changes from zero to non-zero, the rest of the active segment is checked again. If it fails, a forced step to a stored successor of the segment's start goal is drawn at once (that stored segment is clearance-checked; only its goal is sent).

**Logging (D32, D47).** The command term counts, per 1000 accepted transitions: steps; steps accepted only because a step is checked at its goal; forced steps because the current target failed check 3; mid-segment re-checks that forced a step; exhausted draws and fallback counts; and M1 candidates rejected by the moving minimum or the wheel zone. Report rule fire rates per transition; > 1 % or any exhaustion requires a report. The historical kept-goal counter remains a regression diagnostic; invalid goals must never be kept.

**Why:** DeepWBC and VBC check only ranges and collisions; Jiang et al. describe no check. T3 never sends a target that fails checks 2–3, and every target is a collision-checked FK pose.

### 6.4 Coverage report

For the training pool, report the fraction of the VBC sampling region (l ∈ [0.40, 0.95] m, pitch ∈ [−π/2.5, π/3], yaw ∈ [−1.2, 1.2]) covered by valid targets, as the fraction of its (l, pitch, yaw) bins (0.1 m × 0.2 rad × 0.2 rad) that contain at least one target. This shows how the B2W + Z1 workspace compares with B1 + Z1. Spherical coordinates are relative to the F_T origin (Z1 base height), so the VBC ranges are a reference, not a sampling rule.

---

## 7. Evaluation protocol

### 7.1 Conditions

| Condition | Dynamics | Status |
|---|---|---|
| E-nom | Nominal parameters | v0.3 |
| E-DR | WP1 DR ranges with fixed seeds | Deferred (D10) |

### 7.2 Velocity profiles

Constant during the test phase.

| ID | vx* (m/s) | ω* (rad/s) | Why |
|---|---|---|---|
| V0 | 0.0 | 0.0 | Standing; T1 consistency (A10) |
| V1 | 0.3 | 0.0 | Slow forward |
| V2 | 0.6 | 0.0 | VBC maximum speed |
| V3 | 0.9 | 0.0 | DeepWBC maximum training speed |
| V4 | −0.3 | 0.0 | Backward (VBC) |
| V5 | 0.0 | +0.6 | Turn in place, left |
| V6 | 0.0 | −0.6 | Turn in place, right |
| V7 | 0.5 | +0.5 | Curve |

Stress set (secondary): X1 = (1.0, 0), X2 = (0, +1.0), X3 = (0, −1.0). From the DeepWBC test bands.

### 7.3 Target scenarios (D15)

Evaluation scenarios inherit the schedule of their source task; T3 only adds the velocity command.

| ID | Source | Schedule in the 10 s test phase | Scored ("hold") window |
|---|---|---|---|
| S1 | T1 fixed targets, T1 2.0.0 evaluation target set (seed 1101, file SHA-256 `908f0ad6…3c3d`, `ee_frame: tcp`; D38), converted to F_T; unfiltered except by the moving-cell rules (D28) | **2 points**, each a step target held 5 s (T1 schedule) | last 2 s of each point (T1 steady window) |
| S3 | T2 evaluation target set (regenerated from the frozen map, seed 2026, T2 `EVAL_SET_SHA256`), shifted into F_T | **1 target**, step, held 10 s (T2 schedule: `EPISODE_S` = 10 s) | last 1.0 s (T2 `HOLD_S`) |
| S4 | M1 generator on the evaluation pool (seed disjoint from training) | Continuous goal chain from p_home, training transition rule (D16) and online checks (Sec. 6.3) | none (all-window metrics only) |

- **S1:** the first points of the 64 episodes cycle through a seeded permutation of the valid T1 targets (all 50 appear as first point); the second point is a random other valid T1 target.
- **S3 (D48):** moving cells alternate mid and high band (32 each); V0 alternates low and high (32 each). Draw without replacement from each band's valid targets.
- S1 targets are excluded only by check 3 in moving cells; S3 targets by checks 2–3. The numbers are recorded in the evaluation-set metadata.
- Primary success follows the source task (D28): S1 = T1's rule (a started point succeeds if it completes without a termination); S3 = T2's rule (the episode completes and every scored step is within 5 cm, position only). S4 has no success rule.
- There is no S2 (circle) in v0.3 (D8). The scenario IDs keep their v0.1 numbers.

**A10 (D15):** only the **first S1 point** of cell (V0, S1) is compared with T1, because it is the only point that starts from the settled nominal state as in T1.

### 7.4 Episode structure

| Phase | Time | Velocity command | EE target | In metrics |
|---|---|---|---|---|
| Settle | 0–2 s | V0 | p_home | No |
| Test | 2–12 s | Profile | Scenario | Yes |

- Reset: deterministic nominal state (D9), same as T1/T2.
- The 64 episodes of a cell differ only by the targets.
- An episode ends at any termination of Sec. 4.3. No reset inside an episode.

**Evaluation set size:**

| Set | Cells | Episodes |
|---|---|---|
| Core | 8 profiles × 3 scenarios = 24 | 24 × 64 = 1536 |
| Stress | 3 profiles × 3 scenarios = 9 | 9 × 64 = 576 |
| Per method | 3 policy seeds | (1536 + 576) × 3 = 6336 |

The validated list is `t3_eval_set_v5.npz` (v0.6, D38; v4 superseded), generated by `evaluation/build_t3_eval_set.py` with seed 3301 and pinned in `walk_reach/protocol.py`. D48 requires v6 with the moving-cell 0.30 m floor. Its generation, validation and hash pin are pending; archive v5 as superseded when v6 passes. Results MUST cite the actual version and digest used.

---

## 8. Metrics

All per-step metrics are computed at 50 Hz on the **alive steps of the test phase**, against the target sent to the policy at that step. Jiang et al. likewise exclude failed trials from the error metrics.

### 8.1 EE tracking (primary)

- e_pos (cm) and e_ori (geodesic, rad); the Frobenius form is logged as secondary.
- Windows:
  - **All:** all test-phase steps.
  - **Hold:** the scored windows of the source schedule (Sec. 7.3): S1 last 2 s of each point, S3 last 1.0 s. S4 has no hold window.
- **Primary success (D28):** the source task's rule (Sec. 7.3), reported as `primary_success_rate`.
- Hold success (secondary): a hold window succeeds if mean e_pos ≤ 5 cm **and** mean e_ori ≤ 0.1 rad, over hold windows that are fully alive.
- First-point values of S1 (e_pos, e_ori over the first scored window) are logged separately for A10.

### 8.2 Velocity tracking (primary)

In F_H:

- e_vx = |v_H,x − vx*| (m/s)
- e_vy = |v_H,y| (m/s)
- e_ω = |ω_z − ω*| (rad/s)

The first 1.0 s of the test phase is excluded from the steady-state values. Velocity settling time = first time after the command step with e_vx < 0.1 m/s and e_ω < 0.1 rad/s for 0.5 s continuously (NaN if never reached).

### 8.3 Falls and other terminations (primary)

Report separately, each with a Wilson 95 % interval:

- **Fall rate:** episodes ended by F1, F2 or F3.
- **Safety termination rate:** episodes ended by S1, S2, S3 or S4.
- **Drift rate:** episodes ended by D.
- Mean time to termination, per class.

### 8.4 Secondary metrics

| Metric | Definition | Why |
|---|---|---|
| Base height | Mean and min above terrain (m) | Same as T2 |
| Base tilt | Mean and max (rad) | Same as T2 |
| Nominal deviation | (1/T) Σ_t Σ_wheels ‖p_i,xy − p_n,i,xy‖ in the body frame (m), p_n = nominal wheel centres in the body frame (Sec. 10) | Jiang et al. Eq. 16 |
| Joint-limit violations | Fraction of steps with any non-wheel joint within 1 % of the range from a limit | Safety; WP3 (G1) |
| Torque saturation | Fraction of steps with any torque at its limit | Sim-to-real feasibility |
| Mechanical power | Σ \|τ · q̇\| over all joints (W), mean | Jiang et al. "Aver. Power"; DeepWBC "Tot. Energy" |

### 8.5 Legacy metrics (cross-reference only)

- `legacy_ee_sphere_l1`: DeepWBC's normalized spherical L1 in F_T with the VBC range widths.
- `legacy_vx_l1`: body-frame |vx error|.

Both as per-step means over alive steps. Never primary.

---

## 9. Aggregation and reporting

1. Per episode: mean of each per-step metric over alive test-phase steps, per window.
2. Per cell: mean over 64 episodes, per policy seed.
3. Per method: mean ± std (ddof 1) over 3 policy seeds; 95 % percentile bootstrap CI over episodes (10 000 resamples).
4. Termination rates: pooled over episodes, Wilson 95 % interval.

**Required tables:** Main (all core cells pooled), per speed (V0–V7), per scenario (S1, S3, S4), stress (X1–X3), per height band (D36: T2 bands low / mid / high by target height above the terrain, plus `outside` above 1.10 m; e_pos and e_ori as per-seed means of the episode band means, mean ± std over seeds; hold success pooled over holds with a Wilson 95 % interval; a hold's band is that of its target).

**Required figure:** e_pos and e_ori against commanded speed |vx*| for V0–V3.

### 9.1 Log format

One row per episode (CSV, appended as episodes finish, as in T2):

`method, policy_seed, eval_set_version, eval_set_hash, cell_V, cell_S, episode_index, termination_class (none/fall/safety/drift), termination_id (F1/F2/F3/S1/S2/S3/S4/D), t_termination, n_alive_steps, e_pos_mean_all, e_pos_mean_hold, e_pos_p95, e_ori_mean_all, e_ori_mean_hold, e_frob_mean_all, primary_success_rate, hold_success_rate, n_holds_completed, e_pos_mean_first_hold, e_ori_mean_first_hold, e_vx_mean, e_vy_mean, e_w_mean, vel_settle_time, base_h_mean, base_h_min, tilt_mean, tilt_max, nominal_deviation, joint_limit_frac, torque_sat_frac, power_mean, legacy_ee_sphere_l1, legacy_vx_l1`

Plus a manifest file: asset hash, protocol version, evaluation-set digest, goal-pool digests, code commit, image ID.

---

## 10. Measurement procedure and results

Measured by forward kinematics on the gripper USD at the T1 nominal state (`evaluation/measure_t3.py`, CPU, run `diag-measure-20261123T121813Z-2df42c5d`). The T1 nominal state is itself the final sample of a 30 s settled standing simulation (T1 draft.5), so no extra physics settling is done. Results are stored in `walk_reach/data/measurements.json` with the asset tree hash and the T2 map hash, and pinned in `walk_reach/protocol.py`.

| Value | How | Result |
|---|---|---|
| h_T | `link00` origin height at the nominal state | 0.6910 m |
| p_home | TCP pose in F_T at the nominal state | (0.3489, 0.0088, 0.5168) m; TCP height 1.208 m |
| b_nom | Base pose offset of the nominal state (ZYX decomposition) | (0, 0.0001, −0.0146) rad; rebuild error 1e-16 |
| B_body | AABB of all non-arm collider bounds in F_T, + 0.05 m per side | Sec. 3 |
| P_wheels | Wheel centres (foot-joint anchors) in F_T; contact point = centre x/y on the terrain | Sec. 3; wheel radius 0.107–0.109 m |
| Nominal wheel positions, body frame (D24) | Wheel centres in `base_link` | FR (0.306, −0.186, −0.499), FL (0.336, 0.198, −0.493), RR (−0.351, −0.200, −0.500), RL (−0.321, 0.184, −0.492) m |
| h_knee | Calf joint origin heights | max 0.368 m |
| Feasibility table (D12) | Posture table of the frozen T2 map (`posture_feasible`, T2 leg IK + clearance) | 188 / 255 feasible; Δh ∈ {−0.32, −0.30} infeasible at every θ; Δh = −0.28 feasible at θ ∈ {0, +0.04} only |
| Base-offset kinematics | `link00` pose in F_T over the (Δh, θ) grid; Z1 chain exported to `walk_reach/data/kinematics.json` for the torch FK | chain FK error vs. USD tree 2e-16 m; torch FK vs. USD < 1e-9 (test) |
| Clearance check cost | one pool point (leg IK + whole-body clearance) | mean 45 ms, p95 0.12 s (single core) |

---

## 11. Acceptance tests

Scripted inputs only; no trained policy except where stated. "CPU" tests are in `tests/test_t3.py` and run in the Isaac image without a simulator (`evaluation/diagnostics/run_pytest_t3.py`).

| ID | Test | Pass criterion | Where |
|---|---|---|---|
| A1 | Change base height, roll, pitch with a fixed target in F_T | Target world position changes < 1 mm | CPU |
| A2 | Rotate base yaw by 90° | Target rotates by 90° around o_T (< 1 mm) | CPU |
| A3 | Joint-space interpolation: exact endpoints, monotonic s, FK consistency; goal sampler: every new segment starts at the previous target, step fraction 0.20 ± 0.05 | All hold | CPU |
| A4 | Draw 10⁶ segments from the training pool with random velocity commands | 0 segments violate checks 2–3 of Sec. 6.3 at the sent points; check 4 holds for stored segments (re-checked with the USD model on a random subset) | CPU |
| A5 | Height histogram of M3 pool goals and S3 targets | Every 0.10 m height bin above 0.05 m that contains T2 evaluation targets contains M3 goals; S3 spans the low and high bands above 0.05 m (0–0.05 m excluded by D7) | CPU |
| A6 | Synthetic states: base pitched ±0.28 rad, pure pitching motion and forward motion with vertical velocity (D23) | \|v_H,x\|, \|v_H,y\| < 0.01 m/s for pure pitching; v_H equals the horizontal heading velocity | CPU |
| A7 | Synthetic trajectories with known errors | Metrics match within 1e-4 | CPU |
| A8 | Tip the robot over | Fall detected with correct ID | Sim |
| A9 | Extreme postures stored in the T2 map (deepest Δh, largest \|θ\|), written as robot state and held (D23) | No F2/F3 termination | Sim |
| A10 | Same policy on T1 and on the first point of cell (V0, S1) | Scored-window e_pos, e_ori within 5 % relative or 0.5 cm / 0.01 rad | **Blocked** until a trained policy exists |
| A11 | Zero action on V0 and V1 | V0: no termination, e_vx ≈ 0; V1: e_vx ≈ 0.3 m/s | Sim |
| A12 | Evaluation set run twice with a deterministic controller | Same metrics within GPU tolerance (report max difference). Each evaluation runs in a fresh process (a second pass after `env.reset` in the same process is not bit-identical) | Sim |
| A13 | Regenerate the evaluation set from its seed and inputs | Same SHA-256 digest | CPU |
| A14 | Run T1 and T2 oracle evaluations with the shared termination set | F2, F3 and D never trigger; other outcomes unchanged | Sim |
| A15 | T1 and T2 oracle evaluations with active wheel channels and zero wheel action (D22) | Results reproduced exactly (regression) | Sim |
| A16 | Coverage report (Sec. 6.4) | Report produced; no pass threshold | CPU |
| A17 | Ground-filtered contact sensor (`filter_prim_paths_expr`) on the multi-body robot sensor, small scripted scene: one body on the ground, one arm–body contact (D21) | Terrain contact reported only for the ground contact; otherwise fall back to geometric classification | Sim |
| A18 | All cells of V1, V5, V7 with a scripted controller that moves and turns the base (D41) | Every step: target in the policy observation = target used by the metrics = debug-marker pose, in B, within 1e-6 (position and quaternion) | Sim |

Simulator tests run through the existing launcher on an allocated GPU, in tmux, logged under `logs/t3`.

### 11.1 Results (verified at runtime unless stated; image `sha256:b52a5210…`, GPU `GPU-fee1ef35-…`, runs under `repos/robot_lab/logs/t3/`)

| Test | Result | Run(s) |
|---|---|---|
| A17 | Fallback. A ground-filtered sensor on the multi-body robot reports no force for `/World/ground`, `/World/ground/.*` and `/World/ground/.*/.*` (Isaac Lab filters one-to-many only). Terrain vs. self contact is classified by geometry (D21); the self-contact case was not exercised (the arm zero pose gave no self contact) and is added to the step-5 env tests. | `diag-a17-20261123T140727Z-ac2ba2f4` |
| A9 | **Pass.** 430 extreme map postures held 2 s with T2's posture controller: no F2/F3. Deepest Δh (200): min base height 0.322 m; nose-down +0.28 (200): max tilt 0.29 rad; nose-up −0.24 (30): max tilt 0.25 rad. | `diag-a9-20261123T140727Z-dee3769c` |
| A15 | **Pass.** s_w = 10, zero wheel action: T2 hold (6 000 ep.) and A3a (600 ep.) byte-identical to the 1.0.0 references; T1 full validation 8/8, trial summaries, trajectories and metrics byte-identical to `diag-validate-v1c-…` (120 trials, 73 384 rows). | `diag-a15-t2-hold-…`, `diag-a15-t2-a3a-…`, `diag-a15-t1-r2-20261123T154553Z-ed2d756c` |
| CPU suite (A1–A7, A13, A16, pool, sampler) | **18/18 pass** on the v0.4 artifacts: 17 in the full run; `test_pool_segments_recheck` failed there because it re-checked M2 segments with T2 margins (stale test, fixed to the D28 margins) and passed in the re-run with the other changed tests. A5 passes (height stratification, D27). | `diag-cpu-suite-v4-20261123T195054Z-1bf982e5`, `diag-cpu-recheck-20261123T195851Z-d61d35f9` |
| Stranding counters (CPU emulation, 4 096 envs × 200 s, 311 880 transitions) | Per 1000 transitions: steps 199.7; step accepted only at its goal 0.003; forced step because the current target failed 0.003; re-check forced step 0.003; kept goal 0. M1 candidates while moving: 0.10 m minimum rejected 0 of 130 907 (non-binding, D35), wheel zone rejected 20 (0.015 %). Dead-end mask: 52 goals masked, none drawn. To be repeated in the Isaac training env (step 5). | `diag-sampler-v4-20261123T195054Z-f3d5641a` |
| A14 | **Pass.** Shared termination set in T1 and T2: T2 hold and A3a byte-identical to the references; T1 validation 8/8 incl. the new fault tests (tilt stops on the 5th step only, injected 0.2 m height on the 5th evaluation only, 0.31 m drift); all non-fault T1 rows byte-identical to v1c (73 374 rows, 120 trials). F2, F3 and D never fired. | `diag-a14-t1-20261123T170135Z-cfb5c47b`, `diag-a14-t2-hold-20261123T170155Z-f955e4e0`, `diag-a14-t2-a3a-20261123T170155Z-2ccd0aab` |
| Step 4: T1 2.0.0 (TCP switch) | **Pass.** Validation 8/8 (48.8 min, commit `9296146`). D33 regression vs v1c: 73 374 trial rows matched, orientation error identical in all rows, failure reasons identical, \|e_pos_tcp − e_pos_flange\| ≤ 0.171·θ_geo + 1e-6 in all rows (max violation 0.0 m, max \|Δe_pos\| 0.314 m). This run is the new T1 reference; v1c stays archived. | `diag-t1v2-validate-20261123T204134Z-26af8a39` |
| Evaluation set v5 (D38) | **Pass.** Built from the T1 2.0.0 targets (3.6 s, CPU). Against v4: 704 S1 episodes, S1 max \|Δpos\| 2.2e-16 m, max \|Δq\| 0 (tolerance 1e-9); every other array identical. Array digest `0a7dd22d8d7bf3fcee335b70e658d12b990d52399c0c8f07c0fd0bf6cd0d4151`, file SHA-256 `1de666a2…855b`. | `diag-eval-set-v5-20261124T073730Z-cf80791b`, `diag-eval-set-v5-compare-20261124T073734Z-834cd4f5` |
| CPU suite on v5 | **18/18 pass** (A13 regenerates the v5 digest from the T1 2.0.0 targets). | `diag-cpu-t3-v5-20261124T073809Z-179ac298` |
| Observation layout (D40) | **Pass.** T3 policy observation = T2's terms, order and dims (95); the velocity-goal slot equals the velocity command. | `diag-env-checks-20261124T074833Z-5e3688b9` |
| A8 | **Pass.** Base pitched 1.2 rad (raised 0.6 m): no termination on steps 1–4, F2 only on step 5. Tip-over (0.35 m, roll 1.3 rad): F1 on step 1 (FR/RR calf on the terrain; S3 also fired). Injected base height 0.2 m: F3 on the 5th evaluation only, no other env. Control env: no termination in 100 steps. Run before D39; no S2/S4 label involved. | `diag-env-checks-20261124T074833Z-5e3688b9` |
| S2 case (A17 follow-up) | **Pass.** Z1 commanded to a pose penetrating the trunk (found with the T1 clearance model): step 8, gripperStator against lidar_link, IDs = [S2]. Under D39 the same contact is still S2 (arm body in self-contact). | `diag-env-checks-20261124T074833Z-5e3688b9` |
| A18 | **Pass.** 9 cells (V1, V5, V7 × S1, S3, S4), 576 envs, 600 steps, scripted `carry` input (open item 12): max \|Δ\| observation vs. metrics vs. marker 4.6e-7 m (position), 2.8e-7 (quaternion); schedule recomputed independently in float64: 2.1e-7 m, 3.7e-7. Base motion per episode: V1 5.8 m, V5 8.2 rad yaw, V7 6.0 rad and 7.9 m. The kinematic carry caused body self-contacts (V5 66/192, V7 192/192: rear calves, FL thigh–trunk; labelled S2 before D39, S4 under D39); only alive steps are compared. Earlier passes with the open-loop wheel controller (no yaw) and a velocity-only carry: max 6.1e-8 / 4.5e-7 m. | `diag-a18-carry3-20261124T081952Z-b0d13bb6` (also `diag-a18-…075049Z…`, `diag-a18-carry-…`, `diag-a18-carry2-…`) |
| A11 | **Pass.** Zero action, cells V0 and V1 × S1, S3, S4 (384 episodes): no termination; V0 e_vx ≤ 1.4e-4 m/s; V1 e_vx = 0.29998–0.29999 m/s (the robot stands still). | `diag-a11-20261124T101812Z-1f8c2ac4` (commit `b1c5a6c`) |
| A12 | **Pass.** Evaluation set v5, all 33 cells (2 112 episodes), open-loop wheel controller: two separate processes byte-identical (0 of 2 112 rows differ), and identical to the first pass of the in-process run. A second pass in the same process after `env.reset` differs slightly (max \|Δ\| e_pos 1.7e-4 m, e_ori 2.5e-4 rad, e_vx 1.8e-3 m/s; all termination IDs, success rates and hold counts identical): PhysX state carries over the reset, so every evaluation starts in a fresh process. | `diag-a12-p1-20261124T101950Z-fcee4c1f`, `diag-a12-p2-20261124T102023Z-a4e0a385`, `diag-a12-20261124T101842Z-76de78a5` |
| Throughput (D41), 4 096 envs, zero action | T1 2.0.0: 7 env steps/s (587 s per control step; per-env Python loops in the failure monitor and step recorder, CPU-bound; 3 steps measured). T2 1.1.0: 137 421 env steps/s (29.8 ms per step). T3: 103 104 env steps/s (39.7 ms per step, 10 000 steps); target generator 5.3 ms per step, 15 % of the profiled step. | `diag-speed-t1-20261124T104212Z-f85c06cc`, `diag-speed-t2-20261124T112145Z-5004a314`, `diag-speed-t3-20261124T112218Z-181a9fbe` |
| Stranding counters in the env (D32) | 4 096 envs × 204 s, 318 298 transitions, random velocity commands, zero action. Per 1000 transitions: steps 200.2; step accepted only at its goal 0.003; forced step because the current target failed 0.003; re-check forced step 0.009; kept goal 0. M1 candidates while moving: 0.10 m minimum rejected 0 of 134 108, wheel zone 12 (0.009 %). Matches the CPU emulation. No termination other than time-out. | `diag-speed-t3-20261124T112218Z-181a9fbe` |
| T1/T2 regression after D39 and the drift-rule edit | **Pass.** T1 2.0.0 validation 8/8; metrics (73 390 rows incl. fault rows), trial summaries (120) and trajectories byte-identical to the T1 2.0.0 reference. T2 hold (6 000 episodes) and posture A3a (600) byte-identical to their references. | `diag-reg-t1-20261124T112949Z-b71abc16`, `diag-reg-t2-hold-20261124T113009Z-fc8a3eb9`, `diag-reg-t2-a3a-20261124T113009Z-e4b42e01` |
| Training presets (D42), 4 096 envs, zero action, 7 000 steps | **Pass.** `train-t1`: standing fraction measured 1.000; goal modes M1 0 / M2 225 294 / M3 0 (100 % M2); 121 990 env steps/s; generator 3.5 ms per step. `train-t1t2`: standing 1.000; M1 52.5 % / M2 24.4 % / M3 23.1 % of 225 617 goals; 115 329 env steps/s; generator 3.8 ms. `train-t3`: standing 0.2004 (cfg 0.20); M1 52.6 % / M2 24.3 % / M3 23.0 % of 225 462 goals; 108 500 env steps/s; generator 5.4 ms (15 %). The accepted mix leans slightly to M1 versus the 0.50 / 0.25 / 0.25 draw weights because a draw whose mode has no stored successor at the current goal is redrawn. No terminations other than time-outs; no kept goals. M2-only masks 3 693 goals (goals without an M2 successor; all other presets 52, D34). CPU suite 19/19 incl. the new preset test. | `diag-preset-train-t1-20261124T122748Z-a2fffe83`, `diag-preset-train-t1t2-20261124T123221Z-d9fb942f`, `diag-preset-train-t3-20261124T123710Z-504a06ad`, `diag-cpu-presets2-20261124T122625Z-9c8c8653` (commit `db46599`) |
| CPU suite, release tree (code 0.8.0) | **19/19 pass.** | `diag-cpu-final-20261124T124246Z-e45f755b` |
| `train-t1` masked goals (D43) | Mode-restricted graph (v0.8): 3 693 masked goals = 1 922 M1 + 1 024 M2 + 747 M3; further 1 338 M2 goals unreachable from home; usable M2 5 138 / 7 500 (31.5 % lost; per 0.1 m TCP-height bin 61–78 % usable, 0.4–1.7 m). With the D43 fallback step: usable M2 7 488 / 7 500 (12 D34-masked; 0.7 m bin 505 / 512, 0.8 m 640 / 645, every other bin complete). | `diag-goal-stats-m2-20261124T125327Z-61324497`, `diag-goal-stats-m2-fallback-20261124T125808Z-19a23266` |
| `train-t1` smoke after D43 | **Pass.** 4 096 envs, zero action, 7 000 steps: standing fraction 1.000; 235 733 accepted goals, 100 % M2, kept goals 0; distinct M2 goals visited 7 389 of 7 488; fallback steps 80.0 / 1000 transitions, steps 264.5 / 1000; 120 130 env steps/s; generator 3.7 ms per step. | `diag-preset-train-t1-v11-20261124T125935Z-ae75cc60` (commit `99ce67c`) |
| T1 2.1.0 (D44) | **Pass.** Full T1 validation 8/8; metrics (73 390 rows), trial summaries (120) and trajectories byte-identical to the T1 2.0.0 reference. T1 vs T3 observation for the same state: same 9 terms, order and dims (95); robot states identical over 340 steps; max observation difference 0.0 (goal command copied from T1). T2 hold (6 000 episodes) and A3a (600) byte-identical to their references after moving the observation functions into the shared module. CPU suites: T3 20/20, T1 + T2 120/120. | `diag-reg-t1-v21-20261124T130420Z-949b131f`, `diag-obs-t1-20261124T130441Z-de1a5c07`, `diag-obs-t3-20261124T130520Z-b941319f`, `diag-reg-t2-hold-v11-20261124T130441Z-0be44e01`, `diag-reg-t2-a3a-v11-20261124T130441Z-df3b1638` |
| CPU suites, release tree v1.1 (code 0.9.0) | **T3 20/20; T1 + T2 120/120.** | `diag-cpu-t3-v11-final-20261124T135416Z-3281be9d`, `diag-cpu-t1t2-v11-final-20261124T135416Z-6cd9044b` |

---

### 11.2 v1.2 Part A results (2026-11-26)

Verified on the branch using image `sha256:b52a521085e561319e84e79e157b8cd8846e1a5089fb946d8e3909f4a6c0f8f4`. This is environment validation with scripted zero actions, not learned turning/tracking performance.

| Check | Result | Evidence under `repos/robot_lab/logs/t3/` |
|---|---|---|
| Focused CPU sampler/eval checks | 24 passed, 2 deselected (million-goal and stored-segment recheck); includes D46 boundary/above-1.10 m, switch, exhaustion, home detour, empty eligible sets and V0 equivalence | `diag-v12-cpu-checks-20261126T105721Z-5ee9e293` |
| File determinism and no-route error | 2 passed; regenerated v6 NPZ bytes identical | `diag-v12-file-identity-20261126T110124Z-210177b3` |
| T1/T2/train-t1/train-t1t2 regression | Byte-identical raw observation/action/command/termination/state arrays in fresh processes, 8 envs × 1200 zero-action steps each, against fresh pre-change f6302ae captures. This does not rerun the historical full T1/T2 target suites | `diag-v12-reg-t1-20261126T105837Z-a91db16b`, `diag-v12-reg-t2-20261126T110015Z-e97f45fe`, `diag-v12-reg-train-t1-20261126T110041Z-1bae78b6`, `diag-v12-reg-train-t1t2-20261126T110109Z-dd8158c7` |
| New train-t3 reference | 8 envs × 1200 steps; second fresh process byte-identical. Path and hash in artifacts_manifest.json | `diag-v12-train-t3-reference-20261126T105809Z-c3a61120`, repeat `diag-v12-train-t3-repeat-20261126T110139Z-7e5e5585` |
| Eval v6 | 2112 core + stress episodes; T1 points below 0.30 m: **0**. V0 arrays byte-identical to v5; moving S3: 32 mid + 32 high. Array digest `e300fcda66717e8857c4e33476926806731703bb1bf9600817e137d99902d9fe`; file SHA-256 `1c3c69c30e59552fe14c9d1f6733ac951e487e5020b9deebe2dd06aa15132962`. Pools unchanged; v5 archived as superseded | `diag-v12-eval-set-v6-20261126T105553Z-4b0127c0` |
| In-env counters | 4096 envs × 204.4 s including warmup/profile, 321548 transitions. No kept goal or exhaustion/fallback. Minimum emitted moving height 0.3007265 m; no below-floor env-step. No fall/safety/drift/invalid-state termination; time-outs only | `diag-v12-in-env-counters-20261126T110209Z-a046430b` |
| Stranding rule rates | Goal-only step: 0.5010 %; forced step from invalid current target: 0.4954 %; remaining-segment recheck: 0.8447 %. All below 1 %. M1 height rejections: 477/147202 candidates (0.3240 %); wheel-zone rejections 12 | Same counter run |
| Accepted mode mix | M1/M2/M3 = 56.09/25.87/18.04 %; measured standing share 20.032 %. Draw weights stay 50/25/25 | Same counter run |
| Throughput | 101426.5 env-steps/s, 10000 timed steps at 4096 envs. Separately profiled generator: 6.799 ms/step (18.69 % of profiled step). Not a matched reward/PPO throughput result | Same counter run |

The ordinary run did not exhaust a draw, so real-asset fallback routing was not exercised there. Synthetic tests exercise the routing logic and its required certificate callback; the runtime/builder callback uses the existing USD leg/clearance checker. Reward/PPO and payload gates remain separate.

### 11.3 S3 performance investigation (2026-11-26; stopped at throughput gate)

Researcher clarification: preserve **immediate** S3 termination. Only F2/F3 have a five-step debounce. The non-wheel scope, collider geometry, 5 mm margin, existing numerical tolerance and geometric reason classification remain unchanged. No training preset disables S3.

Original-checker profiles used independent raw N(0,1) actions (seed 1781), reset seed 17, training preset train-t1. Every invocation was a fresh process in its own tmux session; GPU availability was checked before each run. Each case requested 24 steps, with a 120 s budget checked between complete steps. Candidate counts below are totals of GPU collider-AABB body/ground candidates, not self-pairs. Short profiles include startup transients; they are not steady throughput measurements.

| Envs | Actions | Completed steps | Checker ms/step | Candidate body/ground pairs |
|---|---|---|---|---|
| 64 | zero | 24 | 1.368 | 1 |
| 64 | N(0,1) | 24 | 191.918 | 226 |
| 512 | zero | 24 | 1.305 | 1 |
| 512 | N(0,1) | 24 | 1386.274 | 1682 |
| 1024 | zero | 24 | 1.386 | 1 |
| 1024 | N(0,1) | 24 | 2902.410 | 3499 |
| 4096 | zero | 24 | 4.480 | 5 |
| 4096 | N(0,1) | 13 | 9505.438 | 6038 |

Evidence: `diag-clearance-profile-{64,512,1024,4096}-{zero,random}-*/artifacts/profile.json`, individual `steps.jsonl`, and recorded pre-reset body states under `repos/robot_lab/logs/t3/`. At 4096 random-action envs the original checker used 92.7 % of runtime (excluding separately timed diagnostic work). Hypothesis confirmed: benign zero actions rarely trigger CPU work; random actions trigger many candidates. The original ground-only consumer also computed and discarded self-clearance rows.

Implementation order and equivalence:

1. Body-level GPU culling with a conservative additional 5 mm broad-phase guard; unchanged CPU collider-bound and physical surface tests; omit unrelated self-pair work. Preserve the historical float32 environment gate. Replay matched every decision and reason over 228352 recorded env-steps. Checker time on the 4096 random-action recording: 29.554 ms/step (`diag-clearance-culled-cpu-equivalence-20261126T124144Z-505d2848`).
2. Candidate-only batched float64 GPU collider/plane support test (`reach_height/ground_gpu.py`), using the same polytope vertices, capsule endpoints/radii, normalized quaternions, collider-bound gate, unresolved classification and tolerance. Within 1e-9 m of a numeric threshold, use the CPU oracle. The CPU path remains available as `GroundClearance.use_gpu = False` for diagnostics. The first GPU implementation evaluated unnecessary surfaces; it was narrowed to candidate colliders before the runtime throughput check.
3. Replay including a separate original-checker recording of physically injected fallen robots: **228672 env-steps, zero decision mismatches, zero reason mismatches**, including 62 low-base env-steps. Evidence: `diag-clearance-gpu-fallen-equivalence-20261126T124548Z-99730d26/artifacts/equivalence.json`, fallen recording `diag-clearance-profile-64-fallen-20261126T124536Z-806a1f3d`. This is recorded-state equivalence, not exhaustive proof or a rerun of the full historical T1/T2 suites. One earlier fallen-recording attempt produced no profile artifact and was not accepted.

Runtime checks requested 500 steps at 4096 envs with independent N(0,1) actions, without recording states. The 120 s budget limited each run to the completed count below. Steady figures exclude the first 20 steps; adjusted throughput subtracts separately timed diagnostic work, while raw figures include it.

| Preset / diagnostic | Completed steps | Steady raw env-steps/s | Steady adjusted env-steps/s | Steady checker ms/step | Evidence run |
|---|---|---|---|---|---|
| train-t1, S3 enabled | 156 | 5259.96 | 5265.49 | 1.785 | `diag-clearance-random-gpu-train-t1-20261126T124625Z-93f636d9` |
| train-t1t2, S3 enabled | 157 | 5275.30 | 5280.89 | 1.775 | `diag-clearance-random-gpu-train-t1t2-20261126T124850Z-f72baad9` |
| train-t3, S3 enabled | 154 | 5169.43 | 5174.81 | 1.799 | `diag-clearance-random-gpu-train-t3-20261126T125114Z-88c68319` |
| train-t1, S3 disabled, diagnostic only | 157 | 5266.84 | 5271.24 | 0.024 | `diag-clearance-disabled-crash-diagnostic-20261126T125338Z-8787e82f` |

All four exited 0; no segfault or contact/patch/found-lost overflow warning was found. The original 4096-env random profile also exited 0. The earlier stack-probe segfault is **not reproduced or explained**; these bounded runs do not establish that longer runs cannot crash. Existing mesh-cooking diagnostics remain present; no evidence identifies a GPU buffer overflow. PhysX capacities were not changed: rigid contacts 8388608, rigid patches 163840, found/lost pairs 2097152, found/lost aggregate pairs 33554432, total aggregate pairs 2097152, collision stack 67108864 bytes, heap 67108864 bytes, temp buffer 16777216 bytes.

**Stop gate:** 80 % of the earlier 108–122k range is 86.4–97.6k env-steps/s; the measured 5.2–5.3k fails this target. Disabling S3 produces essentially the same throughput, so the remaining bottleneck is outside S3; its location has not been profiled. Stop as instructed: no 4096-env PPO preflight retry, B-5 smokes, or payload implementation after this gate. Proposed next options: profile the complete step (physics, contact terms, resets and command sampling), then optimize the measured hot path with equivalence checks; or explicitly revise the performance/environment-count requirement. S3 relaxation is neither implemented nor required by the evidence.

### 11.4 Full-step profile and performance-gate clarification (2026-11-26)

Researcher lifted the performance gate for B-5: correctness is evaluated independently of speed. Run all three 4096-env, 200-iteration smokes sequentially, without tuning; do not start payload work on a failed B-5 result. The prior §11.3 stop describes the earlier instruction, not a remaining performance prerequisite.

**Zero-action regression.** The same `evaluation/t3_env_tests.py --phase speed --task t3 --preset train-t1 --num-envs 4096 --steps 7000`, 20 warmup steps, image and GPU gave 104565.35 env-steps/s (39.172 ms/step), versus 120129.76 (34.096 ms/step) in `diag-preset-train-t1-v11-20261124T125935Z-ae75cc60`. Current run: `diag-zero-regression-current-7000-20261126T131607Z-58fa47df` (304.5 s container wall). Goal-transition counts, visited-goal count and timeout count match; no safety terminations. Current code includes baseline rewards and the S3 optimization. Part A does not change this preset's sampling configuration.

Matched synchronized zero-action profiles (200 measured steps after 20 warmup) gave 37.190 ms/step with rewards and 33.928 ms/step without them: +3.262 ms/step, principally reward math/history plus physical wheel-contact support. Contact terminations remain about 0.16/0.13 ms in both cases, and the goal sampler draw is 2.07/2.11 ms. Thus new rewards explain most of the smaller zero-action difference; these short synchronized profiles do not establish the cause of the remaining 1.8 ms difference to the historical long run. Evidence: `diag-full-step-zero-baseline-20261126T132705Z-c3274dd4`, `diag-full-step-zero-no-rewards-20261126T132737Z-9c74d957`.

**Random-action full step, before name caching.** Train-T1, 4096 envs, raw independent N(0,1), action seed 1781, reset seed 17, 20 warmup + 160 measured steps. All timers synchronize CUDA; nested timers report inclusive/exclusive time separately. These diagnostic barriers and cProfile affect overlap, so timings are attribution measurements, not ordinary PPO throughput. Total step 767.021 ms; measured workload wall 122.776 s; complete profiling matrix container wall 218.2 s, below 45 minutes (three-step timer validation adds 26.0 s). Evidence: `diag-full-step-random-baseline-20261126T132807Z-0aaa2470/artifacts/`.

| Block | ms per control step | Scope |
|---|---|---|
| Physics | 37.908 | Four substeps total |
| Scene update | 2.641 | Four updates total |
| Scene write | 2.253 | Four writes total |
| Action processing / application | 0.163 / 0.324 | Application total over four substeps |
| Observations | 0.544 | Entire observation manager |
| All rewards | 3.338 | Includes manager work |
| rfm_core | 2.990 | Includes r_ac contact geometry: 1.810 |
| action_rate / action_smoothness / alive | 0.0157 / 0.0120 / 0.0115 | Return precomputed terms; component math is inside core |
| power / torque / torque_rate | 0.0111 / 0.0109 / 0.0107 | Return precomputed terms; component math is inside core |
| All terminations | 711.318 | Includes manager work |
| body_contact / arm_contact | 669.139 / 39.166 | Includes physical contact decisions and diagnostic names |
| time_out / fall_tilt / fall_height | 0.0276 / 0.2553 / 0.0586 | Individual terms |
| invalid_state / walk_away / ground_clearance | 0.3913 / 0.1448 / 1.7979 | Individual terms |
| Reset, complete | 3.207 | Nested rows below must not be added to this total |
| Reset root / joints events | 0.530 / 0.279 | Individual event calls |
| Reset scene / reward manager | 0.435 / 0.759 | Includes reward component-log reset |
| Commands, complete compute | 4.891 | Includes sampler update/draw below |
| GoalSampler draw / reset | 2.284 / 0.109 | Draw includes segment validation; fallback calls 0 |

Mean terminations/resets: 329.269 envs/step (8.039 %); no timeouts in this measured window. Contact sensor reports 3874.594 bodies with net force >1 N per step, across 2520.625 envs. This is a net-contact-body count, not a PhysX contact-point/manifold count. `steps.json` stores per-step counts; `profile.json` includes every timed command-resampling and manager-reset sub-block, and sampler draw/fallback counters.

Top three bottlenecks and proposed behavior-preserving fixes:

1. Body-contact term: 669.139 ms/step. cProfile attributes the bulk to repeatedly fetching `ContactSensor.body_names`, which queries the entire PhysX `prim_paths` list once per selected body. Proposed trivial fix: cache immutable sensor body names after scene initialization, preserving index order, forces, threshold, outputs and reason lists.
2. Arm-contact term: 39.166 ms/step, the same metadata lookup. The same name cache addresses it. No sensor filtering or force threshold change.
3. Physics fetch/results: 37.908 ms over four substeps (cProfile: about 36.9 ms/step in `fetch_results`). Profile collision workload/device transfers before proposing a change; keep timestep, solver, geometry and collision filtering unchanged. No physics fix implemented.

**Sync/loop inventory.** `sync_inventory.json` conservatively lists source file, line, function and expression for `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `nonzero()`, tensor-to-Python candidates (`bool/int/float`) and Python loops in the instrumented managers and suite modules. Conditional, evaluation and profiling branches are included explicitly as potential sites, not all claimed to have executed. `cpu.prof` and `cpu_top.txt` identify executed Python call paths. Key live paths: `ManagerBasedRLEnv.step` reset-ID `nonzero`; IllegalContact hit-ID extraction, CPU force rows and per-hit reason loops; ClassifiedContact hit IDs/dictionaries; S3 dynamic candidate extraction, CPU reason codes and rare CPU fallback; GoalSampler's draw/recheck masks, Python retry loop, tensor-to-bool/count conversions and per-env fallback; CommandTerm command-resample `nonzero` and reset `.item` metrics; reward/termination-manager reset scalar `.item`; action/reset subset checks; sensor-buffer refresh dynamic indices and PhysX writes. r_ac uses GPU physical-surface support; it does not run the expensive terrain/self classifier. The PhysX prim-path metadata lookup is expensive CPU work, not evidence of a tensor GPU→CPU transfer.

The only additional optimization authorized by the researcher's trivial-change exception is the immutable sensor-name cache in `IllegalContact.__init__`. **Accepted after strict trace equivalence:** 4096 envs × 24 independent N(0,1) action steps, all observation/action/command/state/reward arrays, every termination flag, and body/arm/S3 geometric reason strings byte-identical. Reference: `diag-contact-cache-reference-20261126T134534Z-def4a2b4`; comparison: `diag-contact-cache-equivalence-20261126T134706Z-f5ca6235` (no different/missing/new arrays). This limited trace is not exhaustive proof; the cache only stores fixed sensor metadata and does not touch force values or decisions. No reward/PPO parameters, termination semantics, reset RNG, timestep or solver settings are changed.

## 12. Extensions (not in v0.3)

| ID | Extension |
|---|---|
| T3-C | Moving circle. MUST use T1's circle parameters unchanged (0.05 Hz, 2 s quintic lead-in, full period). |
| T3-R | Rough terrain (F_T already uses terrain height). |
| T3-L | Lateral velocity commands. |
| E-DR | DR evaluation condition, after WP1 defines DR. |

---

## 13. Open items

| # | Item | Default |
|---|---|---|
| 3 | Wheel K_d (s_w fixed by D22) | K_d = 20 (current asset config) |
| 13 | Payload mass | Defined by TASK_T4.md: domain randomization only, with no payload observation for actor or critic. Implementation/acceptance pending. |

Closed by the v1.2 decisions: item 1 (0.10 m moving minimum replaced by D46's 0.30 m floor) and item 12 (wheel yaw authority, D45). The scripted skid test produced no yaw; learned turning remains a controller matter and policies may step to turn (WP5 caveat).

Closed in v0.9: 14 (T1 observation layout, D44). Closed in v0.5: 4 (F2, F3 and the drift rule in T1: implemented, A14 passed 2026-11-23). Closed in v0.4: 6 (lowest base height, D26), 7 (pool size, D30), 8 (S3 success rule, D28), 9 (body box, D29), 10 (M2 margins, D28), 11 (A5 height coverage, D27). Closed earlier: 2 (D18/D25), 5 (Section 10).

---

## 14. Sources

1. K. Jiang, Z. Fu, J. Guo, W. Zhang, H. Chen. *Learning Whole-Body Loco-Manipulation for Omni-Directional Task Space Pose Tracking with a Wheeled-Quadrupedal-Manipulator.* IEEE RA-L, 2025. Sec. III-C (action space, Eq. 2), Sec. IV-A (Eq. 4, 6), Sec. V-B (failure conditions, Eq. 15, 16, Table III), Table IV.
2. Z. Fu, X. Cheng, D. Pathak. *Deep Whole-Body Control.* CoRL 2022. Sec. 2, Tables 1–4, Fig. 5, 7.
3. Deep Whole-Body Control code: `widowGo1.py` (frame: lines 597, 1353; goal generator: 1316–1350; termination: 937–963; command zeroing: 842; metric normalization: 745–750), `widowGo1_config.py`.
4. M. Liu, Z. Chen, X. Cheng et al. *Visual Whole-Body Control for Legged Loco-Manipulation.* CoRL 2024. Sec. 3.1, App. C.1, App. E Table 4.
5. Coding-agent repository reports (2026-11-23): T1/T2 action layout, EE frames, T2 map limits, terminations, Isaac Lab v2.3.2 components; T3 measurement run and pool builds.
6. Project plan "Semester Thesis": WP1 targets, Benchmark Task Suite T1–T5.
