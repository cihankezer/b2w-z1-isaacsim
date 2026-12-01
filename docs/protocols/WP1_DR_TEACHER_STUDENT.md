# WP1 Steps 2–3 — Domain-Randomized Teacher and Proprioceptive Student

Target path in repo: `docs/protocols/WP1_DR_TEACHER_STUDENT.md`
Version: **v0.4 (decisions §11 approved, body updated to match, stop gates §8 approved; nothing implemented)**. Date: 2026-11-27; v0.2 and v0.3 2026-11-29; v0.4 2026-11-30. Open source items checked 2026-11-29 (§6.2).
Labels: **verified in code**, **verified at runtime**, **inferred**, **proposal (needs approval)**.

## 1. Purpose and scope

WP1 step 1 (nominal baseline v0.9, `BASELINE_REWARD_PPO.md` B-D13) is closed. Steps 2 and 3 add:

- **Step 2:** a teacher trained with PPO under domain randomization (DR). The teacher sees privileged simulator state through an encoder.
- **Step 3:** a student that keeps the teacher's policy, replaces the privileged encoder by an estimator over proprioceptive history, and is fine-tuned with PPO.

The reward (§3 of `BASELINE_REWARD_PPO.md`), its parameters and the PPO hyperparameters stay as frozen in v0.9. The 95-d `policy` observation, the 22-d action and the termination set are unchanged. T4 becomes an evaluation task (§7).

## 2. What the source paper states

Source: Jiang et al., LimX W1, arXiv:2412.03012 v2, §III-B (read 2026-11-27).

| Item | Paper | This document |
|---|---|---|
| Teacher encoder | "MLP privilege encoder", input "contact forces, friction coefficient, EE twist, etc.", latent z ∈ ℝ³², trained together with the policy by PPO | Adopted (§5) |
| Student | Copies the teacher as warm start; "MLP privilege estimator" from "10 frames of proprioceptive observation history" → ẑ; loss Mean(‖ẑ − sg[z]‖²); policy fine-tuned with PPO | Adopted (§6) |
| Budgets | 7000 iterations × 24 steps (teacher), 4000 (student), 4096 envs | §8 |
| Critic input | **Not stated**; only says e_cb should go "at least" to the critic | Approved: critic gets the policy observation and the scaled privileged group (§5) |
| DR quantities and ranges | **Not stated** ("We add domain randomization"; terrain height field) | All ranges in §3 are **ours** |
| Network sizes, PPO settings, privileged list with dims | **Not stated** | Ours, approved (§4–§6, §11) |
| Curriculum, decaying entropy, PPO + SAC | Mentioned, not specified | **Not adopted** (unchanged from v0.9) |

## 3. Domain randomization (approved, §11 decisions 1–2 and 8)

Simulation: dt 0.005 s, decimation 4, policy 50 Hz (verified in code, `standing_ee/env_cfg.py:118-121`). Currently the only physics event is `nominal_material` (friction 1.0 at startup, `standing_ee/env_cfg.py:80-82`). Resets randomize only joint positions ±0.05 rad and base yaw (`reach_height/env_cfg.py:50-57`) (verified in code).

Friction, base mass, link masses and base CoM are sampled **once at startup**, per env, from the DR generator, and stay fixed for the run. Payload, motor strength and latency are sampled **at every reset**.

| ID | Quantity | Distribution | When | Granularity | Implementation | Status |
|---|---|---|---|---|---|---|
| DR-m | Payload mass at the TCP | P(0) = 0.2, else U[0, 2] kg | reset | per env | **Reuse** `PayloadEvent`, `PayloadCfg` (verified in code: same values already, `walk_reach/payload_cfg.py`), composite inertia, feasibility goal filter, guaranteed fallback; changed write rule, Interaction 3 below | approved |
| DR-μ | Friction coefficient (static = dynamic) | U[0.3, 1.5] | startup | per env, one value for all robot shapes | Replaces `nominal_material` in DR presets. Wrapper around `randomize_rigid_body_material` (stock samples per shape from the global RNG): one value per env, DR generator. DR presets set the **ground** material to `friction_combine_mode = "multiply"`, μ 1.0, so the effective μ equals the robot sample (PhysX priority multiply > average; robot USD has no physics material, §6.2 item 2) | approved |
| DR-mb | Base mass scale | U[0.9, 1.15] | startup | per env | Wrapper around `randomize_rigid_body_mass` (scale from default mass, recompute inertia) on `base_link`, DR generator | approved |
| DR-cb | Base CoM offset | U[−5, 5] cm per axis | startup | per env | Wrapper that starts from the nominal CoM snapshot and uses the DR generator (stock `randomize_rigid_body_com` adds to the current CoM and uses the global RNG, §6.2 item 1) | approved |
| DR-ml | Other link mass scales | U[0.9, 1.1] | startup | per env, per body | Wrapper around `randomize_rigid_body_mass` on the N_l = 26 bodies with mass ≥ 0.01 kg other than `base_link` and `link06` (§6.2 item 5), DR generator | approved |
| DR-k | Motor strength | legs U[0.9, 1.1], arm U[0.8, 1.2], wheels U[0.9, 1.1] | reset | per env, per joint | New event: scale PD stiffness, damping **and** effort limit by k (implicit actuators: the PhysX drive computes and clips the torque, so a pure torque scale does not exist; scaling all three scales both the PD response and the saturation). Wheels are velocity drives: scale damping and effort limit | approved |
| DR-ℓ | Action latency | k ∈ U{0, 1, 2, 3, 4} physics substeps (0–20 ms) | reset | per env | New delay buffer in `StandingAction.apply_actions`: for the first k of the 4 substeps of a policy step, keep the previous target. k = 4 equals one full policy step of delay | approved |

**Rules (approved):**

- **RNG.** All DR sampling uses its own generator, as the payload does (D-T4-5). The command/goal random stream must stay byte-identical with DR on or off. Stock Isaac Lab events draw from the global torch RNG, so every DR term is a wrapper with the DR generator (test DR-A1).
- **Reward unchanged.** The weighted power/torque terms (B-D8) keep using the **nominal** resolved limits, not the DR-scaled effort limits, so the reward is the same function in all envs.
- **Composition order.** Startup: friction → base and link mass → base CoM. Reset: payload composite → motor strength → latency → command reset (payload must still precede the goal filter, `env_cfg.py` `PayloadEventsCfg`).
- **Interaction 1, link06 mass vs payload (resolved).** `payload.py` composes from a nominal link06 snapshot (D-T4-4), so link06 is excluded from DR-ml; the payload covers its mass uncertainty.
- **Interaction 2, arm strength vs feasibility (resolved).** The feasibility screen allows |τ| ≤ 0.8·k·τ_max (D-T4-7). DR training uses the **pinned k = 0.8 artifact for all envs** (A-T4-8 passed, TASK_T4.md §14: coverage at 2.0 kg = 1.0 in every set and band, so with v1 payload settings the filter never fires). No per-env k·τ_max plumbing. For envs with sampled arm strength above 0.8 the screen is conservative. Nominal evaluation keeps k = 1.0 (`PayloadCfg` default).
- **Interaction 3, payload vs startup DR (TASK_T4.md §12; design requirement).** Current code (verified in code, `walk_reach/payload_runtime.py:93-101, 118-139`): `PayloadEvent.__init__` snapshots the full mass/CoM/inertia buffers when the event term is built (before startup events run), and `apply()` writes these full buffers for every changed env, so a payload reset would overwrite the startup DR of every body. Requirement: `PayloadEvent.apply()` reads the **current** mass/CoM/inertia from the PhysX view right before writing, changes **only link06** (nominal link06 + payload composite), and writes all other bodies back **as read**. Test DR-A6. Implementation (2026-11-30, after the GPU DR-A6 check, verified at runtime): writing back a fresh read-back inertia drifted (PhysX re-diagonalizes every written inertia in float32 without a fixed point; tensor relative error 6e-5 after 1000 resets), so mass and CoM are read live and the inertia of every body is the value read at the env's first payload write (`payload.live_buffers`), which keeps the error at one round trip.
- **Friction combination (decided).** DR presets: ground `multiply`, μ 1.0, effective μ = robot sample. Nominal presets keep ground and scene default `average`, μ 1.0 (test DR-A5). The privileged value is the effective coefficient; the per-shape combine mode PhysX uses after the friction write is checked at runtime (DR-A2-μ).
- **No other DR** (no pushes, observation noise, terrain, PD-gain randomization separate from strength, curriculum). Observation corruption stays off. Each would need a separate approval.

## 4. Privileged observation group (approved, §11 decision 3)

New Isaac Lab observation group `privileged`, no corruption, concatenated, ordered as below. Inputs to the teacher encoder and, together with the policy observation, to the critic. Fixed affine scaling maps each DR parameter's range to [−1, 1]; physical signals are scaled by a nominal magnitude. rsl_rl empirical normalization stays on for the critic (v0.9). The encoder input uses the fixed scaling only, so z has a stationary input definition across teacher and student phases.

| Slice | Term | Dims | Scaling |
|---|---|---|---|
| 1 | Payload mass m | 1 | (m − 1.0) / 1.0 |
| 2 | Effective friction μ (= robot sample in DR presets, ground `multiply`) | 1 | (μ − 0.9) / 0.6 |
| 3 | Base mass scale | 1 | (s − 1.025) / 0.125 |
| 4 | Base CoM offset (base frame) | 3 | c / 0.05 m |
| 5 | Other link mass scales (fixed body order, resolved by name) | N_l = 26 | (s − 1) / 0.1 |
| 6 | Motor strength, action-joint order (12 legs, 4 wheels, 6 arm) | 22 | legs/wheels (k − 1)/0.1, arm (k − 1)/0.2 |
| 7 | Latency k | 1 | k/2 − 1 |
| 8 | Wheel contact forces, 4 `*_foot` bodies (the wheels on B2W, verified in code: `WHEELS = *_foot_joint`), net force in the base frame. Source (verified in code, `dr_runtime.PrivilegedObs`): only `data.net_forces_w` of the existing unfiltered `contacts` ContactSensor (`{ENV_REGEX_NS}/Robot/.*`), rotated into the base frame; no `friction_forces_w` or `force_matrix_w` | 12 | f / 215 N (nominal weight per wheel: 860.9 N total, verified at runtime in the PhysX probe), clipped to ±5 |
| 9 | TCP twist in the base frame (linear, angular) | 6 | v / 1.0 m/s, ω / 3.0 rad/s |

Total: **47 + N_l = 73** dims. N_l = 26: bodies with mass ≥ 0.01 kg other than base_link and link06 (4 hip, 4 thigh, 4 calf, 4 foot, head_Link, tail_link, link00–link05, gripperStator, gripperMover; §6.2 item 5). The threshold excludes the 7 near-zero sensor links (≤ 4.2e-12 kg) and the 1 g `world` body. The body list is resolved by name at runtime and recorded.

Note (2026-11-30): a filtered diagnostic sensor (wheels vs ground, `track_friction_forces`) gave |F_t|/|F_n| ≈ 0.28 for every μ during sliding, which contradicts the momentum measurement; this readout is unexplained and is not used anywhere in the task (only in `wp1_dr_checks.py --check friction`, as information). Only the wheels' contacts are included. Any other non-wheel body contact already terminates the episode (`body_contact`, `arm_contact`), so it has no informative value while alive.

With DR off (evaluation, regression), every slice takes its nominal value (m = 0, μ 1.0, scales 1, offsets 0, k = 1, latency 0).

## 5. Teacher (step 2; approved, §11 decisions 3–4)

```
z      = E(priv)                        E: MLP [256, 128] → 32, ELU            (sizes: ours, approved)
a      ~ π([obs_95, z])                 π: MLP [512, 256, 128], ELU (as v0.9), input 127
V      = V([obs_95, priv])              critic: MLP [512, 256, 128], input 95 + 73 = 168
```

- E is trained end-to-end through the PPO surrogate loss of π. The critic takes the policy observation and the same scaled privileged group, not z, so value learning does not shape z (paper silent; our choice).
- PPO settings: v0.9 unchanged (std 0.25, entropy 0, adaptive LR, 24 steps, 5 epochs, 4 minibatches).
- **Reverses** "actor and critic get the same observation" (B-D7, §2 table) for the WP1 teacher/student presets only. Nominal baseline v0.9 is unchanged and stays the reference.

## 6. Student (step 3; approved, §11 decision 4)

```
h_t    = [x_{t−9..t} for each term x]   term-major (§6.2 item 4); terms of the proprioceptive slice obs_95[0:72]
                                         (joint_pos 22, joint_vel 22, base_ang_vel 3, projected_gravity 3, previous_action 22)
ẑ      = S(h_t)                         S: MLP [512, 256] → 32, ELU, input 720      (sizes: ours, approved)
a      ~ π([obs_95, ẑ])                 π copied from the teacher
L_est  = mean ‖ẑ − sg[E(priv)]‖²        E frozen (teacher's encoder)
```

- **Warm start:** copy π, std, critic and normalizers from the teacher's final checkpoint. E is kept frozen and used only to produce targets.
- **Training:** each iteration runs student rollouts with ẑ. PPO updates π and the critic. S is updated by L_est on the same minibatches. In student v0.1, ẑ is **detached** in the PPO loss (approved), so S is trained only by regression. The paper does not say whether the PPO gradient reaches S.
- The critic stays asymmetric (privileged) in fine-tuning. At deployment only obs_95 and h_t are needed.
- **History source:** an observation group `proprio_history` built with Isaac Lab group `history_length = 10`: flattened per term, oldest first, term-major (not frame-major); reset-filled with the first post-reset frame (verified in code, §6.2 item 4; test TS-A4).

## 6.1 Mapping onto rsl_rl 3.1.2 (verified in code: image `isaac-lab:2.3.2`, stock RECORD-verified rsl_rl)

| Need | Exists | Must be written |
|---|---|---|
| Separate actor/critic observation sets | `obs_groups` (`{"policy": [...], "critic": [...]}`, `utils.resolve_obs_groups`); `ActorCritic` concatenates groups per set | Config only: `critic: ["policy", "privileged"]` |
| Encoder feeding the actor | No. `ActorCritic.actor` is one MLP over the concatenated `policy` set | `ActorCriticPrivEncoder` (subclass of `ActorCritic`): E, π on [obs, z], act/act_inference/evaluate overrides, separate normalizer per group |
| Estimator + latent regression + PPO | No. `Distillation` / `StudentTeacher` do **action** behaviour cloning (`loss_fn(actions, privileged_actions)`, `distillation.py:130`), not latent regression, and no PPO | `ActorCriticStudent` (π, S, frozen E) and `PPOWithEstimator` (subclass of `PPO`, adds L_est in `update`; needs the privileged and history groups in the rollout storage, which stores the obs TensorDict: verified in code, every env group is stored, §6.2 item 3) |
| Selecting a custom class | `OnPolicyRunner` resolves `class_name` with `eval` in its own module namespace (`on_policy_runner.py:416-422`); robot_lab `train.py` accepts only `OnPolicyRunner` / `DistillationRunner` (`train.py:202-207`) | Approved: register the three classes into `rsl_rl.runners.on_policy_runner`'s namespace on `import robot_lab.tasks` (rsl_rl files stay unmodified; recorded in the manifest), plus a smoke test that the classes resolve through `OnPolicyRunner`'s `eval`. Not chosen: own runner subclass + own train entry script |
| Teacher → student warm start | `load` loads whole state dicts | Partial-load function mapping teacher keys (π, std, critic, normalizers, E) into the student module |
| Policy evaluation | `eval_t1.py --controller policy` loads an `ActorCritic` actor (verified in code, earlier) | Controller support for both new modules, including the history buffer |
| Export (ONNX/JIT) | Isaac Lab exporter assumes a plain actor MLP | Deferred to WP5 |

## 6.2 Verification of open items (2026-11-29; source inspection only, no simulator run)

Sources: Isaac Lab checkout `repos/IsaacLab` at tag `v2.3.2` (`37ddf6268`), which is the copy the containers run (mounted over the image copy by `isaac/isaac_env.sh`, installed editable). rsl_rl: stock PyPI wheel `rsl_rl_lib-3.1.2-py3-none-any.whl` (sha256 `406867356b70920e99ed8fd12c5b3463a64895407cc3ed96c917fddb9bfae06d`), read outside the image; the image copy was RECORD-verified as stock in the earlier session and was not re-hashed now. Line numbers refer to these sources.

| # | Item | Status | Facts |
|---|---|---|---|
| 1 | `randomize_rigid_body_com` | **verified in code** | `isaaclab/envs/mdp/events.py:400`, `randomize_rigid_body_com(env, env_ids, com_range: dict[str, tuple[float, float]], asset_cfg: SceneEntityCfg)`. Samples one offset per env (`math_utils.sample_uniform`, i.e. global `torch.rand`, CPU), applies the **same** offset to all selected bodies, and **adds it to the current** `root_physx_view.get_coms()` (not to a stored default). In `mode="reset"` the offset therefore accumulates over resets (random walk). Contrast: `randomize_rigid_body_mass` (`events.py:286`, class) restores `default_mass` before applying the operation, so it does not accumulate. Consequence for DR-cb: needs a wrapper that starts from the nominal CoM snapshot (and uses the DR generator, §3 RNG rule) |
| 2 | Friction combine mode | **verified in code and USD (2026-11-29); one PhysX-internal step inferred** | Ground (`standing_ee/env_cfg.py:48-49`, `GroundPlaneCfg`) and the scene default material (`sim.physics_material`, `env_cfg.py:123-124`) are `RigidBodyMaterialCfg` with the default `friction_combine_mode="average"`, `restitution_combine_mode="average"` (`sim/spawners/materials/physics_materials_cfg.py:47, 57`); the resolved `params/env.yaml` of the v0.9 run shows `average` for both. The robot spawn sets no material (`physics_material: null`). `randomize_rigid_body_material` writes only static/dynamic friction and restitution per shape (`set_material_properties`), not the combine mode. No overlay code sets a combine mode or another material event (grep). **Robot USD** (read with `pxr` from the image, CPU-only container, no GPU, no network; script, output, image ID and layer hashes in `repos/robot_lab/logs/wp1/usd-material-probe/`, hashes in `walk_reach/data/artifacts_manifest.json` `wp1_usd_material_probe_20261129`): the composed stage of `robots_usd/b2w_z1_gripper.usd` (13 layers: B2W_rl and Z1_gripper description/physics/base/robot/sensor layers, `RealSense/d405.usd`) contains **no prim with `PhysicsMaterialAPI` or `PhysxMaterialAPI`**, hence no static/dynamic friction and no `physxMaterial:frictionCombineMode`/`restitutionCombineMode` anywhere, and **no `material:binding:physics` relationship**; all 62 bindings are all-purpose (visual) `material:binding` with default strength, and the asset has no physics scene. 61 collision prims (same count as the runtime PhysX prim probe): 40 have no binding at all (base/hip/thigh/head/tail/lidar-cage primitives, Z1 link00–link06 cylinders, `camera_collider`, 16 `ring_collider_*`); 13 `wrist_d405` cradle/lip/arm/ear boxes inherit the visual material `wrist_d405/Looks/petg`; the 8 calf/foot `Scene` Xform colliders have no binding, their child `mesh` binds visual `磨砂铝合金_008/_031` (calves) or `黑色硅胶` (the 4 wheel colliders); the 2 gripper `Scene` Xforms' child meshes bind visual `DefaultMaterial`. None of these 11 materials is a physics material. One external reference could not be opened offline (`lidar_link/.../OS0` → Nucleus `Sensors/Ouster/OS0/OS0.usd`); it adds no collision prim (collider count equals the runtime probe). **Answers:** no robot material uses `max` or `multiply` (no robot physics material exists); nothing in the asset, the overlay or the scene config sets `multiply` or `max`, so no override of that kind exists. The robot shapes start on the scene default material (`average`). **Inferred, not verifiable from source:** the combine mode of the per-shape materials that PhysX's tensor API uses when `randomize_rigid_body_material` writes friction (closed C++; PhysX's `PxMaterial` default is `eAVERAGE`); a runtime read-back (DR-A2) would settle it. With `average` on both sides: μ_eff = (μ_robot + 1.0)/2, so robot U[0.3, 1.5] gives μ_eff ~ U[0.65, 1.25], nominal 1.0. The §4 slice-2 scaling (μ − 0.9)/0.6 was written for [0.3, 1.5]; for μ_eff it would map to [−0.42, 0.58]. **Resolved by §11 decision 1:** DR presets use ground `multiply`, μ 1.0, so μ_eff = μ_robot ∈ [0.3, 1.5] |
| 3 | Rollout storage keeps all obs groups | **verified in code** | `storage/rollout_storage.py:49-53`: one buffer per key of the env's obs TensorDict (`obs.items()`), not filtered by `obs_groups`. `PPO.act` stores the full TensorDict (`algorithms/ppo.py:153`); `mini_batch_generator` returns the full TensorDict per minibatch (`rollout_storage.py:170, 189`). So `policy`, `privileged`, `proprio_history` (and any other group) are available in `update`. `resolve_obs_groups` does not reject groups that no set uses. Naming the group `privileged` (not `critic`) avoids the automatic `critic` default-set fallback. Storage is float32 (`torch.zeros`) |
| 4 | History ordering and reset | **verified in code** | `utils/buffers/circular_buffer.py:80-89`: `buffer` returns oldest first, newest last. History is kept **per term**: a group's `history_length` is copied to each term (`managers/observation_manager.py:550-552`) and each term is flattened on its own (`:423-424`) before the group concatenation. The flattened group is therefore **term-major**: [joint_pos_{t−9..t}, joint_vel_{t−9..t}, base_ang_vel_{t−9..t}, …], not [p_{t−9}, …, p_t]; the evaluation controller's buffer must reproduce this layout. Update: once per policy step, after resets (`envs/manager_based_rl_env.py:238`, `compute(update_history=True)`), and noise/clip/scale are applied before appending (`observation_manager.py:400-411`). Reset: `observation_manager.py:306-309` → `CircularBuffer.reset` zeroes the env's slots and `_num_pushes`; the next append (the first post-reset observation) fills all slots with that frame (`circular_buffer.py:137-139`) |
| 5 | N_l | **verified at runtime** (earlier run, read now) | `diag-t4-inertia-probe-20261126T184219Z-734e9c01/artifacts/inertia_probe.json` (train-t1 env, commit `f6302ae`, asset `b2w_z1_gripper.usd` unchanged since 2026-10-13): 36 PhysX bodies, total 87.757 kg; **no body has mass exactly 0**. Near-zero sensor links: `f_oc_link`, `f_dc_link`, `imu_link`, `lidar_link`, `logo_link`, `r_dc_link` (4.19e-15 kg each), `r_oc_ink` (4.19e-12 kg); `world` 0.001 kg. Literal rule (mass > 0, not base_link, not link06): **N_l = 34**. Excluding the 7 near-zero links (threshold 1e-6 kg, which is also `randomize_rigid_body_mass`'s `min_mass` floor): **27**. Also excluding `world`: **26** (4 hip, 4 thigh, 4 calf, 4 foot, head_Link, tail_link, link00–link05, gripperStator, gripperMover). Privileged total accordingly 81 / 74 / 73 dims |
| 6 | Which `train.py` | **verified in code and launch record** | robot_lab's: `repos/robot_lab/scripts/reinforcement_learning/rsl_rl/train.py` (unmodified checkout, imports `robot_lab.tasks` at line 105). Used by `run_suite_b5.py:57`, `run_sweep_t1.sh:14` and the v0.9 run (`diag-wp1-train-t1-3000-…/launch.txt`, `/workspace/repos/robot_lab/scripts/reinforcement_learning/rsl_rl/train.py`). It accepts runner `class_name` **`OnPolicyRunner`** or **`DistillationRunner`** only (`train.py:202-207`, else `ValueError`). Isaac Lab's own `scripts/reinforcement_learning/rsl_rl/train.py:198-201` has the same two-runner check. The policy/algorithm `class_name`s are resolved by `eval` in `rsl_rl/runners/on_policy_runner.py:416, 422` |

## 7. Presets and T4 evaluation (approved, §11 decision 6)

New presets. Code defaults and all existing presets are unchanged. `train-t4s` / `train-t4` stay registered and become **evaluation-only** once the DR presets work. They are not deleted, so that earlier results remain reproducible.

| Preset | Env base | Additions | Runner |
|---|---|---|---|
| `train-t1-dr-teacher` | train-t1 | DR §3 (incl. ground `multiply`) + `privileged` group | teacher (§5) |
| `train-t3-dr-teacher` | train-t3 v1.2 | DR §3 (incl. ground `multiply`) + `privileged` group | teacher |
| `train-t1-dr-student` | train-t1 | DR §3 (incl. ground `multiply`) + `privileged` + `proprio_history` | student (§6) |
| `train-t3-dr-student` | train-t3 v1.2 | same | student |

- **Order (approved):** teacher on train-t1 first, directly comparable to nominal baseline v0.9 on T1. train-t3 is the main WP1 result.
- Experiment names equal preset names. Outputs go to new log directories, so v0.9 checkpoints are never overwritten.
- **T4 as an evaluation task.** `t4_eval_set_v1` (TASK_T4.md §8: payload cells P0–P3 matched schedules, P4-OOD/P0′, switch cells) is run on the T3 eval env with `payload.fixed`, all other DR at nominal. Policies evaluated: student (deployable result), teacher with true privileged values (upper bound), nominal baseline v0.9 (reference without DR). Checkpoint inference for these evaluators is still to be written (TASK_T4.md §8.1).

## 8. Iteration budgets and stop gates (approved, §11 decisions 7 and 7a)

| Phase | LimX | This protocol | Expected wall time (inferred) |
|---|---|---|---|
| Smoke (teacher, student) | – | 200 iterations each, gates below | ≈ 5 min each |
| Teacher | 7000 × 24 steps | 7000 (approved); report every 50; gates at 1500 and 3000 below | ≈ 2.5–3 h (v0.9 train-t1 ran 3000 iterations in 3670 s at ≈ 80 k steps/s; DR, payload and train-t3 cost more, measured 71 k steps/s for train-t3 in B-5) |
| Student | 4000 | 4000 (approved) | ≈ 1.5–2 h |

**Stop gates (approved 2026-11-30).** Every gate is evaluated in its own process on a saved checkpoint (save interval 100). A failed gate means stop and report; no tuning without a researcher decision.

| Phase | When | Gate | On fail | On pass |
|---|---|---|---|---|
| Smoke, teacher and student | iteration 200 | No NaN/Inf; action std < 1.0; episode length increasing; record total and collection steps/s (replaces the deferred A-T4-6 for planning, TASK_T4.md §11) | stop and report | full run |
| Teacher | iteration 1500 | **Nominal check:** DR and payload off (privileged group at nominal values, §4); T1 evaluation survival ≥ 0.85 and position error ≤ 0.20 m | stop and report | continue |
| Teacher | iteration 3000 | **Plateau check** of tracking, plus **linear probe of z** for payload mass and for friction on held-out DR rollouts: R² ≥ 0.5 for each | probe fails: stop and report | probe passes and tracking has plateaued: early stop allowed, go to the student; probe passes, no plateau: continue to 7000 |
| Student | iteration 1000 | Estimator loss L_est decreasing; R²(ẑ vs z) ≥ 0.5 per DR-parameter probe | not specified (see note) | continue |
| Student | final | On DR evaluation, survival and position error at most 20 % worse than the teacher's: survival_student ≥ 0.8 · survival_teacher and d_p,student ≤ 1.2 · d_p,teacher. This is the TS-A2 threshold | stop and report | student result |

Teacher run 2026-11-30 (`diag-wp1-teacher-7000-20261130T185251Z-5e1321bc`, 7000 iterations, exit 0; notes 2026-12-01):
- 1500 gate: not evaluated during the run; since the run completed, it is superseded by the final nominal T1 evaluation of `model_6999.pt` (researcher decision 2026-12-01).
- 3000 plateau (verified at runtime, `diag-teacher-plateau-20261201T071544Z-8448eb48`): d_p_step 0.1160 → 0.1061 (−8.5 %), d_θ_step 0.7955 → 0.7474 (−6.0 %) between the blocks 2001–2500 and 2501–3000: no plateau, so no early stop (moot, the run reached 7000). The 3000 probe is pending (`evaluation/diagnostics/wp1_z_probe.py`).

Measurement definitions (proposal, filled in for implementation; the gate values above are the approved part):
- Action std: mean policy std over the 22 action dimensions, rsl_rl `Policy/mean_noise_std`, at every iteration 1–200 (the WP1 sweep's diverging runs B/C reached 1.15).
- Episode length increasing: mean over iterations 181–200 > mean over 1–20 (B-5 windows).
- T1 survival and position error: T1 protocol 2.1.0, seeds 1101–1103, fixed family; survival success rate and steady-state d_p mean over successful targets, each a mean over seeds (as for v0.9 in `BASELINE_REWARD_PPO.md` P-1: 0.913 and 0.176 m). Needs the teacher controller in `eval_t1.py` (§6.1).
- Plateau (approved 2026-11-30): the block means of step-weighted d_p and d_θ over iterations 2500–3000 each improve by < 3 % relative to the block means over 2000–2500 (`summarize_training.py` tags `SuiteReward/d_p_step`, `d_theta_step`).
- Linear probes: least-squares linear map with intercept, fit on one set of held-out DR rollouts and scored (R²) on a disjoint set; target = the sampled DR parameter. "Per DR-parameter probe" for the student: the same probe from ẑ, for the parameters probed in the teacher (payload mass, friction); R²(ẑ vs z) per latent dimension is reported in addition.
- Student fail action at iteration 1000 was not specified; default proposal: stop and report, as for the teacher gates.
- DR evaluation for the student final gate: T1 protocol on the fixed-seed DR env of EV-A1, same seeds for teacher (true privileged values) and student.

## 9. Acceptance tests (proposal unless marked approved)

| ID | Test | Pass criterion |
|---|---|---|
| DR-A1 | Sampling and RNG | Per-parameter histograms match §3 (KS test; startup parameters over 4096 envs, reset parameters over 4096 envs × 10 resets); startup parameters stay constant across resets. With DR on vs off, the goal/command sequences are byte-identical |
| DR-A2 | Applied in simulation | Read-back from the PhysX views equals the sample for mass, CoM, friction, stiffness, damping and effort limit. Physical response: static leg torque scales with base mass; slide test against μ; PD step response scales with k; measured target-to-torque delay equals k substeps; payload tests A-T4 unchanged |
| DR-A3 | Privileged values match the simulator | Privileged slices equal the read-back values (≤ 1e-6 after scaling); contact slice equals the sensor; TCP twist equals J(q)·q̇ plus the base twist, evaluated at the TCP (PhysX Jacobian of link06 applied to the generalized velocities [root CoM twist, q̇]; its linear rows give the link CoM velocity), ≤ 1 % of RMS. Amended 2026-11-30: the central finite difference of the TCP pose was the reference and fails the bound because of high-frequency motion within a physics step (verified at runtime: 2.8 % / 5.8 % linear / angular at 5 ms, 0.6 % / 1.8 % at 1 ms); it is kept as information only. GPU result 2026-11-30: Jacobian reference 0.0000 % / 0.0000 % at 5 ms and 1 ms (`repos/robot_lab/logs/wp1/diag-dr-a3-20261130T144138Z-ac82ce2e`, `diag-dr-a3-dt1ms-20261130T144153Z-90a2641e`) |
| DR-A4 | Regression with DR off | All DR switches off: train-t1/t1t2/t3 observations, actions, commands, terminations, rewards byte-identical to the frozen B-3 references; privileged group at nominal constants |
| TS-A1 | Module tests | Shapes; non-zero gradients into E in the teacher, zero into E in the student, S gets only L_est gradients; save → load → identical actions; teacher → student warm start gives identical actions when ẑ := z |
| TS-A2 | Student latent error and final performance (threshold approved 2026-11-30, §8) | On held-out DR rollouts: R² of ẑ vs z per latent dim, and decoding error of each DR parameter from ẑ (linear probe); reported. **Pass:** on DR evaluation, student survival ≥ 0.8 × teacher survival and student d_p ≤ 1.2 × teacher d_p (§8 student final gate) |
| TS-A3 | Smoke gates (approved 2026-11-30, §8) | No NaN/Inf; action std < 1.0; episode length over iterations 181–200 > 1–20; steps/s recorded |
| DR-A5 | Nominal presets untouched by the DR ground change (approved 2026-11-29) | The ground `friction_combine_mode = "multiply"` is applied in DR presets only. All nominal presets (train-t1/t1t2/t3, T1/T2/T3 eval) resolve to the unchanged ground and scene materials (`average`, μ 1.0) in `params/env.yaml`, and their observations, actions, commands, terminations and rewards are bit-identical to the frozen B-3 references |
| DR-A2-μ | Runtime friction read-back (approved 2026-11-29; part of DR-A2) | In a DR preset: read back per shape the robot material friction and combine mode after the DR event (including the per-shape materials PhysX creates on `set_material_properties`, §6.2 item 2) and the ground combine mode; the effective μ equals the robot sample (ground `multiply`, μ 1.0). Physical check: slide test against μ Coverage (verified at runtime 2026-11-30, `diag-dr-friction-20261130T142254Z-2c24efbf`): the sideways slide test measures μ_eff only below the tipping ratio (μ < 0.45; above it the robot pivots instead of sliding); there μ_eff = μ_robot within 0.006 (7 envs), and the `average` prediction is ≥ 0.285 away. μ_robot > 0.45 is covered by the exact per-shape friction read-back (DR-A2, all envs) together with the combine mode verified on the low-μ envs (the combine mode is a property of the material pair, not of the value) |
| TS-A4 | History layout unit test (approved 2026-11-29) | Flattened `proprio_history` equals the term-major layout of §6.2 item 4 (per term oldest → newest, terms in group order); after a reset all 10 slots equal the first post-reset frame; the evaluation controller's history buffer produces the same tensor on the same trajectory |
| DR-A6 | Payload resets keep startup DR (approved 2026-11-29; Interaction 3) | After N payload resets, every non-link06 body keeps its startup-DR values: mass and CoM position bit-exact, inertia tensor relative error ≤ 1e-6; link06 equals nominal link06 + payload composite; result independent of event order |
| EV-A1 | Nominal vs DR evaluation | T1, T2, T3 protocol evaluations (own process, pinned sets) of teacher, student and v0.9, each on the nominal env and on a fixed-seed DR env; plus T4 cells §7. Report survival, d_p/d_θ mean and median, and targets meeting 5 cm / 0.1 rad |

## 10. Existing decisions reversed or superseded

| Decision | Current | Change |
|---|---|---|
| D-T4-6 (TASK_T4.md) | Payload is DR only; no observation group, no asymmetric critic | **Reversed** for WP1: m is privileged (teacher encoder, critic) |
| TASK_T4.md §5 | No observation change | Superseded for WP1 presets |
| D-T4-9 | `train-t4s`/`train-t4` identical to base presets | Superseded by §7 presets (not deleted) |
| D-T4-12 | No other DR | **Reversed**: §3 |
| B-D7, BASELINE §2 and §6 | Actor and critic share the 95-d input | **Reversed** for WP1 steps 2–3; kept for v0.9 |
| BASELINE §2, teacher–student "do not adopt, WP5 option" | – | **Reversed**: adopted in WP1 |
| B-D2 rationale | r_cb needs e_cb in the critic, which would break the shared input | The asymmetric critic now exists; r_cb stays off (later candidate, needs its own decision) |

## 11. Decisions (approved by the researcher; v0.2 2026-11-29, decisions 1, 2 and 8 revised in v0.3 2026-11-29, 7a in v0.4 2026-11-30)

| # | Decision | Status |
|---|---|---|
| 1 | **DR ranges** as proposed in §3; **no pushes** in WP1. **Timing (v0.3):** friction, base and link mass scaling and base CoM are sampled **at startup** (per env, own generator); payload, motor strength and latency **at reset**. **CoM** (DR-cb) via a wrapper that starts from the nominal CoM snapshot (stock `randomize_rigid_body_com` accumulates, §6.2 item 1). **Friction:** DR presets only set the ground material to `friction_combine_mode = "multiply"` with μ 1.0, so the effective μ equals the robot sample (PhysX priority multiply > average). Nominal presets unchanged (ground and scene default `average`, μ 1.0) | approved |
| 2 | **Interaction 1:** link06 excluded from DR-ml mass scaling. **Interaction 2 (v0.3, simplified):** DR training uses the pinned k = 0.8 feasibility artifact for all envs (A-T4-8: coverage at 2.0 kg = 100 %); no per-env k·τ_max plumbing. Nominal evaluation keeps k = 1.0 | approved |
| 3 | **N_l = 26** (mass threshold 0.01 kg: excludes base_link, link06, the 7 near-zero sensor links and `world`, §6.2 item 5), **privileged group 73 dims**, μ scaling **(μ − 0.9)/0.6** (maps the effective range [0.3, 1.5] to [−1, 1] under decision 1). The **critic** gets the policy observation plus the same scaled privileged observation | approved |
| 4 | Teacher encoder E: MLP **[256, 128] → 32**. Student history encoder S: MLP **[512, 256] → 32**. ẑ is **detached** from the policy loss in the student v0.1 | approved |
| 5 | Custom classes **registered into the rsl_rl runner namespace at task import**, plus a **smoke test** that the classes resolve through `OnPolicyRunner`'s `eval` | approved |
| 6 | **Teacher on train-t1 first.** `train-t4s` / `train-t4` become **evaluation-only** once the DR presets work | approved |
| 7 | **Budgets:** teacher 7000 iterations, student 4000 | approved |
| 8 | **Payload vs startup DR (v0.3; TASK_T4.md §12):** `PayloadEvent.apply()` reads the current mass/CoM/inertia from the view right before writing, changes only link06 (nominal link06 + payload composite) and writes the other bodies back as read. Test DR-A6 | approved (design requirement) |
| 7a | **Stop gates (§8, v0.4 2026-11-30):** smoke at 200 (no NaN, action std < 1.0, episode length increasing, steps/s recorded, replaces deferred A-T4-6 for planning); teacher at 1500 (nominal check, T1 survival ≥ 0.85, position error ≤ 0.20 m) and at 3000 (plateau + linear probe of z for payload mass and friction, R² ≥ 0.5; early stop allowed if both pass); student at 1000 (L_est decreasing, probe R² ≥ 0.5) and final (≤ 20 % worse than the teacher on DR evaluation in survival and position error = TS-A2 threshold) | approved |
