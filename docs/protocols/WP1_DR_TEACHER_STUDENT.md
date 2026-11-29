# WP1 Steps 2–3 — Domain-Randomized Teacher and Proprioceptive Student

Target path in repo: `docs/protocols/WP1_DR_TEACHER_STUDENT.md`
Version: **v0.2 (decisions §11 approved; nothing implemented)**. Date: 2026-11-27; v0.2 2026-11-29. Open source items checked 2026-11-29 (§6.2). Where §3–§9 text differs from §11, §11 governs.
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
| Critic input | **Not stated**; only says e_cb should go "at least" to the critic | Proposal: critic gets the privileged group (§5) |
| DR quantities and ranges | **Not stated** ("We add domain randomization"; terrain height field) | All ranges in §3 are **ours** |
| Network sizes, PPO settings, privileged list with dims | **Not stated** | Proposals (§4–§6) |
| Curriculum, decaying entropy, PPO + SAC | Mentioned, not specified | **Not adopted** (unchanged from v0.9) |

## 3. Domain randomization (every item: proposal, needs approval)

Simulation: dt 0.005 s, decimation 4, policy 50 Hz (verified in code, `standing_ee/env_cfg.py:118-121`). Currently the only physics event is `nominal_material` (friction 1.0 at startup, `standing_ee/env_cfg.py:80-82`). Resets randomize only joint positions ±0.05 rad and base yaw (`reach_height/env_cfg.py:50-57`) (verified in code).

| ID | Quantity | Distribution | When | Granularity | Implementation | Status |
|---|---|---|---|---|---|---|
| DR-m | Payload mass at the TCP | P(0) = 0.2, else U[0, 2] kg | reset | per env | **Reuse** `PayloadEvent`, `PayloadCfg` (verified in code: same values already, `walk_reach/payload_cfg.py`), composite inertia, feasibility goal filter, guaranteed fallback | needs approval |
| DR-μ | Friction coefficient (static = dynamic) | U[0.3, 1.5] | startup (PhysX material buckets) | per env, one value for all robot shapes | Replaces `nominal_material`. Stock `randomize_rigid_body_material` samples per shape; one value per env needs a small wrapper | needs approval |
| DR-mb | Base mass scale | U[0.9, 1.15] | reset | per env | `mdp.randomize_rigid_body_mass` (scale, recompute inertia) on `base_link` | needs approval |
| DR-cb | Base CoM offset | U[−5, 5] cm per axis | reset | per env | `mdp.randomize_rigid_body_com` (exists, verified in code; **adds to the current CoM**, so at reset it accumulates — see §6.2 item 1) | needs approval |
| DR-ml | Other link mass scales | U[0.9, 1.1] | reset | per env, per body | `randomize_rigid_body_mass` on all bodies with mass > 0 except `base_link` (and see link06 below) | needs approval |
| DR-k | Motor strength | legs U[0.9, 1.1], arm U[0.8, 1.2], wheels U[0.9, 1.1] | reset | per env, per joint | New event: scale PD stiffness, damping **and** effort limit by k (implicit actuators: the PhysX drive computes and clips the torque, so a pure torque scale does not exist; scaling all three scales both the PD response and the saturation). Wheels are velocity drives: scale damping and effort limit | needs approval |
| DR-ℓ | Action latency | k ∈ U{0, 1, 2, 3, 4} physics substeps (0–20 ms) | reset | per env | New delay buffer in `StandingAction.apply_actions`: for the first k of the 4 substeps of a policy step, keep the previous target. k = 4 equals one full policy step of delay | needs approval |

**Rules (proposal):**

- **RNG.** All DR sampling uses its own generator, as the payload does (D-T4-5). The command/goal random stream must stay byte-identical with DR on or off. Stock Isaac Lab events draw from the global torch RNG, so they need wrapping or a proven non-interaction (test DR-A1).
- **Reward unchanged.** The weighted power/torque terms (B-D8) keep using the **nominal** resolved limits, not the DR-scaled effort limits, so the reward is the same function in all envs.
- **Composition order at reset:** link and base mass/CoM → payload composite → motor strength → latency → command reset (payload must still precede the goal filter, `env_cfg.py` `PayloadEventsCfg`).
- **Interaction 1, link06 mass vs payload (inferred, must be resolved).** `payload.py` composes from a nominal link06 snapshot (D-T4-4). DR-ml on link06 would be overwritten or double-applied. Proposal: exclude link06 from DR-ml (payload covers its mass uncertainty).
- **Interaction 2, arm strength vs feasibility (inferred, must be resolved).** The feasibility screen allows |τ| ≤ 0.8·τ_max (D-T4-7). With arm strength k = 0.8 the effective limit is 0.8·τ_max, so the screen's margin disappears and some admitted goals become statically infeasible. Options: (a) pass the per-env k·τ_max into `GoalFilter` (new code, exact); (b) screen at 0.8·0.8·τ_max offline (regenerate artifact, lower coverage); (c) accept and report. **Recommendation: (a).**
- **Friction combination (verified except one PhysX-internal step, §6.2 item 2).** The effective contact friction depends on the ground material and the PhysX combine mode. The privileged value must be the **effective** coefficient, not the robot-side sample.
- **No other DR** (no observation noise, pushes, terrain, PD-gain randomization separate from strength, curriculum). Observation corruption stays off. Each would need a separate approval.

## 4. Privileged observation group (proposal, needs approval)

New Isaac Lab observation group `privileged`, no corruption, concatenated, ordered as below. Inputs to the teacher encoder and to the critic. Fixed affine scaling maps each DR parameter's range to [−1, 1]; physical signals are scaled by a nominal magnitude. rsl_rl empirical normalization stays on for the critic (v0.9). The encoder input uses the fixed scaling only, so z has a stationary input definition across teacher and student phases.

| Slice | Term | Dims | Scaling |
|---|---|---|---|
| 1 | Payload mass m | 1 | (m − 1.0) / 1.0 |
| 2 | Effective friction μ | 1 | (μ − 0.9) / 0.6 |
| 3 | Base mass scale | 1 | (s − 1.025) / 0.125 |
| 4 | Base CoM offset (base frame) | 3 | c / 0.05 m |
| 5 | Other link mass scales (fixed body order, resolved by name) | N_l | (s − 1) / 0.1 |
| 6 | Motor strength, action-joint order (12 legs, 4 wheels, 6 arm) | 22 | legs/wheels (k − 1)/0.1, arm (k − 1)/0.2 |
| 7 | Latency k | 1 | k/2 − 1 |
| 8 | Wheel contact forces, 4 `*_foot` bodies (the wheels on B2W, verified in code: `WHEELS = *_foot_joint`), net force in the base frame | 12 | f / 215 N (nominal weight per wheel: 860.9 N total, verified at runtime in the PhysX probe), clipped to ±5 |
| 9 | TCP twist in the base frame (linear, angular) | 6 | v / 1.0 m/s, ω / 3.0 rad/s |

Total: **47 + N_l** dims. N_l is the number of bodies with mass > 0 other than base_link and link06. It is resolved at runtime and recorded. The contact sensor lists 26 non-arm bodies, including sensor links such as `imu_link` that may carry zero mass. The arm links come in addition (verified at runtime: the body list in `diag-physx-prim-probe-*`; masses not yet checked). Measured body masses (verified at runtime, §6.2 item 5): N_l = 34 by the literal rule, 27 if bodies below 1e-6 kg are excluded, 26 if the 1 g `world` body is also excluded; the threshold is an open decision.

Only the wheels' contacts are included. Any other non-wheel body contact already terminates the episode (`body_contact`, `arm_contact`), so it has no informative value while alive.

With DR off (evaluation, regression), every slice takes its nominal value (m = 0, μ effective nominal, scales 1, offsets 0, k = 1, latency 0).

## 5. Teacher (step 2; proposal)

```
z      = E(priv)                        E: MLP [256, 128] → 32, ELU            (sizes: ours)
a      ~ π([obs_95, z])                 π: MLP [512, 256, 128], ELU (as v0.9), input 127
V      = V([obs_95, priv])              critic: MLP [512, 256, 128], input 95 + 47 + N_l
```

- E is trained end-to-end through the PPO surrogate loss of π. The critic takes the raw privileged group, not z, so value learning does not shape z (paper silent; our choice).
- PPO settings: v0.9 unchanged (std 0.25, entropy 0, adaptive LR, 24 steps, 5 epochs, 4 minibatches).
- **Reverses** "actor and critic get the same observation" (B-D7, §2 table) for the WP1 teacher/student presets only. Nominal baseline v0.9 is unchanged and stays the reference.

## 6. Student (step 3; proposal)

```
h_t    = [p_{t−9}, …, p_t]              p = proprioceptive slice obs_95[0:72]
                                         (joint_pos 22, joint_vel 22, base_ang_vel 3, projected_gravity 3, previous_action 22)
ẑ      = S(h_t)                         S: MLP [512, 256] → 32, ELU, input 720      (sizes: ours)
a      ~ π([obs_95, ẑ])                 π copied from the teacher
L_est  = mean ‖ẑ − sg[E(priv)]‖²        E frozen (teacher's encoder)
```

- **Warm start:** copy π, std, critic and normalizers from the teacher's final checkpoint. E is kept frozen and used only to produce targets.
- **Training:** each iteration runs student rollouts with ẑ. PPO updates π and the critic. S is updated by L_est on the same minibatches. Proposal: ẑ is **detached** in the PPO loss, so S is trained only by regression. The paper does not say whether the PPO gradient reaches S.
- The critic stays asymmetric (privileged) in fine-tuning. At deployment only obs_95 and h_t are needed.
- **History source (proposal):** an observation group `proprio_history` built with Isaac Lab group `history_length = 10` (flattened, oldest first; reset-filled with the first post-reset frame; verified in code, §6.2 item 4 — note the layout is term-major, not frame-major).

## 6.1 Mapping onto rsl_rl 3.1.2 (verified in code: image `isaac-lab:2.3.2`, stock RECORD-verified rsl_rl)

| Need | Exists | Must be written |
|---|---|---|
| Separate actor/critic observation sets | `obs_groups` (`{"policy": [...], "critic": [...]}`, `utils.resolve_obs_groups`); `ActorCritic` concatenates groups per set | Config only: `critic: ["policy", "privileged"]` |
| Encoder feeding the actor | No. `ActorCritic.actor` is one MLP over the concatenated `policy` set | `ActorCriticPrivEncoder` (subclass of `ActorCritic`): E, π on [obs, z], act/act_inference/evaluate overrides, separate normalizer per group |
| Estimator + latent regression + PPO | No. `Distillation` / `StudentTeacher` do **action** behaviour cloning (`loss_fn(actions, privileged_actions)`, `distillation.py:130`), not latent regression, and no PPO | `ActorCriticStudent` (π, S, frozen E) and `PPOWithEstimator` (subclass of `PPO`, adds L_est in `update`; needs the privileged and history groups in the rollout storage, which stores the obs TensorDict: verified in code, every env group is stored, §6.2 item 3) |
| Selecting a custom class | `OnPolicyRunner` resolves `class_name` with `eval` in its own module namespace (`on_policy_runner.py:416-422`); robot_lab `train.py` accepts only `OnPolicyRunner` / `DistillationRunner` (`train.py:202-207`) | Proposal: register the three classes into `rsl_rl.runners.on_policy_runner`'s namespace on `import robot_lab.tasks` (rsl_rl files stay unmodified; recorded in the manifest). Alternative: own runner subclass + own train entry script |
| Teacher → student warm start | `load` loads whole state dicts | Partial-load function mapping teacher keys (π, std, critic, normalizers, E) into the student module |
| Policy evaluation | `eval_t1.py --controller policy` loads an `ActorCritic` actor (verified in code, earlier) | Controller support for both new modules, including the history buffer |
| Export (ONNX/JIT) | Isaac Lab exporter assumes a plain actor MLP | Deferred to WP5 |

## 6.2 Verification of open items (2026-11-29; source inspection only, no simulator run)

Sources: Isaac Lab checkout `repos/IsaacLab` at tag `v2.3.2` (`37ddf6268`), which is the copy the containers run (mounted over the image copy by `isaac/isaac_env.sh`, installed editable). rsl_rl: stock PyPI wheel `rsl_rl_lib-3.1.2-py3-none-any.whl` (sha256 `406867356b70920e99ed8fd12c5b3463a64895407cc3ed96c917fddb9bfae06d`), read outside the image; the image copy was RECORD-verified as stock in the earlier session and was not re-hashed now. Line numbers refer to these sources.

| # | Item | Status | Facts |
|---|---|---|---|
| 1 | `randomize_rigid_body_com` | **verified in code** | `isaaclab/envs/mdp/events.py:400`, `randomize_rigid_body_com(env, env_ids, com_range: dict[str, tuple[float, float]], asset_cfg: SceneEntityCfg)`. Samples one offset per env (`math_utils.sample_uniform`, i.e. global `torch.rand`, CPU), applies the **same** offset to all selected bodies, and **adds it to the current** `root_physx_view.get_coms()` (not to a stored default). In `mode="reset"` the offset therefore accumulates over resets (random walk). Contrast: `randomize_rigid_body_mass` (`events.py:286`, class) restores `default_mass` before applying the operation, so it does not accumulate. Consequence for DR-cb: needs a wrapper that starts from the nominal CoM snapshot (and uses the DR generator, §3 RNG rule) |
| 2 | Friction combine mode | **verified in code and USD (2026-11-29); one PhysX-internal step inferred** | Ground (`standing_ee/env_cfg.py:48-49`, `GroundPlaneCfg`) and the scene default material (`sim.physics_material`, `env_cfg.py:123-124`) are `RigidBodyMaterialCfg` with the default `friction_combine_mode="average"`, `restitution_combine_mode="average"` (`sim/spawners/materials/physics_materials_cfg.py:47, 57`); the resolved `params/env.yaml` of the v0.9 run shows `average` for both. The robot spawn sets no material (`physics_material: null`). `randomize_rigid_body_material` writes only static/dynamic friction and restitution per shape (`set_material_properties`), not the combine mode. No overlay code sets a combine mode or another material event (grep). **Robot USD** (read with `pxr` from the image, CPU-only container, no GPU, no network; script, output, image ID and layer hashes in `logs/wp1/usd-material-probe/`): the composed stage of `robots_usd/b2w_z1_gripper.usd` (13 layers: B2W_rl and Z1_gripper description/physics/base/robot/sensor layers, `RealSense/d405.usd`) contains **no prim with `PhysicsMaterialAPI` or `PhysxMaterialAPI`**, hence no static/dynamic friction and no `physxMaterial:frictionCombineMode`/`restitutionCombineMode` anywhere, and **no `material:binding:physics` relationship**; all 62 bindings are all-purpose (visual) `material:binding` with default strength, and the asset has no physics scene. 61 collision prims (same count as the runtime PhysX prim probe): 40 have no binding at all (base/hip/thigh/head/tail/lidar-cage primitives, Z1 link00–link06 cylinders, `camera_collider`, 16 `ring_collider_*`); 13 `wrist_d405` cradle/lip/arm/ear boxes inherit the visual material `wrist_d405/Looks/petg`; the 8 calf/foot `Scene` Xform colliders have no binding, their child `mesh` binds visual `磨砂铝合金_008/_031` (calves) or `黑色硅胶` (the 4 wheel colliders); the 2 gripper `Scene` Xforms' child meshes bind visual `DefaultMaterial`. None of these 11 materials is a physics material. One external reference could not be opened offline (`lidar_link/.../OS0` → Nucleus `Sensors/Ouster/OS0/OS0.usd`); it adds no collision prim (collider count equals the runtime probe). **Answers:** no robot material uses `max` or `multiply` (no robot physics material exists); nothing in the asset, the overlay or the scene config sets `multiply` or `max`, so no override of that kind exists. The robot shapes start on the scene default material (`average`). **Inferred, not verifiable from source:** the combine mode of the per-shape materials that PhysX's tensor API uses when `randomize_rigid_body_material` writes friction (closed C++; PhysX's `PxMaterial` default is `eAVERAGE`); a runtime read-back (DR-A2) would settle it. With `average` on both sides: μ_eff = (μ_robot + 1.0)/2, so robot U[0.3, 1.5] gives μ_eff ~ U[0.65, 1.25], nominal 1.0. The §4 slice-2 scaling (μ − 0.9)/0.6 was written for [0.3, 1.5]; for μ_eff it would map to [−0.42, 0.58] (not changed here; part of decision 3) |
| 3 | Rollout storage keeps all obs groups | **verified in code** | `storage/rollout_storage.py:49-53`: one buffer per key of the env's obs TensorDict (`obs.items()`), not filtered by `obs_groups`. `PPO.act` stores the full TensorDict (`algorithms/ppo.py:153`); `mini_batch_generator` returns the full TensorDict per minibatch (`rollout_storage.py:170, 189`). So `policy`, `privileged`, `proprio_history` (and any other group) are available in `update`. `resolve_obs_groups` does not reject groups that no set uses. Naming the group `privileged` (not `critic`) avoids the automatic `critic` default-set fallback. Storage is float32 (`torch.zeros`) |
| 4 | History ordering and reset | **verified in code** | `utils/buffers/circular_buffer.py:80-89`: `buffer` returns oldest first, newest last. History is kept **per term**: a group's `history_length` is copied to each term (`managers/observation_manager.py:550-552`) and each term is flattened on its own (`:423-424`) before the group concatenation. The flattened group is therefore **term-major**: [joint_pos_{t−9..t}, joint_vel_{t−9..t}, base_ang_vel_{t−9..t}, …], not [p_{t−9}, …, p_t]; the evaluation controller's buffer must reproduce this layout. Update: once per policy step, after resets (`envs/manager_based_rl_env.py:238`, `compute(update_history=True)`), and noise/clip/scale are applied before appending (`observation_manager.py:400-411`). Reset: `observation_manager.py:306-309` → `CircularBuffer.reset` zeroes the env's slots and `_num_pushes`; the next append (the first post-reset observation) fills all slots with that frame (`circular_buffer.py:137-139`) |
| 5 | N_l | **verified at runtime** (earlier run, read now) | `diag-t4-inertia-probe-20261126T184219Z-734e9c01/artifacts/inertia_probe.json` (train-t1 env, commit `f6302ae`, asset `b2w_z1_gripper.usd` unchanged since 2026-10-13): 36 PhysX bodies, total 87.757 kg; **no body has mass exactly 0**. Near-zero sensor links: `f_oc_link`, `f_dc_link`, `imu_link`, `lidar_link`, `logo_link`, `r_dc_link` (4.19e-15 kg each), `r_oc_ink` (4.19e-12 kg); `world` 0.001 kg. Literal rule (mass > 0, not base_link, not link06): **N_l = 34**. Excluding the 7 near-zero links (threshold 1e-6 kg, which is also `randomize_rigid_body_mass`'s `min_mass` floor): **27**. Also excluding `world`: **26** (4 hip, 4 thigh, 4 calf, 4 foot, head_Link, tail_link, link00–link05, gripperStator, gripperMover). Privileged total accordingly 81 / 74 / 73 dims |
| 6 | Which `train.py` | **verified in code and launch record** | robot_lab's: `repos/robot_lab/scripts/reinforcement_learning/rsl_rl/train.py` (unmodified checkout, imports `robot_lab.tasks` at line 105). Used by `run_suite_b5.py:57`, `run_sweep_t1.sh:14` and the v0.9 run (`diag-wp1-train-t1-3000-…/launch.txt`, `/workspace/repos/robot_lab/scripts/reinforcement_learning/rsl_rl/train.py`). It accepts runner `class_name` **`OnPolicyRunner`** or **`DistillationRunner`** only (`train.py:202-207`, else `ValueError`). Isaac Lab's own `scripts/reinforcement_learning/rsl_rl/train.py:198-201` has the same two-runner check. The policy/algorithm `class_name`s are resolved by `eval` in `rsl_rl/runners/on_policy_runner.py:416, 422` |

## 7. Presets and T4 evaluation (proposal)

New presets. Code defaults and all existing presets are unchanged. `train-t4s` / `train-t4` stay registered but are **not used** for WP1. They are superseded, not deleted, so that earlier results remain reproducible.

| Preset | Env base | Additions | Runner |
|---|---|---|---|
| `train-t1-dr-teacher` | train-t1 | DR §3 + `privileged` group | teacher (§5) |
| `train-t3-dr-teacher` | train-t3 v1.2 | DR §3 + `privileged` group | teacher |
| `train-t1-dr-student` | train-t1 | DR §3 + `privileged` + `proprio_history` | student (§6) |
| `train-t3-dr-student` | train-t3 v1.2 | same | student |

- **Order (proposal):** train-t1 first, directly comparable to nominal baseline v0.9 on T1. train-t3 is the main WP1 result.
- Experiment names equal preset names. Outputs go to new log directories, so v0.9 checkpoints are never overwritten.
- **T4 as an evaluation task.** `t4_eval_set_v1` (TASK_T4.md §8: payload cells P0–P3 matched schedules, P4-OOD/P0′, switch cells) is run on the T3 eval env with `payload.fixed`, all other DR at nominal. Policies evaluated: student (deployable result), teacher with true privileged values (upper bound), nominal baseline v0.9 (reference without DR). Checkpoint inference for these evaluators is still to be written (TASK_T4.md §8.1).

## 8. Iteration budgets

| Phase | LimX | Proposal | Expected wall time (inferred) |
|---|---|---|---|
| Smoke (teacher, student) | – | 200 iterations each, B-5-style gates | ≈ 5 min each |
| Teacher | 7000 × 24 steps | 7000; report every 50; stop gate at 3000 to check the plateau | ≈ 2.5–3 h (v0.9 train-t1 ran 3000 iterations in 3670 s at ≈ 80 k steps/s; DR, payload and train-t3 cost more, measured 71 k steps/s for train-t3 in B-5) |
| Student | 4000 | 4000 | ≈ 1.5–2 h |

## 9. Acceptance tests (proposal)

| ID | Test | Pass criterion |
|---|---|---|
| DR-A1 | Sampling and RNG | Per-parameter histograms match §3 (KS test, 4096 envs × 10 resets). With DR on vs off, the goal/command sequences are byte-identical |
| DR-A2 | Applied in simulation | Read-back from the PhysX views equals the sample for mass, CoM, friction, stiffness, damping and effort limit. Physical response: static leg torque scales with base mass; slide test against μ; PD step response scales with k; measured target-to-torque delay equals k substeps; payload tests A-T4 unchanged |
| DR-A3 | Privileged values match the simulator | Privileged slices equal the read-back values (≤ 1e-6 after scaling); contact slice equals the sensor; TCP twist equals the finite difference of the TCP pose (≤ 1 % of RMS) |
| DR-A4 | Regression with DR off | All DR switches off: train-t1/t1t2/t3 observations, actions, commands, terminations, rewards byte-identical to the frozen B-3 references; privileged group at nominal constants |
| TS-A1 | Module tests | Shapes; non-zero gradients into E in the teacher, zero into E in the student, S gets only L_est gradients; save → load → identical actions; teacher → student warm start gives identical actions when ẑ := z |
| TS-A2 | Student latent error | On held-out DR rollouts: R² of ẑ vs z per latent dim, and decoding error of each DR parameter from ẑ (linear probe). Threshold to be set after the first teacher (proposal) |
| TS-A3 | Smoke gates | No NaN/Inf; episode length and step-weighted d_p improve over 200 iterations (B-5 criteria) |
| DR-A5 | Nominal presets untouched by the DR ground change (approved 2026-11-29) | The ground `friction_combine_mode = "multiply"` is applied in DR presets only. All nominal presets (train-t1/t1t2/t3, T1/T2/T3 eval) resolve to the unchanged ground and scene materials (`average`, μ 1.0) in `params/env.yaml`, and their observations, actions, commands, terminations and rewards are bit-identical to the frozen B-3 references |
| DR-A2-μ | Runtime friction read-back (approved 2026-11-29; part of DR-A2) | In a DR preset: read back per shape the robot material friction and combine mode after the DR event (including the per-shape materials PhysX creates on `set_material_properties`, §6.2 item 2) and the ground combine mode; the effective μ equals the robot sample (ground `multiply`, μ 1.0). Physical check: slide test against μ |
| TS-A4 | History layout unit test (approved 2026-11-29) | Flattened `proprio_history` equals the term-major layout of §6.2 item 4 (per term oldest → newest, terms in group order); after a reset all 10 slots equal the first post-reset frame; the evaluation controller's history buffer produces the same tensor on the same trajectory |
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

## 11. Decisions (v0.2: approved by the researcher, 2026-11-29)

| # | Decision | Status |
|---|---|---|
| 1 | **DR ranges** as proposed in §3; **all DR sampled at reset** (this includes DR-μ, which §3 listed at startup); **no pushes** in WP1. **CoM** (DR-cb) via a wrapper that starts from the nominal CoM snapshot (stock `randomize_rigid_body_com` accumulates, §6.2 item 1). **Friction:** DR presets only set the ground material to `friction_combine_mode = "multiply"` with μ 1.0, so the effective μ equals the robot sample (PhysX priority multiply > average). Nominal presets unchanged (ground and scene default `average`, μ 1.0) | approved |
| 2 | **Interaction 1:** link06 excluded from DR-ml mass scaling. **Interaction 2:** option (a), per-env k·τ_max passed into `GoalFilter`, conditional on A-T4-8 (TASK_T4.md) passing at arm strength k = 0.8; if its coverage gate fails, arm strength is narrowed to U[0.9, 1.1] | approved |
| 3 | **N_l = 26** (mass threshold 0.01 kg: excludes base_link, link06, the 7 near-zero sensor links and `world`, §6.2 item 5), **privileged group 73 dims**, μ scaling **(μ − 0.9)/0.6** (maps the effective range [0.3, 1.5] to [−1, 1] under decision 1). The **critic** gets the policy observation plus the same scaled privileged observation | approved |
| 4 | Teacher encoder E: MLP **[256, 128] → 32**. Student history encoder S: MLP **[512, 256] → 32**. ẑ is **detached** from the policy loss in the student v0.1 | approved |
| 5 | Custom classes **registered into the rsl_rl runner namespace at task import**, plus a **smoke test** that the classes resolve through `OnPolicyRunner`'s `eval` | approved |
| 6 | **Teacher on train-t1 first.** `train-t4s` / `train-t4` become **evaluation-only** once the DR presets work | approved |
| 7 | **Budgets:** teacher 7000 iterations, student 4000 | approved |
| 7a | Stop gates (§8) and the TS-A2 threshold | **open** |
