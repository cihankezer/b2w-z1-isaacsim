"""Diagnostic only: which prims trigger "PhysX could not find USD prim or prim is not UsdGeomMesh", and are
they simulated colliders?

Builds a 1-env train-t1 scene. For every prim under env_0/Robot that carries UsdPhysics.CollisionAPI, records
type, applied schemas, approximation, collisionEnabled and the type/schemas of its Mesh descendants. Then, for the
clearance model's approx_hull prims (clearance.py), calls request_convex_collision_representation once on the
CollisionAPI prim and once on its first Mesh descendant, with log markers so the error lines can be attributed.
Also reports the contact sensor's body list and net contact force on the wheel bodies after settling.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
    env, result = None, dict(status="started")
    try:
        import gymnasium as gym
        import torch
        import carb
        import omni.physx
        import omni.usd
        from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
        from pxr import PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdUtils
        import robot_lab.tasks  # noqa: F401
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import PRESETS

        cfg = PRESETS["train-t1"]()
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        env = gym.make("RobotLab-Isaac-Suite-Train-T1-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        env.reset()
        for _ in range(50):
            env.step(torch.zeros(1, env.action_manager.total_action_dim, device=env.device))
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        everything = Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))
        colliders = []
        for prim in everything:
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            meshes = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)) if p.IsA(UsdGeom.Mesh)]
            approx = prim.GetAttribute("physics:approximation")
            enabled = prim.GetAttribute("physics:collisionEnabled")
            colliders.append(dict(path=str(prim.GetPath()), type=prim.GetTypeName(), schemas=list(prim.GetAppliedSchemas()),
                                  instance_proxy=prim.IsInstanceProxy(),
                                  approximation=approx.Get() if approx else None,
                                  collision_enabled=enabled.Get() if enabled else None,
                                  meshes=[dict(path=str(m.GetPath()), schemas=list(m.GetAppliedSchemas()),
                                               points=len(m.GetAttribute("points").Get() or [])) for m in meshes]))
        result["colliders"] = colliders
        result["non_gprim_colliders"] = [c["path"] for c in colliders if c["type"] not in
                                         ("Mesh", "Cube", "Sphere", "Capsule", "Cylinder", "Cone", "Plane")]
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        cooking = omni.physx.get_physx_cooking_interface()
        queries = []
        for c in colliders:
            if not c["path"].endswith("/Scene"):
                continue
            for label, path in (("collision_prim", c["path"]), ("first_mesh", c["meshes"][0]["path"] if c["meshes"] else None)):
                if path is None:
                    continue
                statuses, hulls = [], []
                carb.log_warn(f"PRIM_PROBE_BEGIN {label} {path}")
                def ready(status, convexes):
                    statuses.append(str(status))
                    if status == PhysxCollisionRepresentationResult.RESULT_VALID:
                        hulls.extend(len(x.vertices) for x in convexes)
                cooking.request_convex_collision_representation(
                    stage_id=stage_id, collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),
                    run_asynchronously=False, on_result=ready)
                carb.log_warn(f"PRIM_PROBE_END {label} {path}")
                queries.append(dict(label=label, path=path, statuses=statuses, hull_vertex_counts=hulls))
        result["queries"] = queries
        sensor = env.scene["contacts"]
        names = sensor.body_names
        forces = sensor.data.net_forces_w[0].norm(dim=-1).tolist()
        result["contact_sensor"] = {n: f for n, f in zip(names, forces)}
        d = env.scene["robot"].data
        result["base_height_m"] = float(d.root_pos_w[0, 2] - env.scene.env_origins[0, 2])
        result["status"] = "finished"
    except Exception as exc:
        import traceback
        result.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
    finally:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "physx_prim_probe.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "colliders"}, indent=1))
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
