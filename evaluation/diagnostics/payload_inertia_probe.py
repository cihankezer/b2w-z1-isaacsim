"""Diagnostic only (T4 Phase 4/6 groundwork): authored USD mass properties vs. PhysX runtime values.

Dumps, for every robot body: the USD MassAPI attributes (as authored), the PhysX tensor-view mass, CoM
pose (body frame) and 3x3 inertia, plus the joint tree (parent, child, local frames, axis) from the USD.
No task change; 2 envs, no stepping beyond the initial reset.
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
    env = None
    result = dict(status="started")
    try:
        import gymnasium as gym
        import omni.usd
        from pxr import Usd, UsdPhysics
        import robot_lab.tasks  # noqa: F401
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import PRESETS

        cfg = PRESETS["train-t1"]()
        cfg.scene.num_envs = 2
        cfg.sim.device = args.device
        env = gym.make("RobotLab-Isaac-Suite-Train-T1-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        robot = env.scene["robot"]
        view = robot.root_physx_view
        masses = view.get_masses()[0].tolist()
        coms = view.get_coms()[0].tolist()
        inertias = view.get_inertias()[0].tolist()
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)))
        usd = {}
        for p in prims:
            if not p.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            entry = dict(path=str(p.GetPath()), has_mass_api=p.HasAPI(UsdPhysics.MassAPI))
            if entry["has_mass_api"]:
                m = UsdPhysics.MassAPI(p)
                for name, attr in (("mass", m.GetMassAttr()), ("density", m.GetDensityAttr()),
                                   ("center_of_mass", m.GetCenterOfMassAttr()),
                                   ("diagonal_inertia", m.GetDiagonalInertiaAttr()),
                                   ("principal_axes", m.GetPrincipalAxesAttr())):
                    v = attr.Get()
                    if v is not None and name == "principal_axes":
                        v = [v.GetReal(), *v.GetImaginary()]
                    elif v is not None and not isinstance(v, float):
                        v = list(v)
                    entry[name] = dict(value=v, authored=attr.HasAuthoredValue())
            # Child prims (colliders/visuals) may carry their own MassAPI
            entry["child_mass_api"] = [str(c.GetPath()) for c in Usd.PrimRange(p)
                                       if c != p and c.HasAPI(UsdPhysics.MassAPI)]
            usd[p.GetName()] = entry
        joints = []
        for p in prims:
            if not p.IsA(UsdPhysics.Joint):
                continue
            j = UsdPhysics.Joint(p)
            q0, q1 = j.GetLocalRot0Attr().Get(), j.GetLocalRot1Attr().Get()
            axis = UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get() if p.IsA(UsdPhysics.RevoluteJoint) else None
            joints.append(dict(name=p.GetName(), type=p.GetTypeName(),
                               parent=str(j.GetBody0Rel().GetTargets()[0]).split("/")[-1],
                               child=str(j.GetBody1Rel().GetTargets()[0]).split("/")[-1],
                               local_pos0=list(j.GetLocalPos0Attr().Get()), local_rot0=[q0.GetReal(), *q0.GetImaginary()],
                               local_pos1=list(j.GetLocalPos1Attr().Get()), local_rot1=[q1.GetReal(), *q1.GetImaginary()],
                               axis=axis))
        result.update(status="passed", body_names=robot.body_names, joint_names=robot.joint_names,
                      physx=dict(mass=masses, com_pos_quat=coms, inertia=inertias), usd=usd, joints=joints,
                      default_joint_pos=dict(zip(robot.joint_names, robot.data.default_joint_pos[0].tolist())),
                      body_com_pose_b=robot.data.body_com_pose_b[0].tolist() if hasattr(robot.data, "body_com_pose_b") else None,
                      gravity=list(cfg.sim.gravity), usd_path=cfg.scene.robot.spawn.usd_path)
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "inertia_probe.json").write_text(json.dumps(result, indent=1) + "\n")
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
