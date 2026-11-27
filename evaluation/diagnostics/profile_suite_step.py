"""Diagnostic-only synchronized full-step profile. Never alters production task methods on disk.

Nested timers report inclusive and exclusive time; sum exclusive times rather than inclusive times.
CUDA synchronization changes overlap, so these are attributed diagnostic timings, not PPO throughput.
"""

import argparse
import ast
from collections import defaultdict
import cProfile
import functools
import inspect
import json
from pathlib import Path
import pstats
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", choices=("zero", "random"), required=True)
    parser.add_argument("--no-rewards", action="store_true", help="diagnostic ablation only")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--wall-budget", type=float, default=300)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    env = None
    try:
        import gymnasium as gym
        import torch
        import robot_lab.tasks  # noqa: F401
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import TrainT1EnvCfg
        cfg = TrainT1EnvCfg()
        cfg.scene.num_envs = 4096
        cfg.sim.device = args.device
        if args.no_rewards:
            cfg.rewards = {}
        env = gym.make("RobotLab-Isaac-Suite-Train-T1-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        env.reset(seed=17)
        generator = torch.Generator(device=env.device).manual_seed(1781)

        def action():
            if args.actions == "zero":
                return torch.zeros(4096, 22, device=env.device)
            return torch.randn(4096, 22, device=env.device, generator=generator)

        with torch.inference_mode():
            for _ in range(args.warmup):
                env.step(action())
        totals = defaultdict(lambda: dict(calls=0, inclusive_s=0., exclusive_s=0.))
        stack = []
        sources = set()

        def timed(label, function):
            try:
                source = inspect.getsourcefile(function if inspect.isfunction(function) or inspect.ismethod(function)
                                               else type(function))
                if source:
                    sources.add(Path(source).resolve())
            except TypeError:
                pass

            @functools.wraps(function)
            def call(*a, **kw):
                torch.cuda.synchronize()
                entry = [time.perf_counter(), 0.]
                stack.append(entry)
                try:
                    return function(*a, **kw)
                finally:
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - entry[0]
                    stack.pop()
                    if stack:
                        stack[-1][1] += elapsed
                    row = totals[label]
                    row["calls"] += 1
                    row["inclusive_s"] += elapsed
                    row["exclusive_s"] += elapsed - entry[1]
            return call

        def hook(obj, name, label):
            if hasattr(obj, name):
                setattr(obj, name, timed(label, getattr(obj, name)))

        class TimedTerm:
            def __init__(self, original, label):
                self.original = original
                self.call = timed(label, original)

            def __call__(self, *a, **kw):
                return self.call(*a, **kw)

            def __getattr__(self, name):
                return getattr(self.original, name)

        for manager_name, label in (("termination_manager", "termination"), ("reward_manager", "reward")):
            manager = getattr(env, manager_name)
            for name in manager.active_terms:
                term_cfg = manager.get_term_cfg(name)
                original = term_cfg.func
                if hasattr(original, "reset"):
                    hook(original, "reset", f"reset/{label}/{name}")
                if name == "rfm_core":
                    hook(original, "_ground_contact", "reward/rfm_core/r_ac_contact_geometry")
                term_cfg.func = TimedTerm(original, f"{label}/{name}")
            hook(manager, "compute", f"{label}/manager")
        for mode, configs in env.event_manager._mode_term_cfgs.items():
            for name, term_cfg in zip(env.event_manager._mode_term_names[mode], configs):
                term_cfg.func = TimedTerm(term_cfg.func, f"reset/event/{mode}/{name}")
        for name in env.command_manager.active_terms:
            command = env.command_manager.get_term(name)
            for method in ("compute", "reset", "_resample", "_resample_command", "_update_command"):
                hook(command, method, f"command/{name}/{method}")
            if hasattr(command, "sampler"):
                for method in ("update", "reset", "draw", "_segment_ok", "_accept_fallback"):
                    hook(command.sampler, method, f"sampler/{method}")
        for obj, method, label in (
            (env.sim, "step", "physics/substeps"), (env.sim, "forward", "physics/forward"),
            (env.scene, "update", "scene/update"), (env.scene, "write_data_to_sim", "scene/write"),
            (env.scene, "reset", "reset/scene"), (env, "_reset_idx", "reset/all"),
            (env.action_manager, "process_action", "action/process"),
            (env.action_manager, "apply_action", "action/apply"),
            (env.observation_manager, "compute", "observation/compute"),
            (env.command_manager, "compute", "command/manager"),
            (env.event_manager, "apply", "event/manager"),
        ):
            hook(obj, method, label)
        for name in ("observation", "action", "reward", "curriculum", "command", "event", "termination", "recorder"):
            hook(getattr(env, name + "_manager"), "reset", f"reset/manager/{name}")
        step = timed("step/all", env.step)
        profiler = cProfile.Profile()
        metrics = []
        begin = time.perf_counter()
        profiler.enable()
        try:
            with torch.inference_mode():
                for k in range(args.steps):
                    step(action())
                    # Diagnostic counters are outside the timed step.
                    contacts = env.scene.sensors["contacts"].data.net_forces_w.norm(dim=-1) > 1.
                    metrics.append(dict(step=k + 1, resets=int(env.reset_buf.sum()),
                        terminated=int(env.reset_terminated.sum()), timeouts=int(env.reset_time_outs.sum()),
                        contacting_bodies=int(contacts.sum()), contacting_envs=int(contacts.any(dim=1).sum())))
                    if time.perf_counter() - begin >= args.wall_budget:
                        break
        finally:
            profiler.disable()
        profiler.dump_stats(str(args.out / "cpu.prof"))
        with (args.out / "cpu_top.txt").open("w") as f:
            pstats.Stats(profiler, stream=f).strip_dirs().sort_stats("cumtime").print_stats(100)
        count = len(metrics)
        timings = [{"label": name, **row, "inclusive_ms_per_step": 1000 * row["inclusive_s"] / count,
                    "exclusive_ms_per_step": 1000 * row["exclusive_s"] / count}
                   for name, row in sorted(totals.items(), key=lambda x: -x[1]["exclusive_s"])]
        result = dict(status="completed", actions=args.actions, no_rewards=args.no_rewards, num_envs=4096,
            warmup_steps=args.warmup, steps=count, wall_s=time.perf_counter() - begin, timings=timings,
            mean_resets_per_step=sum(r["resets"] for r in metrics) / count,
            mean_terminated_per_step=sum(r["terminated"] for r in metrics) / count,
            mean_contacting_bodies=sum(r["contacting_bodies"] for r in metrics) / count,
            mean_contacting_envs=sum(r["contacting_envs"] for r in metrics) / count,
            sampler_rates=env.command_manager.get_term("tcp_target").sampler.rates())
        (args.out / "profile.json").write_text(json.dumps(result, indent=2) + "\n")
        (args.out / "steps.json").write_text(json.dumps(metrics, indent=1) + "\n")
        # Conservative source inventory: includes conditional/diagnostic branches in these modules.
        # This lists potential sync sites, not a claim that every listed branch executed.
        package = Path(inspect.getsourcefile(TrainT1EnvCfg)).resolve().parent.parent
        sources.update(p for name in ("walk_reach", "reach_height", "standing_ee")
                       for p in (package / name).glob("*.py")
                       if p.name in {"goals.py", "runtime.py", "baseline_runtime.py", "baseline_math.py",
                                     "terminations.py", "actions.py", "observations.py", "frames.py", "fallback.py"})
        inventory = []
        for path in sorted(sources):
            text = path.read_text()
            lines = text.splitlines()
            class Visitor(ast.NodeVisitor):
                scope = "module"
                def visit_FunctionDef(self, node):
                    old, self.scope = self.scope, node.name
                    self.generic_visit(node)
                    self.scope = old
                def visit_Call(self, node):
                    name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                    if name in {"cpu", "item", "tolist", "numpy", "nonzero", "bool", "int", "float"}:
                        inventory.append(dict(path=str(path), line=node.lineno, function=self.scope,
                                              kind=name, source=lines[node.lineno - 1].strip()))
                    self.generic_visit(node)
                def visit_For(self, node):
                    inventory.append(dict(path=str(path), line=node.lineno, function=self.scope,
                                          kind="Python loop (inspect whether env-indexed)", source=lines[node.lineno - 1].strip()))
                    self.generic_visit(node)
            Visitor().visit(ast.parse(text))
        (args.out / "sync_inventory.json").write_text(json.dumps(inventory, indent=1) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    except Exception:
        traceback.print_exc()
        (args.out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
