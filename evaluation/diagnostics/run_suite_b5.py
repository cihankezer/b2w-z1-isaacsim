"""Run the three authorized B-5 smokes sequentially inside the caller's single tmux session.

Uses the ordinary installed train.py. No scientific settings are changed. Each run has its own
container, source snapshot and output directory. Failed B-5 criteria are recorded without tuning.
"""

import datetime
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
LOG_ROOT = ROOT / "repos/robot_lab/logs/t3"


def launch(mode, label, limit, args, workdir=None):
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"], text=True).strip()
    # The desktop's remote-display daemon holds a small GPU context; it is not a compute job.
    processes = "\n".join(line for line in processes.splitlines() if "gnome-remote-desktop" not in line)
    if mode == "gpu" and processes:
        raise RuntimeError("GPU has compute processes; leave them untouched: " + processes)
    before = set(LOG_ROOT.glob("diag-" + label + "-*"))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    transcript = Path("/tmp") / f"suite-v12-{label}-{stamp}.log"
    environment = dict(os.environ, LAUNCH_TASK="t3")
    if workdir:
        environment["LAUNCH_WORKDIR"] = workdir
    command = ["bash", "evaluation/diagnostics/launch.sh", mode, label, str(limit), *args]
    print(json.dumps(dict(starting=label, command=command, launcher_log=str(transcript))), flush=True)
    with transcript.open("w") as output:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=output, stderr=subprocess.STDOUT)
        # Announce the newly created run once; then block without polling/log spam.
        time.sleep(3)
        created = set(LOG_ROOT.glob("diag-" + label + "-*")) - before
        for run in sorted(created):
            print(json.dumps(dict(running=label, stdout=str(run / "stdout.log"))), flush=True)
        process.wait()
    lines = transcript.read_text().splitlines()
    run = next((Path(line) for line in reversed(lines) if line.startswith(str(LOG_ROOT / "diag-"))), None)
    if run is None:
        raise RuntimeError(f"Launcher did not return a run directory: {transcript}")
    result = json.loads((run / "host_result.json").read_text())
    print(json.dumps(dict(finished=label, run=str(run), **result)), flush=True)
    return run, result


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = Path("/tmp") / f"suite-v12-b5-{stamp}.json"
    records = []
    for preset, label in (("train-t1", "T1"), ("train-t1t2", "T1T2"), ("train-t3", "T3")):
        run, host = launch("gpu", "b5-" + preset, 36000, [
            "repos/robot_lab/scripts/reinforcement_learning/rsl_rl/train.py",
            "--task", f"RobotLab-Isaac-Suite-Train-{label}-Unitree-B2W-Z1-v0",
            "--headless", "--num_envs", "4096", "--max_iterations", "200"], workdir="/t1-run")
        entry = dict(preset=preset, training_run=str(run), host=host)
        records.append(entry)
        report.write_text(json.dumps(records, indent=2) + "\n")
        if host["exit_code"] != 0:
            entry["status"] = "training failed; no tuning"
            report.write_text(json.dumps(records, indent=2) + "\n")
            continue
        root = "/workspace/" + str(run.relative_to(ROOT) / "logs/rsl_rl" / preset)
        check_run, check_host = launch("cpu", "b5-report-" + preset, 180, [
            "evaluation/check_suite_smoke.py", "--root", root])
        entry.update(check_run=str(check_run), check_host=check_host)
        artifact = check_run / "artifacts/smoke_check.json"
        entry["criteria"] = json.loads(artifact.read_text()) if artifact.exists() else {"status": "report failed"}
        report.write_text(json.dumps(records, indent=2) + "\n")
    print("B-5 sequence finished; no later phase started. Report: " + str(report), flush=True)


if __name__ == "__main__":
    main()
