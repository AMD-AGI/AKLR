"""Several forge runs at once, kept going when a node goes away.

A table (JSON) names the runs and how to reach them:

    {"remote": ["/path/to/run_on_login"],               # a prefix for every command (none: run here): a program
                                                        # that runs its argv as given on a host that reaches the jobs
     "exec": ["spur", "exec", "{job}", "--"],           # how a command reaches a node, by its scheduler job
     "job_state": ["squeue", "-h", "-j", "{job}", "-o", "%T"],
     "lock_status": ["python3", "/path/gpulock.py", "status"],   # on a node: "gpu<i>: run ..." when taken
     "launcher": "/path/to/node_forge.sh",              # start | --resume | stop | status | bridge, per tag (below)
     "progress": "/path/to/runs/{tag}/progress",        # the launcher's progress file, on a shared disk
     "bridge": {"up": ["bash", "{launcher}", "bridge"],          # on the node, through exec
                "key": ["bash", "/local/send_token.sh", "{job}", "start"]},   # here, never through remote
     "bridged": ["415220"],                             # jobs whose node has the agent's bridge up
     "spare": [{"job": "415671", "gpus": [0, 1]}],      # where a run may go on (the jobs, not who asks for them)
     "runs": [{"tag": "moe_c48", "job": "415220", "gpu": 6, "regime": "/path/regime.json",
               "env": {"FORGE_FW": "vllm"}, "args": ["--tree", "B", "--max-hours", "3"]}]}

`args` are given to start and to every --resume alike: a resume must name the tree its start took (a launcher that
falls back to its default tree on --resume clones another one, or fails), and the hours run from each resume.

The launcher is the forge's own start script; this tool only calls it, the same way for every run:
`env <env> bash <launcher> <tag> <gpu> <regime> start|--resume|stop|status [args]`, through `exec` on the run's
job. Its progress file is read for the loop's markers: LOOP_STARTED (running), LOOP_ENDED rc=0 (ended), LOOP_ENDED
with another rc or STOP (stopped by hand). A run whose job is gone while its loop had started and not ended was
taken from it (a burst job preempted, a job's end): `watch` goes on with it on a spare job's free GPU with
`--resume` (the run's directory is on the shared disk, so any node can go on with it) and writes where it went back
into the table. It never asks for a node: with no spare GPU it says so and waits.

A spare job's node needs the agent's bridge before a run goes on there: `bridge.up` through exec, then `bridge.key`
on this host (the key is sent by the launcher's own tool, encrypted to the node; this tool never reads it); the job
then joins `bridged`.

`start` starts every run whose loop has not started (the launcher's start, with its env and arguments); `watch`
then keeps them going. A job whose state cannot be read (the remote failed) is UNKNOWN, never taken for gone:
nothing moves on it.

`watch` runs as a loop of its own (setsid, so a closed session does not stop it), or once (`--once`) from a cron.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

RUNNING_JOB = {"RUNNING", "R", "COMPLETING"}  # COMPLETING: still there, about to go
UNKNOWN = "UNKNOWN"  # the scheduler could not be asked: not a job gone


def _fill(parts, **values) -> list[str]:
    return [p.format(**values) for p in parts]


def loop_state(progress: str) -> str:
    """The loop's state from its progress lines: started, ended, stopped, prepared or none."""
    state = "none"
    for line in progress.splitlines():
        if "LOOP_STARTED" in line:
            state = "started"
        elif "LOOP_ENDED" in line:
            state = "ended" if "rc=0" in line else "stopped"
        elif "STOP" in line.split("]", 1)[-1][:12] or " STOP " in line:
            state = "stopped"
        elif "PREPARED" in line and state == "none":
            state = "prepared"
    return state


def decide(run: dict, job_state: str, state: str, free: list[tuple[str, int]]) -> tuple[str, tuple | None]:
    """What to do with a run: ("keep", None), ("done", None), ("resume", (job, gpu)) or ("wait", None) when it
    was taken and no spare GPU is free."""
    if state in ("ended", "stopped"):
        return "done", None
    if job_state.strip().upper() in RUNNING_JOB or job_state == UNKNOWN:
        return "keep", None
    if state != "started":  # never started its loop: a start, not a resume, is someone's call
        return "wait", None
    return ("resume", free[0]) if free else ("wait", None)


class Fleet:
    def __init__(self, table: Path):
        self.path = table
        self.t = json.loads(table.read_text())

    def _run(self, cmd: list[str], timeout=120) -> tuple[int, str]:
        cmd = list(self.t.get("remote", [])) + cmd
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, ""
        return out.returncode, out.stdout

    def job_state(self, job: str) -> str:
        rc, out = self._run(_fill(self.t["job_state"], job=job), 60)
        if rc != 0:
            return UNKNOWN
        return (
            out.strip().splitlines()[0] if out.strip() else "GONE"
        )  # the scheduler answered: no such job running

    def progress(self, tag: str) -> str:
        rc, out = self._run(["tail", "-n", "40", self.t["progress"].format(tag=tag)], 60)
        return out if rc == 0 else ""

    def free_gpus(self, taken: set[tuple[str, int]]) -> list[tuple[str, int]]:
        """Spare GPUs on running jobs that no lock holds for a run (a filler that yields to a lock does not count),
        the jobs with a bridge up first."""
        out = []
        for spare in self.t.get("spare", []):
            if self.job_state(spare["job"]).upper() not in RUNNING_JOB:
                continue
            rc, text = self._run(_fill(self.t["exec"], job=spare["job"]) + list(self.t["lock_status"]), 90)
            if rc != 0:
                continue
            for gpu in spare["gpus"]:
                if (spare["job"], gpu) not in taken and f"gpu{gpu}: run" not in text:
                    out.append((spare["job"], gpu))
        bridged = set(self.t.get("bridged", []))
        return sorted(out, key=lambda jg: jg[0] not in bridged)

    def bridge(self, job: str) -> bool:
        """The agent's bridge up on a job's node: the launcher's own `bridge` there, its key sent from here."""
        if job in self.t.get("bridged", []):
            return True
        b = self.t.get("bridge")
        if not b:
            return False
        up = _fill(self.t["exec"], job=job) + _fill(b["up"], launcher=self.t["launcher"], job=job)
        if self._run(up, 900)[0] != 0:
            return False
        key = _fill(b["key"], job=job)
        try:
            ok = subprocess.run(key, capture_output=True, text=True, timeout=600).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        if ok:
            self.t.setdefault("bridged", []).append(job)
        return ok

    def launch(self, run: dict, verb: str, job: str, gpu: int) -> tuple[int, str]:
        env = [f"{k}={v}" for k, v in run.get("env", {}).items()]
        cmd = _fill(self.t["exec"], job=job) + [
            "env",
            *env,
            "bash",
            self.t["launcher"],
            run["tag"],
            str(gpu),
            run["regime"],
            verb,
            *run.get("args", []),
        ]
        return self._run(cmd, 600)

    def start(self) -> list[dict]:
        """The launcher's start for every run whose loop has not started, with the run's env and arguments."""
        rows = []
        for run in self.t["runs"]:
            state = loop_state(self.progress(run["tag"]))
            if state in ("started", "ended", "stopped"):
                rows.append({"tag": run["tag"], "action": "none", "loop": state})
                continue
            if not self.bridge(run["job"]):
                rows.append({"tag": run["tag"], "action": "wait", "why": f"no bridge on job {run['job']}"})
                continue
            rc, out = self.launch(run, "start", run["job"], run["gpu"])
            rows.append(
                {"tag": run["tag"], "action": "start", "rc": rc, "said": out.strip().splitlines()[-1:]}
            )
        self.path.write_text(json.dumps(self.t, indent=1))
        return rows

    def step(self, act: bool = True) -> list[dict]:
        rows = []
        taken = {(r["job"], r["gpu"]) for r in self.t["runs"]}
        for run in self.t["runs"]:
            js, state = self.job_state(run["job"]), loop_state(self.progress(run["tag"]))
            free = self.free_gpus(taken) if js.upper() not in RUNNING_JOB and state == "started" else []
            action, where = decide(run, js, state, free)
            row = {
                "tag": run["tag"],
                "job": run["job"],
                "gpu": run["gpu"],
                "job_state": js,
                "loop": state,
                "action": action,
            }
            if action == "resume" and act:
                job, gpu = where
                if not self.bridge(job):
                    row.update(action="wait", why=f"no bridge on job {job}")
                    rows.append(row)
                    continue
                rc, out = self.launch(run, "--resume", job, gpu)
                row.update(
                    resumed_on=f"{job}:{gpu}", rc=rc, said=out.strip().splitlines()[-1:] if out else []
                )
                if rc == 0:
                    taken.discard((run["job"], run["gpu"]))
                    run["job"], run["gpu"] = job, gpu
                    taken.add((job, gpu))
                    run.setdefault("moves", []).append(
                        {"to": f"{job}:{gpu}", "at": time.strftime("%FT%TZ", time.gmtime())}
                    )
            rows.append(row)
        if act:
            self.path.write_text(json.dumps(self.t, indent=1))
        return rows


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="fuse_kernel fleet", description=__doc__.split("\n\n")[0])
    ap.add_argument("verb", choices=("status", "start", "watch"))
    ap.add_argument("table", type=Path)
    ap.add_argument("--every", type=int, default=300, help="seconds between two looks (watch)")
    ap.add_argument("--once", action="store_true", help="look once and act (from a cron)")
    ap.add_argument("--log", type=Path, help="append each look's rows as JSON lines")
    args = ap.parse_args(argv)
    fleet = Fleet(args.table)
    if args.verb == "start":
        for row in fleet.start():
            print(json.dumps(row), flush=True)
        return 0
    while True:
        rows = fleet.step(act=args.verb == "watch")
        for row in rows:
            print(json.dumps(row), flush=True)
        if args.log:
            with args.log.open("a") as f:
                for row in rows:
                    f.write(json.dumps({"at": time.strftime("%FT%TZ", time.gmtime()), **row}) + "\n")
        if args.verb == "status" or args.once:
            return 0
        time.sleep(args.every)
        fleet = Fleet(args.table)


if __name__ == "__main__":
    sys.exit(main())
