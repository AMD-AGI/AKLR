"""Optimize one schema's kernel with the commands of harness/skills/forge-loop-campaign, then validate it.

The agent and the code it writes run in the target's own sandbox, where they can read neither the model's key nor
another target. What it leaves there it could have changed: that only steers the campaign. A kernel is checked in a second
sandbox before and after the loop, delivered from there, and validated in a third one, see kernel_validator.py.
"""

import hashlib
import json
import re
import shlex
import time
from dataclasses import asdict
from pathlib import PurePosixPath

from common.reporter import ProgressReporter
from common.result import RESULTS_DIRECTORY, Outcome, Result
from scenarios.kernel.kernel_validator import WORK_DIRECTORY, CampaignError, KernelValidator, save_schema
from scenarios.kernel.sandbox import HOUR, TOOLS, Sandbox, gpu_environment
from scenarios.kernel.schema_file import CODE, SchemaFile, schema_text

MODEL = "claude-opus-5-5"
POLL_SECONDS = 30
# A loop that crashes this often without finishing a round is given up.
MAX_CRASHES = 2
MIN_LOOP_HOURS = 0.5
# What the steps after the loop found, for the person who reviews the kernel.
REVIEW_REPORTS = ("ablation.md", "finalize.md")
# How long a loop may take to end its last round after its time limit.
LOOP_GRACE_HOURS = 1
REPAIR_HOURS = 3
# The development workspaces stop a machine after 6 hours. The loop ends before that, and a later run continues it.
LOOP_HOURS_PER_RUN = 5
# What forge_task says of a kernel that is wrong on a Point, and its driver of one that is wrong under stress.
WRONG_ON_A_POINT = "does not pass the starting kernel"
WRONG_UNDER_STRESS = "stress: FAIL"
# Of a starting kernel, which often has the sizes or options of the schema it was written for in its code, and of what the
# loop made of it.
REPAIR_KERNEL = """\
Change the kernel in {kernel} until these commands, run from here, both accept it:

{prepare}
{stress}

The last lines of the first name the Points that failed. Delete {task} before each try. A kernel that was written for
other sizes or options of the same op keeps its structure: change only what the present schema needs. One that was written
for another op is only an example of the language and of a plan: write the kernel of the present schema, whose reference
says what it computes, and take from the example what fits. The kernel has to be correct on every Point. {speed} Do not change the schema, AKLR or forge_task. The book on kernels is
harness/skills/kernel-optimization-book/SKILL.md.

Nobody reads your questions. Decide yourself, and end only when both commands accept the kernel.

A call that `stress:` says differs from the call alone is a race: often a wait that does not cover a load, a fold that
polls other workgroups, or scratch memory that two calls share. Find it by changing one wait or one option at a time.
harness/skills/kernel-optimization-book/gemm/datapath.md § 4 and gemm/wait_free_fold.md have those that kernels here had.
"""
BEFORE_THE_LOOP = "An optimization loop makes it fast afterwards."
AFTER_THE_LOOP = "It is already optimized, and nothing makes it faster afterwards: keep it as fast as it is."
AGENT_OPTIONS = ("--model", MODEL, "--agent-timeout-sec", 2700)
DELIVERED_FILE = re.compile(r"aklr/plugins/[\w/.-]+/impls/\w+/\w+/[0-9a-f]+\.json")
WHY_THE_LOOP_ENDED = {
    "directions_exhausted": "no direction left to try",
    "budget_exhausted": "the time limit was reached",
    "force_stop": "the loop measured the goal's speedup",
}


class KernelCampaign:
    def __init__(self, target, devices, model_url):
        self.started = time.time()
        self.target = target
        self.devices = devices
        self.progress = ProgressReporter()
        self.logs = RESULTS_DIRECTORY / "logs" / target.id
        self.schema_file = SchemaFile.find(target.schema)
        self.schema = self.schema_file.task(target.points, target.backend)
        self.validator = KernelValidator(target, devices)
        gpus = gpu_environment(devices)
        model = {
            "ANTHROPIC_BASE_URL": model_url,
            # The proxy replaces it.
            "ANTHROPIC_API_KEY": "none",
            "ANTHROPIC_SMALL_FAST_MODEL": MODEL,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL,
            # A job runs as root, for which Claude skips its permission prompts only in a sandbox.
            "IS_SANDBOX": "1",
        }
        self.agent = Sandbox(WORK_DIRECTORY / target.id / "agent", {**gpus, **model})
        self.checker = Sandbox(WORK_DIRECTORY / target.id / "checker", gpus)
        self.task = self.agent.directory / "run"
        self.workspace = self.task / "workspace"
        self.experiments = self.workspace / "forge_experiments"

    def run(self):
        self.logs.mkdir(parents=True, exist_ok=True)
        self.agent.prepare()
        state, archive = self.progress.load_checkpoint(self.target.id) or (None, None)
        can_resume = state is not None and state["fingerprint"] == self._fingerprint()
        # The time limit counts over all runs of the target. A person who grants more raises `hours`.
        hours_used = state["hours_used"] if state else 0.0
        if can_resume:
            self._restore(archive)
        elif self.target.hours - hours_used < MIN_LOOP_HOURS:
            return self._result(
                Outcome.UNMET, "the time limit was reached before the changed target could start"
            )
        else:
            if state:
                print(
                    f"{self.target.id}: the target, its schema or the stack changed; starting over",
                    flush=True,
                )
            self._prepare(hours_used)
        has_ended = can_resume and state["target"] == asdict(self.target)
        ending = (state["ending"] if has_ended else None) or self._optimize(hours_used)
        if ending is None:
            return self._result(
                Outcome.INTERRUPTED, "the machine's time is up; a later run continues the loop"
            )
        if not self._rounds(kept=True):
            return self._result(Outcome.UNMET, f"{ending}, and no candidate was faster than the start")
        kernel = self._finalize()
        return self._validate(kernel, ending)

    def _result(self, outcome, reason, points=(), delivered=None):
        """`delivered` is the path of a kernel that AKLR accepted."""
        details = {"devices": self.devices, "points": list(points), "delivered": delivered}
        return Result(target=self.target, outcome=outcome, reason=reason, details=details)

    def _step(self, stage, command, hours=1.0, is_required=True, sandbox=None):
        """Run one command of the campaign, in the agent's sandbox unless another is given, logged under its stage."""
        self.progress.stage(self.target.id, stage)
        code, _ = (sandbox or self.agent).run(command, hours, log=self._log(stage))
        if code and is_required:
            raise CampaignError(f"{stage} ended with {code}")
        return code == 0

    def _log(self, stage):
        return self.logs / f"{stage.replace(' ', '_')}.log"

    # The skill's step 1.

    def _prepare(self, hours_used):
        self._step("checking the model", ["claude", "-p", "reply ok", "--model", MODEL], hours=0.1)
        start = self._make_correct(self._copy_start(), BEFORE_THE_LOOP)
        # A fresh clone, because the agent could have changed it.
        self.agent.prepare()
        self._step("preparing", self._write_task(self.agent, start, self.task))
        self._save_state(hours_used)

    def _copy_start(self):
        """The files of the kernel to start from, by name. None of them where forge_task needs none."""
        start = SchemaFile.find_start(self.target)
        if start is None:
            path = self.agent.clone / self.target.starting_kernel
            if path.suffix == ".py":
                # forge_task wants this name. The kernels of the kernel book have others.
                files = {"kernel.py": self.agent.read(path)}
            else:
                files = self._read_kernel(self.agent, path)
            if not files.get("kernel.py"):
                raise CampaignError(f"there is no starting kernel at {self.target.starting_kernel}")
            return files
        return {source["path"]: source["content"] for source in start.kernel["sources"]}

    def _read_kernel(self, sandbox, directory):
        """The files of the kernel in the directory, by name. A task's workspace has forge_task's driver beside them."""
        find = [
            "find",
            directory,
            "-maxdepth",
            1,
            "-name",
            "*.py",
            "!",
            "-name",
            "driver.py",
            "-printf",
            "%f\n",
        ]
        _, names = sandbox.run(find)
        return {name: sandbox.read(directory / name) for name in names.splitlines()}

    def _write_task(self, sandbox, kernel, task):
        """Write the schema and the kernel. Returns the command that prepares the task from them and checks the kernel."""
        # Outside the clone, because its name no longer fits its content without the kernel or some of the Points.
        schema = sandbox.directory / "schema" / self.schema_file.path
        sandbox.write(schema, schema_text(self.schema))
        options = ["--schema-file", schema, "--run-dir", task, "--kernel-backend", self.target.backend]
        directory = sandbox.directory / "starting_kernel"
        sandbox.run(["rm", "-rf", directory])
        for name, text in kernel.items():
            sandbox.write(directory / name, text)
        if kernel:
            options += ["--starting-kernel", directory]
        return ["python", "harness/scripts/forge_task", "prepare", *options]

    # The check of a kernel, before the loop and after it.

    def _make_correct(self, kernel, speed):
        """The kernel, which the agent first repairs where it is wrong. The checker then holds the task it passed."""
        if self._is_correct(kernel):
            return kernel
        # forge_task wrote the kernel itself where it was given none.
        kernel = self._repair(
            kernel or self._read_kernel(self.checker, self.checked_task / "workspace"), speed
        )
        if not self._is_correct(kernel):
            raise CampaignError("the kernel is still wrong after the agent's repair")
        return kernel

    def _is_correct(self, kernel):
        """Whether the kernel is right on every Point, also with few compute units and beside a second call of its own.

        `aklr validate` runs one call with the GPU to itself, so it would pass a race.
        """
        self.checker.prepare()
        prepare = self._write_task(self.checker, kernel, self.checked_task)
        return self._passes("checking the kernel", prepare, WRONG_ON_A_POINT) and self._passes(
            "stress testing", stress_command(self.checked_task), WRONG_UNDER_STRESS
        )

    @property
    def checked_task(self):
        return self.checker.directory / "run"

    def _passes(self, stage, command, refusal):
        """Whether the checker's command succeeds. Raises CampaignError when it fails without the words of a refusal."""
        log = self._log(stage)
        length = log.stat().st_size if log.exists() else 0
        if self._step(stage, command, is_required=False, sandbox=self.checker):
            return True
        if refusal.encode() in log.read_bytes()[length:]:
            return False
        raise CampaignError(f"{stage} failed")

    def _repair(self, kernel, speed):
        task = self.agent.directory / "repair"
        prepare = self._write_task(self.agent, kernel, task)
        directory = self.agent.directory / "starting_kernel"
        prompt = REPAIR_KERNEL.format(
            kernel=directory,
            task=task,
            prepare=shlex.join(map(str, prepare)),
            stress=shlex.join(map(str, stress_command(task))),
            speed=speed,
        )
        agent = ["claude", "-p", prompt, "--model", MODEL, "--dangerously-skip-permissions"]
        # What it left is checked in any case: it may be done when its time is up.
        self._step("repairing the kernel", agent, hours=REPAIR_HOURS, is_required=False)
        return self._read_kernel(self.agent, directory)

    # Steps 2 to 4.

    def _optimize(self, hours_used):
        """Run forge-loop until it ends by itself, resumed after a crash.

        Returns why it ended, or None when only this run's share of the time limit is used up.
        """
        crashes = 0
        while True:
            rounds = len(self._rounds())
            hours_left = self.target.hours - hours_used
            if hours_left < MIN_LOOP_HOURS:
                return WHY_THE_LOOP_ENDED["budget_exhausted"]
            started = time.time()
            hours_left_here = LOOP_HOURS_PER_RUN - (started - self.started) / HOUR
            if hours_left_here < MIN_LOOP_HOURS:
                return None
            self._run_loop(min(hours_left, hours_left_here), hours_used)
            hours_used += (time.time() - started) / HOUR
            reason = self._loop_ending()
            is_interrupted = reason == "budget_exhausted" and hours_left_here < hours_left
            ending = None if is_interrupted else WHY_THE_LOOP_ENDED.get(reason)
            self._save_state(hours_used, ending)
            if ending or is_interrupted:
                return ending
            crashes = crashes + 1 if len(self._rounds()) == rounds else 0
            if crashes == MAX_CRASHES:
                raise CampaignError(f"forge-loop crashed twice without finishing a round: {reason}")

    def _run_loop(self, hours, hours_used):
        """One forge-loop process. The state is saved whenever a round ends."""
        # The run's record exists once the loop has started.
        is_started = bool(self.agent.read(self.experiments / "run.json"))
        script = self.task / ("forge_loop_resume.sh" if is_started else "forge_loop.sh")
        # No --gpu: it would replace the devices this target was given.
        options = ["--max-hours", round(hours, 2), "--model", MODEL, "--lanes", 1]
        options += ["--no-experience-kb", "--no-kb-warmstart", "--no-pr-kb"]
        # Left by an earlier loop: its request to stop and why it ended.
        self.agent.run(["rm", "-f", self.workspace / ".stop", self.experiments / "run_state.json"])
        started = time.time()
        deadline = started + (hours + LOOP_GRACE_HOURS) * HOUR
        rounds = self._rounds()
        reported = len(rounds)
        self.progress.stage(self.target.id, "optimizing", dashboard_columns(rounds))
        with open(self.logs / "forge_loop.log", "a") as log:
            process = self.agent.start([script, *options], stdout=log, stderr=log)
            try:
                while process.poll() is None and time.time() < deadline:
                    time.sleep(POLL_SECONDS)
                    rounds = self._rounds()
                    if len(rounds) > reported:
                        reported = len(rounds)
                        self._save_state(hours_used + (time.time() - started) / HOUR)
                        self.progress.stage(self.target.id, "optimizing", dashboard_columns(rounds))
                        if self._has_reached_goal():
                            self.agent.run(["touch", self.workspace / ".stop"])
            finally:
                process.kill()
                process.wait()

    def _rounds(self, kept=False):
        lines = self.agent.read(self.experiments / "kernelforge/rounds.jsonl").splitlines()
        rounds = [entry for entry in map(parse_json, lines) if entry]
        return [entry for entry in rounds if entry["kept"]] if kept else rounds

    def _has_reached_goal(self):
        """Whether the loop measured the goal's speedup on every Point, so that it can stop."""
        dashboard = self.agent.read(self.experiments / "dashboard.json")
        points = (parse_json(dashboard) or {}).get("cases", [])
        return self.target.speedup is not None and bool(points) and is_reached(self.target.speedup, points)

    def _loop_ending(self):
        state = self.agent.read(self.experiments / "run_state.json")
        return (parse_json(state) or {}).get("termination_reason", "it did not end by itself")

    # Steps 5 and 6.

    def _finalize(self):
        """Review the kept change, check the kernel and return its file as (path, text)."""
        forge = ["python", "-m", "kernelforge.cli"]
        workspace = ["--workspace", self.workspace]
        # A loop that was cut off leaves an unfinished round, which the review refuses.
        best = self._rounds(kept=True)[-1]["commit"]
        reset = ["git", "-C", self.workspace, "reset", "-q", "--hard", best]
        self._step("restoring the best kernel", reset, hours=0.05)
        # What each kept round is worth, for the review. Without it the review still runs.
        self._step(
            "ablating", [*forge, "forge-ablate", *workspace, "--max-hours", 1], hours=1.25, is_required=False
        )
        ruff = f"python -m ruff {{}} --config {self.agent.clone}/pyproject.toml"
        lint = ["--lint", ruff.format("check --no-fix"), "--lint", ruff.format("format --check")]
        is_flydsl = self.target.backend == "flydsl"
        guides = sorted((TOOLS / "review_guides").glob("*.md")) if is_flydsl else []
        review = [option for guide in guides for option in ("--review-guide", guide)]
        finalize = [*forge, "forge-finalize", *workspace, *AGENT_OPTIONS, *lint, *review]
        if not self._step("reviewing", finalize, hours=2.5, is_required=False):
            # As when its edits made the kernel slower. The best kernel is then delivered as the loop left it, formatted.
            self._step("restoring the best kernel", reset, hours=0.05)
            sources = [self.workspace / name for name in self._read_kernel(self.agent, self.workspace)]
            self._step("formatting", [*shlex.split(ruff.format("format")), *sources], hours=0.05)
        for name in REVIEW_REPORTS:
            (self.logs / name).write_text(self.agent.read(self.experiments / name))
        # A round of the loop can have brought a race in. The validation measures what is left of the speedup.
        self._make_correct(self._read_kernel(self.agent, self.workspace), AFTER_THE_LOOP)
        if is_flydsl:
            self._distill(forge, workspace)
        return self._publish()

    def _distill(self, forge, workspace):
        """What the run taught, as a patch of the kernel book for a person to review. The kernel does not need it."""
        patch = self.task / "knowledge_patch"
        book = self.agent.clone / "harness/skills/kernel-optimization-book"
        lint = "python maintenance/book_lint.py --errors-only --repo-root {repo}"
        options = [*AGENT_OPTIONS, "--skill-dir", book, "--out", patch, "--reference", self.agent.clone]
        options += ["--guide", "CONTRIBUTING.md", "--lint", lint]
        self._step("distilling", [*forge, "forge-distill", *workspace, *options], is_required=False)
        text = self.agent.read(patch / "knowledge_patch.diff")
        if text:
            (self.logs / "knowledge_patch.diff").write_text(text)

    def _publish(self):
        self.progress.stage(self.target.id, "publishing")
        publish = ["python", "harness/scripts/forge_task", "publish", self.checked_task]
        code, output = self.checker.run(publish, hours=0.25)
        published = re.search(r"^published: (\S+)$", output, re.MULTILINE)
        path = published[1] if published else ""
        expected_directory = self.schema_file.path.parents[2]
        is_expected = PurePosixPath(path).is_relative_to(expected_directory) and ".." not in path
        if code or not is_expected or not DELIVERED_FILE.fullmatch(path):
            raise CampaignError(f"forge_task publish ended with {code}: {output[-300:]}")
        text = self.checker.read(self.checker.clone / path)
        if without_kernel(parse_json(text) or {}) != without_kernel(self.schema):
            raise CampaignError(f"{path} changes the schema beside its kernel")
        return path, text

    # The independent check.

    def _validate(self, kernel, ending):
        path, text = kernel
        verdict = self.validator.compare(path, text, self.schema_file)
        if not verdict.is_judged:
            raise CampaignError(f"the kernel could not be validated: {verdict.rejection}")
        points = verdict.points
        rejection = verdict.rejection
        if not rejection and any(point["accuracy"] != "passed" for point in points):
            rejection = "it is not accurate on every Point"
        if rejection:
            reason = f"{ending}, but AKLR rejected the kernel: {rejection}"
            return self._result(Outcome.UNMET, reason, points)
        if not verdict.measured:
            raise CampaignError("aklr validate wrote no measured schema")
        # A PR delivers the kernel without its measurements, which only CI may write. Dispatch serves no kernel
        # without them, so a run of the model reads the measured schemas through AKLR_MEASURED_DIR.
        save_schema("kernels", path, text)
        save_schema("measured", path, verdict.measured)
        outcome = Outcome.SUCCESS if self._meets_goal(points, ending) else Outcome.UNMET
        return self._result(outcome, ending, points, delivered=path)

    def _meets_goal(self, points, ending):
        if self.target.speedup is None:
            return ending == WHY_THE_LOOP_ENDED["directions_exhausted"]
        return is_reached(self.target.speedup, points)

    # Resuming.

    def _fingerprint(self):
        """What a saved state depends on. After a change of any of these the campaign starts over."""
        inputs = [
            json.dumps(self.schema).encode(),
            # Only then, so that the states saved before a schema could have a kernel still match.
            *([json.dumps(self.schema_file.kernel).encode()] if self.schema_file.has_kernel else []),
            (CODE / "stack.json").read_bytes(),
            self.target.backend.encode(),
            (self.target.starting_kernel or "").encode(),
        ]
        return hashlib.sha256(b"\0".join(inputs)).hexdigest()

    def _save_state(self, hours_used, ending=None):
        """Save the task for a later attempt or run to resume. A round may be running: the loop then repeats it."""
        unfinished = RESULTS_DIRECTORY / f"{self.target.id}.state.tmp"
        with open(unfinished, "wb") as archive:
            exclude = ["--exclude=run/aklr_validate", "--exclude=__pycache__"]
            process = self.agent.start(
                ["tar", "-czf", "-", *exclude, "-C", self.agent.directory, "run"], stdout=archive
            )
            # 1: a file changed while it was read.
            if process.wait() not in (0, 1):
                print(f"{self.target.id}: the state was not saved", flush=True)
                unfinished.unlink()
                return
        state = {
            "fingerprint": self._fingerprint(),
            "target": asdict(self.target),
            "hours_used": hours_used,
            "ending": ending,
        }
        self.progress.save_checkpoint(self.target.id, state, unfinished)

    def _restore(self, archive):
        # As root, tar gives the files their saved owner, which the sandbox may not have.
        extract = ["tar", "--no-same-owner", "-xzf", "-", "-C", self.agent.directory]
        with open(archive, "rb") as file:
            process = self.agent.start(extract, stdin=file)
            if process.wait():
                raise CampaignError("the saved state could not be restored")


def stress_command(task):
    return ["python", task / "workspace/driver.py", "--stress"]


def parse_json(text):
    """The value, or None for text that a stopped process left unfinished."""
    try:
        return json.loads(text)
    except ValueError:
        return None


def without_kernel(schema):
    """What the schema asks of a kernel: all of its fields but the kernel."""
    return {name: value for name, value in schema.items() if name != "kernel"}


def is_reached(speedup, points):
    return all(point["speedup"] and point["speedup"] >= speedup for point in points)


def dashboard_columns(rounds):
    """The scenario's own columns in the dashboard."""
    kept = [entry["mean_case_speedup"] for entry in rounds if entry["kept"] and entry["mean_case_speedup"]]
    return {"Rounds": str(len(rounds)), "Best alone": f"{kept[-1]:.3f}x" if kept else "none yet"}
