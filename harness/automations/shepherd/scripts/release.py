import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / "RESOURCES.md"
REPOSITORY = HERE.parents[3]
BEIJING = timezone(timedelta(hours=8))
PERIOD, OPENS = 14, 10
FLOOR = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
LABEL, BRANCH, NOTES = "release", "release/", "RELEASE-NOTES.md"
CI, GPU_JOBS = "ci.yaml", ("aiter-test", "sglang-test", "vllm-test")
PUBLISHER = "github-actions[bot]"
WRITERS = ("aklr-shepherd[bot]", PUBLISHER)
REMINDER = "Release {version}: review reminder {day}"
GREEN = "Release {version}: CI is green on {head}"
DECLINED = "Release {version} is not published this period."
STOPPED = "Release {version} could not be published"
PYPI = "not published: who owns the project on PyPI and which credential publishes are not settled"
HUB = "https://hub.docker.com/v2/repositories/{image}/tags?page_size=100&name={name}"
RAW = "https://raw.githubusercontent.com/{repository}/{tag}/{path}"
AITER = "ROCm/aiter"
SGLANG = {
    "image": "lmsysorg/sglang",
    "name": "rocm10-mi35x",
    "tag": re.compile(r"v(\d+)\.(\d+)\.(\d+)-rocm10-mi35x"),
    "repository": "sgl-project/sglang",
    "path": "docker/rocm.Dockerfile",
    "stage": "gfx950-rocm1000",
    "pin": re.compile(r'AITER_COMMIT_DEFAULT="?([^"\s]+)'),
}
VLLM = {
    "image": "vllm/vllm-openai-rocm",
    "name": "rocm",
    "tag": re.compile(r"v(\d+)\.(\d+)\.(\d+)-rocm(\d+)"),
    "repository": "vllm-project/vllm",
    "path": "docker/Dockerfile.rocm_base",
    "stage": None,
    "pin": re.compile(r'^ARG AITER_BRANCH="?([^"\s]+)', re.M),
}
REBASE = (
    "mutation($id: ID!, $oid: GitObjectID!) { updatePullRequestBranch(input: "
    "{pullRequestId: $id, expectedHeadOid: $oid, updateMethod: REBASE}) { pullRequest { number } } }"
)


class Failed(Exception):
    pass


def gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode()


def git(root, *command):
    return subprocess.run(
        ["git", "-C", str(root), *command], capture_output=True, text=True, check=True
    ).stdout


def build(root, commit, version, out):
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "aklr"
        git(root, "worktree", "add", "--detach", str(tree), commit)
        try:
            if not git(root, "tag", "--list", version).strip():
                git(root, "tag", version, commit)
            quiet = {name: value for name, value in os.environ.items() if not name.endswith("_TOKEN")}
            command = [sys.executable, "-m", "build", "--wheel", "--outdir", str(out), str(tree)]
            subprocess.run(command, check=True, stdout=sys.stderr, env=quiet)
        finally:
            git(root, "worktree", "remove", "--force", str(tree))
    wheels = sorted(Path(out).glob("*.whl"))
    if len(wheels) != 1:
        raise Failed(f"the build left {len(wheels)} wheels in {out}")
    return wheels[0]


def api(path):
    return json.loads(gh("api", path))


def pages(path, key=None):
    items, page = [], 1
    while True:
        got = api(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        got = got[key] if key else got
        items += got
        if len(got) < 100:
            return items
        page += 1


def upstream(path):
    try:
        return api(path)
    except subprocess.CalledProcessError:
        return json.loads(fetch(f"https://api.github.com/{path}"))


def said(error):
    return (getattr(error, "stderr", None) or str(error)).strip()


def clock():
    return datetime.now(BEIJING)


def today(now=None):
    return (now or clock()).astimezone(BEIJING).date()


def anchor(config=CONFIG):
    import yaml

    front = yaml.safe_load(Path(config).read_text().split("\n---\n")[0])
    value = front["release"]["anchor"]
    value = value if isinstance(value, date) else date.fromisoformat(str(value))
    if value.weekday() != 4:
        raise Failed(f"release.anchor {value} is not a Friday")
    return value


def version_of(friday):
    year, week, _ = friday.isocalendar()
    return f"v{year % 100}.{week}.0"


def numbers(branch):
    match = re.fullmatch(rf"{re.escape(BRANCH)}v(\d+)\.(\d+)\.(\d+)", branch)
    return match and tuple(int(part) for part in match.groups())


def section(text, version):
    lines = text.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("## ")]
    for position, start in enumerate(starts):
        if re.fullmatch(rf"## {re.escape(version)}(\s.*)?", lines[start]):
            end = starts[position + 1] if position + 1 < len(starts) else len(lines)
            return lines[start], "\n".join(lines[start + 1 : end]).strip("\n") + "\n"
    raise Failed(f"{NOTES} has no section for {version}")


def newest(source):
    url, found = HUB.format(image=source["image"], name=source["name"]), []
    while url:
        page = json.loads(fetch(url))
        for tag in page["results"]:
            match = source["tag"].fullmatch(tag["name"])
            if match:
                found.append((tuple(int(part) for part in match.groups()), tag))
        url = page.get("next")
    if not found:
        raise Failed(f"{source['image']} has no release tag of {source['name']}")
    numbers, tag = max(found, key=lambda pair: pair[0])
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", tag.get("digest") or ""):
        raise Failed(f"{source['image']}:{tag['name']} has no digest")
    release = "v" + ".".join(str(number) for number in numbers[:3])
    return release, f"{source['image']}:{tag['name']}@{tag['digest']}"


def pinned(source, release):
    where = f"{source['repository']}@{release} {source['path']}"
    text = fetch(RAW.format(repository=source["repository"], tag=release, path=source["path"]))
    if source["stage"]:
        stages = re.split(r"^FROM\s", text, flags=re.M)
        stage = [
            part for part in stages if re.match(rf"\S+\s+AS\s+{re.escape(source['stage'])}\s*$", part, re.M)
        ]
        if len(stage) != 1:
            raise Failed(f"{where} has no stage {source['stage']}")
        text = stage[0]
    pins = set(source["pin"].findall(text))
    if len(pins) != 1:
        raise Failed(f"{where} pins aiter {len(pins)} times where one pin was expected")
    (pin,) = pins
    if re.fullmatch(r"[0-9a-f]{40}", pin):
        return pin
    try:
        ref = upstream(f"repos/{AITER}/git/ref/tags/{pin}")["object"]
        if ref["type"] == "tag":
            ref = upstream(f"repos/{AITER}/git/tags/{ref['sha']}")["object"]
    except Exception as error:
        raise Failed(
            f"{where} pins aiter at {pin}, neither a commit nor a tag of {AITER}: {said(error)}"
        ) from error
    return ref["sha"]


def relation(base, head):
    return "identical" if base == head else upstream(f"repos/{AITER}/compare/{base}...{head}")["status"]


class Release:
    def __init__(self, anchor, repository, today, root=REPOSITORY):
        self.anchor, self.repository, self.today, self.root = anchor, repository, today, Path(root)
        days = (today - anchor).days
        self.friday = anchor + timedelta(days=max(0, -(-days // PERIOD)) * PERIOD)
        self.version = version_of(self.friday)
        self.in_week = (self.friday - today).days <= 4

    def pulls(self):
        fields = "number,state,headRefName,isCrossRepository"
        listed = gh(
            "pr", "list", "--repo", self.repository, "--state", "all", "--label", LABEL,
            "--json", fields, "--limit", "1000",
        )  # fmt: skip
        ours = [pull for pull in json.loads(listed) if not pull["isCrossRepository"]]
        return [pull for pull in ours if pull["headRefName"].startswith(BRANCH)]

    def pull(self, pulls=None):
        order = {"OPEN": 0, "MERGED": 1, "CLOSED": 2}
        pulls = self.pulls() if pulls is None else pulls
        mine = [pull for pull in pulls if pull["headRefName"] == BRANCH + self.version]
        return min(mine, key=lambda pull: (order[pull["state"]], -pull["number"]), default=None)

    def lines(self, number, writers=WRITERS):
        comments = pages(f"repos/{self.repository}/issues/{number}/comments")
        ours = [comment["body"] or "" for comment in comments if comment["user"]["login"] in writers]
        return {line.strip() for body in ours for line in body.splitlines()}

    def declined(self, number):
        return DECLINED.format(version=self.version) in self.lines(number, (PUBLISHER,))

    def phase(self, event, trial=False):
        pulls = self.pulls()
        pull = self.pull(pulls)
        number, weekday = pull and pull["number"], self.today.weekday()
        opened = bool(pull) and pull["state"] == "OPEN"
        lines = self.lines(number) if opened and self.in_week else set()
        if not self.in_week:
            phase = "off"
        elif event == "workflow_run":
            phase = "tend" if opened and not self.declined(number) else "off"
        elif weekday == 4:
            phase = "publish"
        elif pull is None:
            phase = "prepare"
        else:
            phase = "tend" if opened else "off"
        remind = ""
        if phase == "tend" and event != "workflow_run" and weekday in (2, 3):
            if REMINDER.format(version=self.version, day=self.today.isoformat()) not in lines:
                remind = "daily"
        elif phase == "tend" and event == "workflow_run" and weekday in (3, 4):
            status = self.status(number)
            if status["green"] and GREEN.format(version=self.version, head=status["head"][:12]) not in lines:
                remind = "green"
        mine = numbers(BRANCH + self.version)
        return {
            "phase": phase,
            "version": self.version,
            "friday": self.friday.isoformat(),
            "pr": number,
            "older": sorted(
                other["number"]
                for other in pulls
                if other["state"] == "OPEN" and (numbers(other["headRefName"]) or mine) < mine and not trial
            ),
            "remind": remind,
            "rebase": phase == "tend" and weekday == 3 and event != "workflow_run" and not trial,
        }

    def status(self, number):
        pull = api(f"repos/{self.repository}/pulls/{number}")
        head, base = pull["head"]["sha"], pull["base"]
        runs = pages(
            f"repos/{self.repository}/actions/workflows/{CI}/runs"
            f"?head_sha={head}&event=pull_request&branch={pull['head']['ref']}",
            "workflow_runs",
        )
        same = [
            run
            for run in runs
            if (run.get("head_repository") or {}).get("full_name") == self.repository
            and run["head_branch"] == pull["head"]["ref"]
        ]
        merged = pull["merged_at"]
        ours = [run for run in same if not merged or run["created_at"] <= merged]
        run = max(ours, key=lambda run: run["run_number"], default=None)
        jobs = dict.fromkeys(GPU_JOBS)
        if run:
            for job in pages(f"repos/{self.repository}/actions/runs/{run['id']}/jobs?filter=latest", "jobs"):
                if job["name"] in jobs:
                    jobs[job["name"]] = job["conclusion"]
        reviews = pages(f"repos/{self.repository}/pulls/{number}/reviews")
        verdicts = {}
        for review in reviews:
            if review["state"] != "COMMENTED":
                verdicts[review["user"]["login"]] = review
        asked = {}
        for event in pages(f"repos/{self.repository}/issues/{number}/timeline"):
            reviewer = event.get("requested_reviewer")
            if not reviewer or reviewer.get("type") == "Bot" or reviewer["login"].endswith("[bot]"):
                continue
            if event["event"] == "review_requested":
                asked[reviewer["login"]] = True
            elif event["event"] == "review_request_removed":
                asked.pop(reviewer["login"], None)
        reviewed = {review["user"]["login"] for review in reviews}
        return {
            "pr": pull["number"],
            "state": pull["state"],
            "merged": bool(pull["merged"]),
            "head": head,
            "merge_commit": pull["merge_commit_sha"] if pull["merged"] else None,
            "base": base["ref"],
            "on_default": base["ref"] == base["repo"]["default_branch"],
            "conflict": pull["mergeable"] is False,
            "run": run
            and {
                "id": run["id"],
                "url": run["html_url"],
                "status": run["status"],
                "conclusion": run["conclusion"],
            },
            "jobs": jobs,
            "foreign": len(runs) - len(same),
            "green": bool(run)
            and run["conclusion"] == "success"
            and all(conclusion == "success" for conclusion in jobs.values()),
            "approvals": [
                {"login": login, "on_head": review["commit_id"] == head}
                for login, review in verdicts.items()
                if review["state"] == "APPROVED"
            ],
            "reviewers": [{"login": login, "reviewed": login in reviewed} for login in asked],
        }

    def update_branch(self, number):
        pull = api(f"repos/{self.repository}/pulls/{number}")
        head, kept = pull["head"]["sha"], {"updated": False, "conflict": False}
        if pull["state"] != "open":
            return kept
        events = pages(f"repos/{self.repository}/issues/{number}/timeline")
        if any(event["event"] == "head_ref_force_pushed" for event in events):
            return kept
        if not api(f"repos/{self.repository}/compare/{pull['base']['ref']}...{head}")["behind_by"]:
            return kept
        if pull["mergeable"] is False:
            return {"updated": False, "conflict": True}
        try:
            gh("api", "graphql", "-f", f"query={REBASE}", "-f", f"id={pull['node_id']}", "-f", f"oid={head}")
        except subprocess.CalledProcessError as error:
            if "conflict" not in said(error).lower():
                raise
            return {"updated": False, "conflict": True}
        return {"updated": True, "conflict": False}

    def stack(self):
        sglang, sglang_image = newest(SGLANG)
        vllm, vllm_image = newest(VLLM)
        pins = {"sglang": pinned(SGLANG, sglang), "vllm": pinned(VLLM, vllm)}
        between = relation(pins["sglang"], pins["vllm"])
        if between == "diverged":
            raise Failed(
                f"neither aiter commit is an ancestor of the other: SGLang {sglang} has {pins['sglang']}, "
                f"vLLM {vllm} has {pins['vllm']}"
            )
        source = "sglang" if between == "behind" else "vllm"
        aiter = pins[source]
        if relation(FLOOR, aiter) not in ("ahead", "identical"):
            source, aiter = "floor", FLOOR
        stack = {
            "sglang_image": sglang_image,
            "vllm_image": vllm_image,
            "aiter_image": sglang_image,
            "aiter": aiter,
        }
        now = json.loads((self.root / "stack.json").read_text())
        return {
            "stack": stack,
            "changed": {key: now.get(key) != value for key, value in stack.items()},
            "versions": {"sglang": sglang, "vllm": vllm},
            "aiter": {**pins, "floor": FLOOR, "from": source},
        }

    def notes(self, version):
        heading, body = section((self.root / NOTES).read_text(), version)
        return f"{heading}\n\n{body}"

    def comment(self, number, body):
        gh("api", f"repos/{self.repository}/issues/{number}/comments", "-f", f"body={body}")

    def tagged(self):
        try:
            ref = api(f"repos/{self.repository}/git/ref/tags/{self.version}")["object"]
        except subprocess.CalledProcessError as error:
            if "404" not in said(error):
                raise
            return None
        if ref["type"] == "tag":
            ref = api(f"repos/{self.repository}/git/tags/{ref['sha']}")["object"]
        return ref["sha"]

    def publish(self):
        version, kept = self.version, {"published": False, "version": self.version}
        if self.today != self.friday:
            return {**kept, "reason": f"{self.today} is not a release Friday; the next is {self.friday}"}
        if clock().hour < OPENS:
            return {**kept, "reason": f"a release is published or declined from {OPENS}:00 in Beijing"}
        pull = self.pull()
        if pull is None:
            return {**kept, "reason": f"no release pull request for {version}"}
        number = pull["number"]
        declined = DECLINED.format(version=version)
        if self.declined(number):
            return {**kept, "pr": number, "reason": "this period was declined by an earlier run"}
        status = self.status(number)
        why = None
        if not status["merged"]:
            why = "The pull request is not merged."
        elif not status["on_default"]:
            why = f"The pull request was merged into `{status['base']}`, not into the default branch."
        elif not status["green"]:
            head, run = status["head"][:12], status["run"]
            if run is None and status["foreign"]:
                raise Failed(
                    f"{head}, the head #{number} was merged at, shows {status['foreign']} AKLR-CI runs of "
                    "other pull requests and none of its own; nothing is published or declined"
                )
            if run is None:
                why = f"There is no AKLR-CI run on the head it was merged at, {head}."
            else:
                short = {name: conclusion or "not finished" for name, conclusion in status["jobs"].items()}
                short = ", ".join(f"{name} {conclusion}" for name, conclusion in short.items())
                why = f"AKLR-CI is not green on the head it was merged at, {head}: {short} ({run['url']})."
        if why:
            after = f"What it holds goes out with the next release, a fortnight after {self.friday}."
            self.comment(number, f"{declined}\n\n{why} {after}")
            return {**kept, "pr": number, "reason": why}
        commit = status["merge_commit"]
        wheel, name = None, f"aklr-{version[1:]}-"
        try:
            body = section(git(self.root, "show", f"{commit}:{NOTES}"), version)[1]
            tagged = self.tagged()
            if tagged not in (None, commit):
                raise Failed(f"the tag {version} exists at {tagged}, not at the merge commit {commit}")
            try:
                made = json.loads(
                    gh("release", "view", version, "--repo", self.repository, "--json", "assets")
                )
            except subprocess.CalledProcessError:
                made = None
            assets = [asset["name"] for asset in made["assets"]] if made else []
            if not any(asset.startswith(name) and asset.endswith(".whl") for asset in assets):
                out = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / f"release-{version}"
                wheel = build(self.root, commit, version, out)
                if not wheel.name.startswith(name):
                    raise Failed(f"the wheel is {wheel.name}, not version {version[1:]}")
        except (Failed, subprocess.CalledProcessError) as error:
            self.comment(number, f"{STOPPED.format(version=version)}: {said(error)}")
            raise Failed(said(error)) from error
        if tagged is None:
            gh(
                "api", f"repos/{self.repository}/git/refs", "-f", f"ref=refs/tags/{version}", "-f", f"sha={commit}"
            )  # fmt: skip
        if made is None:
            with tempfile.TemporaryDirectory() as tmp:
                notes = Path(tmp) / "notes.md"
                notes.write_text(body)
                gh(
                    "release", "create", version, "--repo", self.repository, "--verify-tag", "--title", version,
                    "--notes-file", str(notes), str(wheel),
                )  # fmt: skip
        elif wheel:
            gh("release", "upload", version, str(wheel), "--repo", self.repository)
        wheels = [wheel.name] if wheel else [asset for asset in assets if asset.startswith(name)]
        return {
            "published": True,
            "version": version,
            "pr": number,
            "commit": commit,
            "wheel": wheels[0],
            "pypi": PYPI,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="The fortnightly release: its calendar, stack, status and publishing."
    )
    parser.add_argument(
        "--config", default=str(CONFIG), help="RESOURCES.md, whose front matter holds release.anchor"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    phase = sub.add_parser("phase", help="what a run does today")
    phase.add_argument("--today", type=date.fromisoformat, help="take this day for today (a trial run)")
    phase.add_argument("--event", help="the event that started the run; $GITHUB_EVENT_NAME when not given")
    sub.add_parser("stack", help="the newest release images and their aiter, as stack.json would hold them")
    for name in ("status", "update-branch"):
        sub.add_parser(name).add_argument("--pr", required=True, type=int)
    sub.add_parser("notes").add_argument("--version", required=True)
    sub.add_parser("publish", help="tag, build and release a merged pull request on its Friday")
    args = parser.parse_args(argv)
    try:
        repository = os.environ.get("GITHUB_REPOSITORY") or gh(
            "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"
        )
        release = Release(anchor(args.config), repository.strip(), getattr(args, "today", None) or today())
        if args.command == "notes":
            print(release.notes(args.version), end="")
            return 0
        result = {
            "phase": lambda: release.phase(
                args.event or os.environ.get("GITHUB_EVENT_NAME") or "workflow_dispatch",
                args.today is not None,
            ),
            "stack": release.stack,
            "status": lambda: release.status(args.pr),
            "update-branch": lambda: release.update_branch(args.pr),
            "publish": release.publish,
        }[args.command]()
    except (Failed, subprocess.CalledProcessError) as error:
        print(f"release.py {args.command}: {said(error)}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
