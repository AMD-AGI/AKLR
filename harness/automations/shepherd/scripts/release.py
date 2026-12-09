import argparse
import base64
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
PERIOD = 14
WEEK = 7
FLOOR = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
LABEL, BRANCH, NOTES = "release", "release/", "RELEASE-NOTES.md"
UPGRADE_LABEL, UPGRADE_BRANCH = "upgrade-stack", "upgrade-stack/"
CI, GPU_JOBS = "ci.yaml", ("aiter-test", "sglang-test", "vllm-test")
HEADS = {
    LABEL: re.compile(rf"{re.escape(BRANCH)}v\d+\.\d+\.\d+"),
    UPGRADE_LABEL: re.compile(rf"{re.escape(UPGRADE_BRANCH)}.+"),
}
PUBLISHER = "github-actions[bot]"
WRITERS = ("aklr-shepherd[bot]", PUBLISHER)
GREEN = "Release {version}: CI is green on {head}"
UPGRADE_GREEN = "Stack upgrade: CI is green on {head}"
DECLINED = "Release {version} is not published."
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

    front = yaml.safe_load(Path(config).read_text().split("\n---\n")[0]) or {}
    value = (front.get("release") or {}).get("anchor")
    if value is None:
        raise Failed(f"{config} has no release.anchor")
    value = value if isinstance(value, date) else date.fromisoformat(str(value))
    return value


def created(pull):
    return datetime.fromisoformat(pull["createdAt"].replace("Z", "+00:00")).astimezone(BEIJING).date()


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
    def __init__(self, repository, root=REPOSITORY, config=CONFIG):
        self.repository, self.root, self.config = repository, Path(root), config

    def pulls(self, label=LABEL):
        fields = "number,state,headRefName,headRefOid,isCrossRepository,createdAt"
        listed = gh(
            "pr", "list", "--repo", self.repository, "--state", "all", "--label", label,
            "--json", fields, "--limit", "1000",
        )  # fmt: skip
        ours = [pull for pull in json.loads(listed) if not pull["isCrossRepository"]]
        return [pull for pull in ours if HEADS[label].fullmatch(pull["headRefName"])]

    def lines(self, number, writers=WRITERS):
        comments = pages(f"repos/{self.repository}/issues/{number}/comments")
        ours = [comment["body"] or "" for comment in comments if comment["user"]["login"] in writers]
        return {line.strip() for body in ours for line in body.splitlines()}

    def version(self, day):
        prefix = f"v{day.year % 100:02d}.{day.month}."
        names = [tag["name"] for tag in pages(f"repos/{self.repository}/tags")]
        taken = [int(name[len(prefix) :]) for name in names if re.fullmatch(rf"{re.escape(prefix)}\d+", name)]
        return f"{prefix}{max(taken, default=-1) + 1}"

    def remind(self, number, version=None):
        status = self.status(number)
        head = status["head"][:12]
        line = GREEN.format(version=version, head=head) if version else UPGRADE_GREEN.format(head=head)
        ready = status["green"] and (version is None or status["files"] == [NOTES])
        return "green" if ready and line not in self.lines(number) else ""

    def tend(self, pull, reason):
        version = pull["headRefName"].removeprefix(BRANCH)
        return {
            "phase": "tend",
            "version": version,
            "date": None,
            "pr": pull["number"],
            "older": [],
            "remind": self.remind(pull["number"], version),
            "reason": reason,
        }

    def phase(self, event, branch=None, opening=False, day=None):
        day = day or today()
        pulls = self.pulls()
        opened = sorted((pull for pull in pulls if pull["state"] == "OPEN"), key=lambda pull: pull["number"])
        off = {"phase": "off", "version": None, "date": None, "pr": None, "older": [], "remind": ""}
        if event == "workflow_run":
            mine = [pull for pull in opened if pull["headRefName"] == branch]
            if not mine:
                return {**off, "reason": f"{branch} is not the branch of an open release pull request"}
            return self.tend(mine[-1], f"AKLR-CI finished on {branch}, the branch of #{mine[-1]['number']}")
        if opening:
            if opened:
                last = opened[-1]
                return {
                    **off,
                    "reason": f"#{last['number']} ({last['headRefName']}) is open; one release at a time",
                }
            prepare = {**off, "phase": "prepare", "version": self.version(day), "date": day.isoformat()}
            return {**prepare, "reason": "a release was asked for by hand"}
        due = self.due(day)
        opens = due - timedelta(days=1)
        if day >= opens and not any(created(pull) >= opens for pull in pulls):
            return {
                **off,
                "phase": "prepare",
                "version": self.version(due),
                "date": due.isoformat(),
                "older": [pull["number"] for pull in opened],
                "reason": f"{due} is a release day and no release pull request was opened since {opens}",
            }
        if opened:
            return self.tend(opened[-1], f"#{opened[-1]['number']} is open")
        if day >= opens:
            return {**off, "reason": f"the release pull request of {due} was opened and is not open now"}
        return {**off, "reason": f"no release pull request is open; the next opens on {opens}"}

    def upgrade(self, event, branch=None, day=None):
        pulls = self.pulls(UPGRADE_LABEL)
        opened = sorted((pull for pull in pulls if pull["state"] == "OPEN"), key=lambda pull: pull["number"])
        off = {"phase": "off", "pr": None, "older": [], "remind": "", "branch": None, "stack": None}
        if event == "workflow_run":
            mine = [pull for pull in opened if pull["headRefName"] == branch]
            if not mine:
                return {**off, "reason": f"{branch} is not the branch of an open upgrade pull request"}
            number = mine[-1]["number"]
            tend = {**off, "phase": "tend", "pr": number, "remind": self.remind(number)}
            return {**tend, "reason": f"AKLR-CI finished on {branch}, the branch of #{number}"}
        if event == "schedule":
            day = day or today()
            due = self.due(day)
            if (due - day).days >= WEEK:
                return {
                    **off,
                    "reason": f"{due}, the next release day, is a week or more away; "
                    "the timer looks upstream in the week before a release day",
                }
        candidate = self.stack()
        versions = candidate["versions"]
        prepare = {
            **off,
            "phase": "prepare",
            "branch": f"{UPGRADE_BRANCH}sglang-{versions['sglang']}-vllm-{versions['vllm']}",
            "stack": candidate,
        }
        if not opened:
            if any(candidate["changed"].values()):
                return {**prepare, "reason": "upstream's newest stack differs from stack.json"}
            return {**off, "reason": "stack.json is upstream's newest stack"}
        number = opened[-1]["number"]
        if self.carried(opened[-1]) == candidate["stack"]:
            tend = {**off, "phase": "tend", "pr": number, "remind": self.remind(number), "stack": candidate}
            return {**tend, "reason": f"#{number} carries upstream's newest stack"}
        older = [pull["number"] for pull in opened]
        return {
            **prepare,
            "older": older,
            "reason": f"#{number} carries another stack than upstream's newest",
        }

    def carried(self, pull):
        content = api(f"repos/{self.repository}/contents/stack.json?ref={pull['headRefOid']}")
        return json.loads(base64.b64decode(content["content"]))

    def due(self, day):
        first = anchor(self.config)
        days = (day - first).days
        return first + timedelta(days=max(0, -(-days // PERIOD)) * PERIOD)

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
        run = max(ours, key=lambda run: (run["conclusion"] != "cancelled", run["run_number"]), default=None)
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
        behind = api(f"repos/{self.repository}/compare/{base['ref']}...{head}")["behind_by"]
        changed = pages(f"repos/{self.repository}/pulls/{number}/files")
        files = [
            name for file in changed for name in (file["filename"], file.get("previous_filename")) if name
        ]
        return {
            "pr": pull["number"],
            "state": pull["state"],
            "merged": bool(pull["merged"]),
            "head": head,
            "merge_commit": pull["merge_commit_sha"] if pull["merged"] else None,
            "base": base["ref"],
            "on_default": base["ref"] == base["repo"]["default_branch"],
            "conflict": pull["mergeable"] is False,
            "behind": behind,
            "labels": [label["name"] for label in pull["labels"]],
            "files": files,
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
            and all(conclusion == "success" for conclusion in jobs.values())
            and not (merged and run["updated_at"] > merged),
            "approvals": [
                {"login": login, "on_head": review["commit_id"] == head}
                for login, review in verdicts.items()
                if review["state"] == "APPROVED"
            ],
            "reviewers": [{"login": login, "reviewed": login in reviewed} for login in asked],
        }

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

    def tagged(self, version):
        try:
            ref = api(f"repos/{self.repository}/git/ref/tags/{version}")["object"]
        except subprocess.CalledProcessError as error:
            if "404" not in said(error):
                raise
            return None
        if ref["type"] == "tag":
            ref = api(f"repos/{self.repository}/git/tags/{ref['sha']}")["object"]
        return ref["sha"]

    def publish(self, number):
        pull, kept = api(f"repos/{self.repository}/pulls/{number}"), {"published": False, "pr": number}
        ref, labels = pull["head"]["ref"], [label["name"] for label in pull["labels"]]
        ours = (pull["head"]["repo"] or {}).get("full_name") == self.repository
        if not ours or LABEL not in labels or not HEADS[LABEL].fullmatch(ref):
            return {**kept, "reason": f"#{number} is not a release pull request"}
        version = ref.removeprefix(BRANCH)
        kept["version"] = version
        if not pull["merged"]:
            return {**kept, "reason": "the pull request is not merged"}
        declined = DECLINED.format(version=version)
        if declined in self.lines(number, (PUBLISHER,)):
            return {
                **kept,
                "reason": f"#{number} was not published, as its comment says; "
                "releasing it takes a new release pull request",
            }
        status = self.status(number)
        why, extra = None, [name for name in status["files"] if name != NOTES]
        if not status["on_default"]:
            why = f"The pull request was merged into `{status['base']}`, not into the default branch."
        elif extra:
            more = f" and {len(extra) - 3} more" if len(extra) > 3 else ""
            why = f"It changes more than `{NOTES}`: {', '.join(extra[:3])}{more}."
        elif not status["green"]:
            head, run = status["head"][:12], status["run"]
            if run is None and status["foreign"]:
                raise Failed(
                    f"{head}, the head #{number} was merged at, shows {status['foreign']} AKLR-CI runs of "
                    "other pull requests and none of its own; nothing is published"
                )
            if run is None:
                why = f"There is no AKLR-CI run on the head it was merged at, {head}."
            elif run["conclusion"] == "success" and set(status["jobs"].values()) == {"success"}:
                why = f"AKLR-CI finished on {head} only after the merge ({run['url']})."
            else:
                short = {name: conclusion or "not finished" for name, conclusion in status["jobs"].items()}
                short = ", ".join(f"{name} {conclusion}" for name, conclusion in short.items())
                why = f"AKLR-CI is not green on the head it was merged at, {head}: {short} ({run['url']})."
        if why:
            self.comment(number, f"{declined}\n\n{why} Releasing it takes a new release pull request.")
            return {**kept, "reason": why}
        commit = status["merge_commit"]
        wheel, name = None, f"aklr-{version[1:]}-"
        try:
            body = section(git(self.root, "show", f"{commit}:{NOTES}"), version)[1]
            tagged = self.tagged(version)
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
        description="The fortnightly release and the stack upgrade: calendar, stack, status and publishing."
    )
    parser.add_argument(
        "--config", default=str(CONFIG), help="RESOURCES.md, whose front matter holds release.anchor"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    phase = sub.add_parser("phase", help="what a release run is for")
    phase.add_argument("--open", action="store_true", help="open a release pull request now")
    upgrade = sub.add_parser("upgrade", help="what a stack upgrade run is for")
    for command in (phase, upgrade):
        command.add_argument("--today", type=date.fromisoformat, help="take this day for today (a trial run)")
        command.add_argument(
            "--event", help="the event that started the run; $GITHUB_EVENT_NAME when not given"
        )
        command.add_argument("--branch", help="the head branch of the AKLR-CI run that started it")
    sub.add_parser("stack", help="the newest release images and their aiter, as stack.json would hold them")
    sub.add_parser("status").add_argument("--pr", required=True, type=int)
    sub.add_parser("notes").add_argument("--version", required=True)
    sub.add_parser("publish", help="tag, build and release a merged release pull request").add_argument(
        "--pr", required=True, type=int
    )
    args = parser.parse_args(argv)
    try:
        repository = os.environ.get("GITHUB_REPOSITORY") or gh(
            "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"
        )
        release = Release(repository.strip(), config=args.config)
        if args.command == "notes":
            print(release.notes(args.version), end="")
            return 0
        event = getattr(args, "event", None) or os.environ.get("GITHUB_EVENT_NAME") or "workflow_dispatch"
        result = {
            "phase": lambda: release.phase(event, args.branch, args.open, args.today),
            "upgrade": lambda: release.upgrade(event, args.branch, args.today),
            "stack": release.stack,
            "status": lambda: release.status(args.pr),
            "publish": lambda: release.publish(args.pr),
        }[args.command]()
    except (Failed, subprocess.CalledProcessError) as error:
        print(f"release.py {args.command}: {said(error)}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
