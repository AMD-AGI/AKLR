"""The newest upstream stack and what the fortnightly stack upgrade does with it.

candidate  print the newest SGLang and vLLM release images and the aiter they pin, as stack.json would
           hold them; reads only
plan       also decide the upgrade pull request (.github/workflows/fortnightly-stack-upgrade.yml):
           none (stack.json is current), current (its open upgrade PR exists and is reused as it is),
           human (its branch exists without an open PR) or open (open a draft PR from main)
"""

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "harness/automations/shepherd"))

from common.fortnight import beijing_today, off_week_reason
from common.github import Repository

STACK_FILE = ROOT / "stack.json"
AITER = Repository("ROCm/aiter")
# The first aiter that supports kernel providers; the stack never goes below it.
AITER_FLOOR = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
UPGRADE_LABEL, UPGRADE_BRANCH_PREFIX = "upgrade-stack", "upgrade-stack/"
DOCKER_HUB_TAGS = "https://hub.docker.com/v2/repositories/{image}/tags?page_size=100&name={name}"
RAW_FILE = "https://raw.githubusercontent.com/{repository}/{tag}/{path}"
SGLANG = {
    "image": "lmsysorg/sglang",
    "tag_query": "rocm10-mi35x",
    "tag_pattern": re.compile(r"v(\d+)\.(\d+)\.(\d+)-rocm10-mi35x"),
    "repository": "sgl-project/sglang",
    "dockerfile": "docker/rocm.Dockerfile",
    "stage": "gfx950-rocm1000",
    "aiter_pin": re.compile(r'AITER_COMMIT_DEFAULT="?([^"\s]+)'),
}
VLLM = {
    "image": "vllm/vllm-openai-rocm",
    "tag_query": "rocm",
    "tag_pattern": re.compile(r"v(\d+)\.(\d+)\.(\d+)-rocm(\d+)"),
    "repository": "vllm-project/vllm",
    "dockerfile": "docker/Dockerfile.rocm_base",
    "stage": None,
    "aiter_pin": re.compile(r'^ARG AITER_BRANCH="?([^"\s]+)', re.M),
}


class StackError(Exception):
    pass


def http_get(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode()


def newest_image(source):
    """The newest release tag of an image, pinned by digest, and its release like v1.1.0."""
    url, found = DOCKER_HUB_TAGS.format(image=source["image"], name=source["tag_query"]), []
    while url:
        page = json.loads(http_get(url))
        for tag in page["results"]:
            match = source["tag_pattern"].fullmatch(tag["name"])
            if match:
                found.append((tuple(map(int, match.groups())), tag))
        url = page.get("next")
    if not found:
        raise StackError(f"{source['image']} has no release tag of {source['tag_query']}")
    numbers, tag = max(found, key=lambda pair: pair[0])
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", tag.get("digest") or ""):
        raise StackError(f"{source['image']}:{tag['name']} has no digest")
    return "v" + ".".join(map(str, numbers[:3])), f"{source['image']}:{tag['name']}@{tag['digest']}"


def pinned_aiter(source, release):
    """The aiter commit an upstream release's Dockerfile pins."""
    where = f"{source['repository']}@{release} {source['dockerfile']}"
    text = http_get(RAW_FILE.format(repository=source["repository"], tag=release, path=source["dockerfile"]))
    if source["stage"]:
        stage_line = re.compile(rf"\S+\s+AS\s+{re.escape(source['stage'])}\s*$", re.M)
        stages = [part for part in re.split(r"^FROM\s", text, flags=re.M) if stage_line.match(part)]
        if len(stages) != 1:
            raise StackError(f"{where} has no stage {source['stage']}")
        text = stages[0]
    pins = set(source["aiter_pin"].findall(text))
    if len(pins) != 1:
        raise StackError(f"{where} pins aiter {len(pins)} times where one pin was expected")
    (pin,) = pins
    if re.fullmatch(r"[0-9a-f]{40}", pin):
        return pin
    ref = AITER.get(f"git/ref/tags/{pin}")["object"]
    if ref["type"] == "tag":
        ref = AITER.get(f"git/tags/{ref['sha']}")["object"]
    return ref["sha"]


def aiter_status(base, head):
    if base == head:
        return "identical"
    return AITER.get(f"compare/{base}...{head}")["status"]


def candidate(stack_file):
    sglang, sglang_image = newest_image(SGLANG)
    vllm, vllm_image = newest_image(VLLM)
    pins = {"sglang": pinned_aiter(SGLANG, sglang), "vllm": pinned_aiter(VLLM, vllm)}
    status = aiter_status(pins["sglang"], pins["vllm"])
    if status == "diverged":
        raise StackError(f"neither aiter pin is an ancestor of the other: {pins}")
    aiter = pins["sglang"] if status == "behind" else pins["vllm"]
    if aiter_status(AITER_FLOOR, aiter) not in ("ahead", "identical"):
        aiter = AITER_FLOOR
    stack = {
        "sglang_image": sglang_image,
        "vllm_image": vllm_image,
        "aiter_image": sglang_image,
        "aiter": aiter,
    }
    current = json.loads(stack_file.read_text())
    return {
        "stack": stack,
        "changed": {key: current.get(key) != value for key, value in stack.items()},
        "versions": {"sglang": sglang, "vllm": vllm},
        "aiter": {**pins, "floor": AITER_FLOOR},
        "branch": f"{UPGRADE_BRANCH_PREFIX}sglang-{sglang}-vllm-{vllm}",
        "title": f"chore(stack): sglang {sglang}, vLLM {vllm}, aiter {aiter[:12]}",
    }


def plan(github, event, stack_file):
    off_week = off_week_reason(beijing_today())
    if off_week and event == "schedule":
        return {"action": "skip", "reason": off_week}
    found = candidate(stack_file)
    if not any(found["changed"].values()):
        return {**found, "action": "none", "reason": "stack.json is upstream's newest stack"}
    pulls = github.list("pulls?state=open")
    upgrades = [
        pull
        for pull in pulls
        # The repository is null when a fork was deleted.
        if (pull["head"]["repo"] or {}).get("full_name") == github.name
        and pull["head"]["ref"].startswith(UPGRADE_BRANCH_PREFIX)
        and UPGRADE_LABEL in {label["name"] for label in pull["labels"]}
    ]
    decided = {
        **found,
        "superseded": [pull["number"] for pull in upgrades if pull["head"]["ref"] != found["branch"]],
    }
    reused = [pull["number"] for pull in upgrades if pull["head"]["ref"] == found["branch"]]
    if reused:
        return {
            **decided,
            "action": "current",
            "pr": reused[0],
            "reason": f"#{reused[0]} upgrades to this stack",
        }
    branch = github.list(f"git/matching-refs/heads/{found['branch']}")
    if any(ref["ref"] == f"refs/heads/{found['branch']}" for ref in branch):
        return {
            **decided,
            "action": "human",
            "reason": f"{found['branch']} exists without an open upgrade PR",
        }
    return {**decided, "action": "open", "reason": "upstream's newest stack differs from stack.json"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    candidate_parser = commands.add_parser("candidate")
    plan_parser = commands.add_parser("plan")
    plan_parser.add_argument("--repository", required=True)
    plan_parser.add_argument("--event", required=True)
    for command in (candidate_parser, plan_parser):
        command.add_argument("--stack-file", type=Path, default=STACK_FILE)
    args = parser.parse_args(argv)
    try:
        if args.command == "candidate":
            print(json.dumps(candidate(args.stack_file), indent=2))
        else:
            print(json.dumps(plan(Repository(args.repository), args.event, args.stack_file)))
    except StackError as error:
        print(f"stack_candidates.py {args.command}: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
