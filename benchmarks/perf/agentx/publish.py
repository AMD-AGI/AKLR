# SPDX-License-Identifier: MIT
"""Merge one run's report site into the agentx/ section of the site-data branch, by target.

The section's previous state is kept under history/<its run id>/ (perf_utils.history), re-rendered
like the latest one. `rerender` rebuilds that section's pages, and those of its past states, from the
results they already hold, with this checkout's code.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from perf_utils import history
from perf_utils.gh import repo_url

from agentx.model_config import ConfigError, select_runs
from agentx.report import COMPARED_BASELINE, write_report
from agentx.report_all import (
    baseline_kind,
    failure_summary,
    indexed_targets,
    measured_fields,
    page_notice,
    render_index,
    source_commits,
    target_key,
)
from agentx.utils import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    SCHEMA,
    load_config,
    read_json,
    target_path,
    utc_now,
    validated_results,
    write_json,
)

SECTION_SCHEMA = 1
SECTION_TITLE = {"en": "AgentX end-to-end performance", "zh": "AgentX 端到端性能"}


def target_dirs(section: Path) -> dict[tuple[str, str, str], Path]:
    """Map the model/target/framework directories present under a section."""
    return {
        (path.parts[-5], path.parts[-3], path.parts[-1]): path
        for path in section.glob("models/*/targets/*/frameworks/*")
        if path.is_dir()
    }


def remove_tree(path: Path, root: Path) -> None:
    """Remove a target directory and the parents it leaves empty, up to the section root."""
    shutil.rmtree(path, ignore_errors=True)
    for parent in path.parents:
        if parent == root or not parent.is_relative_to(root):
            break
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()


def section_summary(manifest: dict, source: dict) -> dict:
    counts: dict[str, int] = {}
    for item in manifest["targets"]:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    return {
        "schema": SECTION_SCHEMA,
        "id": "agentx",
        "title": SECTION_TITLE,
        "path": "index.html",
        "updated_at": manifest["generated_at"],
        "last_run": source,
        "targets": len(manifest["targets"]),
        "status_counts": counts,
        "commits": source_commits(manifest),
    }


def merge(site: Path, section: Path, source: dict, *, config: Path | str = DEFAULT_CONFIG) -> dict:
    """Replace the run's targets in section, keep the others, and drop targets no longer enabled."""
    run = indexed_targets(read_json(site / "manifest.json"))
    enabled = select_runs(load_config(config))
    prior_path = section / "manifest.json"
    prior_manifest = read_json(prior_path) if prior_path.is_file() else None
    prior = (
        indexed_targets(prior_manifest) if prior_manifest and prior_manifest.get("schema") == SCHEMA else {}
    )
    if missing := sorted("/".join(key) for key in run if key not in enabled):
        raise ConfigError(f"the run measured targets that are not enabled: {', '.join(missing)}")

    previous = history.archive(section, source["run_id"])
    entries = dict(prior)
    for key, item in run.items():
        relative = target_path(*key)
        remove_tree(section / relative, section)
        if (site / relative).is_dir():
            shutil.copytree(site / relative, section / relative)
        entries[key] = {**item, "source": source}
    entries = {key: entries[key] for key in enabled if key in entries}
    for key, path in target_dirs(section).items():
        if key not in entries:
            remove_tree(path, section)

    manifest = {
        "schema": SCHEMA,
        "run_id": source["run_id"],
        "generated_at": utc_now(),
        "targets": list(entries.values()),
    }
    write_json(prior_path, manifest)
    (section / "index.html").write_text(render_index(manifest, home="../index.html"))
    write_json(section / "section.json", section_summary(manifest, source))
    if previous is not None:
        rerender_past(previous)
    history.prune(section)
    return manifest


def rerender(section: Path, *, git_dir: Path = REPO_ROOT, home: str = "../index.html") -> dict:
    """Re-render every target page and the index from the section's own results; no data changes.

    A page keeps the baseline it was published against. An older page that compared with a baseline
    since replaced by its own run cannot be rebuilt faithfully and is left as it is.
    `home` is the dashboard home seen from the section's index.
    """
    manifest = read_json(section / "manifest.json")
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"site-data/agentx manifest schema {manifest.get('schema')!r} is not {SCHEMA}")
    url = repo_url()
    for item in manifest["targets"]:
        relative = target_path(*target_key(item))
        item.pop("mode", None)
        path = section / relative / "results.json"
        if not item.get("report") or not path.is_file():
            continue
        shown = read_json(path)
        if target_key(shown) != target_key(item):
            raise ValueError(f"{relative} holds results of another target")
        view = validated_results(shown)
        historical = item.get("failure_stage") is not None or item.get("status") == "not-run"
        baseline = None
        if not historical:
            compared = section / relative / COMPARED_BASELINE
            promoted = section / relative / f"baseline-{baseline_kind(view)}.json"
            if compared.is_file():
                baseline = read_json(compared)
            elif promoted.is_file() and read_json(promoted)["run"].get("id") != view["run"].get("id"):
                baseline = read_json(promoted)
            elif (section / relative / "report.json").is_file() and read_json(
                section / relative / "report.json"
            ).get("history") is not None:
                print(f"{relative}: its comparison baseline is no longer stored; kept the existing page")
                continue
            item["error"] = failure_summary(view) if item.get("status") != "ok" else None
        item.update(measured_fields(view, url))
        write_report(
            shown, baseline, section / relative, url, git_dir, notice=page_notice(item, shown, historical)
        )
    write_json(section / "manifest.json", manifest)
    (section / "index.html").write_text(render_index(manifest, home=home))
    return manifest


def rerender_past(snapshot: Path, *, git_dir: Path = REPO_ROOT) -> bool:
    """Re-render one past state in place; one this code can no longer read keeps its pages."""
    try:
        rerender(snapshot, git_dir=git_dir, home=history.HOME)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"warning: kept the pages of history/{snapshot.name}: {error}", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m agentx publish", description=__doc__)
    parser.add_argument("--site", type=Path, required=True, help="this run's report site")
    parser.add_argument("--section", type=Path, required=True, help="agentx/ in a site-data checkout")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--commit", required=True, help="the main commit this run measured")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--event", required=True)
    args = parser.parse_args(argv)
    source = {
        "run_id": args.run_id,
        "run_url": args.run_url,
        "commit": args.commit,
        "ref": args.ref,
        "event": args.event,
    }
    try:
        manifest = merge(args.site, args.section, source, config=args.config)
    except (ConfigError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for item in manifest["targets"]:
        print(
            f"{item['model']['id']}/{item['target']['id']}/{item['framework']['id']}: "
            f"{item['status']} from run {item.get('source', {}).get('run_id', '?')}"
        )
    return 0


def rerender_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m agentx rerender",
        description="Re-render site-data/agentx pages from the results it holds, with this checkout's code.",
    )
    parser.add_argument("section", type=Path, help="agentx/ in a site-data checkout; edited in place")
    args = parser.parse_args(argv)
    if not (args.section / "manifest.json").is_file():
        print(f"{args.section} has no manifest.json; nothing to re-render")
        return 0
    try:
        manifest = rerender(args.section)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for item in manifest["targets"]:
        print("/".join(target_key(item)) + (": re-rendered" if item.get("report") else ": index only"))
    for snapshot in history.snapshots(args.section):
        if rerender_past(snapshot):
            print(f"history/{snapshot.name}: re-rendered")
    return 0
