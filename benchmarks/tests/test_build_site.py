# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The dashboard's machines: machines.json, a home table per machine, and the machine switch on section pages."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("build_site", ROOT / ".github/scripts/build_site.py")
build_site = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_site)

RUN = "https://github.com/AMD-AGI/AKLR/actions/runs/"


def section(data: Path, section_id: str, **fields) -> None:
    directory = data / section_id
    (directory / "models/m/targets/mi300x/frameworks/sglang").mkdir(parents=True)
    (directory / "index.html").write_text("<html><body>index</body></html>")
    (directory / "models/m/targets/mi300x/frameworks/sglang/index.html").write_text(
        "<html><body>group</body></html>"
    )
    summary = {"schema": 1, "id": section_id, "title": {"en": section_id}, "path": "index.html", **fields}
    (directory / "section.json").write_text(json.dumps(summary))


def build(tmp_path: Path) -> Path:
    data = tmp_path / "site-data"
    legacy = {"run_id": "1", "run_url": RUN + "1", "commit": "a" * 40}
    section(data, "accuracy", updated_at="2026-12-01T00:00:00Z", last_run=legacy, status_counts={"pass": 2})
    mi300x = {"run_id": "3", "run_url": RUN + "3", "commit": "c" * 40}
    section(
        data,
        "e2e",
        updated_at="2026-12-03T00:00:00Z",
        last_run=mi300x,
        status_counts={"ok": 1},
        machines={
            "mi300x": {"updated_at": "2026-12-03T00:00:00Z", "last_run": mi300x, "status_counts": {"ok": 1}}
        },
    )
    section(data, "kernels", updated_at="2026-12-02T00:00:00Z", last_run=legacy, status_counts={"ok": 5})
    out = tmp_path / "site"
    assert build_site.main(["--data", str(data), "--out", str(out), "--commit", "f" * 40]) == 0
    return out


def tables(home: str) -> dict[str, str]:
    return dict(re.findall(r'<tbody data-machine="([^"]+)"[^>]*>(.*?)</tbody>', home))


def test_machines_json_names_targets_yaml_machines_and_each_sections_results_on_them(tmp_path):
    machines = json.loads((build(tmp_path) / "machines.json").read_text())
    assert machines["default"] == "mi355x"
    assert [machine["target"] for machine in machines["machines"]] == ["mi355x", "mi300x"]
    assert machines["machines"][0] == {
        "target": "mi355x",
        "name": "MI355X",
        "arch": "gfx950",
        "runner": "aklr-gpu-mi355x",
    }
    # a section published before it recorded its machines is the default machine's; the kernels' is no machine's
    assert machines["sections"] == {
        "accuracy": {"mi355x": {"updated_at": "2026-12-01T00:00:00Z", "run_id": "1"}},
        "e2e": {"mi300x": {"updated_at": "2026-12-03T00:00:00Z", "run_id": "3"}},
    }


def test_the_home_page_has_a_table_per_machine_the_first_shown(tmp_path):
    home = (build(tmp_path) / "index.html").read_text()
    assert '<tbody data-machine="mi355x">' in home and '<tbody data-machine="mi300x" hidden>' in home
    assert '<script src="history.js" defer></script><script src="machine.js" defer></script>' in home
    mi355x, mi300x = tables(home)["mi355x"], tables(home)["mi300x"]
    assert (
        'run</span><span lang="zh">运行</span> 1</a>' in mi355x
        and 'run</span><span lang="zh">运行</span> 3' not in mi355x
    )
    assert 'run</span><span lang="zh">运行</span> 3</a>' in mi300x
    rows = {
        table: re.findall(r'<tr><td class="section"><a data-href="(\w+)/', body)
        for table, body in tables(home).items()
    }
    assert rows == {"mi355x": ["accuracy", "e2e", "kernels"], "mi300x": ["accuracy", "e2e", "kernels"]}
    assert mi355x.count("No results") == 1 and mi300x.count("No results") == 1  # e2e there, accuracy here
    assert mi300x.count(">5</b>") == 1  # the kernels' row on every machine


def test_every_page_of_a_section_of_machines_loads_the_machine_switch(tmp_path):
    site = build(tmp_path)
    assert (site / "machine.js").read_text() == (ROOT / ".github/scripts/machine.js").read_text()
    group = "models/m/targets/mi300x/frameworks/sglang/index.html"
    for section_id in ("accuracy", "e2e"):
        assert '<script src="../machine.js" defer></script>' in (site / section_id / "index.html").read_text()
        assert (
            '<script src="../../../../../../../machine.js" defer>' in (site / section_id / group).read_text()
        )
    assert "machine.js" not in (site / "kernels/index.html").read_text()
    assert "history.js" in (site / "kernels/index.html").read_text()
