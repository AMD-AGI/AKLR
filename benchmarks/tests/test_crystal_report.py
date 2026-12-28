# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from crystal.report import fetch_export, render_section, validate_export

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40


def run(result_id="a" * 32, completed_at="2026-12-10T12:00:00Z", **changes):
    return {
        "result_id": result_id,
        "commit_sha": SHA,
        "completed_at": completed_at,
        "conclusion": "neutral",
        **changes,
    }


class CrystalSiteTests(unittest.TestCase):
    def test_export_accepts_metadata_and_approved_scores(self):
        rows = [
            run(),
            run(
                "b" * 32,
                model="Example/Model",
                tasks=[{"label": "GSM8K", "metric": "exact_match", "score": 0.75, "samples": 20}],
            ),
        ]
        self.assertEqual(validate_export({"schema": 1, "runs": rows}), rows)

    def test_export_rejects_private_fields_and_invalid_metrics(self):
        task = {"label": "GPQA Diamond", "metric": "exact match", "score": 0.75, "samples": 20}
        for row in (
            run(internal_url="https://private.example"),
            run(tasks=[{**task, "response": "private answer"}]),
            run(tasks=[{**task, "score": float("nan")}]),
            run(tasks=[{**task, "samples": True}]),
            run(completed_at="2026-02-30T12:00:00Z"),
            run(model="<script>alert(1)</script>"),
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate_export({"schema": 1, "runs": [row]})

    def test_fetch_uses_authenticated_https_and_validates_before_returning(self):
        opener = MagicMock()
        opened = opener.open.return_value.__enter__.return_value
        opened.status = 200
        snapshot = {"schema": 1, "runs": [run()], "superseded_result_ids": ["b" * 32]}
        opened.read.return_value = json.dumps(snapshot).encode()
        with patch("crystal.report.build_opener", return_value=opener) as build:
            self.assertEqual(fetch_export("https://crystal.example/approved", "fixture-token"), snapshot)
            self.assertIsNone(
                build.call_args.args[0].redirect_request(None, None, 302, "", {}, "https://other")
            )
        self.assertEqual(opener.open.call_args.args[0].get_header("Authorization"), "Bearer fixture-token")
        self.assertEqual(
            opener.open.call_args.args[0].full_url, "https://crystal.example/approved?include_superseded=1"
        )
        with self.assertRaises(ValueError):
            fetch_export("http://crystal.example/approved", "fixture-token")

    @patch("crystal.report.require_main_commit")
    def test_replays_are_stable_and_late_arrivals_preserve_history(self, verify_sha):
        with tempfile.TemporaryDirectory() as tmp:
            section = Path(tmp) / "accuracy"
            current = run("b" * 32, "2026-12-10T12:01:00Z")
            older = run(conclusion="failure")
            render_section(section, [current], SHA)
            render_section(section, [older], SHA)
            published = {p.name: p.read_bytes() for p in section.iterdir()}
            render_section(section, [current, older], SHA)
            self.assertEqual({p.name: p.read_bytes() for p in section.iterdir()}, published)
            self.assertEqual(json.loads(published["data.json"])["runs"], [current, older])
            self.assertEqual(
                json.loads(published["section.json"])["status_counts"], {"failed": 1, "informational": 1}
            )
            verify_sha.assert_called_with(SHA, SHA)
            with self.assertRaises(ValueError):
                render_section(section, [{**current, "conclusion": "failure"}], SHA)
            self.assertEqual((section / "data.json").read_bytes(), published["data.json"])

    @patch("crystal.report.require_main_commit")
    def test_resume_replaces_only_superseded_results_and_survives_replay(self, _verify_sha):
        with tempfile.TemporaryDirectory() as tmp:
            section = Path(tmp) / "accuracy"
            old = run(conclusion="failure")
            resumed = run("b" * 32, "2026-12-10T12:01:00Z")
            other = run("c" * 32, conclusion="success")
            render_section(section, [old, other], SHA)
            render_section(section, [resumed], SHA, superseded_result_ids=[old["result_id"]])
            render_section(section, [old], SHA)
            published = json.loads((section / "data.json").read_text())
            self.assertEqual(published["runs"], [resumed, other])
            metadata = json.loads((section / "section.json").read_text())
            self.assertEqual(metadata["status_counts"], {"informational": 1, "ok": 1})
            self.assertNotIn("<td>failure</td>", (section / "index.html").read_text())

    def test_export_rejects_conflicting_or_invalid_superseded_ids(self):
        for retired in ([run()["result_id"]], ["b" * 32] * 2, ["not-an-id"], "b" * 32):
            with self.subTest(retired=retired), self.assertRaisesRegex(ValueError, "superseded"):
                validate_export({"schema": 1, "runs": [run()], "superseded_result_ids": retired})

    def test_pages_builder_can_deploy_the_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.test",
                    "commit",
                    "-q",
                    "--allow-empty",
                    "-m",
                    "Fixture",
                ],
                check=True,
            )
            sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
            section = root / "site-data" / "accuracy"
            exported = root / "export.json"
            render = [
                sys.executable,
                str(ROOT / "benchmarks/crystal/report.py"),
                "render",
                str(exported),
                sha,
                str(section),
            ]
            exported.write_text(json.dumps({"schema": 1, "runs": [run(commit_sha=sha)]}))
            subprocess.run(render, cwd=root, check=True)
            previous = (section / "section.json").read_bytes()
            exported.write_text(json.dumps({"schema": 1, "runs": [run("b" * 32)]}))
            failed = subprocess.run(render, cwd=root, capture_output=True)
            self.assertEqual(failed.returncode, 1)
            self.assertEqual((section / "section.json").read_bytes(), previous)
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / ".github/scripts/build_site.py"),
                    "--data",
                    str(root / "site-data"),
                    "--out",
                    str(root / "pages"),
                    "--commit",
                    sha,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            self.assertIn("Crystal correctness", (root / "pages/index.html").read_text())
            self.assertIn(sha, (root / "pages/accuracy/index.html").read_text())
