# SPDX-License-Identifier: MIT
"""One GPU command: its results file, the prepared host, and the servers of its versions."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from e2e_perf.runtime import Server, cache_weights, prepare_host, start
from utils.files import utc_now, write_json
from utils.identity import aklr_sha, source_dirty
from utils.inferencex import FetchError
from utils.server import stop

from workload.definition import Refused, resolve_launch
from workload.version import Version, loaded

SCHEMA = 1


class Session:
    def __init__(
        self,
        command: str,
        workload_id: str,
        plan: dict,
        versions: list[Version],
        grant: dict,
        out: Path,
        work: Path,
    ):
        if (out / "results.json").exists():
            raise Refused(f"{out} holds the results of another run; choose a fresh directory")
        self.plan, self.versions, self.out, self.work = plan, versions, out, work
        self.host: dict = {}
        self.served_reports: dict = {}
        self.launches = {
            version.label: resolve_launch(plan, version.overrides, grant, version.env(work))
            for version in versions
        }
        self.run = {
            "started_at": utc_now(),
            "finished_at": None,
            "id": os.environ.get("GITHUB_RUN_ID", "local"),
            "host": socket.gethostname(),
            "benchmarks_sha": aklr_sha(),
            "benchmarks_dirty": source_dirty(),
            **{key: plan[key] for key in ("image", "weights", "client", "recipe_sha256", "workloads")},
            "gpus": plan["recipe"]["gpus"],
        }
        self.results = {
            "schema": SCHEMA,
            "command": command,
            "workload": workload_id,
            "outcome": None,
            "error": None,
            "run": self.run,
            "grant": grant,
            "versions": {
                version.label: {**version.identity(), "launch": self.launches[version.label], "loaded": None}
                for version in versions
            },
        }

    def save(self) -> None:
        self.run["finished_at"] = utc_now()
        write_json(self.out / "results.json", self.results)

    def execute(self, hub: Path | None, body: Callable[[Session], str]) -> str:
        """Prepare the host, run the command and record its outcome, which ``body`` returns."""
        self.save()
        try:
            self._prepare(hub)
            self.results["outcome"] = body(self)
        except (
            RuntimeError,
            FetchError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as error:
            self.results.update(outcome="failed", error=f"{type(error).__name__}: {error}")
        self.save()
        if self.results["error"]:
            print(f"{self.results['outcome'].upper()}: {self.results['error']}", file=sys.stderr)
        return self.results["outcome"]

    def _prepare(self, hub: Path | None) -> None:
        self.host = prepare_host(self.plan, hub, self.work, self.run)
        for version in self.versions:
            version.link(self.work)
            env = self._server_env(version, {})
            record = self.results["versions"][version.label]
            record["loaded"] = loaded(
                version, self.plan["framework"]["id"], {**self.host["image_env"], **env}
            )
            print(f"version {version.label} loads AKLR from {record['loaded']['aklr']}", flush=True)
        self.save()

    def _server_env(self, version: Version, extra: dict[str, str]) -> dict[str, str]:
        """The version's environment and ``extra``, whose PYTHONPATH entries all come before the image's."""
        launch = {**self.launches[version.label]["env"], **extra}
        paths = [
            extra.get("PYTHONPATH"),
            self.launches[version.label]["env"]["PYTHONPATH"],
            self.plan["recipe"]["launch"]["env"].get("PYTHONPATH", self.host["image_env"].get("PYTHONPATH")),
        ]
        return {**launch, "PYTHONPATH": ":".join(path for path in paths if path)}

    @contextmanager
    def server(
        self,
        version: Version,
        out: Path,
        extra_env: dict[str, str] | None = None,
        extra_arguments: tuple[str, ...] = (),
    ) -> Iterator[Server]:
        """The version's server, started in ``out`` with its log there; the caller waits for it to be ready."""
        out.mkdir(parents=True, exist_ok=True)
        command = [*self.launches[version.label]["command"], *extra_arguments]
        env = self._server_env(version, extra_env or {})
        # SGLang's Engram table drops the weights from the page cache, so the server before this one may have too.
        cache_weights(self.plan, self.host)
        server = start(command, env, self.host, out / "server.log", cwd=out)
        try:
            yield server
        finally:
            stop(server.process)
