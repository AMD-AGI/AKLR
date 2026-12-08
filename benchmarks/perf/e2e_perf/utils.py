# SPDX-License-Identifier: MIT
"""JSON files, hashes and timestamps; the pinned weight snapshot; metrics and AKLR-off / on pairing of one run."""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import threading
import time
import uuid
import zlib
from collections import deque
from pathlib import Path

SCHEMA = 1
THROUGHPUT = "tput_per_gpu"
INTERACTIVITY = "p90_full_response_intvty"


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


def write_json(path: str | Path, value) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return path


def sha256_json(value) -> str:
    """Hash canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def begin_attempt(out: Path) -> str:
    """Replace any earlier results before setup, so a crash cannot leave them standing."""
    attempt = uuid.uuid4().hex
    write_json(
        out / "results.json",
        {"schema": SCHEMA, "run": {"attempt_id": attempt, "completed": False}, "modes": {}},
    )
    return attempt


def snapshot(weights: dict, hub: Path) -> Path:
    """The snapshot directory of the pinned revision; the server loads it and the client tokenizes with it."""
    path = hub / ("models--" + weights["repo"].replace("/", "--")) / "snapshots" / weights["revision"]
    if not path.is_dir():
        raise RuntimeError(f"model snapshot {path} not found; prefill the HF hub cache")
    return path


def read_into_page_cache(
    directory: Path, readers: int = 32, budget_s: float | None = None
) -> tuple[int, float, list[mmap.mmap]]:
    """Read every file under ``directory`` once, ``readers`` files at a time: (bytes read, seconds, the files'
    mappings, to keep until a server has loaded them). The read stops ``budget_s`` after it began: what it has not
    read by then, a file a stalled mount holds included, is the server's to load.

    A server loads a cold checkpoint a few shards at a time: Kimi-K3's 1.5 TB took SGLang's loader 6,642 s from the
    shared hub, which left its first mode not ready after 7,200 s, and 76 s once the pages were cached. Whole files
    read side by side take the mount's full throughput.

    Each 16 MiB is then read again through a mapping of its file, which stays open. A node whose memory is full of
    other page cache evicts first what was only read from a descriptor: on such a node 37% of that snapshot was gone
    8 minutes after it was read, and the loader read those shards cold. With 650 GiB more read after them, 48% was
    left of files read that way and 95% of files read this way, at the same rate (4.4 GiB/s over 12 files, 11.5
    over 30)."""
    began = time.monotonic()
    deadline = None if budget_s is None else began + budget_s
    files = deque(path for path in sorted(directory.rglob("*")) if path.is_file())
    sizes: list[int] = []
    mappings: list[mmap.mmap] = []
    errors: list[OSError] = []

    def late() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def read(path: Path) -> None:
        buffer, total = bytearray(16 << 20), 0
        with path.open("rb", buffering=0) as file:
            if not path.stat().st_size:
                return
            mapping = mmap.mmap(file.fileno(), 0, prot=mmap.PROT_READ)
            mappings.append(mapping)
            with memoryview(mapping) as view:
                while not late() and (count := file.readinto(buffer)):
                    zlib.crc32(view[total : total + count])  # reads the pages, with the GIL released
                    total += count
        sizes.append(total)

    def reader() -> None:
        while not late() and not errors:
            try:
                read(files.popleft())
            except IndexError:
                return
            except OSError as error:
                errors.append(error)

    # daemon threads: one held in a read by a stalled mount keeps neither this call nor the process's exit
    threads = [threading.Thread(target=reader, daemon=True) for _ in range(readers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(None if deadline is None else max(deadline + 1 - time.monotonic(), 0))
    if errors:
        raise errors[0]
    return sum(sizes), time.monotonic() - began, list(mappings)


def positive(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value > 0


def metrics_of(result: dict, gpus: int, requests: int) -> dict:
    """The two AgentX axes from a bench_serving result, as InferenceX's fixed-sequence results compute them.

    Total tok/s/GPU counts input and output tokens; P90 tok/s/user is 1 / P90 TPOT (per request).
    bench_serving passes with up to 5% of requests failed; an on / off comparison needs all of them.
    """
    completed = result.get("completed")
    if completed != requests:
        raise ValueError(f"{completed} of {requests} requests completed")
    throughput, tpot = result.get("total_token_throughput"), result.get("p90_tpot_ms")
    if not positive(throughput) or not positive(tpot):
        raise ValueError("result needs positive total_token_throughput and p90_tpot_ms")
    return {THROUGHPUT: throughput / gpus, INTERACTIVITY: 1000 / tpot}


def ratio(enabled, disabled) -> float | None:
    return enabled / disabled if positive(enabled) and positive(disabled) else None


def geomean(values: list[float]) -> float | None:
    return math.exp(sum(math.log(value) for value in values) / len(values)) if values else None


def usable(point: dict | None) -> bool:
    return bool(point and point.get("status") == "ok" and positive(point.get(THROUGHPUT)))


def pair(results: dict) -> dict:
    """Rows per workload and concurrency; a row is matched when both modes measured it.

    Status is ok when the run completed with every point matched, partial with some matched, else failed.
    The off and on geomeans of each metric are over the points matched for it, so their quotient is its ratio's
    geomean.
    """
    keys = expected_points(results)
    modes = {
        mode: {
            (point.get("workload"), point["conc"]): point
            for point in results.get("modes", {}).get(mode, {}).get("points", [])
        }
        for mode in ("disabled", "enabled")
    }
    rows = []
    for workload, conc in keys:
        off, on = modes["disabled"].get((workload, conc)), modes["enabled"].get((workload, conc))
        matched = usable(off) and usable(on)
        rows.append(
            {
                "workload": workload,
                "conc": conc,
                "disabled": off,
                "enabled": on,
                "tput_ratio": ratio(on[THROUGHPUT], off[THROUGHPUT]) if matched else None,
                "intvty_ratio": ratio(on.get(INTERACTIVITY), off.get(INTERACTIVITY)) if matched else None,
            }
        )
    ratios = [row["tput_ratio"] for row in rows if row["tput_ratio"] is not None]
    intvty_ratios = [row["intvty_ratio"] for row in rows if row["intvty_ratio"] is not None]
    matched = [row for row in rows if row["tput_ratio"] is not None]
    intvty_matched = [row for row in rows if row["intvty_ratio"] is not None]
    complete = results["run"].get("completed") is True and bool(keys) and len(ratios) == len(keys)
    return {
        "rows": rows,
        "matched": len(ratios),
        "expected": len(keys),
        "status": "ok" if complete else "partial" if ratios else "failed",
        "complete": complete,
        "tput_geomean_ratio": geomean(ratios),
        "intvty_geomean_ratio": geomean(intvty_ratios),
        "disabled_tput_geomean": geomean([row["disabled"][THROUGHPUT] for row in matched]),
        "enabled_tput_geomean": geomean([row["enabled"][THROUGHPUT] for row in matched]),
        "disabled_intvty_geomean": geomean([row["disabled"][INTERACTIVITY] for row in intvty_matched]),
        "enabled_intvty_geomean": geomean([row["enabled"][INTERACTIVITY] for row in intvty_matched]),
        "min_ratio": min(ratios, default=None),
        "max_ratio": max(ratios, default=None),
    }


def expected_points(results: dict) -> list[tuple[str, int]]:
    """Every (workload id, concurrency) the run planned, in run order."""
    return [
        (workload["id"], conc) for workload in results["run"]["workloads"] for conc in workload["concurrency"]
    ]
