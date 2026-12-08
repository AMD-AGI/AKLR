"""`fuse_kernel catalogue`: a first catalogue for a model that has none, from its decode steps and a launch census.

Every kernel family of the steps, heaviest first, gets the kind the tools would guess from its name and time, marked
(inferred), with who launches it by the census (an AKLR op's own kernel, or a kernel an op knows as its baseline)
and one raw name. The heaviest families get a `floors_todo` entry: the shape of a floor to fill in by reading the
kernel (bytes a call, work a row, dtype, a split's fold), which `gaps` ignores until it is moved into `floors`. The
draft saves the typing; reading the source to confirm each kind (`why` with file:line) is still the writer's. Draft
from every concurrency's trace (a kernel can change its name between row counts: GLM-5.2's MoE stages at 1-2 rows
and at 8) and lean on the one of most rows a call: at one row a small GEMM takes the tracer's floor
and reads as light by its time (DeepSeek-V4.1's MXFP8 GEMMs at 4.4 us).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

from . import chains, segments


def draft(steps, census_lines=(), top_floors: int = 12, base: dict | None = None) -> dict:
    """The catalogue of `steps` (or a survey of them): `base`'s entries first (a family it matches keeps them), then
    the steps' other families."""
    survey = steps if isinstance(steps, chains.Survey) else chains.survey(steps)
    time: dict[str, float] = defaultdict(float)
    count: dict[str, float] = defaultdict(float)
    light: dict[str, bool] = {}
    raw: dict[str, str] = {}
    for chain in survey.chains:
        for i, name in enumerate(chain.names):
            time[name] += chain.per_step * chain.traced_us[i]
            count[name] += chain.per_step
            light[name] = light.get(name, True) and chain.light[i]
            if chain.raw:
                raw.setdefault(name, chain.raw[i])
    known = chains.catalogue(base.get("kernels", {})) if base else ()
    owners = segments.owners(census_lines) if census_lines else {}
    kernels = dict(base.get("kernels", {})) if base else {}
    todo = {}
    base_floors = (base or {}).get("floors", {})
    for name in sorted(time, key=lambda n: -time[n]):
        if any(pattern.search(name) for pattern, _ in known):
            # the base's kind stands; a heavy family it gives no floor still needs one
            kind = next(k for pattern, k in known if pattern.search(name))
            floored = any(
                re.search(p.split(">")[1] if ">" in p else p, name)
                for p in base_floors
                if not p.startswith("raw:")
            )
            if kind == chains.HEAVY and not floored and len(todo) < top_floors:
                todo[f"^{_escape(name)}$"] = {
                    "per_step": round(count[name], 1),
                    "us_per_call": round(time[name] / max(count[name], 1e-9), 1),
                    "raw": raw.get(name, name)[:160],
                    "fill": "the base catalogue's kind; no floor yet",
                }
            continue
        guessed = chains.kind(name, light[name], ())
        who = owners.get(name, {})
        if guessed != chains.HEAVY and any(segments._GEMM_OP.search(c) for _, c in who.get("op", set())):
            guessed = (
                chains.HEAVY
            )  # an AKLR GEMM op's own kernel, whatever its name and however short at few rows
        if guessed == chains.EACH and time[name] / max(count[name], 1e-9) > segments.LONG_LIGHT_US:
            guessed = chains.WHOLE  # a "light" kernel that runs long moves data: not one that rides for free
        by = "; ".join(
            f"{role} of {', '.join(sorted(c for _, c in who[role]))}"
            for role in ("op", "baseline")
            if who.get(role)
        )
        kernels[f"^{_escape(name)}$"] = {
            "kind": guessed,
            "why": f"(inferred from name and time{'; ' + by if by else ''}"
            f"{'; near the tracer floor: confirm' if light[name] else ''}; e.g. {raw.get(name, name)[:80]})",
        }
        if guessed == chains.HEAVY and len(todo) < top_floors:
            todo[f"^{_escape(name)}$"] = {
                "per_step": round(count[name], 1),
                "us_per_call": round(time[name] / max(count[name], 1e-9), 1),
                "raw": raw.get(name, name)[:160],
                "fill": "mb (bytes a call reads that do not grow with rows), kb_per_row, gflop_per_row, dtype; "
                "fold: true if the kernel splits K and folds; scenario if an AKLR op serves it; raw:<regex> "
                "patterns where one family runs several shapes",
            }
    floors = dict((base or {}).get("floors", {}))
    for family, spec in gemm_floors(census_lines).items():
        key = f"^{_escape(family)}$"
        if (
            family in time
            and key not in floors
            and not any(re.search(p, family) for p in floors if ">" not in p)
        ):
            floors[key] = spec
            todo.pop(key, None)
    out = {
        "model": (base or {}).get("model", "<model, framework, version>"),
        "read": (base or {}).get("read", "drafted by fuse_kernel catalogue from a trace; kinds inferred"),
        "kernels": kernels,
    }
    if base and "segments" in base:
        out["segments"] = base["segments"]
    if floors:
        out["floors"] = floors
    out["floors_todo"] = todo
    return out


def _escape(name: str) -> str:
    import re

    return re.escape(name).replace("\\ ", " ")


_GEMM_SCENARIO = re.compile(r"gemm\w*?_n(\d+)_k(\d+)")
_WEIGHT_BYTES = (("a4w4|mxfp4|fp4", 0.5, "fp4"), ("a8w8|fp8|mxfp8", 1.0, "fp8"))


def gemm_floors(census_lines) -> dict[str, dict]:
    """{kernel family: floor} for the families an AKLR GEMM op's kernel or baseline runs at one shape only, from the
    scenario's N and K (gemm_n7168_k1536): the weights once, a row's input and output, 2 N K flops a row; the bytes
    a weight by the contract's name (a8w8: one, a4w4: a half, else bf16)."""
    shapes: dict[str, set] = defaultdict(set)
    for line in census_lines:
        if not line.strip():
            continue
        record = json.loads(line)
        found = _GEMM_SCENARIO.search(record.get("scenario", ""))
        if not found:
            continue
        n, k = int(found[1]), int(found[2])
        contract = record.get("contract", "")
        weight, dtype = next(((b, d) for p, b, d in _WEIGHT_BYTES if re.search(p, contract)), (2.0, "bf16"))
        for role in ("kernel", "baseline"):
            for name, _ in (record.get(role) or {}).get("kernels", []):
                shapes[chains.family(name)].add((n, k, weight, dtype, record["scenario"]))
    out = {}
    for family, found in shapes.items():
        if len(found) != 1 or chains._MOVER.search(family):
            continue  # one family over several shapes: raw:<pattern> floors, written by hand
        n, k, weight, dtype, scenario = next(iter(found))
        out[family] = {
            "mb": round(n * k * weight / 1e6, 3),
            "kb_per_row": round((k + n) * 2 / 1e3, 3),
            "gflop_per_row": round(2 * n * k / 1e9, 6),
            "dtype": dtype,
            "scenario": scenario,
            "why": f"(computed by fuse_kernel catalogue from {scenario}: N {n}, K {k}, {weight} bytes a weight; check)",
        }
    return out
