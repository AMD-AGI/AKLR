# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A two-workload AKLR schema, and a AKLR stand-in with the contract calls, the workload key, the serving bar and
the `validate` report the driver reads."""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA_NAME = "gemm_n32_k64"
CASES = ("m=8", "m=16")
# the installed toolchains the stand-in's aklr.core.platform.toolchain reports
FAKE_TOOLCHAINS = {"flydsl": "0.3.4.1"}

# The contract surface the driver and the api-params probe call, with the schema text as plain JSON.
FAKE_CONTRACT = """import hashlib, json
from pathlib import PurePosixPath
from types import SimpleNamespace


class _Param:
    def __init__(self, name):
        self.name = name


class _Narrowed:
    def __init__(self, raw, kernel_call_keys):
        self.raw = raw
        self.kernel_call_keys = kernel_call_keys

    def schema_text(self):
        return json.dumps(self.raw, indent=2) + "\\n"


class _Contract:
    def __init__(self, raw):
        self.raw = raw
        inputs = [name for name in raw["inputs"] if name not in ("a", "b")]
        self.api_params = [_Param(name) for name in ("a", "b", *inputs, "trans_b", "bias", "out_dtype", "out")]

    def point_from_json(self, raw, axes):
        return axes

    def narrow(self, point, *, workloads, kernel):
        hidden = {name for name, spec in self.raw["inputs"].items() if "present_when" in spec}
        keys = tuple(p.name for p in self.api_params if p.name not in hidden)
        return _Narrowed(dict(self.raw, workloads=workloads, kernel=kernel), keys)


class ContractRegistry:
    @staticmethod
    def default():
        return ContractRegistry()

    def for_schema_json(self, raw):
        return _Contract(raw)

    def parse_schema(self, data, where):
        raw = json.loads(data)
        return SimpleNamespace(op_type=raw["op_type"], workloads=raw["workloads"])


class OpContract:
    @staticmethod
    def authored_parts(schema):
        return {"kernel": schema["kernel"], "workloads": schema["workloads"]}


def schema_relative_path(name, language, uuid):
    return PurePosixPath("impls", language, name, f"{uuid}.json")


def schema_uuid(name, parts):
    return hashlib.sha256(json.dumps([name, parts], sort_keys=True).encode()).hexdigest()[:16]
"""

FAKE_OP_BENCH = """class OpBench:
    @staticmethod
    def for_op(op_type):
        return OpBench

    @staticmethod
    def ranks(schema):
        return {ranks}
"""

FAKE_WORKLOAD_KEY = """class WorkloadKey:
    def __init__(self, axes):
        self.axes = axes

    def __str__(self):
        return ",".join(f"{a}={v}" for a, v in self.axes.items())
"""

FAKE_VALIDATE = """import json, pathlib, sys
argv = sys.argv[1:]
out = pathlib.Path(argv[argv.index("--out") + 1])
candidate = json.loads(pathlib.Path(argv[-1]).read_text())
calls = pathlib.Path("validate_calls")
calls.write_text(str(int(calls.read_text()) + 1 if calls.exists() else 1))
with pathlib.Path("validate_argv").open("a") as recorded:
    recorded.write(json.dumps(argv) + "\\n")
aborted = int(calls.read_text()) <= {platform_failures}
passing = any({passing!r} in source["content"] for source in candidate["kernel"]["sources"])
findings, demotions, records = [], [], []
for index, workload in enumerate(candidate["workloads"]):
    key = {{"axes": workload["axes"]}}
    if aborted:
        findings.append({{"code": "platform_fault", "workload": key, "detail": "timing: tracer"}})
        records.append({{"workload": key, "verdict": "platform_fault", "comparison": None}})
        continue
    comparison = None
    if not passing:
        demotions.append({{"code": "numeric_mismatch", "workload": key, "detail": "off"}})
    elif {timed_baseline}:
        comparison = {{"ratio": 0.9, "speedup": 0.9,
                       "candidate_ms": [0.01 * (index + 1)] * 3,
                       "opponent_ms": [0.009 * (index + 1)] * 3}}
    verdict = "passed" if passing else "numeric_mismatch"
    records.append({{"workload": key, "verdict": verdict, "versus": "baseline", "versus_name": "aiter",
                    "comparison": comparison}})
if demotions and not aborted:
    findings.append({{"code": "no_qualifying_workload", "workload": None, "detail": "no workload passes"}})
out.mkdir(parents=True, exist_ok=True)
audit = {{"name": "audit", "status": {audit_status!r}, "detail": {audit_detail!r}, "findings": []}}
report = {{"validators": [audit,
                          {{"name": "bench", "findings": findings, "demotions": demotions,
                            "records": records}}]}}
(out / "report.json").write_text(json.dumps(report))
"""


def install_aklr(
    root: Path,
    *,
    passing: str = "torch.matmul",
    platform_failures: int = 0,
    timed_baseline: bool = True,
    min_speedup: float = 1.05,
    audit_status: str = "passed",
    audit_detail: str = "",
    ranks: int = 1,
) -> Path:
    """Plant the AKLR stand-in at ``root``, a checkout `--aklr-root` can name."""
    core = root / "aklr" / "core"
    contract, platform, builder = core / "contract", core / "platform", core / "runtime" / "builder"
    validators = core / "validation" / "validators"
    for package in (
        root / "aklr",
        core,
        contract,
        platform,
        validators.parent,
        validators,
        builder.parent,
        builder,
        core / "jit",
        core / "utils",
    ):
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
    (validators / "workload_key.py").write_text(FAKE_WORKLOAD_KEY, encoding="utf-8")
    (validators.parent / "__init__.py").write_text(FAKE_OP_BENCH.format(ranks=ranks), encoding="utf-8")
    # what the driver loads and times a candidate with: the builder's package prefix, and the launch cache and
    # the timer's module, each of which notes its use in the checkout
    (builder / "builder.py").write_text('KERNEL_PACKAGE_PREFIX = "_aklr_"\n', encoding="utf-8")
    (core / "jit" / "flydsl_cache.py").write_text(
        f"import pathlib\n\n\ndef install():\n    pathlib.Path({str(root / 'cache_installed')!r}).touch()\n    return True\n",
        encoding="utf-8",
    )
    (core / "utils" / "testing.py").write_text(
        f"import pathlib\n\npathlib.Path({str(root / 'timer_imported')!r}).touch()\n", encoding="utf-8"
    )
    for module in ("registry", "op", "locate"):
        (contract / f"{module}.py").write_text(FAKE_CONTRACT, encoding="utf-8")
    (platform / "env.py").write_text(f"AKLR_MIN_SPEEDUP = {min_speedup!r}\n", encoding="utf-8")
    (platform / "toolchain.py").write_text(
        f"def toolchain_version(name):\n    return {FAKE_TOOLCHAINS!r}.get(name)\n", encoding="utf-8"
    )
    (root / "aklr" / "__main__.py").write_text(
        FAKE_VALIDATE.format(
            passing=passing,
            platform_failures=platform_failures,
            timed_baseline=timed_baseline,
            audit_status=audit_status,
            audit_detail=audit_detail,
        ),
        encoding="utf-8",
    )
    return root


def schema_payload(
    name: str = SCHEMA_NAME,
    *,
    op_type: str = "gemm",
    rank: int = 2,
    sources: list | None = None,
):
    batch = ["batch"] if rank == 3 else []
    return {
        "schema_version": 6,
        "name": name,
        "contract_id": f"{op_type}@1.0",
        "description": "16-bit gemm.",
        "op_type": op_type,
        "axes": {
            "m": {"type": "var", "description": "Tokens."},
            "n": {"type": "const", "value": 32},
            "k": {"type": "const", "value": 64},
        },
        "attrs": {"trans_b": True, "has_bias": False},
        "inputs": {
            "a": {"shape": [*batch, "m", 64], "dtype": "bfloat16"},
            "b": {"shape": [*batch, 32, 64], "dtype": "bfloat16"},
        },
        "outputs": {"out": {"shape": [*batch, "m", 32], "dtype": "bfloat16"}},
        "workloads": [{"axes": {"m": int(case.split("=")[1])}} for case in CASES],
        "compare": {
            "determinism": "bitwise",
        },
        "kernel": {
            "language": "flydsl",
            "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
            "entry_point": "kernel.py::run",
            "sources": sources or [],
        },
    }


def write_schema(
    aklr_root: Path, payload: dict, uuid: str = "0123456789abcdef", op_path: str | None = None
) -> Path:
    path = (
        aklr_root
        / "aklr"
        / "plugins"
        / (op_path or f"aiter/provider/{payload['op_type']}")
        / "impls"
        / "flydsl"
        / payload["name"]
        / f"{uuid}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
