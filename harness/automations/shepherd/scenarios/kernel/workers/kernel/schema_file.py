"""The schema files of the code under work: what a kernel has to compute, and often the kernel that AKLR serves for it."""

import ast
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(ROOT))

from aklr.core.contract import expr

# The checkout to optimize. ROOT holds the automation, always of main. This one may hold what an agent wrote, so its
# files are only read here, and run only in a sandbox.
CODE = Path(os.environ.get("CODE_UNDER_WORK", ROOT)).resolve()
# What the agents write.
ENTRY_POINT = "kernel.py::run"
# AKLR's language of a backend's kernels, where the names differ.
LANGUAGES = {"tlx": "triton"}
MEASURED_FIELDS = ("accuracy", "speedup", "microseconds")


class SchemaFile:
    def __init__(self, path):
        file = (CODE / path).resolve()
        # A link in the checkout could lead to any file of the job.
        if not file.is_relative_to(CODE) or not file.is_file():
            raise ValueError(f"not a schema file: {path}")
        # Relative to the checkout, as every clone of it has the file.
        self.path = file.relative_to(CODE)
        self.text = file.read_text()
        self.content = json.loads(self.text)

    @classmethod
    def find(cls, schema):
        """The file at a path, or the only one without a kernel of a name. Raises ValueError when there is none."""
        if "/" in schema:
            return cls(schema)
        files = sorted(CODE.glob(f"aklr/plugins/**/impls/*/{schema}/*.json"))
        empty = [file for file in files if not json.loads(file.read_text())["kernel"]["sources"]]
        if len(empty) != 1:
            raise ValueError(f"there are {len(empty)} files without a kernel for the schema {schema!r}")
        return cls(empty[0].relative_to(CODE))

    @classmethod
    def find_start(cls, target):
        """The file with the kernel that the target starts from, if any. None when that is a kernel.py or its directory."""
        if not target.starting_kernel:
            return cls.find(target.schema)
        return cls(target.starting_kernel) if target.starting_kernel.endswith(".json") else None

    @property
    def kernel(self):
        return self.content["kernel"]

    @property
    def has_kernel(self):
        return bool(self.kernel["sources"])

    @property
    def is_measured(self):
        return all("accuracy" in workload for workload in self.content["workloads"])

    @property
    def ranks(self):
        """The GPUs that call the kernel together, in the schema attribute that its contract names, if any.

        The contract is only parsed: an agent may have written it, and it imports torch, which the plan job lacks.
        """
        contract = CODE.joinpath(*self.path.parts[: self.path.parts.index("impls")], "contract.py")
        calls = [node for node in ast.walk(ast.parse(contract.read_text())) if isinstance(node, ast.Call)]
        for call in calls:
            arguments = {argument.arg: getattr(argument.value, "value", None) for argument in call.keywords}
            if arguments.get("contract_id") == self.content["contract_id"] and "ranks" in arguments:
                return self.content["attrs"][arguments["ranks"]]
        return 1

    def can_start(self, backend):
        """Whether work with the backend can start from this file's kernel."""
        language = LANGUAGES.get(backend, backend)
        return (self.kernel["language"], self.kernel["entry_point"]) == (language, ENTRY_POINT)

    def task(self, points, backend):
        """The schema to write a kernel for: without the present one, and with only the workloads at the points, if any."""
        workloads = [
            {name: value for name, value in workload.items() if name not in MEASURED_FIELDS}
            for workload in self.content["workloads"]
            if not points or workload["axes"] in points
        ]
        kernel = self.kernel
        if self.has_kernel:
            # Its author and the versions it requires are not the new kernel's.
            kernel = {
                "language": LANGUAGES.get(backend, backend),
                "targets": kernel["targets"],
                "entry_point": ENTRY_POINT,
                "sources": [],
            }
        return {**self.content, "workloads": workloads, "kernel": kernel}


def schema_text(schema):
    """The text of the schema's file as AKLR writes it: AKLR refuses any other formatting or order."""
    return expr.json_file_text(schema)
