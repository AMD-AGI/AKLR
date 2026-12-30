"""Write a kernel into its schema file, as AKLR keeps it. Runs in a sandbox, from the root of the clone:

    python write_schema.py SCHEMA OP_DIRECTORY KERNEL_DIRECTORY

SCHEMA is the schema without a kernel, and KERNEL_DIRECTORY holds kernel.py and the modules it imports. Prints the path of
the new file. Only reads the kernel, and never runs it.
"""

import ast
import json
import sys
from pathlib import Path

ENTRY = "kernel.py"
# AKLR has a kernel name the version of each of these that it imports.
LIBRARIES = {"aiter", "mori"}


def read_kernel(directory):
    """The files that kernel.py reaches by relative imports, and the libraries they import."""
    sources, libraries, pending = {}, set(), [ENTRY]
    while pending:
        name = pending.pop()
        path = directory / name
        if name in sources or not path.is_file():
            continue
        sources[name] = path.read_text()
        for node in ast.walk(ast.parse(sources[name], name)):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                modules = [node.module] if node.module else [alias.name for alias in node.names]
                pending += [f"{module}.py" for module in modules]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                libraries.add(node.module.partition(".")[0])
            elif isinstance(node, ast.Import):
                libraries |= {alias.name.partition(".")[0] for alias in node.names}
    if ENTRY not in sources:
        raise SystemExit(f"there is no {ENTRY}")
    return dict(sorted(sources.items())), LIBRARIES & libraries


def main(schema_file, op_directory, kernel_directory):
    from packaging.version import Version

    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.platform.toolchain import toolchain_version

    schema = json.loads(Path(schema_file).read_text())
    kernel = schema["kernel"]
    sources, libraries = read_kernel(Path(kernel_directory))
    requires = dict(kernel.get("requires") or {})
    for name in (kernel["language"], *sorted(libraries)):
        version = toolchain_version(name)
        if name not in requires and version is not None:
            requires[name] = f">={Version(version).base_version}"
    kernel["requires"] = requires
    kernel["sources"] = [{"path": name, "content": text} for name, text in sources.items()]
    contract = ContractRegistry.default().for_schema_json(schema)
    point = contract.point_from_json(schema, schema["workloads"][0]["axes"])
    written = contract.narrow(point, workloads=schema["workloads"], kernel=kernel)
    path = Path(op_directory) / written.relative_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(written.schema_text())
    print(path)


if __name__ == "__main__":
    main(*sys.argv[1:])
