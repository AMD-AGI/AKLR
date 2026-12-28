"""Checks, before a GPU is taken, that a target can start from the files of the code under work."""

from scenarios.kernel.schema_file import CODE, SchemaFile


def check_files(target):
    """Raise ValueError when the target's files in the code under work cannot start a campaign or a measurement."""
    for path in target.measure or ():
        file = SchemaFile(path)
        if not file.has_kernel:
            raise ValueError(f"target {target.id}: {path} has no kernel to measure")
        check_ranks(target, file)
    if target.schema:
        file = SchemaFile.find(target.schema)
        check_ranks(target, file)
        check_schema(target, file)


def check_ranks(target, file):
    if target.ranks < file.ranks:
        raise ValueError(
            f"target {target.id}: {file.path} runs on {file.ranks} GPUs, ranks is {target.ranks}"
        )


def check_schema(target, file):
    task = file.task(target.points, target.backend)
    if target.points and len(task["workloads"]) != len(target.points):
        raise ValueError(f"target {target.id}: {target.schema} has no Point for some of {target.points}")
    start = SchemaFile.find_start(target)
    if start is None:
        path = (CODE / target.starting_kernel).resolve()
        kernel = path / "kernel.py" if path.is_dir() else path
        if not path.is_relative_to(CODE) or not kernel.is_file():
            raise ValueError(f"target {target.id} starting_kernel is not in AKLR: {target.starting_kernel}")
    elif start.has_kernel:
        if not start.can_start(target.backend):
            raise ValueError(
                f"target {target.id}: {target.backend} cannot start from the kernel of {start.path},"
                f" {start.kernel['language']} with the entry point {start.kernel['entry_point']}:"
                " name its backend, or a starting_kernel"
            )
    elif target.starting_kernel:
        raise ValueError(f"target {target.id} starting_kernel has no kernel: {target.starting_kernel}")
    elif task["op_type"] != "gemm" or not set(task["inputs"]) <= {"a", "b", "bias"}:
        # forge_task has a starting kernel of its own only for these.
        raise ValueError(f"target {target.id} needs a starting_kernel: {target.schema} is not a plain GEMM")
