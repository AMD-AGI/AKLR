"""Runs the kernels that an agent wrote where they reach neither the job's credentials nor another target's files."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from scenarios.kernel.workers.kernel.schema_file import CODE, ROOT

HOUR = 3600
# Written by install_tools.sh.
TOOLS = Path("/tmp/aklr-kernel-tools")
# Not /run and /var, which hold a pod's credentials, and of the checkout not the results. The image has the sources of
# SGLang in /sgl-workspace.
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt", "/proc", "/sys", "/sgl-workspace")
READABLE = [*SYSTEM, TOOLS, ROOT / "aklr", ROOT / "harness"]
DOCKER_SOCKETS = ("/var/run/docker.sock", "/run/docker.sock")
LAUNCHER = Path(__file__).with_name("landlock.py")
# Variables of the job that the agent and the kernels must not see.
PRIVATE_VARIABLES = re.compile(r"(GITHUB|RUNNER|ACTIONS|INPUT|SHEPHERD|MODEL|DOCKER)_.*|GROUP_TARGETS")


class Sandbox:
    """A directory with a clone of the code under work, and commands that can change nothing outside of it but /dev.

    That includes /dev/shm, which the targets of one node share: a private one needs a mount, which a pod may refuse.
    The GPUs are closed to a command, unless it asks for them, and the job's Docker always.

    Each command has a PID namespace of its own, so what it detached ends with it.
    """

    def __init__(self, directory, env=None, ranks=1):
        self.ranks = ranks
        self.directory = directory
        self.home = home = directory / "home"
        inherited = {key: value for key, value in os.environ.items() if not PRIVATE_VARIABLES.fullmatch(key)}
        self.env = {
            **inherited,
            "HOME": str(home),
            "TMPDIR": str(home / "tmp"),
            "XDG_CACHE_HOME": str(home / "cache"),
            "FLYDSL_RUNTIME_CACHE_DIR": str(home / "cache/flydsl"),
            "TRITON_CACHE_DIR": str(home / "cache/triton"),
            "AKLR_KERNEL_CACHE_DIR": str(home / "cache/aklr"),
            "AITER_JIT_DIR": str(home / "cache/aiter"),
            "PYTHONPATH": str(self.clone),
            "GPU_ARCHS": "gfx950",
            # FlyDSL would ask the GPU, which a command that only compiles does not see.
            "FLYDSL_GPU_ARCH": "gfx950",
            **(env or {}),
        }

    @property
    def clone(self):
        return self.directory / "aklr"

    def prepare(self):
        """Empty the directory and clone the code under work. Raises OSError where commands cannot be confined."""
        shutil.rmtree(self.directory, ignore_errors=True)
        (self.directory / "home/tmp").mkdir(parents=True)
        identity = ["-c", "user.name=AKLR shepherd", "-c", "user.email=shepherd@users.noreply.github.com"]
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", *identity, CODE, self.clone], check=True)
        if self.run(["true"])[0]:
            raise OSError("the sandbox does not work on this machine, so nothing is run")

    def command(self, command, can_change_code=True, can_use_gpu=False):
        """The command line that runs the command confined. Killing its process ends all that the command started.

        One that cannot change the code writes only below `home`.
        """
        namespaces = ["unshare", "--user", "--map-current-user", "--pid", "--fork", "--kill-child"]
        docker = ()
        if self.ranks > 1:
            namespaces += ["--mount", "--keep-caps"]
            docker = (*DOCKER_SOCKETS, os.environ.get("DOCKER_HOST", "").removeprefix("unix://"))
        readable, writable = (
            (READABLE, self.directory) if can_change_code else ([*READABLE, self.clone], self.home)
        )
        devices = "gpu" if can_use_gpu else "no-gpu"
        # -I, because PYTHONPATH leads to files of the agent, and the launcher is not confined yet.
        launcher = [
            sys.executable,
            "-I",
            LAUNCHER,
            ":".join(map(str, readable)),
            writable,
            devices,
            ":".join(docker),
        ]
        return [*map(str, [*namespaces, *launcher, *command])]

    def start(self, command, can_change_code=True, **options):
        """Start the command in the clone, without a GPU."""
        return subprocess.Popen(
            self.command(command, can_change_code), cwd=self.clone, env=self.env, **options
        )

    def run(self, command, hours=1.0, log=None, can_change_code=True, errors=None):
        """Run the command to its end. Returns its exit code, and its output when no log is given.

        `errors` is an open file for what it writes to stderr then.
        """
        with open(log or os.devnull, "a") as log_file:
            output = (
                {"stdout": log_file, "stderr": log_file}
                if log
                else {"stdout": subprocess.PIPE, "stderr": errors, "text": True}
            )
            process = self.start(command, can_change_code, **output)
            try:
                stdout, _ = process.communicate(timeout=hours * HOUR)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                return 124, ""
        return process.returncode, stdout or ""

    def read(self, path):
        """The text of a file of the sandbox, or "". Read inside, so that a link cannot lead to other files."""
        process = self.start(["cat", path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        text, _ = process.communicate()
        return text if process.returncode == 0 else ""

    def write(self, path, text):
        """Write a file of the sandbox, and the directories above it."""
        script = 'mkdir -p "$(dirname "$1")" && cat > "$1"'
        process = self.start(["sh", "-c", script, "sh", path], stdin=subprocess.PIPE, text=True)
        process.communicate(text)
        if process.returncode:
            raise OSError(f"{path} could not be written in the sandbox")
