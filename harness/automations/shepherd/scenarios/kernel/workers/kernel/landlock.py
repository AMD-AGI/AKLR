"""Run a command that writes only below one directory, and reads only there and below a few others:

    python3 -I landlock.py READABLE:READABLE:... WRITABLE gpu|no-gpu DOCKER COMMAND...

Landlock (docs.kernel.org/userspace-api/landlock.html) needs no privileges. It also denies the command to inspect a
process that is not confined with it, so /proc shows it no other environment. sandbox.py starts this as the first process of a
PID namespace.

Landlock does not cover Unix sockets, through which the command could have the job's Docker start a container outside.
Without DOCKER, a seccomp filter denies the command all of them. RCCL needs them between the processes of a kernel of
several GPUs: DOCKER then lists Docker's sockets, `:` between them, and this hides those in a mount namespace.
"""

import ctypes
import errno
import os
import struct
import subprocess
import sys

CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
PR_SET_SECCOMP, PR_SET_NO_NEW_PRIVS = 22, 38
MS_BIND = 4096
# Before it, files elsewhere could be truncated.
MINIMUM_ABI = 3
EVERY_RIGHT = (1 << 15) - 1
# Execute, read files and list directories.
READ = 0b1101
# Execute, write, read and truncate: a rule for a file takes no right of directories.
FILE_RIGHTS = 1 << 14 | 0b111
GPU_DEVICES = ("kfd", "dri")

LOAD, IF_EQUAL, IF_AT_LEAST, RETURN = 0x20, 0x15, 0x35, 0x06
ALLOW, DENY = 0x7FFF0000, 0x00050000 | errno.EACCES
# The instructions of seccomp's filter: code, how many to skip if true and if false, and the operand. A load names an
# offset in the call: 0 its number, 4 the architecture, 16 the first argument.
NO_UNIX_SOCKETS = (
    (LOAD, 0, 0, 4),
    (IF_EQUAL, 0, 7, 0xC000003E),  # x86-64: the calls of 32-bit programs have other numbers
    (LOAD, 0, 0, 0),
    (IF_AT_LEAST, 5, 0, 0x40000000),  # as have those of x32
    (IF_EQUAL, 4, 0, 425),  # io_uring_setup: a ring opens sockets without a call
    (IF_EQUAL, 0, 2, 41),  # socket, and not socketpair, which reaches nobody else
    (LOAD, 0, 0, 16),
    (IF_EQUAL, 1, 0, 1),  # AF_UNIX
    (RETURN, 0, 0, ALLOW),
    (RETURN, 0, 0, DENY),
)

libc = ctypes.CDLL(None, use_errno=True)


def syscall(number, *arguments):
    return libc.syscall(number, *(ctypes.c_long(a) if isinstance(a, int) else a for a in arguments))


def hide(sockets):
    """Put /dev/null over them. Landlock denies the command to undo it."""
    for path in filter(os.path.exists, sockets):
        if libc.mount(b"/dev/null", os.fsencode(path), None, MS_BIND, None):
            raise OSError(ctypes.get_errno(), f"this machine does not let {path} be hidden")


def confine(readable, writable, can_use_gpu=False, docker=()):
    """Confine this process and those it starts, for good."""
    hide(docker)
    if syscall(CREATE_RULESET, 0, 0, 1) < MINIMUM_ABI:
        raise OSError(f"this kernel has no Landlock of ABI {MINIMUM_ABI} or later")
    handled = struct.pack("Q", EVERY_RIGHT)
    ruleset = syscall(CREATE_RULESET, handled, len(handled), 0)
    allowed = {path: READ for path in readable if os.path.isdir(path)}
    allowed |= {"/dev": EVERY_RIGHT} if can_use_gpu else devices_without_gpus()
    for path, rights in {**allowed, writable: EVERY_RIGHT}.items():
        rule = struct.pack("=Qi", rights, os.open(path, os.O_PATH))
        if syscall(ADD_RULE, ruleset, 1, rule, 0):
            raise OSError(ctypes.get_errno(), f"Landlock refused the rule for {path}")
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) or syscall(RESTRICT_SELF, ruleset, 0):
        raise OSError(ctypes.get_errno(), "Landlock did not confine the process")
    if docker:
        return
    code = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *line) for line in NO_UNIX_SOCKETS))
    program = struct.pack("HP", len(NO_UNIX_SOCKETS), ctypes.addressof(code))
    if libc.prctl(PR_SET_SECCOMP, 2, program, 0, 0):
        raise OSError(ctypes.get_errno(), "seccomp did not confine the process")


def devices_without_gpus():
    """A rule for each entry of /dev, because a rule for all of it could not leave the GPUs out."""
    entries = [
        entry for entry in os.scandir("/dev") if entry.name not in GPU_DEVICES and not entry.is_symlink()
    ]
    return {entry.path: EVERY_RIGHT if entry.is_dir() else FILE_RIGHTS for entry in entries}


def run(command):
    """The command's exit code. The first process of a namespace also has to collect those that lost their parent."""
    started = subprocess.Popen(command)
    while True:
        pid, status = os.wait()
        if pid == started.pid:
            code = os.waitstatus_to_exitcode(status)
            return code if code >= 0 else 128 - code


if __name__ == "__main__":
    confine(
        sys.argv[1].split(":"), sys.argv[2], sys.argv[3] == "gpu", [*filter(None, sys.argv[4].split(":"))]
    )
    # Without the handlers' clean-up: the namespace ends with this process.
    os._exit(run(sys.argv[5:]))
