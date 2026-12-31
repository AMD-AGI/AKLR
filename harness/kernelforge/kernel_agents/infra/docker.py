# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Docker configuration for GPU kernel jobs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DockerConfig:
    """Docker run configuration for GPU kernel development."""

    image: str = "rocm/megatron-lm:v25.9_gfx950"
    mounts: list[str] = field(default_factory=list)
    shm_size: str = "8G"
    workdir: str = ""             # Set by workspace, not hardcoded
    setup_commands: list[str] = field(default_factory=list)

    @classmethod
    def for_workspace(cls, workspace_dir: str, image: str = "rocm/megatron-lm:v25.9_gfx950") -> DockerConfig:
        """Create Docker config that mounts the workspace as the working directory.

        The workspace contains the cloned repo — Docker runs inside it.
        Uses PYTHONPATH to prioritize local repo over container's pre-installed version.
        """
        return cls(
            image=image,
            mounts=[f"{workspace_dir}:{workspace_dir}"],
            workdir=workspace_dir,
            setup_commands=[
                f"cd {workspace_dir}",
                f"export PYTHONPATH={workspace_dir}:$PYTHONPATH",
                "pip install -e . 2>/dev/null || true",
            ],
        )

    def docker_run_cmd(self, inner_script: str, name: str = "kernel-agent") -> str:
        """Generate a docker run command that executes inner_script."""
        mount_flags = " ".join(f"-v {m}" for m in self.mounts)
        return (
            f"docker run --rm "
            f"{mount_flags} "
            f"--privileged --device=/dev/kfd --device=/dev/dri "
            f"--group-add video --network=host --ipc=host --pid=host "
            f"--shm-size {self.shm_size} "
            f"--security-opt seccomp=unconfined "
            f"--name {name}-$SLURM_JOB_ID "
            f"-w {self.workdir} "
            f"{self.image} "
            f"bash -c '{inner_script}'"
        )
