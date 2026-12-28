# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from enum import StrEnum

import torch


class Arch(StrEnum):
    """The GPU architectures AKLR knows. A kernel is for one: its code is compiled for it, and runs on every
    machine of it.
    """

    GFX942 = "gfx942"
    GFX950 = "gfx950"
    GFX1250 = "gfx1250"


class Machine(StrEnum):
    """The GPU models AKLR knows, each of one arch. Results are of one: a kernel as fast on one model is not
    known to be on another, though of its arch.
    """

    MI300A = "MI300A"
    MI300X = "MI300X"
    MI308X = "MI308X"
    MI325X = "MI325X"
    MI350P = "MI350P"
    MI350X = "MI350X"
    MI355X = "MI355X"
    MI455X = "MI455X"

    @property
    def arch(self) -> Arch:
        return _ARCH_OF[self]


_ARCH_OF = {
    Machine.MI300A: Arch.GFX942,
    Machine.MI300X: Arch.GFX942,
    Machine.MI308X: Arch.GFX942,
    Machine.MI325X: Arch.GFX942,
    Machine.MI350P: Arch.GFX950,
    Machine.MI350X: Arch.GFX950,
    Machine.MI355X: Arch.GFX950,
    Machine.MI455X: Arch.GFX1250,
}


def arch(device: torch.device | int) -> Arch:
    """The device's architecture, as a kernel file's arch names it. An arch not in Arch raises: none is
    taken for one like it.
    """
    name = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if name not in list(Arch):
        raise ValueError(f"the GPU's arch, {name}, is none AKLR knows: {', '.join(Arch)} (Arch, {__file__})")
    return Arch(name)


def machine(device: torch.device | int) -> Machine:
    """The device's model, as a results file's machine and the directory it is in name it: the name torch
    gives the device, less "AMD Instinct ". A model not in Machine raises, and so does one torch gives
    another arch than Machine has for it: none is taken for one like it.
    """
    name = torch.cuda.get_device_name(device)
    # TODO: remove once ROCm names the MI455X, which is too new for it: torch gives this name for now
    if name == "AMD Radeon Graphics" and arch(device) == Arch.GFX1250:
        name = "AMD Instinct MI455X"
    model = name.removeprefix("AMD Instinct ")
    if model not in list(Machine):
        raise ValueError(
            f"the GPU, {name!r}, is no machine AKLR knows: {', '.join(Machine)} (Machine, {__file__})"
        )
    known, device_arch = Machine(model), arch(device)
    if known.arch != device_arch:
        raise ValueError(f"the GPU, {name!r}, is {device_arch}: AKLR knows {model} as {known.arch}")
    return known
