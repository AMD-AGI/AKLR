# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The launches of vLLM's Muse Spark monokernel (``--monokernel``, MI355X) from AKLR's copy of its kernels.

vLLM's ``mono`` package has a host side (``decoder.py``, ``peer.py``: the deployments and steps the launches take,
their buffers and peers) and FlyDSL kernels (``kernels/``), which its loader imports once a deployment has passed
its checks. The route answers that loader with the same modules of ``kernels/`` here, a copy of vLLM 0.35.0's
(``VENDORED.md``): vLLM's host side, checks and choice of steps run as they are, and what they launch is the copy.
vLLM calls its loader under ``--monokernel`` alone, so a server without the flag never reaches the route, and AKLR
passes the flag for no model.

The DSpark drafter's kernel is not replaced: vLLM imports it in a statement of its own (``maybe_attach_drafter``),
and its launch stays vLLM's."""

from __future__ import annotations

import hashlib
import importlib
import logging
from pathlib import Path

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__ = ["KERNELS", "ROUTE_ID", "UPSTREAM", "changed_sources"]

_LOGGER = logging.getLogger(__name__)

# names the route in AKLR_DISABLE; it has no contract
ROUTE_ID = "muse_spark_mono_kernels@1.0"
# the modules vLLM's loader hands its host side
KERNELS = ("k3", "k5", "k5m", "attn_frag")
# The files of vLLM 0.35.0's ``vllm/models/muse_spark/amd/mono/`` (tag v0.35.0, 4cc0dd4cb95e) the copy stands in
# for, by sha256: the host side that calls the kernels, and the kernel files ``kernels/`` here was copied from.
UPSTREAM = {
    "__init__.py": "545c5ece5ec3ad8144efa1ce072de83e2bd989d31c7aaab199bb74faa9ad596f",
    "decoder.py": "e717db4a15e370821a94a4510d7f5649d67bc57a375a4c174b62ee50a4476c57",
    "peer.py": "25b2709a6f2ed0c76d2f3c6cf3606c47526e221a27d59980f66700a5bb5292d3",
    "kernels/__init__.py": "9ba9543a9d94eeadf8931e3c6cfb03ddd3b0a73d84946653a3081350168116ea",
    "kernels/attn_frag.py": "2a0953d779eabb1ecba01d13de72874468d5565f9bf40cbd947b3827698dcf45",
    "kernels/dev.py": "5a8ac0939b8abbe93eeb5ce71d2b049a9c2b2a7556eb18ad0952c88991e36121",
    "kernels/k3.py": "076e01bd6c4d464cc4c778df5070ec48085923e0bc1061f97c001c95bb7e5b12",
    "kernels/k5.py": "3b42b0592180df3ed7326acf852206b7dcd0423f35a6ebb7cb189c586e11a0f1",
    "kernels/k5m.py": "3168c55c2d931b0f403814547c7007892a197d5d73b871d58997f983e34cbd3a",
}


def changed_sources(directory: Path) -> list[str]:
    """The files of ``UPSTREAM`` that ``directory``, a ``mono`` package, holds with other contents or not at all."""
    changed = []
    for name, digest in UPSTREAM.items():
        try:
            found = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        except OSError:
            found = None
        if found != digest:
            changed.append(name)
    return changed


@vllm_route(
    "vllm.models.muse_spark.amd.mono.maybe_attach_mono",
    "vllm.models.muse_spark.amd.mono._load_kernels",
    versions=("0.35.0",),
)
def _load_kernels():
    """vLLM's kernel modules for a deployment that passed its checks, or the reason they cannot be imported: the
    modules of AKLR's copy.

    vLLM's own kernels where ``AKLR_DISABLE`` names the route, and where the installed vLLM's sources are not the
    release's: its version alone does not tell a patched build apart, and the kernels and the host side that calls
    them share no interface but each other's code. Every rank of a server decides alike, from the installed files
    and the server's environment, and vLLM calls the loader only on a rank whose own checks passed, so the route
    enters no collective. A copy that does not import answers as vLLM's own does, with the reason: vLLM then refuses
    the deployment on every rank, and no rank launches vLLM's kernels beside a rank that launches the copy's."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    vllms = importlib.import_module("vllm.models.muse_spark.amd.mono")
    changed = changed_sources(Path(vllms.__file__).parent)
    if changed:
        _LOGGER.warning(
            "aklr Muse Spark monokernel: vLLM's own kernels run, its sources are not those of the release the "
            "copy was taken from (%s)",
            ", ".join(changed),
        )
        return FallbackReason.OUT_OF_CONTRACT
    # AITER points FlyDSL at its bundled read-only cache; vLLM's loader makes it a writable one first
    vllms._ensure_writable_flydsl_cache()
    try:
        modules = {name: importlib.import_module(f"{__package__}.kernels.{name}") for name in KERNELS}
    except ImportError as error:
        return None, (
            f"AKLR's copy of the kernels needs FlyDSL and AITER's FlyDSL helpers ({error}); "
            f"AKLR_DISABLE={ROUTE_ID} runs vLLM's own"
        )
    # a warning, so that the line shows at any vLLM log level
    _LOGGER.warning(
        "aklr Muse Spark monokernel: the launches are AKLR's copy of vLLM's kernels (%s)", __package__
    )
    return vllms.MonoKernels(**modules), None
