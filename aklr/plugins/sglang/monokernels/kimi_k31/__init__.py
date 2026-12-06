# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 monokernels (RFC #43949).

Kimi-K3.1 is Kimi-K3 with DSA full-attention layers, and every shape the Kimi-K3
launches build in is the same. Steps of up to 8 rows run those launches
(``kimi_k3``); a speculative verify step of R >= 2 requests x L draft tokens
above them runs one persistent launch a KDA layer (``wide``,
``gfx950/layer.py``). ``spec`` routes both; SGLang runs every other step.
"""

# aklr: how long a wait of this line's launches lasts, as a share of the server's --watchdog-timeout: Kimi-K3's
# launches through their runner (K1, the MLA projection front, the layer launch) and the DCP reduce's. SGLang
# hands a spec half the watchdog and at most 60 s (ctx.deadline_s), and a wait that passes its limit stops the
# launch on every rank for good; a rank other processes hold for longer than that (79 s and 176 s were seen on a
# shared node) would end a server whose step is only late. SGLang's watchdog watches the scheduler's count of
# finished forwards while a batch is in flight; once it has not moved for the timeout it dumps the stacks and ends
# the server with SIGQUIT, never sooner than the timeout after the last finished forward: a wait cannot usefully
# last longer. Nine tenths, so that a wait that began in the first tenth of that time gives up before the
# watchdog acts and the launch's own stop is in the log first: the HIP runtime's memory fault at address 0x0 on
# every rank, which names the kernel (not the wait). The process does not end at the fault (on Kimi-K3's bench it
# stayed about five minutes in the HIP runtime), so the server's exit is the watchdog's.
WATCHDOG_SHARE = 0.9
# a server with no watchdog (None, 0): as under SGLang's default, --watchdog-timeout 300
WITHOUT_WATCHDOG_S = 270.0


def wait_deadline_s(watchdog_timeout: float | None, longest: float) -> float:
    """aklr: a wait's limit in seconds on a server with ``watchdog_timeout``; at most ``longest``, which is what
    the wait's check can hold (``common.guard``)."""
    if not watchdog_timeout or watchdog_timeout <= 0:
        return min(WITHOUT_WATCHDOG_S, longest)
    return min(WATCHDOG_SHARE * float(watchdog_timeout), longest)

# aklr: Kimi-K3.1's monokernel is on for a server started without --enable-amd-monokernel (``monokernels/flag.py``):
# the model type SGLang keys the spec by beside sgl-amd-mono's own Kimi-K3.1 spec, and the function that says,
# before the flag is resolved on, what the spec would refuse the server for after the load
ON_WITHOUT_FLAG = {
    "model_type": "kimi_k31",
    "reasons": "aklr.plugins.sglang.monokernels.kimi_k31.spec:without_flag_reasons",
}

# aklr: the option bits of Kimi-K3's layer launch (kimi_k3/gfx950/layer.py's names) that a Kimi-K3.1 server has on
# and a Kimi-K3 server off: this spec's word is Kimi-K3's own, layer.K2_OPT, with these on. Each is bit for bit the
# launch without it. OPT_GATE_LOCAL, the one other bit that is off in layer.K2_OPT, stays off: with it the launch
# measured no shorter at 5 rows and 0.3 to 0.5 us longer at 10. SGLANG_AMD_MONO_K3_K2_OPT, where set, is the whole
# word instead, as for Kimi-K3.
K2_MORE = (
    "OPT_LN_WIDE",
    "OPT_DOWN_RAW",
    "OPT_DOWN_TAIL",
    "OPT_UG_TAIL",
    "OPT_DOWN_LEAN",
    "OPT_ROUTE_LEAN",
)


def k2_more(layer) -> int:
    """aklr: ``K2_MORE``'s bits as ``layer`` (kimi_k3/gfx950/layer.py) numbers them. This spec's build hands
    Kimi-K3's this function, and Kimi-K3's switches the bits on in the layer launch, on top of ``layer.K2_OPT``."""
    bits = 0
    for name in K2_MORE:
        bits |= getattr(layer, name)
    return bits
