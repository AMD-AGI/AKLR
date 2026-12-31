# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Loop-native oracle probe: when attribution is ambiguous (``COMPUTE_FEED``), decide
whether to run a bypass-and-remeasure falsification and how to read its result.

A probe is a throwaway iteration — the agent bypasses the suspected component, the
loop benches it timing-only, and ``oracle_decision`` turns stock-vs-bypass timings
into GO/STOP; the edit is reverted either way. This module owns the policy (when to
probe, what to bypass, the GO/STOP steer); the runner seam does the I/O. Pure; no
GPU/LLM.
"""

from __future__ import annotations

from dataclasses import dataclass

from kernel_agents.pipeline.bottleneck import oracle_decision

# Only the ambiguous class warrants a probe — every other klass already names a
# lever, so a probe would just spend a build+bench to confirm what we know.
PROBEABLE_KLASS = "COMPUTE_FEED"


def should_probe(
    *,
    klass: str | None,
    use_oracle: bool,
    already_probed: bool,
    have_baseline: bool = True,
) -> bool:
    """Fire an oracle probe only when it can pay.

    Requires: oracle on; the bottleneck is genuinely ambiguous (``COMPUTE_FEED``);
    we have a stock baseline to compare against; and we have NOT already probed this
    ambiguous basin (a probe costs a build+bench, so at most one per plateau, not one
    per iteration). ``already_probed`` is the loop's per-basin latch.
    """
    return (
        bool(use_oracle)
        and klass == PROBEABLE_KLASS
        and have_baseline
        and not already_probed
    )


def probe_directive(component: str | None = None) -> str:
    """Instruction telling the agent to make ONLY the component-bypass edit."""
    comp = component or (
        "the component you most suspect is the bottleneck (softmax, a transpose, "
        "a memory stage)"
    )
    return (
        f"[ORACLE PROBE] Do NOT optimize. Make the SMALLEST edit that BYPASSES {comp} "
        "— e.g. replace it with a cheap constant / identity so the kernel still runs "
        "but its output is intentionally wrong. Change nothing else. This is a "
        "throwaway measurement to test whether that component is the bottleneck; the "
        "loop will REVERT it regardless of the result."
    )


@dataclass(frozen=True)
class ProbeOutcome:
    """Result of a probe: GO/STOP plus the directive to steer the NEXT real iteration."""

    go: bool
    steer: str
    rationale: str


def interpret_probe(
    *,
    stock_ms: float,
    bypass_ms: float,
    component: str | None = None,
    stock_frac: float | None = None,
    target_frac: float | None = None,
    target_speedup: float | None = None,
) -> ProbeOutcome:
    """Turn the probe's stock-vs-bypass timings into a GO/STOP steer.

    GO  → the component is on the critical path and its ceiling clears the target:
          steer the agent to optimize it for real.
    STOP → it is not the dominant bubble (or even a perfect hide can't reach the
           target): steer the agent OFF it, to another lever. Prevents the loop from
           sinking iterations into a component that cannot pay — the wasted-iteration
           class the oracle exists to kill.
    """
    d = oracle_decision(
        stock_ms, bypass_ms,
        stock_frac=stock_frac, target_frac=target_frac, target_speedup=target_speedup,
    )
    comp = component or "that component"
    if d["go"]:
        steer = (
            f"[ORACLE: GO] The probe confirms {comp} is the bottleneck "
            f"({d['speedup']}x if perfectly hidden). Optimize it for real now."
        )
    else:
        steer = (
            f"[ORACLE: STOP] The probe shows optimizing {comp} cannot pay — do NOT "
            "chase it; steer to a different lever."
        )
    return ProbeOutcome(go=bool(d["go"]), steer=steer, rationale=d["rationale"])
