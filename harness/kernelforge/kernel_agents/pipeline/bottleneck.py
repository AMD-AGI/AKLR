# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fine-grained bottleneck attribution for the tuning loop + the oracle primitive.

``roofline.py`` splits memory-vs-compute at the roofline level. This module
decomposes the *compute-bound-below-roofline* case — where most tuning iterations
are wasted — into the sub-cause that selects the RIGHT lever, and, crucially,
flags when the coarse loop counters cannot disambiguate, naming the cheapest next
probe (an oracle experiment or a busy-% profile). It encodes corrections that
cost real campaigns:

  - "raise occupancy" is DEAD when the kernel is VGPR-ceilinged (more waves would
    spill). Occupancy headroom must be checked against the register file, not just
    the launched-workgroup count — ``diagnose()`` only catches launch-starvation.
  - a high VALU:MFMA *instruction ratio* is composition, NOT issue-saturation;
    cutting VALU on that hunch usually regresses. Separating issue-saturation from
    a dependency-latency stall needs a duty-cycle (busy-%) signal the raw
    instruction counters don't carry -> emit AMBIGUOUS + a next_probe.
  - the achievable ceiling is below nameplate peak; the ORACLE (bypass a component,
    measure the upper bound) is the cheapest way to decide GO/STOP on a rewrite.

Pure + testable — no GPU, no LLM.
"""
from __future__ import annotations

from dataclasses import dataclass

# Physical VGPR file: 32-bit entries per lane per SIMD. Resident waves/SIMD a
# kernel can reach = floor(file / vgpr_per_lane) (granularity/AGPR aside).
VGPR_FILE_PER_SIMD = {"gfx950": 512, "gfx942": 256, "gfx90a": 256}

# workgroups/CU below this => launch-starved (too few blocks to fill the device).
OCC_FLOOR = 0.5
# wait/MFMA thresholds (mirror rocprofv3.KernelCounters): <5 compute, >10 memory.
WAIT_COMPUTE = 5.0
WAIT_MEMORY = 10.0
# VGPR one must shed to gain +1 resident wave/SIMD, at/above which occupancy is an
# expensive (spill-prone) lever rather than free headroom.
OCC_TIGHT_VGPR = 24
# achieved fraction of the (achievable/MAF) roofline at/above which we stop tuning.
CEILING_FRAC = 0.90


def _file_for(arch: str) -> int:
    a = (arch or "").lower()
    for k, v in VGPR_FILE_PER_SIMD.items():
        if a.startswith(k) or k in a:
            return v
    return 512  # gfx950 default


def waves_per_simd(vgpr: int, arch: str = "gfx950") -> int | None:
    """Max resident waves/SIMD the kernel's per-lane VGPR footprint allows."""
    if not vgpr or vgpr <= 0:
        return None
    return max(1, _file_for(arch) // int(vgpr))


def occupancy_headroom_vgpr(vgpr: int, arch: str = "gfx950") -> int | None:
    """VGPR the kernel would have to shed to gain ONE more resident wave/SIMD.

    Large => raising occupancy means a big register cut => likely spills => occupancy
    is an expensive/dead lever. Small => occupancy is cheap real headroom.
    """
    w = waves_per_simd(vgpr, arch)
    if w is None:
        return None
    budget_for_next = _file_for(arch) // (w + 1)  # vgpr/lane to fit one more wave
    return max(0, int(vgpr) - budget_for_next)


@dataclass(frozen=True)
class Attribution:
    """Structured bottleneck verdict for a single kernel."""

    klass: str          # LAUNCH_STARVED|MEMORY_LATENCY|LDS_BOUND|VGPR_CEILINGED|COMPUTE_FEED|AT_CEILING
    directive: str      # the specific lever to try next (or to stop)
    confidence: str     # HIGH | MED | LOW
    evidence: str       # the numbers behind the call
    next_probe: str = ""  # cheapest experiment to disambiguate/confirm when confidence is LOW


def attribute(
    *,
    wait_mfma_ratio: float | None,
    workgroups: int | None = None,
    cu_count: int = 256,
    vgpr: int | None = None,
    arch: str = "gfx950",
    wait_lds: int = 0,
    wait_any: int = 0,
    mfma_count: int = 0,
    valu_count: int = 0,
    roofline_frac: float | None = None,
    mean_occupancy_per_cu: float | None = None,
    simd_utilization: float | None = None,
    vmem_latency_cycles: float | None = None,
    lds_bank_conflict_pct: float | None = None,
    l2_hit_rate_pct: float | None = None,
    serialized_atomic_ratio: float | None = None,
) -> Attribution:
    """Attribute the dominant bottleneck from the loop's available counters + vgpr.

    Order matters: ceiling -> launch-starvation -> memory -> VGPR-ceiling ->
    compute-feed(ambiguous). The first four are HIGH/MED confidence; the last is
    LOW and carries a next_probe because the raw counters cannot separate issue-
    saturation from a dependency stall.
    """
    # 0. Already near the achievable ceiling -> stop tuning this class.
    if roofline_frac is not None and roofline_frac >= CEILING_FRAC:
        return Attribution(
            "AT_CEILING",
            "Within ~10% of the achievable (MAF) roofline — stop tuning; the residual "
            "gap is most likely structural. Confirm with an oracle before a rewrite.",
            "HIGH",
            f"roofline_frac={roofline_frac:.2f}",
        )

    # 1. Launch-starved: too few workgroups to fill the CUs (occupancy by COUNT).
    occ = (workgroups / cu_count) if (workgroups and cu_count) else None
    if occ is not None and occ < OCC_FLOOR:
        return Attribution(
            "LAUNCH_STARVED",
            "Too few workgroups to fill the CUs. Raise the launched grid (smaller "
            "BLOCK_N / split-K); MFMA-tile or num_warps tweaks will NOT move a "
            "launch-starved kernel.",
            "HIGH",
            f"{workgroups} WG on {cu_count} CUs = {occ * 100:.0f}%",
        )

    # Runtime occupancy is more informative than grid size when available. It is
    # a time average and can be noisy for very short kernels, so require matching
    # low SIMD utilization before steering the loop to occupancy.
    if (
        mean_occupancy_per_cu is not None
        and mean_occupancy_per_cu < 0.5
        and (simd_utilization is None or simd_utilization < 0.10)
    ):
        return Attribution(
            "LAUNCH_STARVED",
            "Runtime occupancy and SIMD utilization are both low. Increase useful "
            "parallelism or fuse the short kernel; HBM prefetching is not the first lever.",
            "MED",
            f"mean={mean_occupancy_per_cu:.2f} waves/CU, "
            + (
                f"SIMD utilization={simd_utilization * 100:.1f}%"
                if simd_utilization is not None
                else "SIMD utilization unavailable"
            ),
        )

    if lds_bank_conflict_pct is not None and lds_bank_conflict_pct >= 10.0:
        return Attribution(
            "LDS_BOUND",
            "LDS bank conflicts are high. Fix ownership, bank mapping, padding or "
            "aggregation before adding HBM prefetch or changing MFMA tiles.",
            "HIGH",
            f"LDS bank-conflict/indexed={lds_bank_conflict_pct:.1f}%",
        )

    if serialized_atomic_ratio is not None and serialized_atomic_ratio > 0.10:
        return Attribution(
            "ATOMIC_BOUND",
            "Serialized atomics are on the critical path. Reduce contention or "
            "change aggregation/ownership before tuning memory prefetch.",
            "HIGH",
            f"serialized atomic ratio={serialized_atomic_ratio:.2f}",
        )

    # wait/MFMA is undefined for kernels that issue no matrix instructions. The
    # old infinity fallback mislabeled every top-k/control kernel as memory-bound.
    if mfma_count <= 0 and (
        wait_mfma_ratio is None or wait_mfma_ratio == float("inf")
    ):
        evidence = ["no MFMA instructions"]
        if simd_utilization is not None:
            evidence.append(f"SIMD utilization={simd_utilization * 100:.1f}%")
        if l2_hit_rate_pct is not None:
            evidence.append(f"L2 hit={l2_hit_rate_pct:.1f}%")
        if vmem_latency_cycles is not None:
            evidence.append(f"VMEM latency={vmem_latency_cycles:.0f} cycles")
        return Attribution(
            "CONTROL_LATENCY",
            "This is a non-MFMA kernel, so wait/MFMA cannot classify it. Inspect "
            "VALU/control flow, launch latency, synchronization, LDS and atomics; "
            "do not assume HBM bandwidth is limiting.",
            "MED" if len(evidence) > 1 else "LOW",
            ", ".join(evidence),
            next_probe=(
                "Collect full PMC (traffic, occupancy, LDS, atomics); use ATT when "
                "barrier or instruction-dependency attribution is still ambiguous."
            ),
        )

    # 2. Memory-latency vs LDS-latency: where the waits land.
    if wait_mfma_ratio is not None and wait_mfma_ratio > WAIT_MEMORY:
        if wait_lds and wait_any and wait_lds / wait_any > 0.5:
            return Attribution(
                "LDS_BOUND",
                "Waits dominated by LDS. Attack LDS latency / bank conflicts: XOR "
                "swizzle, padding, wider ds_read, more write->read distance.",
                "MED",
                f"wait/MFMA={wait_mfma_ratio:.1f}, LDS={wait_lds / wait_any * 100:.0f}% of waits",
            )
        return Attribution(
            "MEMORY_LATENCY",
            "Memory-latency bound. Lever: prefetch depth / occupancy to hide HBM "
            "latency, then FEWER BYTES (fusion, lower precision). Compute-side "
            "(MFMA / num_warps) tweaks will NOT help.",
            "MED",
            f"wait/MFMA={wait_mfma_ratio:.1f}",
        )

    # 3. Compute-bound below ceiling — the wasted-iteration zone. FIRST: is occupancy
    #    even a lever, or is the kernel VGPR-ceilinged (raising waves would spill)?
    if vgpr:
        head = occupancy_headroom_vgpr(vgpr, arch)
        w = waves_per_simd(vgpr, arch)
        if head is not None and head >= OCC_TIGHT_VGPR:
            return Attribution(
                "VGPR_CEILINGED",
                f"VGPR-ceilinged at {w} wave(s)/SIMD. Occupancy is NOT a free lever — "
                f"gaining a wave needs shedding ~{head} VGPR, which will spill and "
                "collapse throughput. Shorten the dependency chain or cut the per-wave "
                "register footprint FIRST; do not raise waves_per_eu.",
                "HIGH",
                f"vgpr={vgpr} -> {w} waves/SIMD; +1 wave needs -{head} VGPR",
            )

    # 4. Compute-feed / dependency-latency. The coarse counters can NOT prove issue-
    #    saturation vs a dependency stall (that needs a duty-cycle signal), so be
    #    honest and name the cheapest disambiguating probe rather than guess a lever.
    valu_mfma = valu_count / mfma_count if mfma_count else 0.0
    return Attribution(
        "COMPUTE_FEED",
        "Compute-bound below the roofline: the matrix unit is under-fed but the cause "
        "isn't pinned. Do NOT cut VALU op-count on an instruction-ratio hunch — that's "
        "composition, not saturation, and usually regresses.",
        "LOW",
        f"wait/MFMA={wait_mfma_ratio}, valu/mfma={valu_mfma:.1f}",
        next_probe=(
            "ORACLE (cheapest, 1 build): bypass the suspected critical component "
            "(softmax / a transpose / a memory stage) and re-measure MFMA util. If util "
            "barely moves, that component is NOT the bubble -> STOP; if it jumps, that's "
            "your lever. Alternative: a busy-% (omniperf) profile to test whether the "
            "issue slot is saturated (issue-sat -> reduce/relocate insts) or idle "
            "alongside the matrix unit (dependency-stall -> hide latency / more ILP)."
        ),
    )


@dataclass(frozen=True)
class OracleVerdict:
    """GO/STOP decision on optimizing/rewriting a component."""

    go: bool
    rationale: str


def oracle_verdict(
    stock_util: float,
    oracle_util: float,
    target_util: float,
    *,
    occupancy_preserving: bool = True,
    min_gain: float = 0.03,
) -> OracleVerdict:
    """Decide GO/STOP on a component optimization from a bypass ('oracle') measurement.

    ``*_util`` are matrix-unit utilizations (0..1) at: the stock kernel, the
    component-bypassed oracle, and the target. The oracle is the UPPER BOUND any
    scheme that hides that component's cost can reach.

    - gain below ``min_gain`` -> the component is not the dominant bubble -> STOP.
    - if a proposed rewrite ALSO lowers occupancy (``occupancy_preserving=False``),
      it hides the residual worse, so its real ceiling is below the oracle -> discount.
    - if even the (discounted) ceiling can't clear the target -> STOP.
    """
    gain = oracle_util - stock_util
    if gain < min_gain:
        return OracleVerdict(
            False,
            f"STOP: bypassing the component lifts util only {gain * 100:.1f} pts "
            f"({stock_util * 100:.0f}% -> {oracle_util * 100:.0f}%) — it is NOT the "
            "dominant bubble; the residual is structural, so optimizing it cannot pay.",
        )
    ceiling = oracle_util if occupancy_preserving else stock_util + 0.7 * gain
    if ceiling < target_util:
        return OracleVerdict(
            False,
            f"STOP: even a perfect hide of this component reaches only {ceiling * 100:.0f}% "
            f"util < target {target_util * 100:.0f}% — the target is unreachable via this "
            "lever.",
        )
    return OracleVerdict(
        True,
        f"GO: the component is on the critical path (+{gain * 100:.1f} pts if hidden) and "
        f"the {ceiling * 100:.0f}% ceiling clears the {target_util * 100:.0f}% target.",
    )


def oracle_decision(
    stock_ms: float,
    oracle_ms: float,
    *,
    stock_frac: float | None = None,
    target_frac: float | None = None,
    target_speedup: float | None = None,
    occupancy_preserving: bool = True,
    min_gain: float = 0.03,
) -> dict:
    """Turn a stock vs. component-bypassed *wall-clock* pair into a GO/STOP.

    The bypassed ("oracle") variant deletes the component's cost, so ``oracle_ms``
    is the fastest any real optimization of that component can make the kernel — an
    upper bound, not a proposal. From the two timings::

        speedup    = stock_ms / oracle_ms        # kernel speedup if the component were free
        time_share = 1 - oracle_ms / stock_ms    # fraction of runtime the component costs

    Preferred, roofline-tied framing: given the stock kernel's achieved fraction of
    the achievable (MAF) roofline (``stock_frac``, straight off the bench) and a
    ``target_frac``, a perfect hide of the component lifts the achieved fraction to
    ``min(1, stock_frac * speedup)`` (Amdahl on the roofline). The GO/STOP then
    reduces to :func:`oracle_verdict` on those fractions — so a bypass that barely
    moves the clock reads as "not the bubble", and one whose ceiling still can't
    reach the target reads as "unreachable via this lever".

    Fallback framing (driver reports no FLOPs, so no ``stock_frac``): pass
    ``target_speedup`` and the decision is GO iff freeing the component both clears
    that whole-kernel speedup and is a non-trivial share of runtime.

    Returns a JSON-serialisable dict (``go``/``rationale``/``speedup``/``time_share``
    /``ceiling_frac``) so the MCP oracle tool can hand it straight back to the fellow.
    ``ceiling_frac`` is the perfect-hide (occupancy-preserving) upper bound; any
    occupancy discount is reflected in ``rationale``, not this number.
    """
    if stock_ms <= 0 or oracle_ms <= 0:
        return {
            "go": False,
            "rationale": (
                f"STOP: invalid timings (stock={stock_ms} ms, oracle={oracle_ms} ms) — "
                "cannot decide; re-measure both variants."
            ),
            "speedup": None,
            "time_share": None,
            "ceiling_frac": None,
        }

    speedup = stock_ms / oracle_ms
    time_share = max(0.0, 1.0 - oracle_ms / stock_ms)

    if stock_frac is not None and target_frac is not None:
        ceiling_frac = min(1.0, stock_frac * speedup)
        v = oracle_verdict(
            stock_frac,
            ceiling_frac,
            target_frac,
            occupancy_preserving=occupancy_preserving,
            min_gain=min_gain,
        )
        return {
            "go": v.go,
            "rationale": v.rationale,
            "speedup": round(speedup, 4),
            "time_share": round(time_share, 4),
            "ceiling_frac": round(ceiling_frac, 4),
        }

    if target_speedup is not None:
        if time_share < min_gain:
            go, rationale = False, (
                f"STOP: bypassing the component cuts only {time_share * 100:.1f}% of "
                "runtime — it is not the dominant bubble; optimizing it cannot pay."
            )
        elif speedup < target_speedup:
            go, rationale = False, (
                f"STOP: even freeing the component entirely is a {speedup:.2f}x kernel "
                f"speedup < the {target_speedup:.2f}x target — unreachable via this lever."
            )
        else:
            go, rationale = True, (
                f"GO: freeing the component is a {speedup:.2f}x speedup "
                f"({time_share * 100:.0f}% of runtime) and clears the {target_speedup:.2f}x target."
            )
        return {
            "go": go,
            "rationale": rationale,
            "speedup": round(speedup, 4),
            "time_share": round(time_share, 4),
            "ceiling_frac": None,
        }

    raise ValueError(
        "oracle_decision needs either (stock_frac AND target_frac) for the roofline "
        "framing, or target_speedup for the wall-clock fallback."
    )
