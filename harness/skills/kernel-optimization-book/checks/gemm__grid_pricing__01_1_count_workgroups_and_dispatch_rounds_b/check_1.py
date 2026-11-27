"""gemm/grid_pricing.md, section 1 "Count workgroups and dispatch rounds", lines 65 and 74 (evidence E46):

  L65 "`wg_per_cu` comes from the occupancy arithmetic (gfx950: 512 registers per SIMD in granules of 8, 160 KiB LDS
       and 32 wave slots per CU; `W` = waves per workgroup; `regs_per_wave` is the arch VGPRs rounded up to 4 plus the
       AGPRs; LDS is allocated in 1280-byte blocks):
         waves_per_simd = min(8, floor(512 / round_up(regs_per_wave, 8)))
         wg_per_cu = min(floor(4 * waves_per_simd / W), floor(163840 / round_up(lds_bytes_per_wg, 1280)), floor(32 / W))"
  L74 "(E46) Measured residency on MI355X matched this at W = 1-4, 8 and 16; at W = 5 and 6 one workgroup fewer fit
       per CU (W = 5 at 136 registers: 1, not 2), as `floor(waves_per_simd / ceil(W / 4))` gives, so use that term."

The ruler is the evidence's own: peak resident workgroups per CU, counted inside the launch. occ/gen.py writes one
probe kernel per configuration (W waves, registers forced by an inline-asm clobber of the highest VGPR / AGPR,
dynamic LDS); each workgroup reads XCC_ID and HW_ID (SE, SH, CU), adds itself to its CU's live counter, records the
CU's peak, spins 30 us and leaves; 48 workgroups per CU are launched. The registers and LDS the formula is fed come
from the compiler's resource-usage remarks, not from the requested numbers. One value point per configuration: the
median of the 256 CUs' peaks over 3 dispatches (claimed = the page's formula); min and max over CUs ride along, with
the alternative term's prediction. The card is held and the pad quiet (kb.card, kb.quiet).
"""
import math
import re
import statistics
import subprocess
import sys; sys.path.insert(0, "/exp")
import tempfile
from pathlib import Path

import kbcheck as kb

META = {"order": "gemm__grid_pricing__01_1_count_workgroups_and_dispatch_rounds_b", "page": "gemm/grid_pricing.md",
        "statements": [65, 74]}
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "occ"))
import gen  # noqa: E402

# (W, arch VGPRs forced, AGPRs forced, dynamic LDS bytes): chosen so the terms separate
CONFIGS = [(1, 32, 0, 0), (1, 128, 0, 0), (2, 96, 0, 0), (2, 256, 0, 0), (3, 32, 0, 0), (3, 168, 0, 0),
           (4, 256, 0, 0), (4, 64, 64, 0), (4, 64, 0, 49152), (1, 32, 0, 32764),
           (5, 136, 0, 0), (5, 64, 0, 0), (6, 80, 0, 0), (6, 32, 0, 0), (7, 64, 0, 0),
           (8, 128, 0, 0), (8, 256, 0, 0), (16, 64, 0, 0), (16, 128, 0, 0),
           # W > 4 and W = 2-3 at more register tiers: where the page's term, the alternative and the dealer differ
           (5, 96, 0, 0), (5, 256, 0, 0), (6, 64, 0, 0), (6, 128, 0, 0), (6, 168, 0, 0), (9, 64, 0, 0),
           (10, 64, 0, 0), (12, 64, 0, 0), (12, 96, 0, 0), (3, 128, 0, 0), (2, 168, 0, 0), (7, 96, 0, 0)]
ORIGINAL = {(5, 136, 0, 0), (6, 80, 0, 0)}


def up(x, g):
    return -(-x // g) * g


def page_formula(w, vgpr, agpr, lds):
    regs = up(vgpr, 4) + agpr
    wps = min(8, 512 // up(regs, 8))
    lds_term = 163840 // up(lds, 1280) if lds else 10 ** 9
    return min(4 * wps // w, lds_term, 32 // w), wps, lds_term


def dealt(w, wps, cap):
    """Workgroups that fit one CU if each workgroup's waves are dealt round-robin over the 4 SIMDs, continuing
    from where the previous workgroup stopped, and a workgroup starts only when every SIMD it touches has
    ceil(W/4) free wave slots (a model fitted to this probe's first 19 configurations, tested on the rest)."""
    used, p, n = [0] * 4, 0, 0
    need = -(-w // 4)
    while n < cap:
        touched = {(p + j) % 4 for j in range(w)}
        if any(wps - used[s] < need for s in touched):
            break
        for j in range(w):
            used[(p + j) % 4] += 1
        p = (p + w) % 4
        n += 1
    return n


def resources(tmp, src):
    """{kernel: (vgprs, agprs, lds)} from the compiler's resource-usage remarks."""
    r = subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-w", "--cuda-device-only", "-c", "-o",
                        str(Path(tmp) / "dev.o"), str(src), "-Rpass-analysis=kernel-resource-usage"],
                       capture_output=True, text=True, check=True)
    out, name = {}, None
    for line in r.stderr.splitlines():
        m = re.search(r"Function Name: (\S+)", line)
        if m:
            name = m.group(1); out[name] = {}
        for key, pat in (("v", r" VGPRs: (\d+)"), ("a", r" AGPRs: (\d+)"), ("lds", r"LDS Size \[bytes/block\]: (\d+)")):
            m = re.search(pat, line)
            if m and name:
                out[name][key] = int(m.group(1))
    return out


def run():
    points = []
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "probe.hip"
        src.write_text(gen.source(CONFIGS))
        res = resources(tmp, src)
        binary = Path(tmp) / "probe"
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-w", "-o", str(binary), str(src)],
                       check=True, capture_output=True)
        with kb.card(), kb.quiet(timeout=60):
            raw = {}
            for i, (w, v, a, lds) in enumerate(CONFIGS):
                r = subprocess.run([str(binary), str(i), str(w), str(lds), str(256 * 48), "3"], capture_output=True,
                                   text=True, timeout=120)
                raw[i] = r.stdout
    for i, cfg in enumerate(CONFIGS):
        w, v, a, lds = cfg
        got = res[f"occ_{i}"]
        lds_total = got.get("lds", 0) + lds
        claimed, wps, lds_term = page_formula(w, got["v"], got["a"], lds_total)
        alt = min(wps // math.ceil(w / 4), lds_term, 32 // w)
        sim = dealt(w, wps, min(lds_term, 32 // w))
        peaks = []
        for line in raw[i].splitlines():
            per = [int(t.split(":")[1]) for t in line.split()]
            assert len(per) == 256, (cfg, len(per), raw[i][:200])
            peaks += per
        place = {"op": "occupancy_probe", "waves_per_wg": w, "arch_vgprs": got["v"], "agprs": got["a"],
                 "lds_bytes": lds_total}
        points.append(kb.value(place, [float(p) for p in peaks], what="peak resident workgroups per CU",
                               claimed=float(claimed), unit="workgroups/CU", tolerance_pct=1.0,
                               original=cfg in ORIGINAL, line=74 if w in (5, 6) else 65,
                               cu_min=min(peaks), cu_max=max(peaks), alt_term=alt, dealt_model=sim, waves_per_simd=wps))
    off = [f"W={p['place']['waves_per_wg']} v{p['place']['arch_vgprs']} a{p['place']['agprs']} "
           f"lds{p['place']['lds_bytes']}: {p['median']:.0f} vs page {p['claimed']:.0f} (alt {p['alt_term']})"
           for p in points if not p["within"]]
    alt_miss = sum(p["median"] != p["alt_term"] for p in points)
    sim_miss = sum(p["median"] != p["dealt_model"] for p in points)
    return {"points": points,
            "finding": "configurations where the page's formula missed: " + ("; ".join(off) if off else "none")
                       + f"; the alternative term missed {alt_miss} of {len(points)}, the dealer model {sim_miss}"}
