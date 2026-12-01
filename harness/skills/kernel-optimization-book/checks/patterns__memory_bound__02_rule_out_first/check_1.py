"""patterns/memory_bound.md, section "Rule out first", line 47 (evidence E4):

"A warm ruler. A replayed weight stays in the MALL/L2, while a step that touches each weight once finds it cold
(S13) ... below about 1 GiB moved, also at the kernel's own byte count: on MI355X HIP streams that write peaked at
64-256 MiB, 18-26% above their rate at 1-4 GiB (field, E4)."

E4 used HIP 16 B grid-stride microbenchmarks under rocprofv3 with a 2 GiB flush. That source is not on this machine;
the same relation (bandwidth of a cold stream against its size) is measured here with torch's own elementwise
kernels (copy_, fill_, add out=, sum) on AKLR's graph ruler (1 GiB read flush before every call). Sizes are the
bytes of ONE buffer (as E4's "stream size"). Per-byte comparison: a point's arm a is the small stream's time scaled
to the large stream's bytes (t_small * S_large/S_small), arm b the large stream's time; claim 'a' = small is faster
per byte (E4's statement for the writing streams), 'tie' for read-only (E4: flat).
Warm ruler: two back-to-back calls of the same stream in one reading against twice one call: if the second call
finds the data in MALL, the pair is faster.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "patterns__memory_bound__02_rule_out_first", "page": "patterns/memory_bound.md", "statements": [47]}
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json")
MiB = 1 << 20
SIZES = [32 * MiB, 64 * MiB, 128 * MiB, 256 * MiB, 1024 * MiB, 4096 * MiB]
# bytes moved per call, as multiples of one buffer
PATTERNS = {"copy 1r1w": 2, "add 2r1w": 3, "fill write-only": 1, "sum read-only": 1}


def _arms():
    arms, moved = {}, {}
    for size in SIZES:
        n = size // 4
        a = torch.randn(n, device="cuda")
        b = torch.randn(n, device="cuda")
        c = torch.empty(n, device="cuda")
        r = torch.empty((), device="cuda")
        tag = f"{size // MiB}MiB"
        arms[f"copy 1r1w {tag}"] = (lambda c=c, a=a: c.copy_(a))
        arms[f"add 2r1w {tag}"] = (lambda a=a, b=b, c=c: torch.add(a, b, out=c))
        arms[f"fill write-only {tag}"] = (lambda c=c: c.fill_(1.0))
        arms[f"sum read-only {tag}"] = (lambda a=a, r=r: torch.sum(a, dim=0, out=r))
        for p, k in PATTERNS.items():
            moved[f"{p} {tag}"] = k * size
        if size in (64 * MiB, 1024 * MiB):
            arms[f"copy 1r1w {tag} twice"] = (lambda c=c, a=a: (c.copy_(a), c.copy_(a)))
            arms[f"copy 1r1w {tag} control"] = arms[f"copy 1r1w {tag}"]
    return arms, moved


def _clean(a, b):
    """Drop the rounds where either reading is over 1.5x its arm's median: this ruler shows sporadic readings at
    ~2x the arm's time (1-2 of 16 rounds, the same arm in its control pair too), which swamp the mean ratio."""
    ma, mb = sorted(a)[len(a) // 2], sorted(b)[len(b) // 2]
    keep = [i for i in range(len(a)) if a[i] < 1.5 * ma and b[i] < 1.5 * mb]
    return [a[i] for i in keep], [b[i] for i in keep]


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 1}]))
    arms, moved = _arms()
    t = kb.time_arms(task, arms, rounds=16)
    points, rates = [], {}
    for name, readings in t.items():
        if name.endswith(("twice", "control")):
            continue
        tbs = [moved[name] / (us * 1e-6) / 1e12 for us in readings]
        rates[name] = sorted(tbs)[len(tbs) // 2]
        pattern, tag = name.rsplit(" ", 1)
        points.append(kb.value({"op": "stream", "pattern": pattern, "buffer_mib": int(tag[:-3])}, tbs,
                               what=f"{pattern} TB/s (bytes moved / graph-ruler time)", unit="TB/s", line=47))
    for pattern in PATTERNS:
        for small in (64 * MiB, 128 * MiB, 256 * MiB):
            for big in (1024 * MiB, 4096 * MiB):
                s, b = f"{pattern} {small // MiB}MiB", f"{pattern} {big // MiB}MiB"
                scaled = [x * big / small for x in t[s]]
                points.append(kb.point({"op": "stream", "pattern": pattern, "buffer_mib": small // MiB,
                                        "vs_buffer_mib": big // MiB}, *_clean(scaled, t[b]),
                                       labels=(f"{pattern} at {small // MiB} MiB, per byte",
                                               f"{pattern} at {big // MiB} MiB, per byte"),
                                       claim="tie" if pattern.startswith("sum") else "a", original=False, line=47))
    for tag in ("64MiB", "1024MiB"):
        once, twice = t[f"copy 1r1w {tag}"], t[f"copy 1r1w {tag} twice"]
        points.append(kb.point({"op": "stream", "pattern": "copy 1r1w", "buffer_mib": int(tag[:-3]), "probe": "warm"},
                               *_clean([2 * x for x in once], twice),
                               labels=("two cold copies (2x one flushed call)", "two copies back to back, second warm"),
                               claim="b" if tag == "64MiB" else "tie", line=47))
        points.append(kb.point({"op": "stream", "pattern": "copy 1r1w", "buffer_mib": int(tag[:-3]), "probe": "control"},
                               *_clean(once, t[f"copy 1r1w {tag} control"]), labels=("copy", "copy (same arm)"),
                               control=True, line=47))
    text = "; ".join(f"{k} {v:.2f}" for k, v in rates.items())
    return {"points": points, "finding": "median TB/s: " + text}
