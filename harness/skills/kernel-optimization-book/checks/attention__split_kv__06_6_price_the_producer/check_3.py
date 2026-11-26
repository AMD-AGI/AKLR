"""attention/split_kv.md §6 "Price the producer", lines 237 and 240:

237 "Price the partial write by skipping it. (E44) On an fp8 MLA decode, skipping it took 4.5% off the call. Staging
    the bf16 partials in LDS and storing them 16 B per lane, contiguous across lanes, in place of 8 B per lane into
    head rows 1 KB apart, took 0.8–3.4% off, every shape faster."
240 "Before compute-side work, run the compute-additivity probe on the producer. (E29) Four times the P·V MFMAs cost
    +7%. (E30) Waves spent ~54% of their cycles in SQ_WAIT_ANY and ~20% issuing; (E31) deeper steady-state gather
    prefetch lost 4.6–18%: more random 128 B requests in flight only queued."

E44's kernel (a dense fp8 MLA decode of another run) and E29's (aiter's sparse_mla_decode) are not here. Both probes are
built on the delivered FlyDSL DSA sparse-MLA decode (3011c94c, 16 heads, top-k 2048, fp8 576 B rows, producer and
split merge in one launch):
  skipstore/ : the bf16 partial stores of a split (16 B per lane) removed; everything else, the merge's reads included,
               kept (outputs wrong: a time probe). With 1 split (>128 tokens) there are no partials.
  mfma4/     : every P.V MFMA issued four times into the same accumulator (16 -> 64 per wave per chunk, no extra
               memory traffic; the output comes out x4: checked against the delivered output x4).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as C

META = {"order": "attention__split_kv__06_6_price_the_producer", "page": "attention/split_kv.md",
        "statements": [237, 240]}

NS = (8, 18, 48, 78, 128, 256)


def snr(a, b):
    import math
    a, b = a.double().flatten(), b.double().flatten()
    noise = float(((a - b) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((b * b).sum()) / noise)


def run():
    import torch
    t = C.task(NS)
    d, skip, m4 = C.arm("delivered"), C.arm("skipstore"), C.arm("mfma4")
    arms = {}
    for n in NS:
        call = t.kernel_call(C.case_of(t, n))
        d.run(**call)
        ref = call["output"].clone()
        m4.run(**call)
        torch.cuda.synchronize()
        print(n, "mfma4 output / 4 against delivered: %.1f dB" % snr(call["output"] / 4, ref), flush=True)
        arms[f"del n{n}"] = lambda call=call: d.run(**call)
        arms[f"mfma4 n{n}"] = lambda call=call: m4.run(**call)
        if C.splits(n) > 1:
            arms[f"skip n{n}"] = lambda call=call: skip.run(**call)
        if n == 48:
            arms["del n48 again"] = lambda call=call: d.run(**call)
    tm = kb.time_arms(t, arms, rounds=16)
    points = [kb.point(C.place(48), tm["del n48"], tm["del n48 again"],
                       labels=("delivered call", "delivered call, second label"), control=True, line=237)]
    for n in NS:
        med = {k.split()[0]: round(kb.statistics.median(v), 2) for k, v in tm.items() if k.endswith(f" n{n}")}
        print(n, med, flush=True)
        if C.splits(n) > 1:
            points.append(kb.point(C.place(n), tm[f"skip n{n}"], tm[f"del n{n}"],
                                   labels=("bf16 partial stores skipped", "partial stores kept"), claim="a",
                                   line=237))
            pct = [100 * (1 - s / x) for s, x in zip(tm[f"skip n{n}"], tm[f"del n{n}"])]
            points.append(kb.value(C.place(n), pct, what="% of the call the partial stores cost", claimed=4.5,
                                   unit="%", tolerance_pct=50.0, line=237))
        points.append(kb.point(C.place(n), tm[f"del n{n}"], tm[f"mfma4 n{n}"],
                               labels=("P.V MFMAs x1", "P.V MFMAs x4, same traffic"), claim="a", line=240,
                               original=n in (48, 78)))
        pct = [100 * (m / x - 1) for m, x in zip(tm[f"mfma4 n{n}"], tm[f"del n{n}"])]
        points.append(kb.value(C.place(n), pct, what="% the call grows with the P.V MFMAs x4", claimed=7.0,
                               unit="%", tolerance_pct=30.0, line=240, original=n in (48, 78)))
    return {"points": points, "finding": "partial-store skip and P.V MFMA x4 probes on the delivered DSA decode"}
