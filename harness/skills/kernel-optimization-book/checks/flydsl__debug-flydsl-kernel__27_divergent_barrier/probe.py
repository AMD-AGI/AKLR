"""One arm at a list of places in its own process (a hang is a timeout of this process, not of the check).
argv: arm launches places-json ; prints RESULT <json list of per-place wrong-word counts>."""
import json, os, sys
sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402  (tracer first)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import div_kernel as dk  # noqa: E402

arm, launches, places = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])
flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
res = []
for pl in places:
    waves, blocks, split = pl["waves"], pl["blocks"], pl.get("split", 32)
    n = blocks * waves * 64
    g = torch.Generator(device="cuda").manual_seed(waves * 7919 + blocks)
    src = torch.randint(1, 2 ** 30, (n,), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty_like(src)
    exp = dk.expected(src, waves, blocks)
    fn = dk.build(arm, waves, blocks, split)
    wrong = []
    with kb.quiet():
        for _ in range(launches):
            out.fill_(0)
            flush.fill_(1)
            fn(out, src)
            torch.cuda.synchronize()
            wrong.append(float((out != exp).sum()))
    res.append(wrong)
print("RESULT " + json.dumps(res), flush=True)
