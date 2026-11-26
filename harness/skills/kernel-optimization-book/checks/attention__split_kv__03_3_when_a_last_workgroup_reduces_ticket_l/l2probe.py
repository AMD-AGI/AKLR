"""E54's relation rebuilt in Triton: 256 workgroups (1024 waves) each read the same 64 KiB of hipMalloc memory (from
HBM: the ruler flushes the cache before each call, so the first read fills each XCD's L2), then one atomic on a
private word with the given memory order at gpu (agent) scope, then read the same 64 KiB REPS more times at
addresses offset by the atomic's result (0 at run time, unknown to the compiler, so the re-reads come after it).
Arms: relaxed (no fence), acquire (agent-scope acquire after the atomic: buffer_inv sc1), release (agent-scope
release before it: buffer_wbl2 + wait), and relaxed_cv (re-reads with .cv, i.e. not served by L2: what losing the
L2 lines would cost)."""
import torch
import triton
import triton.language as tl

N = 16384  # fp32 words: 64 KiB
BLOCK = 1024
PROGRAMS = 256


@triton.jit
def _probe(x_ptr, flag_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr, REPS: tl.constexpr, SEM: tl.constexpr,
           CV: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(N // BLOCK):
        acc += tl.load(x_ptr + i * BLOCK + offs)
    old = tl.atomic_add(flag_ptr + pid * 32, 0, sem=SEM, scope="gpu")
    base = x_ptr + old
    for r in range(REPS):
        for i in range(N // BLOCK):
            if CV:
                acc += tl.load(base + i * BLOCK + offs, cache_modifier=".cv")
            else:
                acc += tl.load(base + i * BLOCK + offs)
    tl.store(out_ptr + pid * BLOCK + offs, acc)


class Probe:
    def __init__(self):
        self.x = torch.randn(N, device="cuda", dtype=torch.float32)
        self.flag = torch.zeros(PROGRAMS * 32, device="cuda", dtype=torch.int32)
        self.out = torch.empty(PROGRAMS * BLOCK, device="cuda", dtype=torch.float32)

    def arm(self, mode, reps):
        sem = {"relaxed": "relaxed", "acquire": "acquire", "release": "release", "relaxed_cv": "relaxed"}[mode]
        cv = mode == "relaxed_cv"

        def call():
            _probe[(PROGRAMS,)](self.x, self.flag, self.out, N=N, BLOCK=BLOCK, REPS=reps, SEM=sem, CV=cv,
                                num_warps=4)
        return call

    def expected(self, reps):
        return self.x.view(-1, BLOCK).sum(0) * (1 + reps)

    def asm(self):
        out = {}
        for cache in _probe.device_caches.values():
            for key, ck in cache[0].items():
                text = ck.asm.get("amdgcn", "")
                out[str(key)[:0] + str(len(out))] = {w: text.count(w) for w in ("buffer_inv", "buffer_wbl2", "s_waitcnt vmcnt(0)", " sc1", " nt")}
        return out
