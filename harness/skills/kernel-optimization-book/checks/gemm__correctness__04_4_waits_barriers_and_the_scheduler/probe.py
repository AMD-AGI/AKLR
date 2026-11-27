"""Runtime and ISA probes for gemm/correctness.md section 4, run in a child process with KBCHECK_NO_TRACER=1 (AKLR's
kernel tracer drops a stream's CU mask). Builds probes.hip with hipcc (code object + device assembly), launches
through the HIP runtime torch has loaded. argv[1]: JSON config. Prints one line 'RESULT <json>'."""
import ctypes, json, math, os, re, subprocess, sys, tempfile
os.environ["KBCHECK_NO_TRACER"] = "1"
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CUS = 256
torch.zeros(1, device="cuda")
_hip = ctypes.CDLL([l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l][0])
SRC = os.path.join(HERE, "probes.hip")


def _ok(err, what):
    assert err == 0, f"{what}: hip error {err}"


def build(opt="-O3"):
    out = os.path.join(tempfile.mkdtemp(), "probes.hsaco")
    subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", opt, SRC, "-o", out], check=True, capture_output=True)
    mod = ctypes.c_void_p()
    _ok(_hip.hipModuleLoad(ctypes.byref(mod), out.encode()), "hipModuleLoad")
    return mod


def fn(mod, name):
    f = ctypes.c_void_p()
    _ok(_hip.hipModuleGetFunction(ctypes.byref(f), mod, name.encode()), name)
    return f


def asm(opt="-O3"):
    out = os.path.join(tempfile.mkdtemp(), "probes.s")
    subprocess.run(["hipcc", "--offload-arch=gfx950", opt, "--offload-device-only", "-S", SRC, "-o", out], check=True,
                   capture_output=True)
    text = open(out).read()
    funcs = {}
    for m in re.finditer(r"^(\w+):[^\n]*\n(.*?)s_endpgm", text, re.S | re.M):
        funcs[m.group(1)] = m.group(2)
    return funcs


def launch(f, grid, block, args, stream=None, shmem=0):
    """args: list of ('p', tensor) / ('i', int) / ('u', uint)."""
    vals = []
    for kind, v in args:
        if kind == "p":
            vals.append(ctypes.c_void_p(v.data_ptr()))
        elif kind == "i":
            vals.append(ctypes.c_int(v))
        else:
            vals.append(ctypes.c_uint32(v))
    arr = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in vals])
    s = stream.cuda_stream if stream is not None else torch.cuda.current_stream().cuda_stream
    _ok(_hip.hipModuleLaunchKernel(f, grid, 1, 1, block, 1, 1, shmem, ctypes.c_void_p(s), arr, None), "launch")


def masked_stream(n_cus):
    mask = (ctypes.c_uint32 * (CUS // 32))()
    for cu in range(n_cus):
        mask[cu // 32] |= 1 << (cu % 32)
    h = ctypes.c_void_p()
    _ok(_hip.hipExtStreamCreateWithCUMask(ctypes.byref(h), ctypes.c_uint32(CUS // 32), mask), "cu mask stream")
    return torch.cuda.ExternalStream(h.value)


# ---- lines 115/118: vmcnt order ---------------------------------------------------------------------------------
def dma(cfg, log):
    mod = build()
    hot = torch.arange(16 * 64, dtype=torch.int32, device="cuda") + 1
    cold_lines = (1 << 30) // 256
    cold = torch.arange(cold_lines * 64, dtype=torch.int32, device="cuda") | 1
    res = []
    for arm in cfg["arms"]:
        K, mask, blocks, iters, launches = arm["K"], int(arm["coldmask"], 16), arm["blocks"], arm["iters"], arm["launches"]
        f = fn(mod, f"dma_order_{K}")
        bad = torch.zeros(16, dtype=torch.int64, device="cuda")
        for i in range(launches):
            launch(f, blocks, 256, [("p", hot), ("p", cold), ("u", cold_lines), ("u", mask), ("u", 1000 * K + i + 7 * mask),
                                    ("u", iters), ("p", bad)])
        torch.cuda.synchronize()
        b = bad.cpu().tolist()
        reads_per_slot = launches * blocks * 256 * iters
        landed = 16 - K
        r = {**arm, "bad_per_slot": b, "reads_per_slot": reads_per_slot,
             "bad_counted_landed": sum(b[:landed]), "reads_counted_landed": reads_per_slot * landed,
             "bad_not_counted": sum(b[landed:]), "reads_not_counted": reads_per_slot * K}
        res.append(r)
        log.append(f"dma K={K} cold={arm['coldmask']} blocks={blocks}: counted-landed sentinels {r['bad_counted_landed']}/"
                   f"{r['reads_counted_landed']}, uncounted {r['bad_not_counted']}/{r['reads_not_counted']} {b}")
    return res


# ---- line 153: poll loops ---------------------------------------------------------------------------------------
POLLS = ["aux0", "sc0", "nt", "sc1", "sc0sc1", "sc0ntsc1", "bit31", "bit31_sc0sc1", "sleep1", "sleep0", "waitcnt0", "atomic"]


def loop_loads(body):
    """Loads inside a loop of the final ISA: blocks LLVM marks 'Loop Header' or 'in Loop'."""
    n, inloop = 0, False
    for line in body.splitlines():
        if re.match(r"^\.LBB\w+:|^; %bb", line):
            inloop = "Loop" in line
        elif inloop and re.search(r"\b(buffer|global|flat)_load", line):
            n += 1
    return n


def poll(cfg, log):
    funcs = asm()
    mod = build()
    res = []
    for name in POLLS:
        f = fn(mod, "poll_" + name)
        seen, polls = 0, []
        for i in range(cfg["launches"]):
            flag = torch.zeros(16, dtype=torch.int32, device="cuda")
            out = torch.zeros(2, dtype=torch.int32, device="cuda")
            launch(f, 2, 64, [("p", flag), ("u", cfg["delay_ticks"]), ("p", out)])
            torch.cuda.synchronize()
            o = out.cpu().tolist()
            seen += o[1] < (1 << 20); polls.append(o[1])  # the loop ended before its cap: it saw the flag
        r = {"variant": name, "launches": cfg["launches"], "seen": seen, "polls": polls,
             "loads_in_loop": loop_loads(funcs["poll_" + name])}
        res.append(r)
        log.append(f"poll {name}: flag seen {seen}/{cfg['launches']}, loads in loop {r['loads_in_loop']}, polls {polls[:3]}")
    line = {}
    for name in ("line_aux17", "line_bit31"):
        body = funcs[name]
        line[name] = {"loads": len(re.findall(r"buffer_load", body)),
                      "vmcnt0_between_loads": sum(1 for seg in re.split(r"buffer_load[^\n]*\n", body)[1:-1] if "vmcnt(0)" in seg)}
    log.append(f"straight-line: {line}")
    return {"polls": res, "straight_line": line}


# ---- line 132: drains --------------------------------------------------------------------------------------------
def order_of(body):
    seq = []
    for line in body.splitlines():
        if "load_lds" in line:
            seq.append("P")
        elif "v_mfma" in line:
            seq.append("M")
        elif "s_barrier" in line:
            seq.append("B")
    return "".join(seq)


def drain(cfg, log):
    res = []
    for opt in ("-O2", "-O3"):
        funcs = asm(opt)
        mod = build(opt)
        for name in ("drain_clobber", "drain_noclobber"):
            seq = order_of(funcs[name])
            first_b = seq.index("B")
            hits = torch.zeros(1, dtype=torch.int32, device="cuda")
            a = torch.rand(512, device="cuda")
            nxt = torch.full((1024,), -12345.0, device="cuda")
            out = torch.zeros(cfg["blocks"] * 1024, device="cuda")
            f = fn(mod, name)
            for i in range(cfg["launches"]):
                launch(f, cfg["blocks"], 256, [("p", a), ("p", nxt), ("p", out), ("p", hits)])
            torch.cuda.synchronize()
            r = {"opt": opt, "variant": name, "isa_order": seq, "prefetch_below_first_drain": seq[first_b:].count("P"),
                 "mfma_below_first_drain": seq[first_b:].count("M"), "mfma": seq.count("M"),
                 "launches": cfg["launches"], "prefetched_words_in_staged_tile": int(hits.item())}
            res.append(r)
            log.append(f"drain {opt} {name}: {seq} prefetched words in staged tile {r['prefetched_words_in_staged_tile']}")
    return res


# ---- line 142: split-K polls under residency ---------------------------------------------------------------------
def splitk(cfg, log):
    mod = build()
    S, KC, T = cfg["S"], cfg["KC"], cfg["T"]
    streams = {"full GPU": None, **{f"{n} CUs": masked_stream(n) for n in cfg["masks"]}}
    other = torch.cuda.Stream()
    x = torch.randn(T * S * KC * 256, device="cuda")
    res = []
    epoch = [1]
    for name in ("splitk_all", "splitk_last"):
        f = fn(mod, name)
        part = torch.zeros(T * S * 256, device="cuda")
        flags = torch.zeros(T * S, dtype=torch.int32, device="cuda")
        part2 = torch.zeros_like(part); flags2 = torch.zeros_like(flags)
        ref = None
        for cond in list(streams) + ["full GPU + second launch beside", "16 CUs + second launch beside"]:
            s = streams[cond.split(" +")[0]]
            nan_launches, nan = 0, 0
            for i in range(cfg["launches"]):
                out = torch.zeros(T * 256, device="cuda"); out2 = torch.zeros_like(out)
                epoch[0] += 1
                launch(f, T * S, 256, [("p", x), ("p", part), ("p", flags), ("p", out), ("i", T), ("i", S), ("i", KC),
                                       ("i", epoch[0]), ("i", cfg["cap"])], stream=s)
                if "beside" in cond:
                    launch(f, T * S, 256, [("p", x), ("p", part2), ("p", flags2), ("p", out2), ("i", T), ("i", S),
                                           ("i", KC), ("i", epoch[0]), ("i", cfg["cap"])], stream=other)
                torch.cuda.synchronize()
                n = int(torch.isnan(out).sum()) + (int(torch.isnan(out2).sum()) if "beside" in cond else 0)
                if ref is None and n == 0:
                    ref = out.clone()
                nan_launches += n > 0; nan += n
            r = {"variant": name, "stream": cond, "T": T, "S": S, "launches": cfg["launches"], "nan_launches": nan_launches,
                 "nan_elements": nan}
            res.append(r)
            log.append(f"splitk {name} T={T} {cond}: {nan_launches}/{cfg['launches']} launches with NaN ({nan} el)")
    return res


def main():
    cfg = json.loads(sys.argv[1])
    log = []
    out = {"log": log}
    for part, f in (("dma", dma), ("poll", poll), ("drain", drain), ("splitk", splitk)):
        if part in cfg:
            out[part] = f(cfg[part], log)
    print("\n".join(log), file=sys.stderr)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
