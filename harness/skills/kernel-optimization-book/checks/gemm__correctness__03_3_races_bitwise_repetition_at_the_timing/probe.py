"""Bitwise race probe for gemm/correctness.md section 3, run by check_1.py in its own process with
KBCHECK_NO_TRACER=1 (AKLR's kernel tracer drops a stream's CU mask). Compiles fold_probe.hip with hipcc to a code
object and launches it through the HIP runtime torch has loaded. Prints one line 'RESULT <json>'."""
import ctypes, json, math, os, subprocess, sys, tempfile
os.environ["KBCHECK_NO_TRACER"] = "1"
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
S, KC, CUS = 8, 32, 256
torch.zeros(1, device="cuda")
_hip = ctypes.CDLL([l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l][0])


def _ok(err, what):
    assert err == 0, f"{what}: hip error {err}"


def build():
    out = os.path.join(tempfile.mkdtemp(), "fold_probe.hsaco")
    subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O3", os.path.join(HERE, "fold_probe.hip"), "-o", out],
                   check=True, capture_output=True)
    mod = ctypes.c_void_p()
    _ok(_hip.hipModuleLoad(ctypes.byref(mod), out.encode()), "hipModuleLoad")
    fns = {}
    for name in ("fold_clean", "fold_no_store_sc", "fold_no_vmcnt", "fold_no_load_sc", "fold_nowait"):
        f = ctypes.c_void_p()
        _ok(_hip.hipModuleGetFunction(ctypes.byref(f), mod, name.encode()), name)
        fns[name] = f
    return fns


def masked_stream(n_cus):
    mask = (ctypes.c_uint32 * (CUS // 32))()
    for cu in range(n_cus):
        mask[cu // 32] |= 1 << (cu % 32)
    h = ctypes.c_void_p()
    _ok(_hip.hipExtStreamCreateWithCUMask(ctypes.byref(h), ctypes.c_uint32(CUS // 32), mask), "cu mask stream")
    return torch.cuda.ExternalStream(h.value)


class Probe:
    """One problem: T tiles x S splits; its own workspace, counters and output."""
    def __init__(self, fns, T, w=None):
        self.fns, self.T = fns, T
        self.part = torch.zeros(T * S * 256, device="cuda")
        self.counter = torch.zeros(T, dtype=torch.int32, device="cuda")
        self.xlog = torch.zeros(T * S, dtype=torch.int32, device="cuda")
        self.w = torch.randn(S * KC, device="cuda") if w is None else w

    def inputs(self, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(self.T * S * KC * 256, device="cuda", generator=g)

    def launch(self, name, x, stream=None, spin=0):
        stream = stream or torch.cuda.current_stream()
        out = torch.full((self.T * 256,), float("nan"), device="cuda")
        ptrs = [ctypes.c_void_p(t.data_ptr()) for t in (x, self.w, self.part, self.counter, out, self.xlog)]
        ints = [ctypes.c_int(v) for v in (self.T, S, KC, spin)]
        args = (ctypes.c_void_p * 10)(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in ptrs + ints])
        _ok(_hip.hipModuleLaunchKernel(self.fns[name], self.T * S, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(stream.cuda_stream),
                                       args, None), name)
        return out

    def reference(self, x):
        xs = x.view(S, self.T, KC, 256).double()
        return torch.einsum("stkl,sk->tl", xs, self.w.view(S, KC).double()).flatten()

    def splits_xcds(self):
        """How many tiles have their splits on more than one XCD (read back from the kernel)."""
        log = self.xlog.view(S, self.T).cpu()
        return int(sum(len(set(log[:, t].tolist())) > 1 for t in range(self.T)))


def differ(out, ref):
    return int((~((out == ref) | (torch.isnan(out) & torch.isnan(ref)))).sum().item())


def snr(out, ref64):
    d = out.double() - ref64
    if not bool(torch.isfinite(d).all()):
        return -1.0
    n = float((d * d).sum())
    return 200.0 if n == 0 else min(200.0, 10 * math.log10(float((ref64 * ref64).sum()) / n))


def fold_test(fns, streams, other, T, launches, log):
    """Line 103: every knob variant, two input sets alternating, on full / 64-CU / 16-CU streams and beside a second
    launch of the same kernel on a full-GPU stream; also one input set repeated (stale partial = fresh one)."""
    p = Probe(fns, T); q = Probe(fns, T, p.w)
    xa, xb = p.inputs(1), p.inputs(2)
    ref = {}
    for key, x in (("a", xa), ("b", xb)):
        r = p.launch("fold_clean", x); torch.cuda.synchronize(); ref[key] = r
        r2 = p.launch("fold_clean", x); torch.cuda.synchronize()
        assert differ(r, r2) == 0
        rel = float((r.double() - p.reference(x)).abs().max() / p.reference(x).abs().max())
        assert rel < 1e-5, rel
    cross = p.splits_xcds()
    res = []
    for name in ("fold_clean", "fold_no_store_sc", "fold_no_vmcnt", "fold_no_load_sc"):
        for cond in ("full GPU", "64 CUs", "16 CUs", "full GPU + second launch beside", "16 CUs + second launch beside"):
            for inputs in ("two sets alternating", "one set repeated"):
                bad_launch, bad_elems = 0, 0
                p.launch(name, xb if inputs == "two sets alternating" else xa); q.launch(name, xa if inputs == "two sets alternating" else xb)
                torch.cuda.synchronize()  # warm: the slots hold this cell's own inputs' partials
                for i in range(launches):
                    key = "ab"[i % 2] if inputs == "two sets alternating" else "a"
                    x = xa if key == "a" else xb
                    s = streams.get(cond.split(" +")[0], torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        out = p.launch(name, x, s)
                    if "beside" in cond:
                        with torch.cuda.stream(other):
                            out2 = q.launch(name, xb if key == "a" else xa, other)
                    torch.cuda.synchronize()
                    d = differ(out, ref[key])
                    if "beside" in cond:
                        d += differ(out2, ref["b" if key == "a" else "a"])
                    bad_launch += d > 0
                    bad_elems += d
                res.append({"T": T, "variant": name, "stream": cond, "inputs": inputs, "launches": launches,
                            "bad_launches": bad_launch, "bad_elements": bad_elems, "tiles_split_across_xcds": cross})
                log.append(f"T={T} {name} {cond} {inputs}: {bad_launch}/{launches} launches differ ({bad_elems} el), tiles across XCDs {cross}")
    return res


def nowait_test(fns, T, passes, log, spin=0):
    """Line 94 (E31) and 92: the no-wait fold, four ways of feeding it, each output compared bitwise with the
    race-free fold of the same inputs; the SNR of each differing output against an fp64 reference beside it."""
    p = Probe(fns, T)
    xa, xb = p.inputs(11), p.inputs(12)
    refs = {}
    for key, x in (("a", xa), ("b", xb)):
        refs[key] = (p.launch("fold_clean", x), p.reference(x))
    torch.cuda.synchronize()
    clean_snr = snr(refs["a"][0], refs["a"][1])
    res = []
    for arm in ("one seed every pass", "new seed every pass", "two seeds alternating", "one seed, workspace NaN-filled before each call"):
        bad, elems, snrs = 0, [], []
        prev = xb
        p.launch("fold_clean", xb if arm != "one seed every pass" and not arm.endswith("before each call") else xa)
        torch.cuda.synchronize()  # warm: the slots hold the partials of the input the previous call had
        for i in range(passes):
            if arm == "new seed every pass":
                x = p.inputs(1000 + i); ref = p.launch("fold_clean", x)
                # the race-free fold just wrote this seed's partials: put the previous seed's back, as a call
                # sequence of the no-wait kernel alone would leave them
                p.launch("fold_clean", prev)
                prev = x
                ref64 = None
            elif arm == "two seeds alternating":
                key = "ab"[i % 2]; x = xa if key == "a" else xb; ref, ref64 = refs[key]
            else:
                x = xa; ref, ref64 = refs["a"]
                if arm.endswith("before each call"):
                    p.part.fill_(float("nan"))
            out = p.launch("fold_nowait", x, spin=spin)
            torch.cuda.synchronize()
            d = differ(out, ref)
            if d:
                bad += 1; elems.append(d)
                if len(snrs) < 50:
                    snrs.append(snr(out, p.reference(x) if ref64 is None else ref64))
        res.append({"T": T, "spin": spin, "arm": arm, "passes": passes, "bad_passes": bad,
                    "median_bad_elements": sorted(elems)[len(elems) // 2] if elems else 0, "elements": T * 256,
                    "snr_of_bad_passes": snrs, "clean_snr": clean_snr, "tiles_split_across_xcds": p.splits_xcds()})
        log.append(f"nowait T={T} spin={spin} {arm}: {bad}/{passes} passes differ, median el {res[-1]['median_bad_elements']}/{T*256}, "
                   f"snr bad {sorted(snrs)[:3]}..{sorted(snrs)[-3:] if snrs else ''} clean {clean_snr:.1f}")
    return res


def main():
    fns = build()
    streams = {"64 CUs": masked_stream(64), "16 CUs": masked_stream(16)}
    other = torch.cuda.Stream()
    log = []
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    out = {"fold": [], "nowait": [], "log": log}
    for T in cfg.get("fold_T", [64, 85]):
        out["fold"] += fold_test(fns, streams, other, T, cfg.get("launches", 20), log)
    for T, spin, passes in cfg.get("nowait", [[8, 0, 200], [64, 0, 200]]):
        out["nowait"] += nowait_test(fns, T, passes, log, spin)
    print("\n".join(log), file=sys.stderr)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
