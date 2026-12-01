"""gemm/attribution.md line 45 (E2): "Apparent byte rate. Divide the kernel's bytes by its wall time and compare with
the stream bandwidth you measured on the same box with the kernel's own read/write ratio and, below about 1 GiB, its
byte count. (field, E2) torch's copy_ 4.98 TB/s, add(out=) 6.25 TB/s, sum 3.74, amax 2.01 (a reduction is not a
bandwidth ruler). A rate above that stream bandwidth means caches are serving part of the traffic; the kernel is not
at the HBM limit."

Bytes counted: copy_ = read + write (2 x buffer), add(out=) = 2 reads + 1 write (3 x buffer), sum / amax = 1 read.
fp32 buffers. Ruler: kbcheck's graph timer, cache flushed before each call. The cache-served arm is
add(x[1:], x[:-1], out=) counted as 3 buffers of HBM traffic while only 2 distinct buffers move."""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__attribution__01_1_two_probes_that_classify_the_regime_wi", "page": "gemm/attribution.md",
        "statements": [45]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
CLAIMED = {"copy_": 4.98, "add_out": 6.25, "sum": 3.74, "amax": 2.01}
SIZES_MIB = [8, 64, 512, 2048]   # around the 4 MiB L2 / 256 MiB MALL and the "about 1 GiB" of the text


def run():
    import torch
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points = []
    for mib in SIZES_MIB:
        n = mib * 2**20 // 4
        x = torch.randn(n, device="cuda"); z = torch.randn(n, device="cuda"); y = torch.empty(n, device="cuda")
        arms = {"copy_": lambda: y.copy_(x), "add_out": lambda: torch.add(x, z, out=y),
                "sum": lambda: x.sum(), "amax": lambda: x.amax(),
                "add_shifted": lambda: torch.add(x[1:], x[:-1], out=y[1:])}
        if mib == 512:
            arms["copy_again"] = lambda: y.copy_(x)
        times = kb.time_arms(task, arms, rounds=16)
        nbytes = n * 4
        mult = {"copy_": 2, "copy_again": 2, "add_out": 3, "add_shifted": 3, "sum": 1, "amax": 1}
        for name, us in times.items():
            rates = [mult[name] * nbytes / (t * 1e-6) / 1e12 for t in us]
            if name in CLAIMED:
                points.append(kb.value({"op": "stream", "torch_op": name, "buffer_mib": mib}, rates,
                                       what=f"apparent TB/s of torch {name} (fp32)", unit="TB/s",
                                       claimed=CLAIMED[name], original=(mib == 2048), line=45))
            elif name == "add_shifted":
                points.append(kb.value({"op": "stream", "torch_op": "add(x[1:],x[:-1]) counted 3 buffers",
                                        "buffer_mib": mib}, rates, what="apparent TB/s, half the reads cache-served",
                                       unit="TB/s", line=45))
        points.append(kb.point({"op": "stream", "torch_op": "add, cache-served vs distinct", "buffer_mib": mib},
                               times["add_out"], times["add_shifted"],
                               labels=("add(x,z) 3 distinct buffers", "add(x[1:],x[:-1]) 2 distinct buffers"),
                               claim="b", line=45))
        if mib == 512:
            points.append(kb.point({"op": "stream", "torch_op": "copy_", "buffer_mib": mib}, times["copy_"],
                                   times["copy_again"], labels=("copy_", "copy_ again"), control=True, line=45))
        del x, y, z
        torch.cuda.empty_cache()
    return {"points": points, "finding": "stream rates of torch ops by buffer size; a cache-served add reads faster "
                                         "than its counted bytes allow"}
