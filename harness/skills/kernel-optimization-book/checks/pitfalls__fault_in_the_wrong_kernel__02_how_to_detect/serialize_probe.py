"""Child process of check_1: initialises, waits for 'go' on stdin, then prints one JSON line of host wall-clock
readings (microseconds). Run with AMD_SERIALIZE_KERNEL set (or not) by the parent."""
import json, sys, time
import torch

CYCLES = 1_600_000   # torch.cuda._sleep: ~1 ms on MI355X
N = 20               # kernels per loop
HOST_US = 1000.0     # host busy-work between launches


def spin(us):
    end = time.perf_counter() + us * 1e-6
    while time.perf_counter() < end:
        pass


def main():
    torch.zeros(1, device="cuda")
    for _ in range(3):
        torch.cuda._sleep(CYCLES)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(CYCLES)  # warm-up on the capture stream
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            torch.cuda._sleep(CYCLES)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    print("ready", flush=True)
    sys.stdin.readline()
    out = {}
    for mode, launch in (("eager", lambda: torch.cuda._sleep(CYCLES)), ("graph", graph.replay)):
        launch(); torch.cuda.synchronize()
        # time the host spends inside one launch call of a ~1 ms kernel
        calls = []
        for _ in range(N):
            t0 = time.perf_counter(); launch(); calls.append((time.perf_counter() - t0) * 1e6)
        torch.cuda.synchronize()
        calls.sort()
        out[f"{mode}_launch_us"] = calls[len(calls) // 2]
        # a run that mixes host work and GPU work: launch, host busy 1 ms, repeat; then sync
        t0 = time.perf_counter()
        for _ in range(N):
            launch(); spin(HOST_US)
        torch.cuda.synchronize()
        out[f"{mode}_mixed_us"] = (time.perf_counter() - t0) * 1e6
        # GPU-bound run: N launches back to back, then sync
        t0 = time.perf_counter()
        for _ in range(N):
            launch()
        torch.cuda.synchronize()
        out[f"{mode}_gpu_bound_us"] = (time.perf_counter() - t0) * 1e6
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
