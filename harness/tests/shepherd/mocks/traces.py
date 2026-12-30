"""Made-up traces of a workload, of which the right diagnosis is known.

In every decode layer rank 2 launches its first all-reduce late, so that the other ranks wait in theirs. The all-reduce looks
slow and is not. The largest kernel is the gate/up GEMM of the experts.
"""

import json

LAYERS, RANKS, LATE_RANK = 40, 4, 2
STEPS = {"prefill": 4, "decode": 16}
MODEL = "sglang/srt/models/deepseek_v4.py"
CALLS = {
    "attention": (f"{MODEL}(2679): forward", "sparse_mla", [[48, 16, 512], [840, 256, 584]]),
    "gate_up": (
        "sglang/srt/layers/quantization/fp8.py(3373): apply",
        "moe_gate_up",
        [[48, 5120], [385, 1280, 2560]],
    ),
    "down": (
        "sglang/srt/layers/quantization/fp8.py(3373): apply",
        "moe_down",
        [[48, 7, 640], [385, 5120, 320]],
    ),
    "all_reduce": (
        "sglang/srt/distributed/parallel_state.py(1048): _all_reduce_out_place",
        "cross_device_reduce_2stage",
        [[48, 5120]],
    ),
}
LAYER = ("attention", "all_reduce", "gate_up", "down", "all_reduce")
MICROSECONDS = {
    "prefill": {"attention": 2000, "gate_up": 1500, "down": 500, "all_reduce": 250},
    "decode": {"attention": 60, "gate_up": 100, "down": 30, "all_reduce": 20},
}
# How long the others wait for the late rank in a decode layer.
WAIT = 90
REQUESTS, INPUT, OUTPUT = 48, 8192, 1024


def step_time(phase):
    """Microseconds, the same on every rank."""
    return LAYERS * (sum(MICROSECONDS[phase][call] for call in LAYER) + (WAIT if phase == "decode" else 0))


# Microseconds of all steps for the requests that run at once: two of them fill a prefill step.
TOTAL = REQUESTS / 2 * step_time("prefill") + OUTPUT * step_time("decode")
SHARES = {
    # Both GEMMs of the experts, in both phases. A diagnosis may take them for one hotspot or for several.
    "experts": sum(
        steps * LAYERS * (MICROSECONDS[phase]["gate_up"] + MICROSECONDS[phase]["down"]) / TOTAL
        for phase, steps in (("prefill", REQUESTS / 2), ("decode", OUTPUT))
    ),
    "wait": OUTPUT * LAYERS * WAIT / TOTAL,
}


def create_traces():
    """The files of the artifact `traces`, as text by path."""
    files = {
        f"traces/{phase}-TP-{rank}.trace.json": json.dumps(create_trace(phase, rank))
        for phase in STEPS
        for rank in range(RANKS)
    }
    windows = [{"phase": phase, "steps": steps} for phase, steps in STEPS.items()]
    metrics = {
        "tput_per_gpu": REQUESTS * (INPUT + OUTPUT) / TOTAL * 1e6 / RANKS,
        "p90_full_response_intvty": 1e6 / step_time("decode"),
        "p90_ttft_ms": REQUESTS / 2 * step_time("prefill") / 1000,
        "p90_tpot_ms": step_time("decode") / 1000,
    }
    measured = {"metric": "tput_per_gpu", "goal": 0.1, "gain": 0, "total_gain": 0}
    measured |= {"noise": dict.fromkeys(metrics, 0.002), "baseline": metrics, "metrics": metrics}
    return files | {
        "manifest.json": json.dumps({"requests_in_flight": REQUESTS, "windows": windows}),
        "measured.json": json.dumps(measured, indent=2),
        # As inference-worker.yml has it.
        "tracelens_commit": "5b44f45f4d83a9ff7650a98e26f320075a88e9b3",
        "server.log": f"Decode batch, #running-req: {REQUESTS}, #queue-req: 0, cuda graph: False\n" * 20,
    }


def create_trace(phase, rank):
    trace = Trace(rank)
    for step in range(STEPS[phase]):
        trace.add_step(phase, step)
    group = {"pg_name": "0", "pg_desc": "default_pg", "pg_size": RANKS, "ranks": list(range(RANKS))}
    return {
        "schemaVersion": 1,
        "deviceProperties": [{"id": rank, "name": "AMD Instinct MI355X"}],
        "record_shapes": 1,
        "with_stack": 1,
        "distributedInfo": {"backend": "nccl", "rank": rank, "world_size": RANKS, "pg_config": [group]},
        "displayTimeUnit": "ms",
        "traceEvents": trace.events,
    }


class Trace:
    """The events of one rank, as PyTorch's profiler writes them. Times are in microseconds."""

    def __init__(self, rank):
        self.rank, self.ids = rank, 0
        self.host = {"pid": 100 + rank, "tid": 100 + rank}
        self.gpu = {"pid": rank, "tid": 7}
        self.start = 1_000_000.0
        self.events = [
            {"ph": "M", "name": "process_name", "ts": 0, "pid": pid, "tid": 0, "args": {"name": name}}
            for pid, name in ((100 + rank, f"sglang::scheduler_TP{rank}"), (rank, "python"))
        ]

    def add_step(self, phase, number):
        duration, start = step_time(phase), self.start
        tokens = {"prefill": "EXTEND bs=2 toks=16384", "decode": f"DECODE bs={REQUESTS} toks={REQUESTS}"}
        self.add("user_annotation", f"step[{tokens[phase]}]", start, duration, self.host)
        self.add("gpu_user_annotation", f"step[{tokens[phase]}]", start + 5, duration, self.gpu)
        self.add_function(f"{MODEL}(5134): forward", start, duration)
        now = start + 5
        for _ in range(LAYERS):
            for place, call in enumerate(LAYER):
                own = MICROSECONDS[phase][call]
                wait = WAIT if phase == "decode" and place == 1 else 0
                is_late = self.rank == LATE_RANK
                if is_late:
                    self.add_function(f"{MODEL}(2278): _forward_prepare", now, wait) if wait else None
                    now += wait
                # The others are in the kernel while they wait.
                self.add_call(phase, call, now, own if is_late else own + wait)
                now += own if is_late else own + wait
        self.start += duration + 20

    def add_call(self, phase, call, start, duration):
        """The function, its operator and launch on the host, and the kernel."""
        function, kernel, shapes = CALLS[call]
        shapes = (
            [[16384 if size == REQUESTS else size for size in shape] for shape in shapes]
            if phase == "prefill"
            else shapes
        )
        self.ids += 1
        begin = start - 4
        ids = {"External id": self.ids}
        types = ["c10::BFloat16"] * len(shapes)
        self.add_function(function, begin, 3.9)
        self.add(
            "cpu_op",
            f"aiter::{kernel}",
            begin + 0.2,
            3.5,
            self.host,
            **ids,
            **{"Input Dims": shapes, "Input type": types},
        )
        self.add("cuda_runtime", "hipLaunchKernel", begin + 1, 2, self.host, correlation=self.ids, **ids)
        self.add(
            "kernel",
            kernel,
            start,
            duration,
            self.gpu,
            device=self.rank,
            stream=7,
            correlation=self.ids,
            **ids,
        )
        for phase_of_flow, ts, place in (("s", begin + 1, self.host), ("f", start, self.gpu)):
            flow = {"ph": phase_of_flow, "id": self.ids, "cat": "ac2g", "name": "ac2g", "ts": ts, **place}
            self.events.append(flow | ({"bp": "e"} if phase_of_flow == "f" else {}))

    def add_function(self, name, start, duration):
        self.add("python_function", name, start, duration, self.host)

    def add(self, category, name, start, duration, place, **arguments):
        self.events.append(
            {
                "ph": "X",
                "cat": category,
                "name": name,
                "ts": start,
                "dur": duration,
                **place,
                "args": arguments,
            }
        )
