"""Check a kernel under contention. Runs in a sandbox with a GPU, from the root of the clone:

    python stress.py SCHEMA_FILE

`aklr validate` gives a kernel the GPU alone, so it passes one that is right only while all its workgroups run at once, and
one whose concurrent calls share scratch memory. Here every Point runs on streams with few compute units and beside a
second call, and each output has to pass the schema's own check. Prints `stress: PASS`, or `stress: FAIL` with the reason.
"""

import ctypes
import os
import sys
import time
from pathlib import Path

COMPUTE_UNITS = (16, 64)
TRIES = 3
# A call that takes longer hangs: its workgroups wait for one another.
SECONDS = 60


def limited_stream(torch, units):
    """A stream on the first compute units only, from the HIP runtime that torch loaded: torch can use no other's."""
    maps = Path("/proc/self/maps").read_text().splitlines()
    hip = ctypes.CDLL(next(line.split()[-1] for line in maps if "libamdhip64.so" in line))
    total = torch.cuda.get_device_properties(0).multi_processor_count
    mask = (ctypes.c_uint32 * ((total + 31) // 32))()
    for unit in range(min(units, total)):
        mask[unit // 32] |= 1 << (unit % 32)
    handle = ctypes.c_void_p()
    if hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), len(mask), mask):
        raise RuntimeError(f"no stream with {units} compute units")
    return torch.cuda.ExternalStream(handle.value)


def finish(torch, streams):
    """Whether the work on the streams ends in time. A synchronize would wait for a hung kernel for good."""
    events = [stream.record_event() for stream in streams]
    deadline = time.monotonic() + SECONDS
    while not all(event.query() for event in events):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.001)
    return True


def find_fault(path):
    """What goes wrong first, or None."""
    import torch

    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._input_sampler import InputSampler
    from aklr.core.validation.validators.bench._measure._output_check import OutputCheck
    from aklr.core.validation.validators.report._finding import FindingRaised

    def copy(inputs):
        """The kernel may write into some of them."""
        return {name: value.clone() if torch.is_tensor(value) else value for name, value in inputs.items()}

    schema = ContractRegistry.default().parse_schema(Path(path).read_bytes(), path)
    kernel = BuiltKernel.build(schema, "cuda:0")
    main, side = torch.cuda.current_stream(), torch.cuda.Stream()
    conditions = {f"on {units} compute units": [limited_stream(torch, units)] for units in COMPUTE_UNITS}
    conditions["beside a second call"] = [side, main]
    for workload in schema.workloads:
        inputs = InputSampler(schema, workload.axes).draw(0, 0, "cuda:0")
        check = OutputCheck(schema, workload.axes)
        reference = check.reference([copy(inputs)], 0)
        kernel.bind(copy(inputs), workload.axes)()
        for condition, streams in conditions.items():
            for attempt in range(TRIES):
                # Each call has outputs and state of its own.
                calls = [kernel.bind(copy(inputs), workload.axes) for _ in streams]
                torch.cuda.synchronize()
                outputs = []
                for stream, call in zip(streams, calls):
                    with torch.cuda.stream(stream):
                        outputs.append(call())
                if not finish(torch, streams):
                    return f"{workload.axes} {condition}: no result within {SECONDS} s"
                for output in outputs:
                    try:
                        check.verify(reference, output, attempt)
                    except FindingRaised as error:
                        return f"{workload.axes} {condition}: {error.detail}"
    return None


if __name__ == "__main__":
    fault = find_fault(sys.argv[1])
    print(f"stress: FAIL, {fault}" if fault else "stress: PASS", flush=True)
    # The interpreter's own exit would wait for a hung kernel.
    os._exit(1 if fault else 0)
