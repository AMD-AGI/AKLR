# Scripts

This directory is reserved for reusable scripts that support the AKLR kernel
lifecycle. Expected examples include kernel integration helpers, shape
inference, benchmarking, and reachability analysis.

Scripts should be added only when their behavior and ownership are defined.

- [`forge_task/`](forge_task/README.md): turns one kernel-less schema into a task
  for KernelForge's forge-loop, and puts the kernel it ends with back into AKLR.
- [`op_census/`](op_census/cli.py): `python3 -m op_census` reads a served point's torch-profiler traces into a census
  of its GPU kernels by phase and operator class (`parse`, `report`), and sets candidate AKLR problems from the census,
  a shape pass and an AKLR checkout (`problems`; the `op-census` skill).
