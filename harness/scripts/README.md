# Scripts

This directory is reserved for reusable scripts that support the AKLR kernel
lifecycle. Expected examples include kernel integration helpers, shape
inference, benchmarking, and reachability analysis.

Scripts should be added only when their behavior and ownership are defined.

- [`forge_task/`](forge_task/README.md): turns one kernel-less schema into a task
  for KernelForge's forge-loop, and puts the kernel it ends with back into AKLR.
- [`fuse_kernel/`](fuse_kernel/cli.py): `python3 -m fuse_kernel daily-recipe` writes a model's daily e2e recipe and
  e2e.yaml block, or its AgentX recipe and agentx.yaml block, from the InferenceX lane its owners run (the
  `daily-e2e-recipe` skill).
