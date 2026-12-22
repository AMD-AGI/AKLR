# Tests

This directory is reserved for tests of the AKLR skills, the scripts in
`harness/scripts/`, automation pack helpers, and the end-to-end kernel lifecycle.

- `forge_task/`: the forge_task tool against a AKLR stand-in, CPU only:
  `python -m pytest harness/tests/forge_task`. KernelForge's own tests are in `harness/kernelforge/tests`; a change
  under `harness/kernelforge/` runs both (`AGENTS.md`).
- `fuse_kernel/`: an AgentX recipe point from an InferenceX lane's point (`daily-recipe --agentx-points`) against a
  stand-in planner, CPU only: `python -m pytest harness/tests/fuse_kernel`.
- `kernel_optimization_book/`: the book's lint refuses citations of this repository, and the book lints clean,
  CPU only: `python -m pytest harness/tests/kernel_optimization_book`. Pre-commit runs the lint itself when a page
  of the book changes.
- `op_census/`: the problems tool on synthetic shape passes of either framework, against an AKLR stand-in, CPU only:
  `python -m pytest harness/tests/op_census`.
- `remote_gpu/`: the remote-gpu CLI against a fake two-node cluster on this machine, no scheduler,
  ssh or GPU: `python -m pytest harness/tests/remote_gpu`.

- `shepherd/`: issue requests, candidate listing, atomic state
  snapshots and crash recovery boundaries, the release's timing, drafting and publishing, the stack upgrade, and what the
  workflows compile to, CPU only: `python -m pytest harness/tests/shepherd`.

`.github/workflows/kernelforge-tests.yaml` runs `forge_task/` and `harness/kernelforge/tests` when either, or
`harness/kernelforge/`, changes. No CI workflow runs the others yet.
