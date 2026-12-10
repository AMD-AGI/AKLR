# Tests

This directory is reserved for tests of the AKLR skills, the scripts in
`harness/scripts/`, automation pack helpers, and the end-to-end kernel lifecycle.

- `forge_task/`: the forge_task tool against a AKLR stand-in, CPU only:
  `python -m pytest harness/tests/forge_task`.
- `kernel_optimization_book/`: the book's lint refuses citations of this repository, and the book lints clean,
  CPU only: `python -m pytest harness/tests/kernel_optimization_book`. Pre-commit runs the lint itself when a page
  of the book changes.
- `remote_gpu/`: the remote-gpu CLI against a fake two-node cluster on this machine, no scheduler,
  ssh or GPU: `python -m pytest harness/tests/remote_gpu`.

- `shepherd/`: issue requests, candidate listing, atomic state
  snapshots and crash recovery boundaries, the release's calendar, drafting and publishing, the stack upgrade, and what the
  workflows compile to, CPU only: `python -m pytest harness/tests/shepherd`.

No CI workflow runs these tests yet.
