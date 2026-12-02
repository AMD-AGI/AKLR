# Pools

Campaign steps run as Primus-SaFE workloads ([worker](worker.md)), and nothing is allocated ahead of
them. A pool is the ledger's bound on that use: a window of `execution.pool_hours` with
`policy.max_parallel_campaigns` slots. A campaign's `gpu` is its slot, an index below that count, and a
slot runs one workload at a time. Each workload takes `execution.safe.resources`, a whole node, and
counts as one node.

## Creating

Save a new pool with `bounds.node_hours` (`execution.pool_hours` times the slots) and its `end` (now plus
`pool_hours`) in one save. It has no allocation operation: its use is its campaigns' workloads.

## Placing campaigns

Admit a campaign only onto a pool with a free slot whose end is after the campaign's deadline; make a
new pool only when no pool can take the next candidate. Never put two campaigns in one slot.

A full cluster leaves a workload `Pending`. It keeps its place: observe it again in later runs and never
delete and resubmit it. The time it waits counts against the campaign's deadline, and SaFE ends it
`execution.safe.queue_minutes` after the step's own time limit.

## Releasing

A pool is released once it has ended, or will get no campaign this run, and no campaign holds a slot.
Its release is confirmed when `safe_job.py status` printed `absent` for every workload its campaigns ever
saved an intent for. A failed `status` observes nothing.

Settle the pool in the save that confirms its release (see [state](state.md#settling)).
