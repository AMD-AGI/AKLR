# Pools

Campaign steps run as Primus-SaFE workloads ([worker](worker.md)), and nothing is allocated ahead of
them. A pool is one node's worth of that use: a window of `execution.pool_hours` whose slots are the
node's cards (`execution.safe.resources.gpu` of them). A campaign's `gpu` is its slot and its card. The
pool's campaigns share its workloads: one `<pool>-worker` runs all of them, each on its own card, and one
`<pool>-validate` validates them, one workload at a time. Each workload takes `execution.safe.resources`,
a whole node, and counts as one node. At most `policy.max_parallel_campaigns` campaigns hold a slot over
all pools.

## Creating

Save a new pool with `bounds.node_hours` (`execution.pool_hours`: one node) and its `end` (now plus
`pool_hours`) in one save. It has no allocation operation: its use is its campaigns' workloads.

## Placing campaigns

Nothing can be sent to a workload once it runs, so a pool takes campaigns only until its worker is
submitted: fill a new pool's cards in the run that makes it, as far as the candidates, the caps and the
budget allow, then submit its worker once. A node with idle cards is waste: make a pool for fewer
campaigns than cards only when no more can be admitted. Admit a campaign only onto a pool whose end is
after the campaign's deadline, and never put two campaigns on one card. A pool whose worker was submitted
gets no further campaign; the next candidates go to a new pool.

A full cluster leaves a workload `Pending`. It keeps its place: observe it again in later runs and never
delete and resubmit it. The time it waits counts against the campaign's deadline, and SaFE ends it
`execution.safe.queue_minutes` after the step's own time limit.

## Releasing

A pool is released once it has ended, or will get no campaign this run, and no campaign holds a slot.
Its release is confirmed when `safe_job.py status` printed `absent` for every workload its campaigns ever
saved an intent for. A failed `status` observes nothing.

Settle the pool in the save that confirms its release (see [state](state.md#settling)).
