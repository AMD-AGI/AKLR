# gpulock

Fair sharing of the GPUs of a multi-user node.

`gpulock` puts one lock on every GPU and a first-come, first-served queue in front of it. A
single-GPU job goes to the first GPU that is free, unless it names one; a multi-GPU job goes
first. By default every user has one job in the queue at a time, so users take turns. A user
with urgent work can turn on exclusive mode and go first until it is turned off again. It is a
single Python file that needs only the standard library, and it is written for nodes where most
jobs are started by coding agents.

```console
$ gpulock run -n "attention bench r1" -- docker exec -e HIP_VISIBLE_DEVICES my_ctr timeout 900 bash bench.sh
$ gpulock status
node1: 4 GPUs, locks in /var/tmp/gpu-locks
gpu0  HELD  alice pid 4021 since 14:02:10 (3m12s) [fair, placed by gpulock, held 3m12s]: "attention bench r1" docker exec ...
      proc  pid 4127 81.3 GB my_ctr: python3 bench.py
gpu1  HELD  carol pid 3810 since 13:58:40 (6m42s) [fair, held 6m42s]: "unit tests" docker exec ...
      waits dave pid 4501 since 14:04:30 (52s) [fair, behind the multi-GPU job of bob (pid 4490)]: "kernel test" ...
      kept free for the multi-GPU job of bob pid 4490: no other job starts here before it
gpu2  HELD  bob pid 4490 since 14:04:20 (1m02s) [fair, multi-GPU, goes first]: "e2e 2 GPUs" docker exec ...
      kept free for the multi-GPU job of bob pid 4490: no other job starts here before it
gpu3  HELD  erin pid 4100 since 14:01:00 (4m22s) [fair, placed by gpulock, held 4m22s]: "lint + tests" ...
any GPU (gpulock places these jobs on the first GPUs that are free)
      waits alice pid 4520 since 14:05:00 (22s) [fair, any 1 GPU(s)]: "attention bench r2" docker exec ...
```

Here bob's 2-GPU job holds gpu2 and waits for gpu1, where carol's job runs; nothing else
starts on gpu1 or gpu2 in the meantime. alice's next job takes the first GPU that is free.

## Install

```bash
git clone <this repository> ~/.local/share/gpulock
make -C ~/.local/share/gpulock install      # links ~/.local/bin/gpulock; update with `git pull`
```

Requirements: Linux and Python 3.8 or later. Locking and queueing work on any node. Finding the
processes on a GPU (intruder detection, `status`) reads `/sys/class/kfd`, i.e. AMD GPUs.

The repository is also an agent skill: cloned into an agent's skill directory (Claude Code:
`~/.claude/skills/gpu-lock`), [SKILL.md](SKILL.md) tells the agent how to share the GPUs.

All users of a node should run the same version. Users of an older gpulock, or of plain
`flock <lock dir>/gpu<N>.lock <command>`, still exclude everyone else correctly, but the queue
rules below do not apply to them: they queue directly on the lock, also during someone's
exclusive mode, and they do not step back for a multi-GPU job. gpulock 1.x does not see the
jobs that 2.0 places before they are placed.

## Sharing rules

### Which GPU

- **Leave out `-g`, and gpulock picks the GPU.** The job waits in one queue for all GPUs and
  takes the first one that is free: nobody holds it, waits for it, or uses it without the lock
  (a process with VRAM on it). Among free GPUs it takes the one that has been idle longest.
  The jobs of this queue go on in the order in which they joined it.
- The command finds its GPU in `$HIP_VISIBLE_DEVICES`. `docker exec -e HIP_VISIBLE_DEVICES ...`
  (without a value) passes it into a container; gpulock refuses a `docker` command that does
  not, and a command that sets a GPU number of its own (`HIP_VISIBLE_DEVICES=0 ...`).
- **`-g 3` runs the job on GPU 3**, e.g. for measurements that are to be compared on the same
  GPU. Such jobs wait for the lock of their GPU, and they go before the jobs that gpulock places:
  a GPU that someone waits for is not free.
- `-N 2` lets gpulock pick 2 GPUs, `-g 0-3 -N 1` one of GPUs 0-3.

### Multi-GPU jobs go first

A job on several GPUs (`-g 0-3`, `-N 2`) goes before the single-GPU jobs:

- The jobs that run on its GPUs when it comes run to their end. **No other job starts on its
  GPUs from then on**: jobs that wait for one of them step back and keep their place, and the
  jobs that gpulock places go to other GPUs.
- It takes each of its GPUs as it becomes free and starts once it has all of them. Then the
  jobs that waited go on, in their order. `gpulock status` shows the GPUs that are kept free
  for it.
- With `-N`, it takes the first GPUs that become free, and only those are kept free.
- Among multi-GPU jobs, the earlier one goes first. A user has one multi-GPU job in the queue
  at a time (`-q` raises it); the user's own single-GPU jobs do not keep it back.
- Exclusive mode comes before it: the jobs of the user in exclusive mode go before the
  multi-GPU jobs of others, and a multi-GPU job that an exclusive mode holds back keeps no GPU
  free.

### Fair mode (the default)

- The GPU queue is first come, first served.
- Per GPU, a user has **one job in the queue at a time**, running or waiting; and one job in
  the queue for any GPU. Further jobs wait in the user's own **backlog** and join the queue by
  themselves, in the order they were submitted. Nothing fails and no script has to change.
- `gpulock run -q N` (or `$GPULOCK_QUEUE`) lets up to N of the user's jobs be in the queue at
  once. It is meant for jobs that are short, because the other users wait behind all of them.

When several users have work, they take turns. Beyond that gpulock does not limit anyone; it
reminds, with a `REMINDER` line in the job's own output:

- a user who has **more than 3 jobs** in the queue of a GPU;
- the owner of a job that has **held a GPU for 15 minutes**, again every 15 minutes, and once
  more when the run ends. The reminder shows the job's recent CPU use and VRAM, so that the
  owner can tell whether it is stuck, and `gpulock status` flags the job as `LONG HOLD`.
  gpulock never kills a job.

### Exclusive mode

For urgent work, and for series of measurements that must run back to back. Agree with the
other users first, tell gpulock how long you plan to need it, and end it as soon as you are done.

```bash
gpulock exclusive -g 0 -t 1h -n "perf series for the release"   # on
gpulock exclusive --end                                          # off
gpulock exclusive                                                # who is in exclusive mode
```

While it is on for a user:

- The job that is running when it is turned on runs to its end. From then on **the user's jobs
  always go first**, and the user's queue limit does not apply. The user's jobs without `-g`
  run on the GPUs of the mode.
- **Jobs of other users still join the queue and keep their place**, but they do not go on to
  the GPU; a job that was already waiting for the GPU steps back into the queue. Each of them
  says in its output who it waits for and why.
- Whenever the user has had **no job for 5 minutes**, the other users' jobs are let in, one at
  a time. A job of the user that comes in meanwhile runs right after the one on the GPU.
- It **ends** with `gpulock exclusive --end`, by itself after **15 minutes without a job** of
  the user, and after 4 hours in any case. The held jobs then go on in their queue order.
- One user at a time can have it on a GPU.

The planned time (`-t`) is shown to everyone and is not a limit. The user is reminded in the
output of every job: that the mode is on, since when, whether the planned time is over, how
many jobs of others wait, and, after the last queued job, to end it. `gpulock history` lists
who had exclusive mode on, when, and how it ended.

## Commands

| Command | Purpose |
| --- | --- |
| `gpulock run [-g GPUS] [-N N] [-q N] [-n NOTE] -- CMD...` | Queue, wait until the GPUs are free of other processes, run, watch for intruders, release. Exits with the command's exit code |
| `gpulock hold [-g GPUS] [-N N] [-t TIME] [-n NOTE]` | Reserve GPUs for interactive work until Ctrl-C or the time is up (default 2h) |
| `gpulock exclusive [-g GPUS [-t TIME] [-n WHY] \| --end]` | Turn exclusive mode on or off; without options, show who has it on |
| `gpulock status [--json]` | Per GPU: holder, queue, backlog, exclusive mode and processes |
| `gpulock history [--since 24h] [--user NAME]` | Past runs: waits, exit codes, intruders, totals per user, exclusive modes |

`GPUS` is `3`, `0,1`, `0-3` or `all`; the numbers are `HIP_VISIBLE_DEVICES` indices. Without
`-g`, gpulock picks one GPU (`-N`: N GPUs) and sets `HIP_VISIBLE_DEVICES`. `TIME` is `90s`,
`10m`, `1h30m`. `gpulock <command> -h` lists all options.

Good practice:

- Wrap every GPU command, and lock per run rather than per batch, so that others wait for one
  run at most.
- Keep single runs under 15 minutes where you can.
- Put time limits inside the container (`docker exec ctr timeout 900 ...`). Killing the docker
  client on the host leaves the container processes on the GPU.
- A run that ends with `INTRUDERS` shared the GPU with a process that had no lock: do not use
  its timings.

## Updates

Installed as a clone, gpulock keeps itself up to date. Before each `run`, `hold` and
`exclusive` it asks the upstream branch of its clone for new commits (about half a second),
fast-forwards to them, says so, and goes on with the new version:

```console
[gpulock 14:02:10] UPDATED gpulock 1.1.0 -> 1.2.0 (b1aa45d..3c9e2f1, 2 commit(s); latest: ...). This run uses the new version. What changed: git -C ~/.local/share/gpulock log --oneline b1aa45d..3c9e2f1
```

- `GPULOCK_UPDATE=notify` only reports that there is a new version; `GPULOCK_UPDATE=off` does
  not ask.
- A clone with local changes is not touched; gpulock reports the new version instead. A clone
  on a branch without an upstream or ahead of its upstream, a clone that belongs to another
  user, and a plain copy of the file are left alone.
- When the upstream cannot be reached, the job runs as usual, and gpulock does not ask again
  for 10 minutes.

The update runs what is pushed to the upstream branch, so point the clone only at a
repository you trust.

## Node configuration

`<lock dir>/config.json` is optional and applies to every user. It is honoured only when root
or the owner of the lock directory owns it. The defaults:

```json
{
  "queue_warn": 3,
  "hold_warn": "15m",
  "exclusive_grace": "5m",
  "exclusive_idle": "15m",
  "exclusive_max": "4h"
}
```

The lock directory is `$GPULOCK_DIR`, else the node's one shared directory under `/var/tmp`
(`gpu-locks`, or an existing `<name>-gpu-locks`), else a new `/var/tmp/gpu-locks`.

| File | Content |
| --- | --- |
| `gpu<N>.lock` | The `flock(2)` lock of GPU N. The kernel keeps the waiters in arrival order |
| `queue/` | One ticket per job and one file per exclusive mode. Each user writes only their own files |
| `history.jsonl` | A start and an end record of every run and hold |
| `exclusive.jsonl` | When exclusive mode was turned on, and when and why it ended |

## Development

```bash
make check                                    # black, flake8, pytest (no GPU needed, about 1 min)
IMAGE=python:3.12-slim tests/two_users.sh     # two real users, the second one in a container
```
