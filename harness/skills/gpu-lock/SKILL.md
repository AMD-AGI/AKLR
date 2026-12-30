---
name: gpu-lock
description: Use before running anything on a GPU of a shared node (benchmark, unit test, training, profiling, end-to-end run), and to see who holds or waits for a GPU. gpulock queues GPU jobs fairly between users, puts a single-GPU job on the first free GPU, lets multi-GPU jobs go first, detects processes that use a GPU without its lock, reminds you when you queue too much or hold a GPU for too long, and has an exclusive mode for urgent work.
---

# gpu-lock: share the GPUs of a node fairly

The tool is `gpulock` in this directory (one file, Python 3.8+ standard library). Run it on the
host and let it wrap the command that uses the GPU, e.g. `docker exec`.

```bash
gpulock status                    # per GPU: holder, queue, backlog, exclusive mode, processes
gpulock run -n "unit tests" -- docker exec -e HIP_VISIBLE_DEVICES my_ctr timeout 900 bash test.sh
gpulock run -g 3 -n "llama e2e r1" -- docker exec -e HIP_VISIBLE_DEVICES=3 my_ctr timeout 900 bash run.sh
gpulock run -g 0-3 -n "dsv3 4-GPU e2e" -- docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 my_ctr ...
gpulock run -q 3 -n "kernel bench a" -- ...   # up to 3 of your jobs queued at once (short jobs only)
gpulock hold -g 0-3 -t 2h -n "debugging"      # interactive work; Ctrl-C releases
gpulock exclusive                 # who is in exclusive mode (rule 7 before you turn it on)
gpulock history --since 24h       # who ran what, who waited for whom, intruders
```

`run` queues for the GPUs, waits until no other process is on them (exit code 75 if they stay
busy for 30 minutes; nothing ran), runs the command, checks every 5 seconds that nobody else
uses the GPUs, waits for its own processes to leave, and releases. Its exit code is the
command's.

## Rules

1. **Wrap every GPU command in `gpulock run`.** `-n` says what it is; everyone sees it in
   `status`.
   - **Single-GPU job: leave out `-g`.** gpulock puts it on the first GPU that is free and sets
     `HIP_VISIBLE_DEVICES`. The command must take its GPU from there: pass it into a container
     with `docker exec -e HIP_VISIBLE_DEVICES ...` (no value), and never write a GPU number into
     the command. Read the GPU it got from the job's output (`gpulock placed this job on gpuN`).
   - **`-g` only when the GPU matters**: measurements that are compared with each other run on
     the same GPU, or the user named a GPU. Then `-g` must name the GPUs the command really uses.
2. **Lock per run, not per batch.** In a batch script, wrap each run separately, and keep single
   runs under 15 minutes where you can.
3. **Name all GPUs of a multi-GPU job in one `gpulock run`** (`-g 0-3`, or `-N 2` for any two).
   A multi-GPU job goes first: the jobs on its GPUs finish, no other job starts there, and it
   starts as soon as it has all its GPUs. Single-GPU jobs wait behind it, and their output says
   so (`the multi-GPU job of ... goes first`): that is expected, do not work around it.
4. **Put time limits inside the container** (`docker exec ctr timeout 900 ...`). Killing the
   docker client on the host leaves the container processes on the GPU.
5. **Fair mode is the default; do not work around it.** Per GPU, one of your jobs is in the
   queue at a time. More jobs wait in your backlog and join the queue by themselves, in order:
   just submit them, in the background, and tell the user what they wait for
   (`gpulock status`). Do not use plain `flock`. When the user named a GPU, use it (`-g`) rather
   than letting gpulock pick one.
6. **Use `-q N` only for short jobs.** It lets N of your jobs queue at once, and the other users
   wait behind all of them. Stay at 3 or fewer unless the user says otherwise.
7. **Exclusive mode needs the user's word.** It puts your jobs first and holds everyone else's
   back, so the user agrees it with the other users beforehand. Only when the user asks for it:
   `gpulock exclusive -g <gpus> -t <planned time> -n "<why>"`. Run your jobs back to back, and
   turn it off the moment the work is done: `gpulock exclusive --end`. Then tell the user that
   it is off.
8. **If someone else is in exclusive mode, wait.** Your job keeps its place in the queue and
   says who it waits for. Tell the user; do not work around it.
9. **Never kill or reset what is not yours.** If a GPU is busy, wait.
10. **A collision voids the result.** `WARNING ... is on a GPU this run locked` or `INTRUDERS`
    in the output means another process used the GPU during the run: do not use its timings,
    and tell the user the container name and the time.
11. **Tell gpulock which containers are yours** when it cannot see it: with `docker exec -d`, or
    `docker run` without `--name`, add `--own-container <name>`.
12. **Nesting is fine.** A `gpulock run` inside another one that already holds the same GPUs
    does not lock again; asking for more GPUs than the outer one holds is refused.

## Reminders

gpulock does not stop you from queueing a lot or from running long; it reminds you. Lines that
start with `REMINDER` in a job's output are meant for you: read the output of every job, also
of the ones that succeeded, and act on them.

- **`REMINDER you now have N jobs in the queue`**: you queue more than the others can
  reasonably wait behind. Submit fewer at a time.
- **`REMINDER long hold`**: the job has held the GPU for 15 minutes (repeated every 15 minutes,
  and once more when the run ends). Check at once whether it still makes progress: is its log
  growing, are its processes alive and busy? The reminder shows the job's recent CPU use and
  VRAM. If it is stuck, stop it now, including the processes inside the container
  (`docker exec <ctr> pkill -f <command>`), and confirm with `gpulock status` that the GPU is
  released. If it is healthy, let it run, and split such work into shorter runs next time.
  A job you started in the background does not wake you: look at the output of a long job, or
  at `gpulock status` (it flags `LONG HOLD`), from time to time instead of only at its end.
- **`REMINDER you are in exclusive mode`** / **`exclusive mode is still on`**: other users are
  held back for you. If the work is done, run `gpulock exclusive --end` now.

## Origin

A copy of `SKILL.md`, `gpulock` and `README.md` of
[lhzhang333/gpulock](https://github.com/lhzhang333/gpulock) at commit
`189922b404ccff553c1503d59388eff103b5c11c`, without its tests. This section replaces the one on
updates, because a copy does not update itself, and `gpulock` is changed only as this repository's
ruff asks. To update it, copy the files again and change the commit above.

## Stopping a job

Killing only `gpulock run` or the docker client releases the lock at once while the container
processes keep running, and they collide with the next holder. Stop the processes inside the
container, or let the job script clean up its process group on TERM, then check
`gpulock status`.
