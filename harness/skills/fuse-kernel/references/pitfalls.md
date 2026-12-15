# Pitfalls (each happened)

- **An MFMA whose registers the compiler handed on while it may still read them.** MiniMax-M3.1's attention back half
  (FlyDSL 0.5.3 for gfx950) was wrong on a card while its CPU model was right, twice. Its first build (-762 dB, NaNs)
  had VALUs shift the next scales into a `v_mfma_scale_f32_16x16x128_f8f6f4`'s scale registers 1-3 wait states after
  it issued; that was taken for the cause and is not one: Kimi-K3.1's layer_post, validated on a card, writes an address
  over a scale register 1-2 wait states after its MFMA, so the scales are read at issue (the build was more likely
  wrong in its E4M3 lane layout). Its v3 was right at 16 rows and wrong at 8 by head: in each of its four builds wrong
  at 8 rows, and in none of the three right, a bf16 MFMA's result started inside its C (`v[2:5], ..., v[0:3]`) just
  after an online softmax's rescale shifted the accumulator down into that C (`v_pk_mul_f32 v[0:1], v[2:3]` / `v[2:3],
  v[4:5]`): one case, no hardware timing to say why. LLVM keeps one read-after-issue rule for MFMAs, C written no
  sooner than passes - 1 wait states, the writer counted, for VALU, DS and VMEM writers. `fuse_kernel mfma-hazard`
  fails on that rule alone (over K3.1's 2,474 distinct ISAs, aiter's served FP4 MoE and MiniMax-M3.1's table it found
  one, on a branch path of an FP8 x FP4 MoE) and warns on the other two; its hints (a load into A or B the instruction
  after, a result on B, scale or partly on C) are what LLVM schedules every day. Read warnings and hints only against
  a build of the same kernel that is right on a card; validate is what says an op is right.
  c-written is a gate (the forge's keep gate and start, pr-lint, pack-tree: `gate`, the default; `log` an explicit
  option), and it has already caught what validate could not: Kimi-K3's SGLang EP8 A8W4 fused MoE, on main since
  November, skips a 16-row chunk holding no route (an expert's tail block of 1-16 routes) on a branch where a VALU
  writes the next scale into the C of an 8-pass FP8 x FP4 MFMA 4 wait states after it, where LLVM's own rule wants 7:
  LLVM's hazard recognizer walks back across the branch's two predecessors with one visited set and counts only the
  long path. validate takes the branch every trial and passed at 35-38 dB against the 20 dB bound: the rows it
  breaks carry 0.02-0.04% of the output's energy. No daily recipe reaches it (they run TP8 on SGLang, a4w4 on
  vLLM), so it is the first known exception (`mfma_hazard_exceptions.json`): let through and said, with what to do
  before anyone serves SGLang EP8 with A8W4 (a directed stress on one card, or a barrier that keeps the C register
  from being reused). The calibration: Kimi-K3.1's 1,973 ISAs from schemas right on validate read no false positive
  and that one true one; its 501 not measured, aiter's a4w4 two stages and MiniMax-M3.1's 73 read 0. Before it, the
  first reading made scale-written a failure and read 74 over K3.1's 851 FlyDSL schemas, layer_post at 5 and 10 rows
  (15 files) among them, right on validate at 25 / 45 dB. An SQNR bound on the whole tensor passes a few wrong rows;
  the card's bits against the reference, or the SQNR bound, stay the last word, and the gate is one more look.
- **A node's measured copies in a PR branch.** stage-pod and pack-tree lay the measured copies (`speedup`, `accuracy`,
  `microseconds` written by validate) over a node's tree so that the arm serves the new kernels: they are the node's
  alone. Committed to a PR branch they are measured fields written by hand, which only the bot may write: CI's audit,
  run against the PR's base, fails each as `perf_edited`. `fuse_kernel pr-lint` runs that audit with the same base
  (the branch's tree over the commit it left main at) and names the schema before the PR is pushed; take the copies
  out of the branch, never the check.
- **A call the key turns away that validate never makes.** validate, opcheck and the bench draw an op's inputs from
  its own contract; serving hands it what the route passes, and the dispatch key reads more than the shapes: the
  dtype, the rank, the strides the layout states, a 16-byte aligned pointer, no byte of a written tensor shared, a
  scalar inside its interval. Three ops passed validate and served no call. Kimi-K3.1's DCP decode prep on SGLang
  took q_nope as the first 512 of a [T, H, 576] buffer's columns, its heads 576 apart, where `StridedRows` takes rows
  any distance apart and heads dense: 184 served calls, every one out_of_contract. An op reading vLLM 0.35's
  `layer._k_scale` and `_v_scale` held them as (1,), as the bench drew them; vLLM's are 0-dim (`torch.tensor(1.0)`),
  and the graph-mode server served none. A context-parallel op bounded a length at 1 << 18; vLLM 0.35 captures its
  graphs with max_seq_len at max_model_len (1M), and its eager check passed. One cause each time: an argument's form
  taken from the contract, not from what the route hands over, in each mode. Before a card, `fuse_kernel key-check`
  on serving's calls (a capture's, or written from the framework's source, graph and eager), every width.
- **Routes a whole-layer path takes by itself, which no recorder sees.** vLLM 0.35's MiniMax-M3.1 decode glue
  routes its MoE itself at 24-192 rows and never calls `FusedMoERouter.select_experts`, where `serve_trace --routes`
  records: the daily run's hits had no 64 or 128 rows, and every width of the MoE op's contract lay in that gap. A
  path that routes itself is recorded with it made to give way by the framework's own switch (`serve_trace
  --glue-off`), routes only; what the gap cost is under "A served count filled in between two measured widths".
- **A forge's ratio that the validating machine did not give.** MiniMax-M3.1's MoE op at 128 rows: its forge kept a
  kernel at 1.076x the framework's path (104.9 us) on its node; validated on another machine, 1.034x (109 us), under
  the 1.05x a width needs to be served. On the validating card, `opcheck` against the framework's call in turns, two
  whole Williams squares (2.3 minutes): the delivered kernel 1.041x, the forge's own first KEEP 1.043x, a later
  best 1.048x. Not the merge of the widths into one kernel: compiled on the CPU (FlyDSL's compile-only with its
  assembly dumped), the merged and the forge's kernel were the same bytes at that width. The winner's curse took at
  most 0.4% (the KEEP read 1.053 once, 1.046-1.058 over nine more turns). The machine took the rest, and not
  alike: the kernel ran 3.3% slower there and the framework's path the same; the forge moved to a third node read
  its ratio 2.5% higher, against an anchor it had timed once at its start. A KEEP's pairwise gain under 1% did not
  always come back (+0.6% read as +0.15% and -0.6% on the validating card; another's +0.31% came back, ten turns
  of ten). And validate's one reading moved 0.7% against the mean of ten turns. Order candidates by a forge's
  ratio; deliver one by the validating machine's mean.
- **A width validate passed that serving ran beside a side stream.** vLLM 0.35's MiniMax-M3.1 decode runs the
  shared expert's GEMM on a side stream while the routed experts run (vLLM's own comment there: 15-17 us lost at
  96-128 rows). The MoE op validated 1.088x at 64 rows (83 us against vLLM's 90.3), alone on its card; served in the
  milestone's tree, the 8 requests' level (64 rows) read a median ITL of 13.14 ms against 12.62 / 12.57 ms the
  morning's pair gave without it, the off arms within 1% across both, every other level faster. The same tree had
  also put the sparse decode on 64 rows, so two arms of that tree at 8 requests told them apart, each with a
  profiler window: on, against on with the MoE op alone turned off (`AKLR_DISABLE`). The ITL 13.12 against 12.50 ms;
  the MoE segment of a layer 127.4 against 111.2 us; the op itself 110.3 us served, 1.33x its validate time, where
  vLLM's kernel beside the same GEMM ran 94; the sparse decode 9.6 us a call in both. The op's 64-row kernel was the
  forge's tuning for a card to itself, every CU taken. A width the framework runs beside another stream's kernel is
  not taken on validate's or the forge's microseconds, both timed with the GPU to themselves: read its segment in
  serving once (a profiler window of the on arm against that width turned off with `AKLR_DISABLE`) before it is
  served, or time it with `opcheck --beside` (the side stream's work in one graph with the call).
- **A graph that forks and does not overlap.** `opcheck --beside`'s first graph forked the shared GEMM onto a
  second stream and read a segment of about the sum of op, companion and add, 9 us over, where serving overlapped
  44 us of the MoE op's 78 with that GEMM. The kernel tracer was blamed first and was not it; nor were more hardware
  queues, more streams or a high-priority side stream. HIP schedules a small graph's side-stream branch onto the
  launching stream (`DEBUG_HIP_GRAPH_MIN_OVERLAP`), where serving's large decode graph keeps its streams apart; with
  `DEBUG_HIP_GRAPH_MIN_OVERLAP=0` (or `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1`), set before the runtime starts, the
  branch ran on its own stream: the op 102.0 us beside the GEMM against vLLM's 93.1 (served: 112 against 94), the
  segment 0.91x (served 0.88x). A graph that forks and does not overlap: check this before the tracer or the queues.
- **A prefetch the compiler waited for, and a ratio with no start beside it.** MiniMax-M3.1's MoE op with the
  shared expert folded in: its routed gate-up loop issued the next block's loads and then read this block, and
  the compiler put an `s_waitcnt vmcnt(0)` before each read (10 at 128 rows), which waits for the next block's
  loads too. Only the ISA shows it (`22_final_isa.s`, `FLYDSL_DUMP_IR=1`); a `sched_barrier` between the reads
  and the next block's issue takes them out. It returned nothing steady: against the starting kernel in the same
  round, 120 rows -1.4% on validate's clock and -2.1% on a replay, 128 rows +2% and -4.4%, inside the noise
  of two runs of one code (1.5%). The -4.2% first reported at 128 rows was against another candidate, the
  starting kernel having failed to build that round: a ratio counts against the start timed in the same round.
  Twice more since, a `vmcnt(0)` read in the ISA and priced as microseconds to save gave nothing measured: the
  shared expert's tile read, and route A's gate-up structural skeleton at 8 and 16 rows (10 of 12 K tiles behind a
  `vmcnt(0)` at 8 rows, priced at 4-6 us: the next two K tiles' loads issued early, the weights first, the grid
  cut). In one round, 8 rows: the skeleton 33.00 us against the start's 32.15, slower, and a variant that only
  deepened the pipeline 31.59, 1.7% faster; 16 rows: level. At these row counts a wait the ISA shows is not time
  the kernel loses: before a structural change, time the smallest variant that moves the same way (a deeper
  pipeline alone) against the start in one round, and write the skeleton only if it gains.
  What settled it at 8 rows was the counters, not the ISA: the gate-up 21.7 us on the trace against 13.7 us by its
  bytes; occupancy 15%, its waves waiting 62% of their time, the largest stall in ATT's per-instruction totals
  `vmcnt` and then `lgkmcnt`, VMEM issue 1.1%: a small call's memory latency, which a deeper prefetch moved 1.7%.
  Before a structural change for the few microseconds a small row count leaves over its bytes, read rocprofv3's
  counters and ATT on the starting kernel; latency that dominates is the floor that row count explains. (rocprofv3
  1.4.1 with the decoder the skill uses gave ATT's per-instruction totals only, no per-wave timeline files.)
  Too few loads in flight, which one wave's deeper prefetch did not change; the way not tried there raises the loads in
  flight across waves: split-K or a smaller tile, more workgroups resident at once, or fewer VGPRs (106 there) for
  more waves a CU. That is a structural change, the next step for route A's gate-up at 8 rows if it is moved again.
- **A mixed step's idle read on its CPU span.** `fuse_kernel mixed` took a step's kernels by the runtime calls its
  CPU span launched; on a profiled window's eager mixed steps (vLLM 0.35 at c48) that left out the all-reduces another
  stream ran (2 of 244 NCCL kernels, 326 of 3804 kernels) and read the GPU 91% idle. Taken as every kernel within the
  step's GPU annotation (`gpu_user_annotation`, the union of kernel intervals in it), the steps idled 2.5%: RCCL ran
  93% of them, each all-reduce segment (2.0 ms) longer than the compute beside it (1.7 ms), the steps bound by the
  all-reduce, not by launches. A mixed step's idle and its lines' shares are read on its GPU timeline.
- **A prefill candidate priced on a window's share of the wall.** A K3.1 prefill candidate was priced +2.8-3.5% at
  c48 on the profiled window's mixed-step share (60-76%) and measured -1.3%: the daily bench spent 30-36% of its wall
  in those steps. A window holds a stretch of steady load; 1 - the decode share counts the gaps and the queueing in.
  The bench's share is its prompt tokens a second times a step's time a token (MiniMax-M3.1's c48: 3.93 M prompt
  tokens in 110.1 s, 32768-token steps of 345.7 ms on the GPU's timeline: 0.38, the window's 0.50).
  `fuse_kernel mixed --served RESULT` reads it so; c1 and c2's prefills are steps too (one 8192-row step a prompt,
  not split by the dual-batch overlap), not 0. Two windows' mixed steps compared at one size (`--min-tokens`).
- **A profiler driver never run without the profiler.** The driver for those counters flushed the cache with
  `torch.sum(buf, out=<a 0-dim tensor>)`, which torch 2.13 rejects: all 33 profiled passes ran the failing call and
  recorded nothing. Run a driver's cold path once with no profiler before the profiled passes.
- **A host's timeout around `docker exec` that left the task on the cards.** A validate run as `timeout <s> docker
  exec <box> ...` on the host reached its limit: the timeout killed the exec client, and the processes in the
  container went on holding all eight cards for about 10 minutes; the next arm's server failed to start
  (`hipErrorLaunchOutOfResources`) and both arms were thrown away. Put the limit inside the container (`docker exec
  <box> timeout --kill-after=30 <s> <command>`), and have a script that holds a lock trap its exit to kill its own
  processes in the container before it frees the lock. Before the next arm, check that nothing is left (no python in
  the container, every card's memory back to idle); a step that reads an earlier one's product (a report, a measured
  copy) fails where it is missing, never skips it as nothing to do.
- **A row-by-row gate turned off for an op whose ties may swap.** A top-k op (MiniMax-M3.1's indexer over context-
  parallel ranks) failed the forge's bitwise per-row slice gate on rows where two scores tied and the candidate
  ranked them the other way round, and the gate was turned off (`FORGE_SLICE_GATE=0`) to let the loop go on. Off, it
  no longer catches a race: the draft attention's forge had one that only that gate stopped. For such an op compare
  each row's set, with the scores within a tolerance, not its order; set the tolerance by the kernel's own
  accumulation (FP8 MFMA: about 2**-14 of the row's largest score), not by a float32 sum's bound; and before
  delivery run the same inputs several times and compare the sets, a check aimed at races, wherever the gate was
  off.
- **A width's best config alone that ranked last beside the side stream.** MiniMax-M3.1's MoE op at 64 rows: the
  config the forge kept on a card to itself (1.10x vLLM there) read 0.91x on `opcheck --beside`, last of 35 variants,
  where vLLM's own tiles in our kernel read 1.01-1.03x and the best variant 1.02-1.04x over two turns, at the noise.
  A width served beside a side stream is swept on the concurrent clock, never only alone.
- **A forge whose op adds with atomics cannot hold a bitwise race gate.** MiniMax-M3.1's c48 MoE start (its second
  stage adds each route into the output with atomics) gave two runs on the same inputs 1.3e-3 apart, so its forge
  ran with `FORGE_NONDETERMINISTIC=1`, the reason written. Before delivery such an op runs the same inputs several
  times: each run within the contract's bound, and the runs no further apart than the start's own spread, measured on
  the same card and inputs first and kept in the forge's report as the criterion.
- **A shared disk that filled and took its writers with it.** The cluster's NFS filled one night (not by our runs):
  for half an hour a new file there failed with "Disk quota exceeded" while `df` still showed hundreds of GB free.
  A pod's job runner that failed to write its status file exited, and the pod with it; the fillers and the
  utilization samplers writing logs there died on three nodes. A long-lived script writes its logs and products to
  the node's or the pod's own disk and copies only small results to the shared one; a write that fails is logged
  and passed, never a reason to exit or to retry in a loop.
- **A profiler window's close that killed a rank.** vLLM 0.35, Kimi-K3.1-Pro at TP8, `serve_trace.sh` with two
  windows (1 and 48 requests): as the first window stopped and wrote its trace, rank 3's worker printed "Segfault
  encountered" with its stack in rocprofiler-sdk (`pool<signal_t>::release` from `Queue::release_signal` from
  `AsyncSignalHandler`), died, and the engine shut down; the second window never ran. Not memory (a full one is a
  SIGKILL, with no stack); rank 0's first trace was whole. Put the level that matters most in the first window, or
  serve once a level; where a rank's trace is missing, grep its server log for the segfault first.
- **A server rocprofv3 intercepts from its start that never got ready.** On the stack's vLLM 0.35 image (torch
  2.13 on ROCm 10.1), `rocprofv3 --kernel-trace` wrapped around `vllm serve` from the process's start (windows at a
  worker's 840th and 1260th second, as Kimi-K3.1's own image had taken in November) held Kimi-K3.1-Pro at TP8 with
  DCP8 short of ready: its weights loaded in 3 minutes, its KV cache and CPU offload in 5.5, then nothing, EngineCore
  logging "No available shared memory broadcast block found in 60 seconds" each minute while its 8 workers sat in
  the graph capture and warm-up, 15 minutes and stopped, an empty trace. Not the windows (the first opened 8 minutes
  after the stall): rocprofv3 intercepts every queue from the start (each worker: "device-memory ring-buffer
  requested but profiling requires system-memory InterceptQueue"). The same server ready in about 520 s unwrapped.
  On that image trace with `serve_trace.sh`'s torch-profiler windows, opened after the server is ready and warm:
  they record the GPU there (Kimi-K3.1-Pro at one request: 142,600 kernel events of a window's 391,979), unlike
  Kimi-K3.1's own image. Count a trace's kernel events (the whole gzip read) before reading it.
- **A served line that a setup route wrote.** `[aklr op]` and `[aklr plugin]` lines log a point once a process,
  its first call. MiniMax-M3.1's glue setup route warms every width as the server starts, so both glue ops read
  served at 8-256 rows before a decode step ran: the line said the route took the width, not that a decode step
  ran the op's kernel. The evidence is a decode window of `serve_trace --profile 1`, one level a kind of width (8
  rows and 128 here): the op's two Gluon kernels there, `m31_decode_glue_s*` nowhere.
- **A baseline on a path the framework does not take at that row count.** The glue front's baseline ran vLLM's
  stepwise path at every width; vLLM runs its own one-launch FlyDSL kernel at 24-192 rows (decode.WIDTHS). validate
  stored 2.04-3.21x there; against the served path, 1.55-1.91x. As main's fused_moe@1.0 at 16 rows, the stored
  speedup was not serving's. The baseline asks which path the framework takes at the row count and runs it,
  calling under the route's own entry where the route sits on it (`_setup_flydsl`, not `DecodeGlue.setup`).
- **Bits a kernel never writes, read as a race.** MiniMax-M3.1's glue front, stressed on four ranks, read "PASS,
  not bitwise" at every row: no eager call differed, and all 100 graph replays did, in sorted_weights alone and
  only past num_valid ([144:2080] at 8 rows, [1088:3072] at 256), where the kernel writes nothing and the
  replays' outputs held the NaN stress set them to; eager calls reused one buffer and hid it. stress now fills
  each output with two bytes before a graph replay, leaves out of every comparison what keeps both fills, names it
  (`unwritten`), and still wants every written element's bits; a call that differs names where and how many NaN.
  What a kernel leaves unwritten the framework's call has to leave too, or write with the same value: a
  downstream kernel may launch over the whole length. stress fills the framework's call's outputs the same way
  (a buffer it keeps, or torch's allocations in the call) and fails a candidate that leaves what it writes; an
  output allocated where no fill reaches is named unmeasured, for a person to check (aiter's moe_sorting kept both
  prefills past num_valid). A new op with no start whose written bits differ ends STRESS_UNSURE, not STRESS_OK.
  The framework's call is read with the outputs it allocates left to it and after two calls: handed the
  contract's buffers, the glue front's baseline copied vLLM's FlyDSL glue buffers over their whole length, the
  tail of the zeros its first call set up with them, and stress read the tail as written. Only the empty family
  of allocations takes the fill (torch.zeros and torch.full do not).
- **A fused op's later output judged on the reference's own earlier one.** MiniMax-M3.1's all-reduce + RMSNorm +
  router op: its normed output may differ from the reference by one bf16 step, and that step moves the router's
  weights by up to 8e-5; a reference that routed its own normed rows failed a kernel that was right. A reference of
  several steps computes each later output from the kernel's own earlier output (the normed rows the kernel
  returned), and checks each output against its own bound.
- **A library's IPC pool asks for the server's store.** MiniMax-M3.1's two fused all-reduce + RMSNorm ops, carried
  from aiter's gfx950 Gluon into AKLR ops, exchanged their peer buffers through aiter's `IPCBufferPool`, which
  passes the IPC handles through torch.distributed's default store and asserts it is a TCPStore. vLLM's server
  runs one, so the e2e arm served; AKLR's multi-rank bench runs a FileStore, so every workload of validate raised
  (`IPC metadata exchange requires a pure-TCP KV store`) and the report read "accuracy 0/N, none timed", as if
  the kernel were wrong. The kernel allocates its own uncached buffers (aiter's `IPCBuffer`), gathers the handles
  on the group's own gloo group (`all_gather_object`) and opens them (`hipIpcOpenMemHandle`), as AKLR's
  multi-rank kernels do: right in both. `carry --audit` names a source that uses the pool or the default store.
  vLLM 0.35's own custom all-reduce on ROCm takes the same pool: every multi-rank op whose baseline runs on
  vLLM's TP group failed validate as a platform fault until the bench's ranks met on a TCP store on the
  loopback (a core change, made for this and reviewed by the core's owner).
- **A cache fence a wave on uncached peer memory.** A one-launch all-reduce + RMSNorm skeleton whose flag protocol
  wrote its L2 back (`buffer_wbl2 sc0 sc1`) before each wave's flag and invalidated it (`buffer_inv sc0 sc1`) before
  each slot it read took 144 us at 8 rows on four MI355X where vLLM's call took 15; its peer buffers were
  `hipDeviceMallocUncached` memory, whose writes skip L2 and whose reads go to HBM, so both fences fenced nothing a
  launch of 2048 waves needed. Without them (`s_waitcnt vmcnt(0)` and a barrier before the flag, plain reads after
  it), on two cards: 11.0 us against 13.9 at 8 rows. In Triton, `.wt` and `.cv` accesses compile as volatile, each
  waiting on the last: plain stores for the data, the cache bits on the flag alone.
- **A skeleton in a language that cannot say the start's instructions.** MiniMax-M3.1's NVFP4 sparse decode
  (vLLM's FlyDSL kernel) decodes E2M1 and rounds to E4M3 with gfx950's packed FP4 / FP8 conversions in registers;
  its Triton skeleton, right at every level and reading 4.5-5.0x fewer pages on serving's inputs, ran 17.9 us
  against the start's 9.8 at one request (opcheck on serving's inputs): Triton emits none of those conversions, so
  a page cost it several times the start's, and its two launches and merge alone were the start's whole call.
  Before writing a skeleton, list the hardware instructions the start's hot loop uses (its ISA: `cvt_scalef32`,
  `mfma`, buffer and LDS shapes) and write the skeleton where they can be said, the start's own language first.
- **A whole tile masked to -inf in a compiled online softmax.** The FlyDSL skeleton of the same op scored a
  request's distinct blocks for two verify rows a workgroup and masked a block a row had not chosen to -inf, as the
  start masks the keys past a row's position; the math leaves that row's (max, sum, O) as they were, but the
  compiled kernel's max went +inf and every output NaN, while one row a workgroup was right (31-32 dB). Keeping the
  row's state by select for such a block (its max, alpha 1, no weights) was right at every level. A change that
  masks whole tiles keeps the state by select, not through -inf. When outputs are wrong, store each row's
  (max, sum, O) after the loop into a scratch buffer and compare variants (one row attended, every block live, one
  row's blocks only) before reading the ISA: three runs found it.
- **Fewer reads where the call waits on a path.** That skeleton, right at every level, read each page once for two
  verify rows and ran 18.5 us at one request against the start's 9.7 (opcheck on serving's inputs; one row a
  workgroup, the same code, 11.1): at 0.5% of the ceiling the call waits on its slowest workgroup, and sharing
  gave each workgroup two rows' blocks to walk. At 48 requests, 11% of the ceiling, it lost too: 45.6 us, the same
  code reading apart 44.7, the start 40.6 (serving's calls replayed cold). The start never waited on the re-reads:
  with a request's 8 rows all on its first row's blocks (16 distinct a request, not 24.6), it ran 1.00-1.03x its
  served time at 8 to 384 rows. `triage` counts shared reads as structure only where the call is busy (near the
  ceiling, or a workgroup a CU), and before such a skeleton `replay --same-rows INDEX:L` says whether the
  re-reads cost anything: a minute's replay against the skeleton's hours. Sharing a decode across a request's
  rows is bounded the same way: the start with its decode taken out (its K and V bytes moved as they are, timed
  only, on serving's calls replayed cold) ran 17.5 / 19.0 / 30.9 us at 64 / 128 / 384 rows against 20.4 / 23.7 /
  41.9, the decode at most 25% of the call; times the share of rows that would share it, at most 19.5% of the
  call, about 2.4% of a step at 48 requests, and only were the grid's reordering free, which neither skeleton's
  was. Before a skeleton that shares a read or a decode, ablate it on the start and multiply by the share.
- A capture made before `fk_calls` recorded strides (a tree packed with an older harness) holds shapes and dtypes only: key-check takes its tensors contiguous and its verdict line says so. No verdict on strides, offsets or alignment then holds: MiniMax-M3.1's draft attention K and V, split from a [B, H, N, 2*hs] cache (strides [32768, 256, 32768, 1]), were read as dense and turned away. A capture is of the framework's function, not of what the route hands the op: the route's own changes (a 0-dim scale viewed as (1,), a window list made a tuple, a layout named) go in `--set`, else every call reads out of contract. Pack the capture's tree with `pack-tree --harness-ref` at the skill's head.

- **A served count filled in between two measured widths.** MiniMax-M3.1's MoE contract drew its routes from the
  experts a served step reads: 40 at 64 rows and 54 at 128, a chord between the 16 and 336 rows the 12-12 routes run
  measured. That run had no c8 or c16 decode step at all: vLLM's decode glue routes inside itself at 24-192 rows and
  the recorder sits on the router. Serving reads 65 and 82 there. The kernel tuned on the chord read 1.05-1.07x
  against vLLM's path on validate's clock and 0.94-1.02x on serving's routes; validate read 80 us at 128 rows where
  serving took 125, and a cold clock (copies over 8 GiB of addresses) was built and calibrated before a capture of
  serving's own routes settled it. The chord is a lower bound of a concave count: fine for a floor, wrong for a draw.
  Every width a served draw stands for is measured (`fuse_kernel routes --recipe --conc --schema` names the missing
  ones).
- **A gain or a loss the op's own clock cannot see.** Serving's ordering between streams (a side stream's overlap,
  a wait on its join) is no part of an op's timing. MiniMax-M3.1's MoE op at 64 rows runs after the shared expert,
  where vLLM ran the two on two streams at once (the shared GEMM 47 us beside the routed ones, 4.3 us alone): one
  served pair read the step 2.8% shorter, four more (two of each, c8, the delivered tables) within the noise
  (-0.3% and +2.8%): the kernels' 0.1-0.2 ms a step went to the overlap given up, end to end nothing. validate times
  the op alone and reads neither; a change that moves work across a stream's join counts by a served pair.
- **validate's floor flatters and hides.** A short kernel reads about 4.4 us on validate's clock with this branch's
  tracer, though not every one (a `fill_` launch read 2.1 us in round 26: time the one you remove): a removed
  launch reads as up to 4 us saved where serving saves 1.6, and two kernels under the floor cannot be told apart
  ([method.md](method.md), What one launch costs). Judge on both clocks (`opcheck`).
- **A warm single-GPU estimate undershot.** 32 calls back to back with warm caches predicted 0.44 ms a step for
  the quantizer-into-GEMM fusion; serving gained 0.86 ms: between a layer's two calls the caches go cold, and a
  removed kernel takes its cold reads with it. Price by launches, expect more, and measure in serving.
- **A route that never ran.** Routes installed for one framework version do not hook the next
  (`aklr hooks ... outside their version policy`); a route that hooks can still fall back on every call
  (`out_of_contract` for a KV pool above 2 GB; `no_workload` at row counts 40, 56, 80). `served` shows it in one
  screen; read it before and after.
- **Fusing what upstream already fused.** vLLM's monokernel paths and SGLang's newer images fuse whole layers at
  some row counts and flags; a chain taken from an older trace can be gone. Check the image the model is served
  with and the framework's in-flight PRs first.
- **A fusion priced against the model's code, not against what the trace launches.** MiniMax-M3.1's draft layer's
  input norm and MXFP8 quantization read, in the model's Python, as a norm, a residual add and a quantization: a
  fusion priced at 4.5-5 us a layer. vLLM already ran that stretch as two fused launches (`_gemma_fused_add_rmsnorm_kernel`
  and a quantization kernel, 4.9 us together at 7 rows), and the new single launch came out 0.42-0.62x on the card
  (12-14). Before pricing "fold X and Y into one launch", count and name the kernels the served trace shows for that
  stretch: the saving a fusion can claim is the trace's time for the stretch less the new kernel's measured time.
- **A segment's microseconds from another clock do not add up on validate's.** The c48 MoE front was priced at 8.4 us
  saved a layer, from its author's own bench of the unit. On `validate`'s clock the unit's first launch took 17.3 us,
  against the 8.27 the author's bench gave. With its route launch the front came to about 19.9 us, against vLLM's
  26.9 us for the same stretch: a saving of about 7 us. `validate` flushes L2 and the MALL before every call, and the
  unit's 8 m-tiles each read the router weights again. A short kernel's floor on that clock is also lower than
  assumed (vLLM's SwiGLU+quant is 2.5 us, not 4). Price a candidate on the clock it is judged on. Before pricing, read
  each segment on that same clock: `opcheck` with the per-kernel times (the `KT` lines).
- **A server slow to load on a pod is not always the page cache.** serve_trace's warm.py line says how much of the
  weights the cache holds; at 99% the slowness is elsewhere. On a SaFE pod (128 cores) with two or three servers
  loading at once, MiniMax-M3.1's shards took 25-47 s each and its weights 1378 s; the same server alone was ready
  in 716 s (12-14). Stagger the loads of a pod's servers, or serve on a node. serve_trace drops the cache
  only below 200 GiB of the host's free memory or where the recipe pins a CPU KV cache, and neither held.
- **Two trees' jobs at once on a pod on stack.json's AITER.** With the recipe's `"aiter": "stack"`, gpu_task's box
  installs the tree's AKLR into the pod's one Python (install_aklr.sh), not by PYTHONPATH as on the image's AITER:
  a second tree's box installed beside a running task swaps the AKLR that task serves for its own (two trees' served
  checks queued on one SaFE pod, MiniMax-M3.1, 12-14). gpu_task now refuses a box of another tree while a task of the
  installed one runs, and a task whose box's tree was replaced since; submit a pod's jobs of different trees one after
  another, or give each tree a node.
- **A fused path the image ships and the recipe refuses.** MiniMax-M3.1-Flash's survey priced its c1 / c2 light
  kernels (21% of the step) and its MoE segment kernel by kernel, and a skeleton was about to be written for them,
  while its own vLLM 0.35 image held a launch for each sparse layer's whole FFN at 1-16 rows (`--monokernel`, the
  attention all-reduce to the MoE all-reduce): the daily recipe never enters it, as upstream refuses its NVFP4 KV,
  DSpark drafts and DBO, none of which that launch reads, so no trace showed it. `fuse_kernel upstream` (and
  `survey.sh --framework-src`) lists such paths and their refusals; read them before pricing what they cover.
  Listed is not worth it: that launch, measured with the recipe relaxed until upstream took it (no drafts, an FP8
  KV and indexer cache, the shared experts requantized and fused, both arms; the flag alone between them), read
  8 rows -2.1% and 16 rows +0.7% against the stock path, whose own fused MoE already held the shared expert. It
  was also written for MiniMax-M3's layers (sparse attention from layer 3 on, BF16 attention projections): two
  of its checks refuse M3.1-Flash outright. Measure upstream's own pair before carrying ([whole_layer.md](whole_layer.md), step 1).
- **A framework path that falls back for want of a library op.** vLLM 0.35's MiniMax-M3.1 decode glue takes a MoE
  layer's whole front (the all-reduce to the expert sort) at 1-256 rows with aiter's fused all-reduce + RMSNorm +
  MoE route, and folds the all-reduce after the experts with the next layer's norm and MXFP8 quant; the image's aiter
  had neither op, so the glue took its own kernel at 24-192 rows and one and two requests (8 and 16 rows) ran the
  stock chain, 21% of their step in light kernels. The two ops from aiter's main, loaded from an overlay on one arm
  only (the image's package untouched), read +9.6% decode rate at 8 and 16 rows on the daily recipe. Grep the
  served model's package for the library imports it guards (`except ImportError`, an import inside a method) and
  read its log for "unavailable"; carried into AKLR, such an op routes where the framework calls it, never on the
  library's function (`scaffold --hook-only --caller`).
- **validate called a slower kernel faster** (a one-launch kernel at 4 rows: [method.md](method.md), What a
  hand-off costs). Listed for that row it would have passed validation and slowed serving by a microsecond a layer.
- **The last finisher is not free.** The fold runs on one CU: against a spin fold it lost 15.6% at 128 rows and
  22% at 256; against a separate fold launch it lost at 128 rows on the wall clock while winning on validate's.
  List a fused kernel only for the rows where `opcheck` shows it winning on both clocks.
- **Redoing work in every workgroup is not always cheap.** A routing sort repeated by every workgroup lost on a
  wide grid; quantizing every row of a block lost until only live rows were quantized.
- **A profiler window stalls the server.** Exporting a trace window blocks serving for 10-20 s; client results
  of a run with windows are comparable only with another run with the same windows. Median ITL survives it,
  the mean does not.
- **Kernel names lie about kinds.** `_project_async` is a GEMM; a name with `reduce` may be a cross-rank
  collective. The tier A number from `chains` needs a catalogue written from source for the chains that matter.
- **The tracer has to be loaded first.** `census` and `opcheck` import `aklr.core.utils.testing` before the
  process's first kernel; otherwise the replays of a graph cannot be attributed.
- **Served in the census is not served in serving.** The census runs a kernel at workloads its file records as
  served. A row count the file marks `not_qualified`, an op whose aiter function has no route (kernels without a
  selector), an aiter build without the plugin interface (`aklr: this aiter has no plugin interface` in the log: a
  recipe that serves on the image's own aiter), a route outside its version policy: none of these shows in the
  census. Only `served` on the run's log does.
- **A baseline can hang the census.** Two MoE baselines spun on the CPU for ten minutes with an idle GPU under the
  tracer at 2 and 4 rows; the census has no watchdog. Split it (`census --shard I/N`, every Nth schema), give each
  shard its own lock's time limit (`gpu_task.sh run --minutes`), and rerun without the file that hung.
- **A prefill-sized workload under the replay clock.** A workload with a small first axis can still be 8K tokens:
  32 calls a graph, a thousand replays of it take tens of minutes. The replay timing keeps to a time budget; a
  census filter has to read the row axis, not the smallest axis.
- **The candidate that was not measured.** A check that builds the candidate from a copy of the incumbent's
  schema got the incumbent's kernel back from the builder's cache (the copy kept the cached content hash) and
  reported it as the candidate, right and no faster. `opcheck` re-hashes now; in any harness of your own, see
  that the candidate's row lists the candidate's kernel names.
- **The launch share is not the gain.** GLM-5.2's MXFP4 MoE in one launch returned 1-2% where its launches were
  38-42% of its replay time: they were stages ([method.md](method.md), What a stage boundary costs; Pricing).
- **A row nobody listed** (GLM-5.2's MXFP4 MoE: [coverage.md](coverage.md)). Run the scenario's committed kernels
  at unlisted rows (`opcheck --also`) before writing a kernel, and before pricing any fusion for that op.
- **A margin inside the spread.** Two kernels 0.1-0.3 us apart with 0.3 us between readings: `opcheck --repeat`.
  And compare a tool's numbers with its own only: `opcheck`'s replay clock read one kernel up to 1 us below a
  hand-written 32-call replay loop.
- **A disturbed run.** With another load on the GPU a 4-row incumbent read 64.6 us on validate against 24.2
  stored, and the candidate's replay doubled. `opcheck` flags a row whose incumbent is a quarter off its stored
  time; drop such a run.
- **A profiler that paces the step it measures.** Kimi-K3 on vLLM read as "the host limits vLLM"; it was the
  tracer, an open window making the runtime submit the graph node by node, and on a bare node the host's page
  migration under the server's pinned KV ([ledger.md](ledger.md), First, has both). `pace`
  shows the pattern; a run without windows decides.
- **Ranking a segment by its launches.** A KDA verify chain priced at 1.5% by its launches returned 8%: its heavy
  kernel was 8x its floor ([ledger.md](ledger.md), Three sources). Price heavy kernels before ranking.
- **A kernel's time on a second stream is not its floor.** A framework that overlaps two branches on two streams
  (vLLM's shared expert beside the router) shows both branches' kernels longer than they are alone: a 4 MB router
  GEMM read 19 us. Do not price such a kernel from the trace; time it alone.
- **A stretch off the critical path.** A fresh agent, given only this skill (2026-12-04), fused Kimi-K3.1's shared
  experts on vLLM (gate_up, SiTU and down: 3 launches to 2, right at 46 row counts, served at 15-125 rows on all 8
  ranks). It priced them at 2.5-2.9% of the step from another session's rocprofv3 trace of an earlier build, in
  which every graph node sat on one queue. End to end: +0.2%, decode steps unchanged (21.065 against 21.088 ms at
  40 rows). In the build it served, the shared experts run on a second stream beside the 90-110 us routed-experts
  kernel; a trace of that build showed them in parallel, and moving them to the main stream slowed the step by
  only 0.16-0.43 ms. Read the stream in the source and trace the build being served before pricing.
- **A segment named after a shared kernel.** A router GEMV that the sparse indexer also calls put every index
  layer's attention segment in the MoE's row of the ledger. Name a segment by kernels only it launches
  (the catalogue's `"segments"` table).
- **A disturbed micro-benchmark.** A stream join inside a graph read 85-110 us with a filler on the same GPU and
  3 us alone. Another process on the GPU makes every queue switch wait for its kernels.
- **Variants that were one binary.** FlyDSL keys a compiled kernel on the scalars, strings and tuples its closure
  holds, not on lists or dicts: four variants that differed in a list of stages timed alike to 0.01 us, because
  they were the first one compiled. Pass a structure as a tuple, and distrust variants that agree to the digit.
- **A counter in a small kernel** costs 3.0 us a launch: take the launch tag from the dispatch id
  ([method.md](method.md), A chain of GEMMs that pays).
- **An entry point with a knob.** audit's SA4 wants a schema's `run` to take exactly the contract's keyword-only
  parameters: a tuning switch on it fails the schema. Keep switches on an inner function.
- **A contract written from a function's branches, not from the checkpoint's layers.** sglang's
  `rocm_absorb_v_bmm` has a branch that hands a block-fp8 o_proj fp8 codes and scales. GLM-5.2's FP8 checkpoint
  never takes it: sglang 0.5.23 keeps a block-fp8 linear's scales in `weight_scale_inv`, the branch tests
  `weight_scale`, so o_proj gets the bf16 row and quantizes it inside its own linear. A contract, a baseline and
  a kernel were written for the pair of codes before the loader was read. Before a contract, read what the
  loader leaves on the layer (its attributes after `process_weights_after_loading`) and follow that through
  every early branch of the functions on the path.
- **A reference that divides on the GPU.** `x.abs().amax(-1) / 448.0` on a GPU tensor is a product with a rounded
  reciprocal: the scale comes out one ulp from IEEE's in about one row in thirty, and every code of that row that
  lands on a rounding tie moves (a row whose largest value is 3.25 has ties at every multiple of it by k/16). A
  kernel that matched sglang's quantizer and the CPU bit for bit read 37 dB on those rows against a reference
  computed on the GPU, and validate failed 2 of 28 workloads at 42-44 dB. A reference's divisions that feed a
  rounding go through float64 (`(amax.double() / 448.0).float()`), which is IEEE's float32 quotient on any
  device; a unit check computes the quantizer on the CPU.
- **Rows read one after another.** A GEMV workgroup that quantizes its rows in a loop of load, reduce through
  LDS, quantize pays each row's load latency and two barriers in turn: 0.55 us a row (7.4 us at 1 row, 9.4 at 4,
  11.6 at 8, on a 34 MB weight). Issuing the rows' loads together and exchanging all their maxima through LDS at
  once took 4 rows to 8.1 us; holding 8 rows' words in registers at once slowed the waves again (10.6 at 8 rows),
  batches of 4 did not (9.8).
- **A row left for a caller that was not the only one.** DeepSeek-V4.1's tail route left `wo_a`'s row unwritten for
  `MQALayer._project_wo_b`, "the function's one caller's next statement". The DSpark draft model's attention
  (`deepseek_v4_dspark.py`) calls the same module function and hands the row straight to its own `wo_b`: the
  served model failed at its first graph capture, in the arm that had no measured file at all (a route that
  leaves rows does so before any op is asked). Before a route leaves anything unwritten: grep every caller of
  the target across the model files, the draft model's included, and tie the route to the caller it was read
  on (here a context the route around `MQALayer.forward` sets; outside it the function is the framework's).
  And serve the model once with the routes installed before validating anything else on it.
- **A route target that is bound only on some machines.** Two routes targeted functions through the modules that
  import them (`deepseek_v4_fused_mhc.post_attention_norm`, `deepseek_v2_hip_moe.rocm_dsv3_router_split_k`),
  which import them only on gfx950 with aiter on. AKLR resolves every target at start and treats a name missing
  from a module it can import as a renamed target: a server on another GPU, or without `SGLANG_USE_AITER`,
  would have ended at start, for any model. Target the function where it is defined; sglang's registry carries
  the patch to every module that imported it (check: import both modules, apply the hooks, compare the
  bindings before and after).
- **A baseline with a launch the framework does not make.** A clone of the input inside the baseline's timed
  call made a fused op read 2.07-2.52x where it is 1.41-1.84x. Count the baseline's launches against the
  framework's own call path before believing a ratio.
- **Timing a build with a stage missing.** A diagnostic variant that leaves out a producer stage does not get
  faster: its consumers wait the full poll bound at every launch. Take a stage out by having it publish zeros,
  never by removing it.
- **A Triton kernel run from a string.** A committed Triton kernel's source taken out of its schema file and
  `exec`'d fails at its first launch (`No function definition found`): Triton reads the source back. Write it to
  a file and import it.
- **Workloads at row counts only one kind of graph runs.** Read the recipe first. main's daily Kimi-K3 vLLM recipe
  (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`) runs FULL_DECODE_ONLY: its startup logs `Cudagraph mode FULL_AND_PIECEWISE
  requires piecewise capture, but the loaded model provides neither a compiled submodule nor breakable CUDA graphs.
  Overriding to FULL_DECODE_ONLY`, and its graphs' rows are requests x tokens a request (5 n), unpadded. A recipe that
  keeps PIECEWISE also captures at `cudagraph_capture_sizes` (2, 4, ... 480: even): an op whose schemas listed the
  even counts only served at 2 and more requests and never at one (5 rows), and its "serves: first at 6 rows" log
  line came from the PIECEWISE capture; list both there. Eager prefill and mixed steps call an op at other rows
  still; the step log's scheduled tokens are the graphs' rows.
- **A schema whose point lists the scalars' dtypes.** `OpContract.narrow` rejects a point whose `dtypes` name the
  scalar inputs (`beta`, `routed_scaling_factor`) as "outside the domain": a point's dtypes are the tensors'; the
  scalars' values go into every workload's `scalars`.
- **A consumer that changes at a row count.** sglang 0.5.23's DeepSeek-V4.1 router is a split-K GEMV whose fp32
  partials a fused gate sums up to `gate.rocm_router_max_tokens` (64) rows, and `MoEGate.forward`'s bf16 GEMM past
  them. An op fused onto the router must write what the consumer at those rows takes: one op whose output is the
  partials up to 64 rows, another whose output is the bf16 logits past them, both behind one route on the
  producer (two `around` routes on one target chain and warn). Read the consumer's branch at every row count the
  schemas list before writing the contract.
- **A stale schema file in a copied tree.** A tree copied over an older copy keeps the older copy's schema files
  (rsync without `--delete`): validate then times those too, and an arm's measured overlay can carry them. Delete
  what the commit deleted.
- **A MoE timed on the contract's routing** (DeepSeek-V4.1, whose recipe puts the shared expert in every row with
  `--enforce-shared-experts-fusion`: [coverage.md](coverage.md) and SKILL.md, step 8). Read the served log's `point=` lines, not only per-contract row counts: a model's MoE and its draft's are
  different points of one contract.
- **Two cold weight streams and three hand-offs at ~100 rows.** DeepSeek-V4.1's attention front at 96 rows (wqkv_a 10
  MB fp8, RMSNorm + fp8 quant, wq_b 10 MB) lost to sglang's three launches (16.5 us) as one launch (18.8 us) and as
  two (19.3 us). Cold weights arrived at about 10 KB/us per CU here (method.md, What work costs inside one launch),
  so each GEMM needs ~4 us for its weights and sglang's GEMMs already sit there; the fused form needs a split-K
  reduce, a row-wide sum of squares and a codes hand-off between workgroups at 1.2-2.4 us each. Retried at 54-96 rows
  as two launches, one launch and one launch with a unit finish, the best read 0.87-0.91x at 72-96 rows. Before
  fusing a GEMM-norm-GEMM chain past ~50 rows, add the hand-offs' latency to the weights' arrival time and compare
  with the incumbent's launches.
- **One bad record in a profiler window.** A Qwen3.8-Next trace showed a bf16 GEMM family at 31% of the step (61
  calls at 97 us): one window held a single router GEMM recorded as 6.9 s, which, averaged over that window's steps
  and the other windows, added 14.7 ms to every step (the family is 8% without it). Read the per-window step times
  before ranking families; drop a window whose step time is far from the others, or take each family's median, not
  its mean.
- **A FlyDSL launch outside the graph.** A harness took a FlyDSL kernel's stream before the graph capture: the launch
  stayed outside the captured graph and its replay read 0.5 us for a GEMM that takes 4. Take the stream when the
  kernel is called.
- **Contract helpers with narrow shapes.** `StridedRows` reads its row stride from `T.shape[2]` and takes 3-D tensors
  only (a 2-D input forms no point on the fast key); a registered contract's presence attribute must allow both its
  values (an op that supports one bound only drops the attribute).
- **A contract axis only in a derived axis.** Kimi-K3.1's DFlash draft MLP op passed validate (1.16-1.53x at eight
  row counts) and served no call: every rank logged one `result=fallback reason=out_of_contract` and no `served`.
  The contract's `inter_size` appeared in no input's shape, only in the derived `gate_up_rows = 2 * inter_size`;
  the dispatcher does not solve a derived axis back, and the route passed no `out`, so the call formed no key.
  validate allocates its own output and never sees it. Write every axis an input's shape can give, or have the
  route pass `out`, and check the served lines (step 10) before an A/B: the DFlash op's first arm counted for
  nothing.
- **A wait-free fold that was right and slower.** Kimi-K3's split-K GEMMs had their polling fold swapped for the
  last finisher's, with a launch tag (12-06): right under every stress (1-64 CUs, the latest arrival rotated, stale
  tags, preemption), and 2-26% slower, up to 73% for a 16-way split (n1280), most for reducer kernels with many
  slices (n8448, 7 slices, 10-26%); 83 of 141 workloads fell under 1.05 and two files lost every workload. The
  polling fold ran its reduction beside producers still storing, or spread it over the slices (the book's E41:
  7-10%); the last finisher folds the others serially after its own main loop, on the critical path's tail. Pick
  the tile shape and the split anew with the fold, not the synchronization alone, and time the new fold before it
  replaces a waiting one.
- **One IR dump for two kernels.** `FLYDSL_DUMP_IR=1` names its files by the kernel's name, and builds of one
  source share it (`gemm_0`): dumping two variants in one process left the last one only (round 26). Dump each
  variant in a process of its own before reading counts off the ISA.
- **A faster front that lost the op.** Kimi-K3's SGLang MoE front at 64 rows ran 6.6 us faster split along K, but
  the split moved the shared experts' 11 MB down projection out of the router launch, where it ran beside the
  routing and cost nothing, into a launch of its own, bound by its bytes: +2.6-4.8 us, and the op lost on every clock
  (round 24, 12-06). At 128 rows the same front won (36.4 -> 24.4 us; the op 302.9 -> 293.4 cold). Price what a
  change moves out of its hiding place, and time the whole op, not the kernel you rewrote.
- **validate's first file reads low.** An unchanged copy of Kimi-K3's SGLang MoE op, timed as a candidate against
  itself, read 0.997 when it was the run's first file and 1.010 when it was second (round 24, 12-06): the first
  file's first trial runs about 9 us slow. The round's candidate read 1.040-1.041 first and 1.053-1.056 after a
  warm-up file, on either side of the 1.05 entry threshold. A new file counts as over 1.05 only when both readings are:
  measured alone (first in its run) and measured after a warm-up file (a copy of a costlier committed file of the op,
  saved as a new file: validate times only files new or changed against `--base`, so a committed file left as it is
  is not run, and both readings are the "alone" one; [tools.md](tools.md), validate); report both for a
  ratio of 1.03-1.07, and the self-copy's ratio as the ruler's offset. A repro (12-06) found the first file's first
  trial 3-4% slow on one side, the candidate's or the incumbent's (30 us and 300 us ops alike: a fraction, not a
  fixed time), so that file's ratio moves 1-1.6% either way; and the 300 us MoE op's self-copy read 0.989-1.009 in
  any position: on it the ruler cannot tell 1% apart. For a provider op under `--base` the opponent is the
  framework's baseline, not the incumbent: a self-copy reads its own speedup. Compare its microseconds with the
  ones CI stored, not its speedup: the baseline itself drifts, and a self-copy's speedup moved 0.97-1.09 while its
  microseconds stayed within -1.3 / +0.9% (round 27; round 26: within +0.9 / -1.7%). No first-file penalty showed
  at 20-40 us (rounds 26, 27: under 0.5%).
  validate times its files most expensive first (workloads x input bytes), not in the order they are given:
  "alone" is the file in a run of its own, and "after a warm-up" needs a warm-up file that costs more, copied as a
  new file (round 27 used another committed file of the op with twice the workloads).
- **A bench that bypassed the builder.** A FlyDSL kernel timed by importing its `kernel.py` as a plain package ran
  30-55 ms a call: without an explicit compiled function, FlyDSL 0.5 traces the whole kernel again in Python on
  every call. AKLR's builder installs a cache for schemas it loads, so served ops trace once. Load a candidate
  through the builder (`opcheck`, validate, or the builder's own loader), the path serving takes, in every
  single-card bench; a graph replay hides the cost, an eager call pays it.
- **A launch worth keeping.** Kimi-K3's SGLang MoE at 128 rows spends 4.6 us on `_build_jobs`, which writes the
  grouped GEMMs a compact job table in expert order. Nine ways of doing without it (round 25: atomics into
  per-expert slots, job = expert number, a lookup at each workgroup's start) all cost more than the launch, and the
  best was 1% slower than with it. Before removing a launch, price what it hands the next stages (order, density),
  not only its own time.
- **Per-kernel times differ between arms.** One file put in two arms of one comparison read 3-5 us apart per kernel
  (round 25). Compare per-kernel splits only within an arm or against a self-copy arm; for a margin of 1% or less,
  run one validate over [a self-copy, A, B].
- **A core dump in the checkout.** A GPU fault under a lock left a 17 GB core in the tree twice (round 25), and a
  scratch tree's `git add -A` once packed three of them (53 GB on NFS, 12-03). Start every GPU task with
  `ulimit -c 0` and `HSA_COREDUMP_PATTERN=/dev/null`, and look before `git add -A`.
- **A served check counting a size served in a graph's capture from the trace's lines alone.** AKLR_TRACE prints an
  `[aklr op]` line once a process: a size the load's eager profile run served already prints nothing more when its
  graph is captured, and the capture's window counts it 0 (K3.1's MoE prefill at 10240 rows judged FAIL,
  12-15). A size served at load wants direct evidence of the replay: one step padded to that size, and a profile
  trace of it (rocprofv3 or the engine's) showing the op's kernel by the name `census` gives it; the log's lines are
  corroboration, and `census --served` is not that evidence (it picks the scenarios from the log and times the kernels
  alone on a card). And a GEMM sharded inside an op is not the op's rows: vLLM 0.35's K3.1 at 8192 rows or more
  computes the routed down-proj's GEMM on ceil(T/8) rows a rank and all-gathers, so a log's m=1280 is the GEMM's
  shard, not a MoE taking another path.
- **A forge searched from a start slower than serving.** The 384-row mxfp8_linear forge (MiniMax-M3.1, 12-15) carried
  AITER's FlyDSL GEMM with the 384-row tile configuration for 256, 384 and 512 rows, where AITER picks a configuration
  a row count from its tuned table: the start read 0.925x serving at the forge's prepare, nobody read it before the
  search, and two rounds only caught it up. Carry a start with the table it is chosen from; the forge's prepare now
  reads each case against serving and holds a LOW start (`FORGE_START_MIN`, `FORGE_START_ALLOW`).

