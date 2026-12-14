# Before fusing: is the op served, and by its best kernel?

Not fusion, and settled before any fusion is priced: a row that falls back to the baseline, or runs a slower
committed kernel than it could, hides what a fused kernel would be compared with. The dispatcher serves a row only
through a kernel file that lists it and, among files that list it, the one with the highest stored speedup: a
kernel is never tried where nobody listed it.

## The audit

In the framework image, per scenario the model serves (the op directories `served` names):

    python3 -m fuse_kernel opcheck --schema <any kernel file of the scenario> --also all --rows 1-48 --json r.jsonl
    python3 -m fuse_kernel listing r*.jsonl
    python3 -m fuse_kernel relist r*.jsonl --root <checkout> [--apply]

`opcheck --also all` runs every committed kernel of the scenario, in every language the image can build, at every
row, against the baseline; `listing` prints the rows nothing is listed for where a committed kernel is right and
1.05 times the baseline, and the rows whose listed kernel another committed kernel beats in a replay; `relist`
writes the change (no GPU). On AKLR main (213 scenarios, 6858 scenario-rows) the audit found 2885 unlisted rows a
committed kernel could serve and 128 rows whose listed kernel was not the fastest.

## What it found, and how it is priced

A row count nothing is listed for (`no_workload` in `served`, or a gap in the scenario's workload lists) is priced
by running the scenario's committed kernels there: `opcheck --schema <one> --also <the others> --rows <the gaps>`.
GLM-5.2's MXFP4 MoE fell back to the baseline at 3, 5, 7, 9-11 and 13-15 rows; the 3-launch kernel listed at 6, 8,
16 and 18 rows is right at all nine and 1.16-1.75 times the baseline on validate's clock, 13-19 us a call in a
replay: 1.0-1.4 ms a step, 15-20% of it, for a longer workload list and no new kernel. The daily runs
(concurrency 1, 2, 8, 16, 48) hardly serve those rows, which is why nothing showed it. survey's across table lists such fallbacks after the gaps: Kimi-K3's MoE lists no kernel at 384 rows, and at 48 requests the framework's MoE took 35% of SGLang's step and 38% of vLLM's. No fusion candidate of that
model returns as much: look for gaps first.

The same run tells whether the listed kernel is the fastest committed one (the dispatcher serves, per row, the
file with the highest stored speedup among those that list it; a kernel never listed at a row is never compared
there). GLM-5.2's FP8 MoE, five readings in turn, validate / replay us: at 2 rows the listed kernel 27.55 / 21.31
against 24.76 / 18.58 for the kernel listed only at 1 row; at 8 rows 63.21 / 51.43 against 55.43 / 44.95 for the
same kernel; at 16 rows 105.77 / 100.31 against 93.52 / 91.35 for the kernel listed from 22 rows. That is 2.7,
6.5 and 9.0 us a call, 0.2-0.7 ms a step at three row counts the daily runs do serve. A kernel is worth listing
at every row where it is right and 1.05 times the baseline; CI's measurement then picks the fastest.

A stored speedup holds at the axes it was measured at, not only the row axis. Kimi-K3's SGLang MLA verify at
8K/1K (about 1,100 keys a request on a rank) is served at batch 3, 5, 6, 7 and 10 by a file measured at 12,500
keys, where it read 1.1-1.75 times the baseline; at the served keys it ran 31.4-44.8 us against 31.0-41.9 for the
file listed at 8K/1K's keys (round 27). Price a listing at the served point's other axes (keys, lengths, slots),
read from the served lines.

A kernel whose time follows its inputs' values is not listed from a contract-input audit (`relist` refuses it, and takes one timed on serving's own inputs, `opcheck --inputs`): MoE, top-k,
routing, sparse indices. A committed DeepSeek-V4.1-Flash MoE kernel listed at 48 rows read 1.14-1.18x on the contract's uniform routing
and made the served decode step 15% slower (a new kernel's first schema, the same way, 8%: SKILL.md step 8) (a request's verify tokens share most experts: the baseline served at
about 82 us against 204 on the contract's inputs). Prove such a row in a served arm first (12-07, from-zero test 2). Or time it on serving's own inputs: `serve_trace.sh --capture
"<contract regex>;<calls a point>;<dir>"` serves once without graphs and saves the op's calls (its routing, its
lengths), and `opcheck --inputs <dir>` times every contender on them. Qwen3.8-Flash-Next's MoE at 32 rows
(12-07): the baseline 144.5 us on the contract's inputs, 89.5 on the captured ones; the AKLR kernel 105.5 and
61.2 (1.37x and 1.46x): served routing reads far fewer experts, and the times, not only the ratio, move.

A provider op's baseline is aiter's own path, which need not be what serving falls back to: GLM-5.2's o_proj
(gemm_n6144_k2048) fell back to aiter's Triton `_gemm_a16_w16_kernel` in serving, while opcheck's baseline ran
aiter's hgemm. Before listing a provider row, run `opcheck --served-trace <a served trace>`: it says when the
baseline runs none of the kernels serving does, and the ratio is then not serving's.

Adding rows is a new file, not an edit: a file's workloads are all measured or none, only CI's bot writes a
measurement, and a file's name hashes its workloads, so an edited file would lose its measurements and unlist its
rows until the bot has run. `relist --apply` writes, per kernel, a file with the same kernel and only the new rows
(the way the committed scenarios already hold one kernel in several files); a row goes to a kernel when it is
1.08 times the baseline on validate's clock (unlisted) or 5% under the listed kernel in a replay and 3% on
validate's clock, and kernels within 2% of each other count as one.

A kernel run at a row it was not written for can be wrong, raise, spin, or fault the GPU and take the process
with it (a 0.5 GB `gpucore` file lands in the working directory): the audit writes its records row by row, and a
batch of audits needs a time limit per job, a scratch working directory and its own kernel cache per process.

## Running many audits

A workload that varies more than the row axis keeps the listing file's own point (a row with only the row axis
changed can be outside the contract: it is left out). A kernel that faults at a row it was not written for can
leave its process spinning on the CPU: a batch needs a time limit, a stall limit on the job's output (`opcheck`
prints a line per contender on stderr), a scratch working directory for the 0.5 GB `gpucore` files, and its own
kernel cache per process. One GPU is busy 40-55% of the time under an audit: compiles and process start-up take
the rest.

## Widening a contract

A model value a contract does not take (Kimi-K3's 96 heads, where aiter's kernels have 16, 32, 64 and 128) needs
the constraint widened before any schema can list it. Follow the repository's precedent for a constraint change
(#320 added one to `fused_moe@1.0` without a new version); show every existing file's dispatch keys before and
after (identical, round 27: 73 keys); give the baseline the framework's own path at the new value (sglang pads
the heads to 128 and slices them back: the baseline does the same, so the ratio is against what serving runs);
and run the audit over the provider's files. Every op on the path needs a workload at the new value, the one that
packs the operands as well as the one that reads them: a route that asks the op before packing falls back cleanly
where either declines.
