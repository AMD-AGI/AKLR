---
title: "Attention residual with the prefix updated in place (vLLM's form of Kimi-K3's residual mix): a softmax-weighted mix of 0–8 bank rows and the running prefix, then an RMS norm, hidden 7168, bf16 or per-token fp8 out, 3–600 and 1024–16384 tokens (bf16: none at 241–399) — one launch; a 14-wave workgroup per token with a helper workgroup that pulls its bank rows into L2, to 600 tokens; a persistent grid of one workgroup a CU that walks the tokens with the next token's rows in flight; the fp8 quantization on a workgroup maximum in the same launch"
kind: case
ops: [attn_residual, norm]
dtypes: [bf16, fp8]
regimes: ["tokens 3-128", "tokens 129-240", "tokens 400-600", "tokens 1024-16384"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.4.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over vLLM's Triton kernel for the op, as stored with each kernel, one run per kernel", value: "bf16 out, a 14-wave workgroup per token with a helper: 1.177–1.945 at 5–125 tokens, 0.816–1.153 at 130–240, 1.037–1.44 at 400–600; bf16 out, a persistent grid: 1.074–1.862 at 4–125 tokens, 1.058–2.161 at 1024–16384", gpu: MI355X, workload: "hidden 7168, 8 bank rows of which 1–8 are scored, 24 variants (with and without the addend, the bank write, the norm), 120 token counts from 3 to 16384", date: "2026-12"}
  - {metric: "speedup over vLLM's Triton kernel with its per-token fp8 output, as stored with each kernel, one run per kernel", value: "a persistent grid with the quantization in the launch: 1.039–2.251 at 4–500 tokens, 0.96–1.643 at 1024–16384", gpu: MI355X, workload: "hidden 7168, 8 bank rows of which 0–7 are scored, 21 variants, 113 token counts from 4 to 16384", date: "2026-12"}
---

# Attention residual with the prefix updated in place (hidden 7168, bf16 or per-token fp8 out)

Kimi-K3's decoder-layer input as vLLM calls it: a softmax-weighted mix of the token's residual-bank rows and a running
prefix. 192 FlyDSL kernels on 15 texts, 45 variants (rows scored, addend, bank write, norm, bf16 or fp8 out). Each
copied text is one launch, no atomic on data, every sum in a fixed order. SGLang's form (fp32 score weight, separate
`prefix_out`): [cases/attn_residual_prefix_out_hidden7168](attn_residual_prefix_out_hidden7168.md).

| File under `sources/attn_residual_inplace_prefix_hidden7168/` | Kernel | Lines | Source of |
|---|---|---|---|
| `kernel_1.py` | bf16 out, 1–8 rows: a 14-wave workgroup per token plus a helper workgroup that pulls its bank rows into L2; 5–600 tokens | 545 | 48 kernels |
| `kernel_2.py` | bf16 or fp8 out: a persistent walk, or one token a workgroup with L2-warming workgroups on idle CUs; delivered for fp8 with 1–7 rows at 4–64 tokens | 1,013 | 11 kernels (a 43-line host entry forwards to `launch`) |
| `kernel_3.py` | bf16 out, 5 rows with addend and norm: a 7-wave workgroup per token, and at 513–560 tokens an eighth wave running column shares of the tokens past 512; 406–600 tokens | 987 | 1 kernel |
| `kernel_4.py` | bf16 out, 7 or 8 rows: a persistent grid of one workgroup a CU, later tokens claimed from a counter, rows packed in registers; 1024–16384 tokens | 790 | 6 kernels |
| `kernel_5.py` | bf16 out, 1–4, 7 or 8 rows: a persistent grid of min(tokens, CUs) on a fixed stride, rows unpacked, no helper; 4–125 tokens | 754 | 13 kernels |
| `kernel_6.py` | fp8 out, 0–6 rows: the first version of `kernel_2.py`, fixed-stride or claimed walk, rows unpacked; 4–16384 tokens | 804 | 34 kernels |

Where two files store a size, run first: to 125 tokens `kernel_5.py` with 1–3 rows and `kernel_1.py` with 4 or more;
at 406–600 tokens `kernel_3.py` with its share path off (§ Counter-signals).

## Applies when

- **Op.** `p` = `prefix`, or bf16(`prefix` + `addend`) stored back to `prefix`. Rows: the first `n_valid_rows` of the
  token's 8 bank rows, then `p`. Row r scores (r · (score norm weight × score projection weight)) × rsqrt(mean(r²) +
  `score_eps`); the softmax weights the rows into the mix; `out` = mix × rsqrt(mean(mix²) + `norm_eps`) × norm weight,
  or the mix with no norm weight. The bank write also stores `p` as bank row `n_valid_rows`. No row scored: mix = `p`.
- **fp8 out.** `o` = bf16 `out`; `scale` = max(max |o|, 1e-10) × (1 / 448) per token, fp32; `quantized` =
  e4m3(clamp(o × (1 / scale), ±448)).
- **Operands.** `prefix`, `addend`, `out` (tokens × 7168), `bank` (tokens × 8 × 7168), three weights (7168), all bf16;
  two fp32 scalars. With 8 rows and an addend a token reads 10 rows of 14,336 B and writes 2 (estimated).
- **Baseline.** vLLM 0.34.0's Triton kernel (`vllm/models/kimi_k3/amd/ops/attn_res.py`): one program per token over the
  row padded to 8192 columns, an online softmax across tiles of sources, `evict_first` on the bank loads; one launch.
- **Sizes.** bf16: 120 token counts, 3–240, 400–600 and 13 at 1024–16384; fp8: 113, 4–500 and 11 at 1024–16384.
- **Accuracy.** `bitwise`. Against an fp32 reference `out` to 2⁻¹² abs + 2⁻⁷ rel, `prefix` and `bank` equal,
  `quantized` to one fp8 code, `scale` 2⁻⁷ rel; passed at all 3963 stored sizes. FlyDSL 0.4.2 or later (0.3.2 for the
  24 kernels of 3–12 tokens).

## Counter-signals

- **bf16, 130–240 tokens: the helper design is under the baseline; try dropping the helper.** `kernel_1.py` stored
  4.86–7.02 µs at 125 tokens and 7.18–11.1 at 130, where its grid of 16 workgroups per 8 tokens (272 at 130, 480 at 240)
  passes the 256 CUs (estimated; registers a wave not read). Of its 414 sizes there, 253 below 1.05 and 161 below 1:
  0.816–0.907 with 3 rows, 0.859–1.023 with 7, 0.915–1.045 with 6, 1.009–1.092 with 5, 1.031–1.116 with 4, 1.041–1.148
  with 8, 1.121–1.153 with 1. Two fp8 kernels (another op and baseline: vLLM's kernel with its fp8 out) running `_body` there,
  one token a workgroup, no helper, stored 8.23–9.75 µs
  against `kernel_1.py`'s 10.4–11.8 with 7 rows, 6.1–6.93 against 8.33–9.32 with 3 *(field, E1)*.
  1.05 needs 9.39 µs at 130 tokens and 11.6 at 240 (7 rows, addend, bank write), 5.86 and 6.74 (3 rows, no addend)
  (estimated). Order to time, none timed: `kernel_2.py` (`launch` takes a bf16 `out=`; `_plan` gives `_body`; its host
  entry must pass `out`); `kernel_4.py`'s `_body`; `kernel_5.py` (8.06–8.31 µs at 4–16 tokens where `kernel_1.py` stored
  5.26–5.32); `kernel_3.py`. With 3 rows and no addend `kernel_5.py` may come first: 4.24–4.4 µs at 4–64 tokens
  *(field, E1)*. `kernel_1.py` with `HELPERS = 0` launches that grid too: dropping the helper only past 128 tokens needs
  a flag in `_launch_for`'s key (a grid of 144 is also 65–72 tokens with a helper).
- **bf16, 516–600 tokens: second step.** `kernel_1.py` 15.4–25.0 µs at 510, 18.9–28.3 at 516 where the grid passes 1024
  workgroups; its 3-row kernels read 1.037–1.107, 12 of 49 below 1.05. At 406–500 tokens 7 waves with no helper stored
  11.6–13.3 µs against 18.2–19.9 (5 rows) *(field, E1)*.
- **`kernel_3.py`'s column shares at 513–560 stored slower:** 18.5 and 20.6 µs (1.456, 1.335) at 520 and 550, against
  15.8 and 15.9 (1.721, 1.743) without the path, one run each *(field, E1)*: not shown to pay. Set `SPLIT_MAX_TOKENS = 512` to turn it off.
- **fp8, two sizes on `kernel_6.py`** *(field, E2)*. 1 row, no addend, 2048 tokens: 0.96 (30.2 µs) after 1.576 (11.5)
  at 1024; the claimed walk claims slots only above 1024 tokens; time grows 2.63× from 1024, the baseline's 1.6×
  (estimated). No row, addend and bank write, 500 tokens: 1.039 (8.3 µs) on the strided `_body`, 244 of 256 workgroups
  on two tokens; 1.05 needs 8.21 µs (estimated). To try: `kernel_2.py`, whose `_plan` gives 1–2 rows the stride with two ahead (the
  version before stored 1 row with addend at 1.426–1.476, 2048–16384 tokens) and takes the block maximum on the norm
  sum's barrier.
- **Packed rows** are stored for 7 and 8 rows only; `kernel_2.py` leaves 5 rows unpacked on the claimed walk as faster.
  8 rows, addend, no norm weight is `kernel_4.py`'s lowest: 1.155–1.315 at 1024–16384 *(field, E1)*.
- **3–125 tokens sit near the profiled-clock floor:** 4.08–9.89 µs stored *(field, E1)*, an empty kernel reads about
  4 µs ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)).
- **Helpers rest on unmeasured placement and timing:** a helper helps only on the token's XCD and if its requests go out
  first (the sleep leaves about 0.3 µs, by the docstring); nor what they gain up to
  125 tokens is measured. In `kernel_2.py` token t's helper for row j is workgroup
  tokens × (j + 1) + t, on the token's XCD class only where that is a multiple of 8 (`../gemm/schedule_and_locality.md`
  §2).
- **Host work per call:** a `torch.zeros` counter where the walk claims; `kernel_3.py`'s workspace and tag zeroing;
  untimed, and graph replays leave it out ([pitfalls/eager_call_host_time](../pitfalls/eager_call_host_time.md)).
- **State in place:** each call adds the addend to `prefix` again and the bank write overwrites a row; whether the
  stored runs refreshed the buffers between replays is not recorded ([pitfalls/state_kept_across_calls](../pitfalls/state_kept_across_calls.md)).
- **Not covered:** 601–1023 tokens, and 241–399 with bf16 out; bf16 with no row scored, or no norm weight under 8 rows;
  fp8 with 8 rows, no norm weight, or 7 rows without addend or bank write; bank write without addend; hidden ≠ 7168; a
  bank past 2³¹ bytes (asserted; 18,724 tokens at 8 rows).

## Mechanism

**Token body, all six files** (§ Code 2–4). All but `kernel_3.py` run 896 threads (14 waves); thread `tid` owns columns
8·`tid`…+7 of every row, one 16 B load a row, as four `vector<2 × f32>` pairs (`v_pk_fma_f32`).
- `prefix` + `addend` rounded to bf16 through an empty asm (§ Code 2), stored back right after the loads.
- **First exchange:** each thread's `nr` dots and `nr` sums of squares go through `permlane32_swap`/`permlane16_swap`
  swap-and-add, so each wave quarter keeps ⌈`nr` / 2⌉, then four DPP steps per 16-lane row; one value per wave to LDS,
  one `s_barrier`, then every wave sums the 14 waves in one order: identical totals in every wave, lane j holds row j's.
- **Softmax across lanes:** lane j scores row j (−∞ past the rows); max by DPP, `exp2`, `readlane` to scalars, Z summed
  in row order ([attention/softmax](../attention/softmax.md) §2).
- **Mix and norm:** a multiply and an FMA per row by scalar weights; Z is not divided out:
  rsqrt(Σ(mix / Z)² / D + ε) / Z = rsqrt(Σmix² / D + ε·Z²). The mix's sum of squares is the second exchange.
- **Overflow:** `kernel_1.py` re-sums on values scaled by 2⁻⁹⁶ past float32 max; the others scale exponentials by 2⁻⁴.
- **Launch:** `fx.Pointer` with `amdgpu-kernarg-preload-count` 8; an empty asm uses the two scalars early so their
  `s_load` waits under the data loads ([patterns/launch_floor_small_m](../patterns/launch_floor_small_m.md)).

**`kernel_1.py`, helper** (§ Code 1, 2): 16 workgroups per 8 tokens, a token and its helper 8 ids apart, one XCD class;
a build per variant and grid. The helper issues the token's bank-row loads with no cache bits (allocate in L2) and
ends. The token loads `prefix`/`addend` `nt`, the weights, `s_sleep 12`, then its bank rows `nt`.

**`kernel_4.py`, persistent walk** (§ Code 4, 5, 8): grid min(tokens, CUs), a build per variant, grid and walk
(`../gemm/grid_pricing.md` §10); weights loaded once a workgroup; loads `nt`, stores `sc1`; `s_setprio 1` per token,
dropped after its store ([attention/schedule_sync](../attention/schedule_sync.md) §5).
- The next token's bank rows go out before the current token's work, its `prefix`/`addend` ahead of the norm's exchange
  (`_late`); bounded descriptors read zero past the last token (`../hardware/gfx950/memory_and_sync.md` §2.3).
- **Claims** (§ Code 5): under 4 tokens a workgroup a fixed stride; from 4, slots 0–3 assigned, later tokens claimed by
  thread 0's buffer atomic add on a host-zeroed int32, passed to the waves through an LDS word.
- **Rows stay packed** and are widened just in time, twice ([patterns/register_pressure](../patterns/register_pressure.md)).
- **8 rows with a norm:** the norm weight parked in LDS (§ Code 8), LDS 2,120 → 16,464 B (estimated).
- **Prefix store `sc1 nt`** for 8 rows and 7 rows (± bank write) with addend and norm (§ Code 8).
- **Port from this file, not the 732-line text of 22 kernels** (this host entry with `kernel_5.py`'s body): with 7 rows
  that text stored 1.195–1.43 where this file stored 1.616–2.138; 8 rows at 1024 tokens 1.126 (56.0 µs) against 2.017
  (31.2 µs) *(field, E1)*. This file adds packed rows, the parked weight, store bits, and late loads ahead of the norm's
  exchange; which carries the gap was not timed apart.

**`kernel_2.py`** (§ Code 6) shares `kernel_4.py`'s body and claimed walk; the grid is a kernel argument, late loads go
after the norm's exchange, every store `sc1`, rows packed only from 7 rows (5 in `_body`). `_plan` picks the walk:

| Walk | Taken when | What it does |
|---|---|---|
| `_body` | under 4 tokens a workgroup, or no row and no norm (fp8: no row scored as well) | stride, two tokens a trip |
| `_body_dyn` | 4 or more tokens a workgroup with a row or a norm (fp8: no row, or 4 or more rows) | slots 0–3, then claimed |
| `_body_stride` | fp8, more tokens than workgroups: 1 ahead for 3 rows or any rows under 4 tokens a workgroup, 2 ahead for 1–2 rows at 4 or more | fixed stride, no counter |
| `_body_one` (+ helpers) | fp8 with a row, as many workgroups as tokens; helpers where they fit the CUs | one token, idle CUs warm rows |

fp8: max |o| is a third exchange, or rides the norm's barrier as max |mix × weight| (rounding is monotone); two pairs
of `cvt_pk_fp8_f32` per thread, 8 B stored, thread 0 stores the scale.

**`kernel_3.py`** (§ Code 7): 448 threads, two 8-column chunks per thread 3584 apart, no helper, a build per count. At
513–560 tokens wave 7 runs column shares (14 shares of 512 columns per token past 512), publishing partials and a tag
with `sc0 sc1`, polling partners' tags for up to 2000 `s_memrealtime` ticks and recomputing missing ones
([attention/split_kv](../attention/split_kv.md) §2, [gemm/wait_free_fold](../gemm/wait_free_fold.md)).

**`kernel_5.py`:** `kernel_4.py`'s body without packed rows, parked weight or store bits, late loads after the norm;
grid doubled for 1 row with no addend and no bank write; fixed stride, no counter.

**Not copied:** `kernel_1.py`'s 3–12 token texts; `kernel_3.py` without the share path; three persistent bf16 texts
(each a step to `kernel_5.py`); three fp8 versions between `kernel_6.py` and `kernel_2.py`.

**Porting** (read; no port timed). Hidden size is `D = 7168`, asserted; token count is a kernel argument everywhere;
rows, addend, bank write, norm and fp8 are build constants; `kernel_1.py` hard-codes 8 XCDs, `kernel_3.py` 256 CUs.
- **Another hidden size:** `D` fixes 896 threads and 14 waves, held in `WPAD` (16 wave rows), `j < NW` and `last = q ==
  3` (zeroes waves 14 and 15, § Code 3): re-derive them; at most 16 waves; columns a multiple of 512 (estimated).
- **More rows:** the exchange holds at most 16 rows with `p` (estimated); registers bind first: count on the built ISA.
- **Bigger bank:** offsets are 32-bit bytes from the base; past 2³¹ needs a descriptor per token. `kernel_4.py`'s store
  bits are keyed with the bank rows: another bank size silently falls back to `sc1`.
- **fp8 ↔ bf16 in `kernel_2.py`:** one build flag, reaching `_emit_out`, `_token` and `_plan`; no bf16 walk is stored.
- **`kernel_3.py`'s shares** assume 256 CUs, 512 resident 8-wave workgroups, at most 2 shares each.

## Code

`tid` thread, `lane`, `wave`, `nb` rows scored, `nr` = `nb` + 1, `h2` = ⌈`nr` / 2⌉.

### 1. `kernel_1.py`: workgroup to token or helper

`kernel_1.py`, the kernel's entry: role 0 a token, 1 its helper; grid `GROUP * -(-n_tokens // XCDS)`.

```python
            t = (b // GROUP) * XCDS + b % XCDS
            role = (b // XCDS) % (1 + HELPERS)
            live = t < n_tokens
            _scf_if(live & (role == 0), lambda: _token(cfg, t, *args))
```

Not this: the helper past 128 tokens (§ Counter-signals).

### 2. `kernel_1.py`: the token's loads, the sleep, `p` rounded once and stored back

`kernel_1.py`, `_token`: loads `nt` (last argument 2), the sleep, then `p` rounded through an empty asm so LLVM does
not fold widen(round(x)).

```python
        if HELPERS and HELP_SLEEP:
            _llvm.InlineAsmOp(None, [], f"s_sleep {HELP_SLEEP}", "~{memory}", has_side_effects=True)
            fx.rocdl.sched_barrier(0)
    braw = [_load16(r_bank, hb, (t * nbank + r) * (D * 2), bf16, 8, 2) for r in range(nb)]
```

Cache bits on rows read once: `../hardware/gfx950/memory_and_sync.md` §2.4, [hip/memory_bound](../hip/memory_bound.md) §1.

### 3. `kernel_1.py`: the wave reduce-scatter and the fixed-order sum over 14 waves

`kernel_1.py`, after the dots: `_scatter` swap-adds across lane bits 5 and 4, DPP finishes each row, then every wave
reads `_four_waves` from LDS in the same order.

```python
    vals = _scatter(dots + sss, 5)
    vals = _scatter(vals, 4)
    for ctrl in _DPP_ALL:
        vals = [v + _dpp(v, ctrl) for v in vals]
    q = lane >> 4
```

### 4. `kernel_4.py`: the softmax across lanes, the mix from packed rows, the norm with Z left in

`kernel_4.py`, `_token`: weights read to scalars, Z summed in row order; the norm folds Z into ε.

```python
    if norm:
        # rsqrt(sum (mix / Z)^2 / D + eps) / Z = rsqrt(sum mix^2 / D + eps Z^2)
        # the next token's late loads and the staged norm weight go out ahead of the norm's exchange
        _late(late)
```

### 5. `kernel_4.py`: claiming tokens past the assigned slots

`kernel_4.py`, `_body_dyn` (also in `kernel_2.py`, `kernel_5.py`): thread 0 claims from slot `STATIC` on; other lanes
point past the word so their atomic is dropped (`../hardware/gfx950/memory_and_sync.md` §2.3).

```python
    def claim(slot):  # thread 0's add, from slot STATIC on
        return _buf_atomic("add.i32", i32, [_i32(1)], rc, off(is0 & (slot >= STATIC)))
```

### 6. `kernel_2.py`: the per-token fp8 output in the launch

`kernel_2.py`, `_emit_out` and `_token`: scale from the workgroup max, clamp, two `cvt_pk_fp8_f32` per 4 values; with a
norm the max rides the norm sum's barrier (`_block_sum_max`).

```python
    scale = _fmax(amax, _f32(1e-10)) * _f32(1.0 / FP8_MAX)
    inv2 = _splat2(_f32(1.0) / scale)
```

### 7. `kernel_3.py`: a column share's bounded wait for its partners' tags

`kernel_3.py`, wave 7: a while loop on `_missing_mask` until all tags land or `WAIT_TICKS` pass.

```python
                c2 = _arith.CmpIOp(_arith.CmpIPredicate.ult, el, _i64c(WAIT_TICKS)).result
                _scf.ConditionOp(_arith.AndIOp(c1, c2).result, [nok])
```

Not this: constant tags left unzeroed between calls read as landed; a launch-made tag needs no zeroing
([gemm/wait_free_fold](../gemm/wait_free_fold.md)).

### 8. `kernel_4.py`: the prefix store's cache bits by variant, and the norm weight parked in LDS

`kernel_4.py`, `_ST_POLICY` (18 = `sc1 nt`; raced against six other bit sets, `nt` on the prefix alone pays) and the
LDS copy of the norm weight in `_body_dyn`.

```python
_ST_POLICY = {
    (8, 8, False, True, True): (18, ST_AUX, ST_AUX),
    (8, 7, False, True, True): (18, ST_AUX, ST_AUX),
    (8, 7, True, True, True): (18, ST_AUX, ST_AUX),
}
```

## Result

vLLM's Triton time over the kernel's, as stored with each kernel, one run per kernel, the ruler's settings not stored
*(field, E1)*:

| Out | Design (source) | Tokens | Stored speedup | Kernel, µs |
|---|---|---|---|---|
| bf16 | 14 waves + helper (`kernel_1.py`, 48 kernels) | 5–125; 130–240; 400–510; 516–600 | 1.177–1.945; 0.816–1.153; 1.065–1.44; 1.037–1.321 | 4.31–7.03; 7.18–12.6; 14.5–25.1; 17.7–29.3 |
| bf16 | the same, two texts not copied (24) | 3, 6, 9, 12 | 1.211–1.961 | 4.34–5.6 |
| bf16 | 7 waves (`kernel_3.py`; not-copied text without shares) | 406–600 | 1.335–1.957; 1.721–2.018 | 12.0–20.6; 11.6–16.1 |
| bf16 | stride, no helper (`kernel_5.py`, 13) | 4–125 | 1.074–1.862 | 4.08–9.89 |
| bf16 | packed persistent (`kernel_4.py`, 6) | 1024; 2048–16384 | 1.315–2.161; 1.155–1.935 | 24.5–31.2; 48.1–430.0 |
| bf16 | three persistent texts not copied (32) | 1024; 2048–16384 | 1.126–2.135; 1.058–2.074 | 10.5–56.0; 17.9–505.0 |
| fp8 | `kernel_6.py` (34) | 4–500; 1024–16384 | 1.039–1.826; 0.96–1.607 | 4.15–17.6; 11.5–401.0 |
| fp8 | three later versions (22) | 4–500; 1024–16384 | 1.247–1.921; 1.222–1.643 | 4.31–17.7; 14.5–374.0 |
| fp8 | one token a workgroup + helpers (`kernel_2.py`, 11) | 4–16; 64 | 1.633–2.251; 1.473–1.738 | 4.18–5.58; 4.58–7.01 |

`kernel_5.py` against `kernel_1.py` at 8, 10, 16 tokens, µs *(field, E1)*: 4.09–4.35 against 4.42–4.5 with 1–2 rows,
4.26–4.31 against 4.45–4.48 with 3 rows and no addend; 4.72–4.8 against 4.41–4.43 with 4 rows and no
addend; 6.86–9.89 against
5.26–5.67 with 7–8 rows. Not timed: any port, the bf16 files at 126–399 tokens but `kernel_1.py` at 130–240 (since
the 2026-12 re-measure `kernel_5.py`'s text stores 1.347–1.81 there with 1–2 rows and no addend, in definitions this
page does not count), the helper and walk thresholds as separate arms.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.4.2 or later as the kernels require (0.3.2 or later for the 24 kernels of 3–12 tokens; the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 192 kernels, one run per kernel; the ruler's settings are not stored] hidden 7168, 8 bank rows, `score_eps` and `norm_eps` 1e-5 (0 where no norm weight), baseline vLLM's Triton kernel with its launch configuration; 3963 stored sizes, 267 below 1.05 and 162 below 1: 265 and 161 on the 14-wave helper design (253 and 161 at 130–240 tokens, 12 and 0 at 516–600 with 3 rows), two and one on the fp8 walk's first version; per design, size band and variant as in § Result and § Counter-signals; accuracy passed at every size
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.4.2 or later (the version of the runs is not recorded), N=1, stored with two of the 34 kernels of `kernel_6.py`, one run per kernel] tokens: speedup (µs): 1 row, no addend 16: 1.657 (4.31); 120: 1.615 (4.61); 500: 1.431 (7.79); 1024: 1.576 (11.5); 2048: 0.96 (30.2); no row scored, addend and bank write 120: 1.133 (4.28); 500: 1.039 (8.3); accuracy passed at every size
