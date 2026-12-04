---
title: "The MLA query padded to the head count an fp8 attention kernel takes: 96 heads of 576 values tiled to 128, as bytes (vLLM) or with the 512 latent and 64 rotated bf16 values concatenated and cast to fp8 (SGLang's Kimi-K3 verify) — two FlyDSL copy kernels of one launch, every load and store bounded by a buffer descriptor, no branch"
kind: case
ops: [mla]
dtypes: [fp8, bf16]
regimes: ["tokens 5-480", "96 heads tiled to 128"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.4.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over vLLM's torch `repeat` along the heads followed by a contiguous copy of the first 128, as stored with the kernel, one run", value: "2.161 at 5 tokens rising to 9.059 at 475 (9.019 at 480); 2.161, 2.278 and 2.497 at 5, 10 and 15 tokens are the lowest; kernel time 4.42–12.0 µs", gpu: MI355X, workload: "fp8 query (tokens × 96 × 576) tiled to 128 heads, the 96 token counts 5, 10, … 480", date: "2026-12"}
  - {metric: "speedup over SGLang's torch concatenation, cast to fp8 and tiling of the heads, as stored with the kernel, one run", value: "4.556 at 8 tokens, 4.826 at 16, 5.258 at 24, rising to 7.259 at 96, then 6.959–7.188 at 112–384; kernel time 4.63–19.5 µs", gpu: MI355X, workload: "bf16 latent (rows × 1 × 512) and rotated (rows × 1 × 64) values of 96 heads a token, strided rows, packed to fp8 (tokens × 128 × 576); 23 token counts from 8 to 384", date: "2026-12"}
---

# The MLA query padded to an fp8 kernel's head count (96 heads tiled to 128, as bytes or with the cast to fp8)

An MLA attention kernel that exists at 128 heads is handed a query of 96 by repeating the query's first heads: head
h of the kernel's query is head h mod 96 of the caller's. In torch that is a `repeat` and a contiguous slice, two
launches that allocate, in front of every attention call. This page has the two delivered kernels that do it in
one launch: one copies the bytes of an fp8 query, the other also concatenates the query's two bf16 parts and casts
them to fp8. Neither computes anything but the cast; what they show is a copy written so that no thread takes a
branch. A 128-head attention op of the kind such a query goes to, a token and its drafts over a round-robin
shard, is [cases/mla_cprr_split_kv](mla_cprr_split_kv.md).

The kernels this page describes are written whole under `sources/mla_query_heads_fp8_pack/` from the delivered files
(CONTRIBUTING.md § Code):

| File under `sources/mla_query_heads_fp8_pack/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, byte copy of an fp8 query (tokens × 96 × 576) into (tokens × 128 × 576), head h from head h mod 96: one thread per 16 bytes of the source, stored once per copy; 5–480 tokens (96 sizes) | 98 |
| `kernel_2/` (2 files, entry `kernel.py`) | FlyDSL, the query's 512 latent and 64 rotated bf16 values cast to fp8 into one 576-byte row per (token, kernel head), rows of 96 heads tiled to 128: a 64-thread workgroup per output row; 8–384 tokens (23 sizes) | 164 |

## Applies when

- **Op, bytes only (`kernel_1.py`).** `out[t, h, :] = q[t, h mod 96, :]` for h < 128. `q` fp8 e4m3 (tokens × 96 ×
  576), contiguous; `out` the same dtype (tokens × 128 × 576), contiguous. It replaces what vLLM 0.34.0 runs where
  the kernel's head count is no multiple of the query's and the rows are dense
  (`AiterMLAHelper.get_mla_padded_q`): `q.repeat(1, reps, 1)[:, :128].contiguous()`, which is also the baseline.
- **Op, with the cast (`kernel_2/`).** `q[t, h]` = fp8 of row t · 96 + (h mod 96) of `q_nope` (rows × 1 × 512,
  bf16), then of `q_pe` (rows × 1 × 64, bf16); `q` fp8 e4m3 (tokens × 128 × 576), contiguous. The cast is torch's:
  to nearest, ties to even, the type's NaN code past its range. The operands' rows may be any distance apart: in
  SGLang the rotated values are a column slice of the query projection. It replaces, and the baseline runs,
  SGLang's steps on the same operands: `torch.cat` of the two parts, `.to(torch.float8_e4m3fn)`, then the same
  repeat, slice and contiguous copy.
- **Sizes.** `kernel_1.py`: 5 to 480 tokens in steps of 5. `kernel_2/`: 8 to 64 tokens in steps of 8, 80 to 256 in
  steps of 16, then 320, 352 and 384; every size has 96 heads a token.
- **Accuracy.** `kernel_2/` (SGLang's contract) is held to the reference byte for byte, which for the cast tells −0
  from +0 and one NaN code from another; `kernel_1.py` (vLLM's) at tolerance 0, a numeric bound that takes −0 for +0
  and one NaN for another. The check stored with each of the 119 sizes reads passed.
- **Toolchain.** `kernel_1.py` requires FlyDSL 0.4.2 or later, `kernel_2/` 0.4.0 or later; the version the stored
  runs used is not recorded. This page's `flydsl` field is the book's pin.

## Counter-signals

- **Few tokens sit near what a profiled clock reads for an empty kernel.** The kernels store 4.42 µs at 5 tokens
  and 4.63 µs at 8 *(field, E1, E2)*; a clock that profiles the queue reads about 4 µs for an empty kernel, and so
  did the earlier tracer the stored values were taken on
  ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)). At those sizes the stored speedups, 2.161
  and 4.556, may be the baseline's launches over a floor. The ruler's timer since it signals only the timed kernels
  reads an empty kernel at about 2.2 µs (E9 there) and no longer holds such sizes at that floor.
- **The baselines allocate inside the timed call.** They are torch calls that each write a new tensor: the
  repeat and the contiguous slice, and before them, for the cast, the concatenation and the cast. The kernels
  write into a buffer the caller passes. The stored speedups hold against that path, not against a torch copy
  into a kept buffer, which was not timed.
- **`kernel_1.py` calls a jitted function on every call.** Its launcher is a `@flyc.jit` function behind
  `functools.cache`; `kernel_2/` keeps a `flyc.compile` object. A speedup timed in graph replays leaves that host
  time out ([pitfalls/eager_call_host_time](../pitfalls/eager_call_host_time.md)).
- **One wave per output row in `kernel_2/`.** Its grid is tokens × 128 workgroups of 64 threads: 1,024 at 8
  tokens and 49,152 at 384 (computed from the launch). The stored time grows from 14.2 µs at 256 tokens to 19.5 µs
  at 384 *(field, E2)*. A workgroup that packs several rows was not built or timed.
- **32-bit offsets in `kernel_1.py`.** One descriptor spans each tensor, and the entry asserts the output under
  2³¹ bytes. `kernel_2/` bases a descriptor at every row from a 64-bit address and has no such limit.
- **Not covered.** Any head pair but 96 to 128, the only one stored; a `q` or `out` that is not contiguous in
  `kernel_1.py` (asserted); another row width than 512 + 64 in `kernel_2/`, where both are literals; any cast but
  bf16 to fp8 e4m3.

## Mechanism

The sizes with the speedup and kernel time stored with each *(field, E1, E2)*; one launch at every size:

| Kernel | Tokens | Stored speedup | Kernel, µs | Workgroups (computed) |
|---|---|---|---|---|
| `kernel_1.py` | 5, 10, 15 | 2.161, 2.278, 2.497 | 4.42, 4.45, 4.46 | 68, 135, 203 |
| | 20–80 | 2.617–4.837 | 4.51–4.96 | 270–1,080 |
| | 85–240 | 4.855–7.93 | 5.08–7.09 | 1,148–3,240 |
| | 245–480 | 7.93–9.059 | 7.1–12.0 | 3,308–6,480 |
| `kernel_2/` | 8, 16, 24 | 4.556, 4.826, 5.258 | 4.63, 4.7, 4.74 | 1,024, 2,048, 3,072 |
| | 32–96 | 5.619–7.259 | 4.82–7.0 | 4,096–12,288 |
| | 112–384 | 6.959–7.188 | 7.73–19.5 | 14,336–49,152 |

**`kernel_1.py`: one thread per 16 bytes of the source** (§ Code 1). A workgroup is 256 threads; thread g of the
launch owns 16-byte pack g of `q`, 36 packs a head and 3,456 a token. It loads the pack once and stores it at head
h and at head h + 96 while that is below 128, so heads 0–31 are stored twice and the others once: two stores in
the code, the second dropped for 64 of the 96 heads. The grid is ⌈packs / 256⌉.

**`kernel_2/`: a 64-thread workgroup per output row** (§ Code 2, 3). Workgroup b is token b // 128, kernel head
b mod 128, and reads operand row (b // 128) · 96 + (b mod 128) mod 96. Thread j loads latent vector j (8 bf16
values, 16 bytes) and rotated vector j, both before its first store, converts each to 8 fp8 bytes and stores them
at bytes 8j and 512 + 8j of the row.

- **The cast.** Each bf16 pair is widened to fp32 and clamped to ±448; `v_cvt_pk_fp8_f32` packs two values into
  two bytes of a word, four values a word. A value whose magnitude bits exceed those of 464.0, which covers the
  infinities and the NaNs, has its byte replaced by 0x7F under the value's sign: 464 is halfway from 448 to 480,
  the value the next code would hold; up to it torch's cast rounds to 448, past it torch gives the NaN code.
- **Rows anywhere.** The two source descriptors are based at the operand row's 64-bit address, pointer + row ×
  pitch, with the pitches as launch arguments: the kernel never forms an offset between rows.

**No thread branches, in either kernel.** Every load and store goes through a buffer descriptor whose
`num_records` is the tensor's size (`kernel_1.py`) or one row's (`kernel_2/`): a load past it returns zero and a
store past it is dropped (`../hardware/gfx950/memory_and_sync.md` §2.3). `kernel_1.py` aims the access of a thread
past the last pack, and the second copy of a head past 127, at the tensor's byte count. In `kernel_2/` the
rotated part is 8 vectors against the latent's 64: threads 8–63 load past the 128-byte rotated row and store past
the 576-byte output row, and both vanish.

**What is taken from the call, what is written in** (read from the sources; no port was made or timed).

| | `kernel_1.py` | `kernel_2/` |
|---|---|---|
| Token count | launch argument (the pack count and the grid) | launch argument (the grid) |
| Head counts | build constants (96, 128), a build per pair | build constants (96, 128), a build per pair |
| Row width | build constant, a multiple of 16 bytes (asserted) | 512 and 64, literals; 64 threads = 512 / 8 |
| Element | any one-byte dtype (asserted) | bf16 in, fp8 e4m3 out (asserted) |
| Rows | `q` and `out` contiguous (asserted) | any pitch; values dense within a row (asserted) |
| Offsets | 32-bit, the output under 2³¹ bytes (asserted) | 64-bit row bases, offsets within a row |
| Kernel-argument preload | none | a preload count of 7; the kernel takes 5 arguments |

- **Another head pair.** `kernel_1.py` unrolls ⌈kernel heads / heads⌉ stores; nothing else changes. `kernel_2/`
  computes the source row by `% heads` and needs no change.
- **Another row width.** `kernel_1.py` takes it from the call. In `kernel_2/` the workgroup size is the latent's
  vectors: a latent of other than 512 values changes `BLOCK`, and a rotated part wider than the latent's would
  need its own threads.
- **The cast alone, or the bytes of several parts.** `kernel_2/` with equal head counts is the concatenation and
  cast with no tiling; `kernel_1.py` has no second source.

## Code

The whole sources are `sources/mla_query_heads_fp8_pack/kernel_1.py` and `kernel_2/q_pack.py` (`kernel_2/kernel.py`
only forwards to `pack`): port from the files.

### 1. `kernel_1.py`: load a pack once, store it once per copy, out of range instead of a branch

`H`, `M` and `D` are the query's heads, the kernel's heads and the row width; `PPH` and `PPT` the packs of a head
and of a token of `q`; `R` the copies. `q_bytes` and `o_bytes` are the tensors' sizes, the descriptors' bounds.

```python
        g = fx.Int32(fx.block_idx.x) * THREADS + fx.thread_idx.x
        ok = g < n_packs
        t = g // PPT
        p = g % PPT
        h = p // PPH
        c = p % PPH
```

```python
        v = rocdl.raw_ptr_buffer_load(
            T.i32x4,
            q_rs,
            fx.Int32(ok.select(g * PACK, q_bytes)).ir_value(),
            zi,
            aux=aux,
        )
        for j in range_constexpr(R):
            head = h + j * H
            off = (ok & (head < M)).select(((t * M + head) * PPH + c) * PACK, o_bytes)
            rocdl.raw_ptr_buffer_store(v, o_rs, fx.Int32(off).ir_value(), zi, aux=aux)
```

### 2. `kernel_2/q_pack.py`: the source row of a tiled head, descriptors one row long

`heads` and `kernel_heads` are build constants; `nope_pitch` and `pe_pitch` the operands' row pitches in bytes.
`_row` issues both loads before the first store.

```python
        b = fx.Int32(fx.block_idx.x)  # q's row: token b // kernel_heads, head b % kernel_heads
        # the operands' row: the token's head, or past the query's heads the one it repeats
        src = fx.Int64(b // kernel_heads * heads + b % kernel_heads % heads)
        latent = _rsrc(q_nope + src * nope_pitch, NOPE * 2)
        rotated = _rsrc(q_pe + src * pe_pitch, PE * 2)
        out = _rsrc(q + fx.Int64(b) * WIDTH, WIDTH)
        _row(latent, rotated, out, fx.Int32(fx.thread_idx.x))
```

```python
def _row(latent, rotated, out, j):
    """Thread j's share of a query row, both loads issued before the first store: latent vector j, rotated vector j
    (past the row's 64 values, j >= 8, zeros), into q's row at 8 j and 512 + 8 j (past its 576 bytes, dropped)."""
    vec = _load(latent, j * (VEC * 2))
    tail = _load(rotated, j * (VEC * 2))
    _store(out, j * VEC, _fp8(vec))
    _store(out, NOPE + j * VEC, _fp8(tail))
```

Kernel-argument preload: [patterns/launch_floor_small_m](../patterns/launch_floor_small_m.md).

### 3. `kernel_2/q_pack.py`: torch's bf16 to fp8 cast, the NaN code past 464

`values` are the 8 widened inputs, `clamped` the same clamped to ±448; `ROUNDS_TO_MAX` is the bit pattern of
464.0 and `FP8_NAN` 0x7F.

```python
    for w in range(2):
        e = clamped[4 * w : 4 * w + 4]
        low = fx.rocdl.cvt_pk_fp8_f32(i32, e[0], e[1], _i32(0), False)
        word = fx.Int32(fx.rocdl.cvt_pk_fp8_f32(i32, e[2], e[3], low, True))
        for byte, value in enumerate(values[4 * w : 4 * w + 4]):
            # past 464 (an infinity and a NaN too, by their bits): the NaN code under the value's sign
            bits = fx.Int32(_arith.BitcastOp(i32, value).result)
            code = ((bits >> 24) & 0x80) | FP8_NAN
            shift = 8 * byte
            patched = (word & _s32(~(0xFF << shift) & 0xFFFFFFFF)) | (code << shift)
            word = ((bits & 0x7FFFFFFF) > ROUNDS_TO_MAX).select(patched, word)
        words.append(fx.as_ir_value(word))
```

Not this: the clamp alone. A clamped infinity packs as 448, where torch's cast gives the NaN code, and the output
is held byte for byte.

## Result

Nothing was timed for this page. What is stored with the kernels, against the baselines of § Applies when:

- `kernel_1.py` *(field, E1)*: 2.161, 2.278 and 2.497 at 5, 10 and 15 tokens, 2.617–4.837 at 20–80, 4.855–7.93
  at 85–240 and 7.93–9.059 at 245–480; the kernel's time is 4.42–4.96 µs up to 80 tokens and reaches 11.3 µs at
  480 (12.0 at 470).
- `kernel_2/` *(field, E2)*: 4.556, 4.826 and 5.258 at 8, 16 and 24 tokens, 5.619–7.259 at 32–96 and 6.959–7.188
  at 112–384; the kernel's time is 4.63 µs at 8 tokens, 8.43 µs at 128, 14.2 µs at 256 and 19.5 µs at 384.

No stored size is under 1.05. Not timed: either kernel back to back or against an empty kernel, the baselines
with a kept output buffer, a workgroup of several rows in `kernel_2/`, cache bits on the loads or stores (both
kernels pass none), and any port.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.4.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] fp8 query (tokens × 96 × 576) tiled to 128 heads, baseline vLLM's torch repeat and contiguous slice; 96 sizes, tokens 5 to 480 in steps of 5: 2.161 (4.42 µs) at 5, 2.278 (4.45) at 10, 2.497 (4.46) at 15, 4.837 (4.96) at 80, 4.855 (5.08) at 85, 7.93 (7.09) at 240, 7.93 (7.1) at 245, 8.375 (12.0) at 470, 9.059 (11.2) at 475, the highest, 9.019 (11.3) at 480; none below 1.05; the accuracy check stored with every size reads passed (byte copy of the query's heads)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.4.0 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] bf16 latent and rotated values of 96 heads a token, strided rows, packed to fp8 (tokens × 128 × 576), baseline SGLang's torch concatenation, cast and tiling; 23 sizes, tokens: speedup (µs): 8: 4.556 (4.63); 16: 4.826 (4.7); 24: 5.258 (4.74); 32: 5.619 (4.82); 40: 6.141 (4.88); 48: 6.573 (4.98); 56: 7.032 (5.06); 64: 7.16 (5.37); 80: 7.157 (6.23); 96: 7.259 (7.0); 112: 7.128 (7.73); 128: 7.107 (8.43); 144: 6.959 (9.23); 160: 6.981 (9.94); 176: 7.04 (10.7); 192: 6.963 (11.4); 208: 6.967 (12.1); 224: 7.049 (12.7); 240: 7.021 (13.5); 256: 7.016 (14.2); 320: 7.15 (16.8); 352: 7.177 (18.2); 384: 7.188 (19.5); none below 1.05; the accuracy check stored with every size reads passed (query concatenation, cast to fp8 and head tiling)
