# What this NPU can actually do

Measured on this box: AMD Ryzen 7 7840HS, **XDNA1** (fw 1.5.5.391), 5 AIE columns,
inside `xdna-npu-stack:46` (mlir-aie 1.3.2 / llvm-aie 22.0.0.20261209), against the
vendored tree `~/source/NPU/iron/mlir-aie/v132`.

Full detail: [`iron/results/npu-capability-coverage.md`](https://github.com/tibrezus/xdna-npu-toolkit/blob/main/iron/results/npu-capability-coverage.md). This page is the summary, plus the three claims it corrects.

## 1. Vector ops are available on XDNA1 — not just GEMM

The open tree's `programming_examples/ml/` ships **rmsnorm, layernorm, rope, swiglu,
gelu, silu, softmax**, every one declaring `NPU1()` — our device. All seven compile
and run on hardware here.

**Availability, not correctness.** Those upstream examples do not self-verify: no
comparison against a reference anywhere in `rmsnorm.py` / `rope.py` / `swiglu.py`
(the `print()` emits runtime/trace info, not a cosine). So we know the lowering
succeeds and the kernel executes; we do **not** know the output matches a
reference. Any adoption needs its own numerical check at our shapes —
[#76](https://github.com/tibrezus/xdna-npu-toolkit/issues/76).

Why this matters: `serve/qwen_forward.py` implements `rmsnorm`, `_rope_cos_sin`,
`apply_rope` in torch because we had concluded such kernels needed AMD's licensed
Early Access tooling. They do not.

Still not available as tested: GEMM fused with an eltwise op — `aie.mm` + `aie.add`
(bias) and `aie.mm` + `aie.max` (ReLU) both return **4203** ("no available kernel"),
while the eltwise ops alone and the GEMM alone lower fine. That, not "no fusions",
is the open question for attention masking and final-norm fusion.

## 2. There is no 4-context limit

Earlier pages here and in the repo claimed the amdxdna driver allows only 4
simultaneous `hw_context`s (max 2 per xclbin). Measured: **24 distinct xclbins**
(that is every xclbin on this disk) and **96 context objects** register and hold
simultaneously, with nothing failing at either count. Every xclbin on this disk
holds exactly **1** kernel, so "max 2 per xclbin" had no instance here either.

What is true: amdxdna **serialises execution**.

| same four Qwen GEMMs | enqueued together, then wait | one at a time |
|---|---|---|
| 102.6 ms | 103.8 ms | — |

No overlap. Consequences worth re-reading:

* per-layer weight baking is **not blocked** by context count (~24 needed, 24
  available). It stays unattractive for the measured reason instead: the weight
  copy is ~0.03 ms against ~60 ms of GEMM.
* fusion is a **perf win**, argued on dispatch overhead and intermediate traffic
  — not a necessity forced by a context budget, because there is no budget.

## 3. dtype: the lowering boundary is joint, not a dtype limit

`mm.cc` declares exactly seven combos — `i8→{i8,i16,i32}`, `i16→{i16,i32}`,
`bf16→{bf16,f32}` — and **all seven compile** at M=4096 K=1024 N=4096, tiles
64x64x32, `n_aie_cols=4`. Throughput from **one interleaved run** (15 rounds,
every kernel warmed first, minimum per combo — so run drift cannot favour one
dtype):

| dtype_in → dtype_out | ms | GOP/s |
|---|---|---|
| i16 → i16 | **58.2** | **590.7** |
| bf16 → bf16 | 58.6 | 586.3 |
| i8 → i16 | 58.7 | 585.3 |
| bf16 → f32 | 94.9 | 362.2 |
| i8 → i32 | 101.0 | 340.3 |
| i16 → i32 | 106.1 | 323.9 |

`i8 → i8` is unmeasured: its xclbin compiled but the 7th concurrent hw-context
failed to create in that run.

**bf16 and i8→i16 and i16→i16 are indistinguishable (within 1 %)**; the effect
that costs ~1.8× is **int32 output**. bf16 stays the dtype of choice — it ties
the integer combos on speed while carrying ~8 bits of mantissa, and the usual
way to recover accumulation headroom (i32 output) is the expensive path.

Earlier text here said `i16→i32` / `i8→i32` "do not lower at all" for wide N. They
do lower — at N=4096. Holding `dtype_in=i16` and tiles fixed while sweeping N:

| dtype_out | N=2048 | N=3072 | N=4096 | N=6144 | N=8192 |
|---|---|---|---|---|---|
| i32 | OK | OK | **OK** | fail | fail |

So the boundary depends on **(N, tile, dtype_in, dtype_out) together** — neither
a dtype limit nor an N limit on its own: at N=6144/64x64x32 `bf16→bf16` lowers
while `i16→i32` does not. (`i16→i16` at N=6144 remains unmeasured. A claim here
that "`i16→bf16` does not lower at any N" was **retracted** — `mm.cc` never
advertises that pair, so the probe asked the harness an unsupported question.)

**No quantisation win exists** at these tiles, matching the negative AIE2 MMUL
test — the narrow integer combos tie bf16, and quantising only buys headroom
problems. Measured numbers for the same config in *separate* per-dtype runs (59.6 /
66.6 / 89.8 / 95.6 / 97.9 ms) are kept in the repo file for the record, but they
are **not** comparable to each other: NPU timings drift by tens of percent between
runs, and the interleaved table above supersedes them.

Method trap that produced an earlier bad table: the mlir-aie `Makefile` names the
kernel object **`mm_<m>x<k>x<n>.o` with no dtype in it**, so a `make` at a new
dtype silently relinks the previous dtype's object. `make clean` per dtype is
mandatory.

## 4. Cost split of the real 28-layer Qwen forward

Availability is only half the question — is the missing glue worth buying?
Measured, one forward at batch 64 / seq 64 (5084 ms wall, 79.4 ms/text):

| component | ms | share |
|---|---|---|
| device — 112 GEMM calls, 29.6 ms each | 3314 | 65.2 % |
| `rmsnorm` (113 calls) | 750 | 14.8 % |
| `apply_rope` (56 calls) | 456 | 9.0 % |
| host fp32 attention matmul + permute/repeat + mask | 474 | 9.3 % |
| `silu` (28) / `softmax` / bf16↔numpy crossings | 90 | 1.8 % |

* **rmsnorm + rope = 1.21 s of 5.08 s (~24 %)** — in exactly the two ops with
  native `NPU1()` kernels. Worth attempting, pending the numerical check.
* The **host fp32 attention** is 15.0 GMAC per forward on CPU, where ~590 GOP/s
  bf16 is available on the NPU. A fused attention is the real prize — and the
  piece the toolchain answers 4203 to (see §3 of the repo file).

Method: device time timed at the single runner every GEMM passes through; glue
timed by wrapping the functions the real `forward()` calls. Shares from **one**
run — ratios trustworthy, absolute ms not comparable across runs.

## Reproduction

```bash
cd programming_examples/ml        # vendored tree, staged writable in the container
python rmsnorm/rmsnorm.py   -d npu -s 64 -e 1024
python layernorm/layernorm.py -d npu -r 64 -c 1024
python rope/rope.py         -d npu -s 64 -e 128
python swiglu/swiglu.py     -d npu -l 4096 -co 4
python gelu/gelu.py         -d npu -l 4096 -co 4 -ch 1   # -ch must be 1 or 2
```

```bash
make clean && make use_iron=1 dtype_in=bf16 dtype_out=bf16 \
  M=4096 K=1024 N=4096 m=64 k=64 n=32 n_aie_cols=4 \
  build/final_4096x1024x4096_64x64x32_4c.xclbin
```

## Measurement rule that applies everywhere here

Never compare NPU wall times across separate runs — they drift by tens of percent.
Interleave the kernels inside one run (as the 102.6 / 103.8 ms pair above does)
or do not compare.
