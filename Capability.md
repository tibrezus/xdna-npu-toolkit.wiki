# What this NPU can actually do

Measured on this box: AMD Ryzen 7 7840HS, **XDNA1** (fw 1.5.5.391), 5 AIE columns,
inside `xdna-npu-stack:46` (mlir-aie 1.3.2 / llvm-aie 22.0.0.20261209), against the
vendored tree `~/source/NPU/iron/mlir-aie/v132`.

Full detail: [`iron/results/npu-capability-coverage.md`](https://github.com/tibrezus/xdna-npu-toolkit/blob/main/iron/results/npu-capability-coverage.md). This page is the summary, plus the three claims it corrects.

## 1. Vector ops on XDNA1 — narrower than first believed

The open tree's `programming_examples/ml/` ships rmsnorm, layernorm, rope, swiglu,
gelu, silu, softmax. An earlier version of this page said "all seven compile and
run on hardware". **That was wrong** and is corrected below: the check that was
run is each example's `.py`, which only *resolves MLIR* — it never compiles the
kernel object, never produces an xclbin, never touches the device.

Compiling the kernels for AIE2 (`make devicename=npu build/<kernel>.o`), then
building an xclbin and driving it from pyxrt:

| op | AIE2 kernel object | xclbin built | ran on device | numerically checked |
|---|---|---|---|---|
| **rope** | compiles | yes | **yes** | **cos = 0.99999022** vs its own interleaved formula at θ=1e6 |
| **silu** | compiles | yes | **yes** | **cos = 0.99999666** vs `x·sigmoid(x)` |
| gelu / softmax / swiglu | object compiles | not driven end-to-end | — |
| **layernorm** | object compiles | **link fails**: `ld.lld: error: undefined symbol: sqrtf` | — |
| **rmsnorm** | **does not compile for AIE2** (`aie::accum<__acc32,16>::operator=` — no matching overload) | — | — |

**rope: correct, but not drop-in.** The kernel rotates **even/odd interleaved
pairs**; `serve/qwen_forward.py:apply_rope` rotates **half-split**. Measured against
Qwen's layout: **cos = 0.579**. Adopting it needs a permutation on the 28×2 q/k
tensors — comparable in cost to the 456 ms it would save.

**The norm kernels take no weight tensor at all.** Signatures are
`rms_norm(input, output, cols)` / `layer_norm(input, output, cols)` with
`gamma = 1.0f`, `beta = 0.0f` hardcoded. Qwen's norms are **affine** (measured:
`layers.0.post_attention_layernorm.weight` spans −1.49…1.07, 56 norm tensors), so
even a successful build would compute the wrong operation. Getting a usable RMSNorm
means **writing** an AIE2 kernel (or folding the weight into the adjacent GEMM).

So on this box: **rope and silu are real and verified**; the norm ops Qwen needs
most (rmsnorm, 750 ms/forward) have **no as-shipped AIE2 path**.

`aie.mm` fused with `aie.add` (bias) or `aie.max` (ReLU) returns **4203**
("no available kernel"), while the eltwise ops alone and the GEMM alone lower fine.
**But that is not "no fusion" — the question is answered.**
`programming_examples/ml/conv2d_fused_relu` (`VPATH := aie_kernels/aie2`) compiles
and **builds `final.xclbin` (11145 B) for AIE2** on this box, and inside
`aie_kernels/aie2/conv2dk1.cc` the convolution and ReLU live in **one kernel body**
via `acc.mac(in_a, in_b)` accumulation written in C++ — not requested as
`aie.mm() + aie.max()` in the dialect. So the toolchain refuses **dialect-level**
fusion while **hand-written kernel-source** fusion is the supported route. That is
the path a fused attention (mask + softmax + V-mix) would have to take, and it is
a bigger commitment than picking a kernel off a shelf. (Caveat kept: that example's
own `test.py` run failed in this container on an API detail, so fusion *correctness*
is argued from kernel source + upstream intent, not re-measured here.)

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
