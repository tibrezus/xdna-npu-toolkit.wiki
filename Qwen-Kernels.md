# Qwen3 GEMM kernels — verified, and not rebuildable

The NPU path for `qwen3-0.6b` uses four fused bf16 GEMMs, loaded by
`serve/qwen_backend.py` from `iron/gemms/qwen-gemms-bf16/` (published at
`mrtib/phoenix-npu1-iron-kernels`, `kernels/qwen-gemms-bf16/`).

```
  qkv     1024 -> 4096   (m=128 tile)
  o       2048 -> 1024   (m=128 tile)
  gate_up 1024 -> 6144   (m=64 tile)
  down    3072 -> 1024   (m=64 tile)
M = 4096 (batch 64 x seq 64). Four shapes is a design choice, not a driver limit:
this box holds 24 distinct xclbins / 96 `hw_context` objects at once (measured).
amdxdna **serialises kernel execution** instead — four GEMMs enqueued together
wait 102.6 ms, the same four run one at a time 103.8 ms. See [[Capability]].
```

## Correctness, measured on hardware (2026-12-11, container NPU stack)

Run through the repo's own `serve/fast_kernel.py`, vs an fp32 CPU reference:

```
 kernel      M      K      N   cos     rel      ms
      qkv   4096   1024   4096  0.999572   0.0365    51.8
        o   4096   2048   1024  0.998382   0.0611    15.4
  gate_up   4096   1024   6144  0.999572   0.0374   168.8
     down   4096   3072   1024  0.996448   0.0825    22.9
```

Layout probe (B = identity → output must equal A's first N columns): **max error
0.0000** on all four, so no transpose or stride bug.

Normalising per-element error by K puts every Qwen kernel in the same band as
MiniLM's healthy kernels:

```
 kernel      K      N   relMean   relMean/K
ffn1     384   1536   0.03902   1.016e-04
ffn2    1536    384   0.17193   1.119e-04
qkv     1024   4096   0.11247   1.098e-04   (qwen)
o       2048   1024   0.23300   1.138e-04   (qwen)
gate_up 1024   6144   0.11201   1.094e-04   (qwen)
down    3072   1024   0.35086   1.142e-04   (qwen)
```

So the `Qwen3 cos 0.80` in the kernels README is **end-to-end 28-layer accumulation**,
not a defective GEMM. The one genuine outlier is MiniLM's own `qkv` (6.7e-3).

A lower *runtime* M against a kernel compiled for a larger M is not wrong at the
GEMM level — measured identical quality at M=512 / 1024 / 4096. The dangerous direction
is a kernel compiled for a **smaller** M than the data (rows silently skipped), which
`serve/qwen_backend.py`'s `assert M == self.M` exists to stop.

## Rebuilding them (recovered -- see build_qwen_gemms.sh)

The invocation was recovered from the artifacts, not from memory: a surviving
`whole_array/build/` in the mlir-aie tree holds
`final_4096x3072x1024_64x64x32_4c.{xclbin,insts.txt}` **byte-identical (sha256)** to the
published `down.{xclbin,insts.txt}`. It is scripted at `iron/designs/build_qwen_gemms.sh`.

The parameter that makes lowering succeed is **`n_aie_cols`**. The `dma_bd` gate is on
the column-tile count **per AIE column**: `N/n/n_aie_cols <= 64`. Wide `gate_up`
(N=6144, n=32) is 192 tiles on one column -> `aie.dma_bd Size 3 exceeds [1:64]`; split
across four columns -> 48, which passes. `whole_array` defaults `n_aie_cols?=4`;
`single_core` has no such variable and runs one column, which is why every
`single_core` sweep below fails:

```
M4096 K1024 N6144 m64  k64 n32  -> aie.dma_bd  Size 3 exceeds [1:64]   (single_core)
M4096 K1024 N6144 m128 k64 n32 -> aie.dma_bd  Size 3 exceeds [1:64]   (single_core)
```

Recovered recipe: design `whole_array`, `use_iron=1`, `n_aie_cols=4`, `m/k/n` =
**128x64x32** for `qkv`/`o` and **64x64x32** for `gate_up`/`down` -- the `m` split is
confirmed by the insts arithmetic (`insts = 16 + 322*tiles`, tiles = M/m: 10320 B vs
20624 B), not inferred. `down` reproduces byte-for-byte; the other three build and pass
correctness but differ by sha256 because the published set used an older `llvm-aie`
nightly (xclbin payloads embed toolchain build ids). Rebuilt set on device (M=4096):

```
  qkv      K1024 N4096 cos=0.999360 rel/K=3.06e-05  106.5 ms   322.6 GOP/s
  o        K2048 N1024 cos=0.998338 rel/K=3.00e-05   14.2 ms  1211.7 GOP/s
  gate_up  K1024 N6144 cos=0.999349 rel/K=3.06e-05   46.1 ms  1118.9 GOP/s
  down     K3072 N1024 cos=0.996396 rel/K=2.98e-05   23.0 ms  1122.6 GOP/s
```

NPU timings drift between sessions, so cross-run comparisons are meaningless (my first
"qkv is 3.5x slower" claim was exactly that error). Interleaved head-to-head, one kernel
per round, best-of-6: published 94.7 ms vs rebuilt(m=128) 93.5 ms -- within noise. And
correctness in the real 28-layer forward, swapping only the rebuilt qkv via
`XDNA_QWEN_ROOT`: embeddings are **bit-identical** to the published-qkv run. The rebuilt
qkv is interchangeable.

### End-to-end: the 0.80 is measured accumulation, not a bad GEMM

Residual hidden state compared (NPU kernels vs an fp32 matmul reference through the
same numpy/torch glue, batch padded to the compiled M=4096) at increasing depth:

```
 layers kept   mean cos(h_npu, h_fp32ref)
     1         0.99378
     2         0.98944
     4         0.97844
     8         0.96035
    14         0.92430
    28         0.79616   (min over texts 0.73164)
```

Smooth and monotone -- no cliff at any layer -- so bf16 error compounds through 28
residual additions. Retrieval survives it: cross-backend top-1 is **8/8 in both
directions**, and the NPU's cross-text similarity (mean 0.42, max 0.61 over 8 texts)
stays clearly below self-similarity (1.0). The drift moves the scale, not the ordering.

**Measurement rule for this page:** never compare NPU wall times across separate runs
-- the same configuration re-ran at 9515 ms and 7776 ms (22% drift). Interleave
kernels within one run, or do not compare them.

## Running them

Device work needs a consistent XRT triple; the host pair is ABI-mismatched, so use the
container-local stack (see [[Home]]) — every measurement above ran inside it.

Note: the Qwen3 weights are **not** present under `XDNA_HOME/weights` on this box, so the
end-to-end `engine bench -m qwen3-0.6b` path was **not** exercised here. The numbers above
are kernel-level (GEMM correctness + timing) only — they show the kernels are correct, but
they do **not** cover whether the full Qwen model runs. The report "unable to use it with
qwen3-0.6b" could equally be a tokenizer/pooling/weights problem, and this measurement
neither confirms nor rules that out.
