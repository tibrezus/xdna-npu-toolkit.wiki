# Qwen3 GEMM kernels — verified, and not rebuildable

The NPU path for `qwen3-0.6b` uses four fused bf16 GEMMs, loaded by
`serve/qwen_backend.py` from `iron/gemms/qwen-gemms-bf16/` (published at
`mrtib/phoenix-npu1-iron-kernels`, `kernels/qwen-gemms-bf16/`).

```
  qkv     1024 -> 4096   (m=128 tile)
  o       2048 -> 1024   (m=128 tile)
  gate_up 1024 -> 6144   (m=64 tile)
  down    3072 -> 1024   (m=64 tile)
M = 4096 (batch 64 x seq 64). Four shapes is the amdxdna 4-context limit.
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

## Do not expect to rebuild them

Nothing in the repo, and nothing on the host, records how these artifacts were
produced — no build script, no log, no matching `.mlir`/`.prj`. Under
`mlir_aie==1.3.2` + the current `llvm-aie` nightly, the `single_core` design (both
`placed` and IRON variants) fails lowering at the tiles above:

```
M4096 K1024 N6144 m64  k64 n32  -> aie.dma_bd  Size 3 exceeds [1:64]
M4096 K1024 N6144 m128 k64 n32  -> aie.dma_bd  Size 3 exceeds [1:64]
M4096 K1024 N6144 m32  k32 n96  -> aie.dma_bd  Size 1 exceeds [0:1023]
M4096 K1024 N6144 m128 k64 n96  -> aie.tile    allocated buffers exceeded available memory
```

The first gate fires on `<size = 192, stride = 0>`, and **192 = N/n** — the *column*-tile
count. So the deciding parameter is `n`, not `m`; the earlier note blaming `m=128` on
"wide N" is wrong and has been corrected in both the kernels README and
`serve/qwen_backend.py` (PR #55, issue #28).

Two lowering gates sit in series and no parameter set found passes both. Until provenance
is recovered, **the published artifacts are the supported way to use the Qwen path.**
Anyone wanting a rebuild should supply the original invocation or the source `.mlir`.

## Running them

Device work needs a consistent XRT triple; the host pair is ABI-mismatched, so use the
container-local stack (see [[Home]]) — every measurement above ran inside it.

Note: the Qwen3 weights are **not** present under `XDNA_HOME/weights` on this box, so the
end-to-end `engine bench -m qwen3-0.6b` path was **not** exercised here. The numbers above
are kernel-level (GEMM correctness + timing) only — they show the kernels are correct, but
they do **not** cover whether the full Qwen model runs. The report "unable to use it with
qwen3-0.6b" could equally be a tokenizer/pooling/weights problem, and this measurement
neither confirms nor rules that out.
