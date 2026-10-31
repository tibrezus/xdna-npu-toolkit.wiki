# Benchmarks — the honest, same-precision verdict

> Correction of the earlier "NPU beats CPU 2.7×" claims, which compared
> NPU-bf16 against CPU-**fp32**. The honest same-precision comparison
> (bf16 vs bf16) shows **CPU bf16 beats the NPU** on this hardware.

## The fair comparison (all bf16, batch 64, seq 64, same hardware)

| model | torch CPU fp32 | torch CPU **bf16** | NPU bf16 | NPU vs CPU-bf16 |
|---|---|---|---|---|
| MiniLM-L6-v2 | 2.89 ms/txt | **1.23 ms/txt** | 3.34 | CPU **2.72× faster** |
| Qwen3-Embedding-0.6B | 89.3 ms/txt | **49.1 ms/txt** | 92.3 | CPU **1.88× faster** |

Measured end-to-end by the embedding engine (`engine/`), which `auto` mode
reproduces at runtime — it measures and picks the winner itself.

## Why CPU bf16 wins

1. **Zen 4 has native bf16 support** (AVX-512 BF16 / AMX); torch's oneDNN
   bf16 GEMM kernels hit a large fraction of the 8 cores' bf16 throughput.
2. **No host↔device tax.** CPU runs fully fused in-place; the NPU path pays
   ~112 dispatches/forward (Qwen), torch↔numpy conversions at every Linear,
   and ~2s of CPU glue (fp32 attention, RoPE, rmsnorm).
3. **NPU1 (Phoenix) is ~10 TOPS, 4 AIE columns** — silicon sized for
   *low-power always-on* inference (TOPS/W), not for beating a 65W 8-core
   CPU at dense batched GEMM.

## NPU dispatch overhead (int16 GEMV, batch=1)

The dispatch path itself is optimizable. gemv-288², exact vs numpy, Phoenix
(fw 1.5.5.391, XRT 2.21.75):

| path | ms/op | GOPS | speedup |
|---|---|---|---|
| per-call BO alloc + syncs (old `NpuKernel.run`) | 0.479 | 0.35 | 1× |
| pooled BOs (`run()`) | 0.223 | 0.74 | 2.1× |
| pipelined, 50 in flight (`run_many()`) | 0.120 | 1.38 | 4.0× |

Per-call `pyxrt.bo()` allocation is the largest cost; syncs are ~free; ~0.12 ms
is the driver-level floor. Batch=1 stays ~8× behind CPU even at the floor —
batching→GEMM or fusion remains the NPU's only win path.

## When to use the NPU anyway

**Power efficiency / CPU offload.** Use `-b npu` explicitly when you want to
free the CPU or run on battery, even if wall-clock is slower.
