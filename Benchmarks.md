# Benchmarks — the honest, same-precision verdict

> Correction of the earlier "NPU beats CPU 2.7×" claims, which compared
> NPU-bf16 against CPU-**fp32**. The honest same-precision comparison
> (bf16 vs bf16) shows **CPU bf16 beats the NPU** on this hardware.
>
> A later correction superseded the *fastest* column: the Radeon 780M iGPU
> (gfx1103, reachable from stock torch via HIP — no ROCm install) beats CPU
> bf16 by ~9× on the same model. On XDNA 1 hardware the ordering is
> **gpu > cpu > npu**, and the NPU's case is power/CPU-offload, not speed.

## The fair comparison (all bf16, batch 64, seq 64, same hardware)

| model | torch CPU fp32 | torch CPU **bf16** | NPU bf16 | NPU vs CPU-bf16 |
|---|---|---|---|---|
| MiniLM-L6-v2 | 2.89 ms/txt | **1.23 ms/txt** | 3.34 | CPU **2.72× faster** |
| Qwen3-Embedding-0.6B | 89.3 ms/txt | **49.1 ms/txt** | 92.3 | CPU **1.88× faster** |

## The accelerator row (measured, same box, `xdna-embed bench -b all`)

Stock `torch` sees the iGPU as a CUDA device through HIP
(`AMD Radeon 780M Graphics (11, 0)`), so no ROCm stack is required. MiniLM
at 384 texts, batch sizes 1/8/32/64:

| backend | ms/text (b1 / b8 / b32 / b64) |
|---|---|
| **gpu** (gfx1103) | 2.96 / 1.08 / 1.01 / **0.99** |
| cpu | 14.19 / 9.75 / 9.14 / 9.27 |
| npu | ~3.03 on a healthy stack; **unavailable** when `xrt` and `xrt-plugin-amdxdna` are an ABI-mismatched pair |

With the opt-in compiled forward (`--compile`, `torch.compile` reduce-overhead),
the accelerator gets a further **1.6-1.7×** at batch>=8 (0.65 vs 1.04 ms/text at
64; batch=1 unchanged). Cold compile is ~8.1 s, so it pays off on a server,
not a one-shot call.

Steady state (batch 64): the accelerator is **~9.4×** over CPU bf16 and
**~3×** over the NPU. `cos(gpu, cpu) = 0.9998` on Qwen3-0.6B with `last_token`
pooling, so the speed is not bought by a quality loss. The engine's `auto`
backend *measures* cpu/gpu/npu per machine and serves the winner; see
`engine/backends.py`.

`auto` and `gpu` agree within noise (auto: 2.88 / 1.07 / 0.99 / 0.93).
Calibration is paid **once** — at construction, visible on stderr
(`[auto] calibrated: cpu=26.4ms gpu=9.4ms -> gpu`) — and `bench -b all`
gives every backend its own process, so no row bills another backend's
startup. What does vary between runs is the first GPU work in a process
(HIP kernel compilation, clock ramp): rows are not warmup-matched across
processes, so compare a row to itself across runs, not to a neighbour row
from another run.

Measured end-to-end by the embedding engine (`engine/`), which `auto` mode
reproduces at runtime — it measures and picks the winner itself.

## Why CPU bf16 wins

1. **Zen 4 has native bf16 support** (AVX-512 BF16 / AMX); torch's oneDNN
   bf16 GEMM kernels hit a large fraction of the 8 cores' bf16 throughput.
2. **No host↔device tax.** CPU runs fully fused in-place; the NPU path pays
   ~112 dispatches/forward (Qwen; see [[Qwen-Kernels]] for the four GEMM shapes),
   torch↔numpy conversions at every Linear,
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
