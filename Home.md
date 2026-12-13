# xdna-npu-toolkit wiki

Detect, validate, enable, and run inference on the **AMD XDNA NPU on Linux** —
with an honest, machine-specific verdict on what's feasible.

## Start here

- **[[Embeddings]]** — the complete step-by-step record of getting embedding/transformer inference running on a Ryzen 7 7840HS (Phoenix, XDNA 1).
- **[[Compile-Embeddings]]** — the one remaining gate: compiling an embedding model for Phoenix.
- **[[Embed-Runner]]** — how `xdna-npu embed-run` loads and validates a compiled model.
- **[[Benchmarks]]** — the honest, same-precision NPU vs CPU verdict.

## Running device work when the host XRT pair is broken

`xrt` and `xrt-plugin-amdxdna` are separate packages; after an `xrt` upgrade the
two can share the `.2` ABI filename tag while being built against different cores,
so XRT dlopen-fails the plugin and **no** device can be opened. `xdna-npu doctor`
reports that as a FAIL naming both versions (existence was never loadability).

The mismatch is user-space, so it does not have to be fixed on the host:

```bash
./containers/npu-stack/run.sh                       # doctor inside the stack
./containers/npu-stack/run.sh python -m engine bench -m minilm -b npu
```

The image owns a consistent core + plugin + `pyxrt` + boost set, pinned by `BUILDINFO`
build dates — the same *version* from a newer build carries a different boost and
fails to load, so version matching is not enough. Only the `amdxdna` kernel module
and `/dev/accel/accel0` stay host-side (the node is world-writable), so no
privileged container, no `sudo`, no host writes. Measured inside it: `bench -b npu`
returns 3.21 ms/text at batch 64 — the healthy-stack figure this box could not
produce for months. The IRON wheels (`mlir_aie`, `llvm-aie`/Peano, `aiecc`) install
into the same image; a lowering repro additionally needs an mlir-aie checkout mounted.

## The headline

| Workload | XDNA 1 (Phoenix) | XDNA 2 (Strix) |
|---|---|---|
| **LLMs** (FastFlowLM/Lemonade) | ❌ not supported by any runtime | ✅ |
| **Embeddings / CNN / transformer** (VitisAI EP) | ✅ runtime supports it | ✅ |
| **Compiling your own model** | ⚠️ compiler is AMD-account-gated | ⚠️ same |

For embeddings, the only gate is *model compilation*. See
[[Compile-Embeddings]].

## Quick commands

```bash
xdna-npu doctor          # detect + validate the NPU stack
xdna-npu enable          # memlock fix + NPU performance power mode
xdna-npu embed-setup     # install the AMD VitisAI stack (Python 3.12)
xdna-npu embed-check     # prove the VitisAI EP initializes on your NPU
xdna-npu embed-export sentence-transformers/all-MiniLM-L6-v2
xdna-npu embed-run "hello" --cpu --model ./all-MiniLM-L6-v2/model.onnx --tokenizer ./all-MiniLM-L6-v2
```

## Why can't I run LLMs on XDNA 1?

LLM runtimes ship `.xclbin` overlays compiled for XDNA 2 only, and there is no
open AIE overlay compiler to rebuild them for Phoenix. Full analysis:
[FastFlowLM XDNA1 feasibility](https://github.com/tibrezus/FastFlowLM/blob/docs/xdna1-feasibility/docs/XDNA1-FEASIBILITY.md).

## See also

- Qwen3 GEMM kernels: verified correct on hardware, and the build invocation is **recovered** —
  [[Qwen-Kernels]]
- What this NPU can actually do (vector ops, dtype matrix, hw_context capacity):
  [[Capability]] — measured, and it has corrected several of this repo's own claims, twice (including one of mine).
- [[Architecture-and-Coupling]] — how the two packages are split, which trees are frozen, and the one seam into them (ADRs live in the repo).
- Issues track every step of the investigation: https://github.com/tibrezus/xdna-npu-toolkit/issues
- The companion LLM analysis: https://github.com/tibrezus/FastFlowLM
