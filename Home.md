# xdna-npu-toolkit wiki

Detect, validate, enable, and run inference on the **AMD XDNA NPU on Linux** —
with an honest, machine-specific verdict on what's feasible.

## Start here

- **[[Embeddings]]** — the complete step-by-step record of getting embedding/transformer inference running on a Ryzen 7 7840HS (Phoenix, XDNA 1).
- **[[Compile-Embeddings]]** — the one remaining gate: compiling an embedding model for Phoenix.
- **[[Embed-Runner]]** — how `xdna-npu embed-run` loads and validates a compiled model.
- **[[Benchmarks]]** — the honest, same-precision NPU vs CPU verdict.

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

- Issues track every step of the investigation: https://github.com/tibrezus/xdna-npu-toolkit/issues
- The companion LLM analysis: https://github.com/tibrezus/FastFlowLM
