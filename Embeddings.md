# Embeddings on the AMD XDNA 1 NPU (Phoenix) — Walkthrough

> **One-line status:** unlike LLMs (whose runtimes reject Phoenix outright),
> the AMD **VitisAI runtime supports XDNA 1 for embedding/transformer
> inference**. The EP initializes on the NPU. The only remaining gate is
> *model compilation* — see [[Compile-Embeddings]].

## Prerequisites

- An AMD XDNA 1 NPU: Ryzen 7040 (Phoenix, e.g. **7840HS**) or 8040 (Hawk Point).
- Kernel 6.11+ with `amdxdna` (best on 7.x), `linux-firmware` for `amdnpu/*`.
- `xrt` + `xrt-plugin-amdxdna` (Arch: `sudo pacman -S xrt xrt-plugin-amdxdna`).
- `xdna-npu enable` (memlock fix + NPU performance power mode), then
  `xdna-npu doctor` — all checks PASS, reporting `XDNA 1`, `5 cols`,
  `AIE-ML (AIE2)`.

## Why embeddings are different from LLMs

LLM runtimes (FastFlowLM, Lemonade 10) ship precompiled `.xclbin` overlays
built for **XDNA 2** (Strix: 8 columns, AIE2P). A 5-column Phoenix AIE-ML
array cannot load them and there's no open AIE overlay compiler — see
[FastFlowLM XDNA1 feasibility](https://github.com/tibrezus/FastFlowLM/blob/docs/xdna1-feasibility/docs/XDNA1-FEASIBILITY.md).

Embeddings/CNNs/transformers take a **different, public, Phoenix-supported
path**: AMD's VitisAI Execution Provider stack. Evidence (all from the
installed wheels):

| Signal | Where | What it shows |
|---|---|---|
| `voe` branches on `device in ["phx","stx"]` | `voe/passes/fuse_MATMULINTEGER.py` | Phoenix is a first-class target |
| `4x4` design param selected | `voe/passes/op_fusion.py` | `4x4` = the PHX/HPT partition |
| AIE-ML (Phoenix) + AIE2P (Strix) kernels | `ryzenai_dynamic_dispatch/include/xaiengine/` | both gens shipped |
| Public pip index, **no account gate** | `pypi.amd.com/ryzenai_llm/1.7.1/linux/simple/` | the whole runtime is downloadable |

## Install and prove it

```bash
uv python install 3.12          # the AMD wheels are cp312
xdna-npu embed-setup            # installs from pypi.amd.com, then probes the EP
xdna-npu embed-check
```

Expected on a 7840HS — **the headline result**:

```
✓ EP listed by onnxruntime : True
✓ EP initializes on NPU   : True
providers                   : VitisAIExecutionProvider, CPUExecutionProvider
at-runtime compile available: False (deployment-only build)
```

## The two embedding backends

**CPU reference — works today.** Runs the same ONNX model on CPU via stock
onnxruntime; it is the ground truth the NPU run must match, and a usable RAG
backend in its own right:

```bash
xdna-npu embed-export sentence-transformers/all-MiniLM-L6-v2   # correct export, see gotcha
xdna-npu embed-run "a cat sat on the mat" --cpu --model ./all-MiniLM-L6-v2/model.onnx --tokenizer ./all-MiniLM-L6-v2
```

Verified (MiniLM-L6-v2, 384-d): paraphrase cosine 0.525, unrelated 0.346 —
matches the PyTorch reference; masked mean-pooling is correct.

> **Export gotcha:** `torch.onnx.export(model, dict(inputs), ...)` produces a
> graph whose outputs saturate (cosine ~0.99 between any two inputs) because
> kwargs aren't wired positionally. Export a thin **positional wrapper** (see
> `xdna_npu/export_model.py`).

**NPU — ready, blocked only on a compiled PHX model** (see [[Embed-Runner]]).

## The one gate: model compilation

The public Linux wheels are a **deployment-only** build: they *run* a
pre-compiled model but cannot compile one. Two ways forward:

- **(Recommended) A pre-compiled PHX embedding model.** None ships publicly
  yet (the lone HF model, `amd/NPU-Nomic-embed-text-v1.5-ryzen-strix-cpp`, is
  Strix-only) — publishing one is the single highest-value unblock.
- **Compile your own** with AMD's account-gated installer — full guide in
  [[Compile-Embeddings]].

## Reproduce the whole thing

```bash
xdna-npu doctor          # 1. detect + validate the NPU stack
xdna-npu enable          # 2. memlock + performance power mode
xdna-npu embed-setup     # 3. install the AMD VitisAI stack
xdna-npu embed-check     # 4. prove the EP initializes on the NPU
xdna-npu embed-export sentence-transformers/all-MiniLM-L6-v2
xdna-npu embed-run "test" --cpu --model ./all-MiniLM-L6-v2/model.onnx --tokenizer ./all-MiniLM-L6-v2
# 5. NPU path: blocked only on a compiled PHX model
```

## Open work

- Publish a PHX-compiled embedding model (see issues).
- Wire the compile step into `xdna-npu embed-compile` once the compiler is
  obtainable without an account.
- More architectures (E5/GTE/BGE) in the export/compile matrix.
- Honest NPU vs CPU vs iGPU benchmarks — current verdict in [[Benchmarks]].
