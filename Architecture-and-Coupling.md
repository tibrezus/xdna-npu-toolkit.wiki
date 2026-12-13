# Architecture and Coupling

How the toolkit is laid out, and the coupling a change must not silently break.
**This page is intentionally thin.** The decisions and the module inventory
already live in the repo (`CONTEXT.md`, `docs/adr/0001-*.md`…`0003-*.md`) as
comments pointing at them; re-stating them here would create a second home for
the same facts, which is the defect class this round of work is removing. What
belongs here is the layer above: how the packages touch things **outside** the
repo, and the measured properties of the coupling.

## Shape

Two production packages, split by what they may depend on:

| package | job | may import torch / need a device? |
|---|---|---|
| `xdna_npu` | can this machine run NPU work, and how do I reach it — detect, enable, validate, raw ioctl | no at import time; must work on a host with a broken XRT stack and no torch |
| `engine` | run the workload — an embedding server over compiled NPU kernels | yes; meaningless without both |

`engine` is the consumer of `xdna_npu`'s answers. Device discovery has **one**
home: `xdna_npu.ioctl.find_device_node()` (sorted glob + `os.access` R|W). `engine`
reaches it through the module attribute so stubbing the upstream function changes
what `engine` reports — that is what makes it a seam rather than a copy. Two
constants used to exist, one of them in `engine/cli.py` with the comment
"mirror backends for cmd_info". They were deleted, and availability now means
readable **and** writeable: the driver refuses an unreadable node.

## Frozen trees

`serve/` and `iron/` are **append-only measurement records**: a published number
is attributable only while the code and artifacts that produced it are unchanged.
Corrections land as new documents, or with the retraction kept visible — this repo
has corrected its own published claims repeatedly, which was only possible because
the prior measurement was preserved. CI encodes the boundary: full ruff on `engine`,
`--select F` only on `iron serve` (see ADR-0001).

Consequence for anyone proposing a cleanup: a "hardcoded paths / env names / dead
code" audit must **stop at the package boundary**. `serve/`'s `MINILM_WEIGHTS`,
absolute paths and bare-name mutual imports are part of the record.

## The one seam into the frozen tree

Production reaches `serve/` through exactly one mechanism, `engine/_frozen_seam.py`,
which puts the frozen directory on `sys.path`; `engine/backends.py` imports it and
is the only place allowed to. Seven lazy frozen imports depend on it. Measured
properties, recorded rather than assumed:

- resolves from a source checkout **and** from an installed wheel (both probed;
  an earlier claim that it did not work from a wheel was wrong);
- `sys.path` position 0 makes a local checkout win over a stale installed copy
  (probed with a marked decoy module);
- the shadowing hazard it creates is **dormant**: none of `serve/`'s 41 module
  names collide with a stdlib module, and nothing imports a bare colliding name
  today. The live near-miss is `serve/embed.py` vs `xdna_npu/embed.py` — use
  package-relative imports.

The alternative (rewrite the frozen import lines to be relative) was measured to
need **2 files**, not the whole tree — production's import closure is 5 modules —
and is still rejected because those 2 are the benchmark backends behind published
numbers. ADR-0002 records both options and the reason.

## Facts with one home

Duplicated facts drift silently, and this repo was already burned by one: the
retracted "rebuilt qkv is 3.5× slower" claim came from two code paths disagreeing
about compiled M. `engine/backends.py` is now the single source for
`NPU_COMPILED_M` / `NPU_MAX_SEQ` → `NPU_BATCH`, feeding both adapters, the server
default and the CLI default, and `check_npu_geometry()` asserts the model registry
against the compiled geometry **without hardware** — which is where a mismatch
would otherwise hide until a device call asserted inside frozen backend code.

The `qkv`/`o`/`gate_up`/`down` chunk-and-pad loop also had one home now, after
measuring the two copies as 88 % identical (`difflib` 0.881). Equivalence was
pinned two ways: the pre-refactor loop kept in a test and compared bit-for-bit
across 7 sizes × 2 batch widths, and a real-device run at the chunk boundaries
(130 texts → 64+64+2) against both the old and new tree in one session.
`iron/results/npu-refactor-equivalence.md`.

## Cross-repo touchpoints

- **`aie_kernels/` and `programming_examples/`** (mlir-aie checkout): the vector-op
  examples hardcode `VPATH := aie_kernels/aie2p` for rmsnorm/layernorm/rope, which
  is why those three fail for AIE2 while gelu/silu/swiglu/softmax (which switch
  on `devicename`) compile. See [[Capability]].
- **`~/source/NPU`** (`XDNA_HOME`): every compiled-kernel and weights path derives
  from it in production; `serve/` reads its own names (`XDNA_GEMM_ROOT`,
  `MINILM_WEIGHTS`, `QWEN_WEIGHTS`, `HF_HOME`). Two config vocabularies, kept
  apart deliberately — ADR-0003.
- **The Arch system site-packages** holds `pyxrt`; `engine` appends it *after* the
  torch import on purpose (before, Arch's slower torch shadows the venv build —
  a ~5× slowdown). Do not hoist that block.
