# Compile Embeddings for the XDNA 1 (Phoenix) NPU

The definitive guide for the **one remaining gate** on the embedding path:
turning a HuggingFace embedding model into a Phoenix-runnable compiled model.
Referenced from `xdna-npu embed-run`'s error message.

## Status

🟡 **The compiler is AMD-account-gated.** The public Linux wheels
(`pypi.amd.com`) are *deployment-only* — they run a compiled model but cannot
compile one:

```
F... vaiml_compile.cpp:633] Model compilation is not supported in a
deployment only installation. Please compile the model with a full installation.
```

## Path A (preferred): use a pre-compiled PHX model

Once a PHX-compiled embedding model exists on HuggingFace, **no compiler is
needed** — `xdna-npu embed-run --model <name>` runs it directly.

**There is no such model published yet.** The lone HF NPU embedding model
(`amd/NPU-Nomic-embed-text-v1.5-ryzen-strix-cpp`) is Strix/XDNA2-only.
Publishing `amd/<model>-phx` is the single highest-value unblock.

## Path B: compile your own with the gated installer

1. **Get the installer.** Sign in to `account.amd.com` (free AMD account) and
   download the Ryzen AI Software 1.7.1 package. This provides the full `voe`
   compiler + `quark` quantizer + VAIML flow.

2. **Export the model to ONNX correctly** (do NOT skip — a naive export
   saturates outputs; see [[Embeddings]]):
   ```bash
   xdna-npu embed-export sentence-transformers/all-MiniLM-L6-v2
   ```

3. **Quantize** to int8 (weights/activations) with `quark`, targeting `phx`:
   ```bash
   quark --model_dir ./all-MiniLM-L6-v2 --target phx --quant_int8 ...
   ```

4. **Partition + compile** to the PHX `4x4` overlay. The VAIML flow produces
   `model_compiled.onnx` + a `cache/` directory of compiled subgraphs.

5. **Place the output and run + validate** — see [[Embed-Runner]].
