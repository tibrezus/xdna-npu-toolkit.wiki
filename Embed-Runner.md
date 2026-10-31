# Embed-Runner

How `xdna-npu embed-run` loads a compiled NPU model, and how to validate it.

## Model layout

Place a Phoenix-compiled model (from [[Compile-Embeddings]]) under:

```
~/.local/share/ryzen-ai-models/<name>/
  model_compiled.onnx
  cache/
  tokenizer/          # copy the HF tokenizer here
  vitisai_config.json # device: "phx"
```

## Run

```bash
xdna-npu embed-run "hello" --model <name>        # NPU
xdna-npu embed-run "hello" --cpu --model ./all-MiniLM-L6-v2/model.onnx --tokenizer ./all-MiniLM-L6-v2
```

**Validate against the CPU reference:** the NPU vector must match the CPU
vector within quantization tolerance (cosine > ~0.98 typical). This
validation is exactly why the CPU reference backend exists.

## The runtime wiring (reference)

The runner configures onnxruntime like this:

```python
so = ort.SessionOptions()
so.add_session_config_entry("dd_root", <ryzenai_dynamic_dispatch pkg>)   # 4x4/PHX kernels
so.add_session_config_entry("dd_cache", <cache dir>)
so.register_custom_ops_library(<voe/lib/libcustom_op_library.so>)
s = ort.InferenceSession(model, so,
    providers=["VitisAIExecutionProvider"],
    provider_options=[{"config_file": <vaip.json>, "cache_dir": <cache>, "enable_preemption":"0"}])
```

where `vaip.json` pins `device: "phx"` for this hardware.
