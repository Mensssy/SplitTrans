# Activation Capture

`capture_activations.py` reads a jsonl dataset, runs offline inference with a local HuggingFace model, captures one transformer layer's hidden states, and saves activations into sharded `.safetensors` files plus `metadata.json`.

## Config Priority

Configuration is merged in this order:

1. built-in defaults
2. values from `--config`
3. explicit CLI arguments

That means CLI arguments override the config file.

## Input Format

Each jsonl line must be:

```json
{"sample_id": "xxx", "text": "some text"}
```

The script reads the first `max_samples` valid samples.

## Offline Model Loading

Set `model_path` to a local model directory. The script always uses `local_files_only=True` and never tries to download from Hugging Face. If the directory is missing or incomplete, it fails immediately.

For larger models, the script loads with `device_map="auto"` plus an explicit `max_memory` budget per visible GPU. It also runs `accelerate.infer_auto_device_map(...)` in verbose mode for diagnostics, so you can compare the planner result with the actual runtime placement. Per visible GPU, it reserves `gpu_memory_margin_gib` GiB and uses the rest for model loading.

## Startup Self-Test

After loading the model, the script runs a short generation test before processing the dataset. The default prompt is `你是谁？`, and the generated text is printed to stdout so you can confirm the model works normally.

You can override it with `startup_test_prompt` and `startup_test_max_new_tokens`.

## Logging

Default logging is concise and only shows the current stage, sample progress, flush events, and the final metadata path.

Set `ACT_CAPTURE_VERBOSE=1` to enable detailed logs, including:

- sharding diagnostics
- per-GPU memory diagnostics
- startup self-test details
- generated text for each processed sample

## Example

```bash
python capture_activations.py --config config.json
```

```bash
python capture_activations.py \
  --config config.json \
  --layer 12 \
  --max_samples 20 \
  --output_dir outputs_layer12
```
