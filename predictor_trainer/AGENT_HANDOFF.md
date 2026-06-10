# Predictor Trainer Handoff

## Project Purpose

This project trains a lightweight predictor on intermediate LLM activations. The predictor consumes a short activation history and predicts either:

- the next activation directly, or
- the delta between the next activation and the last input activation.

The downstream goal is communication optimization: use the predictor to reconstruct a close approximation of the next activation, then transmit only the residual.

## Current Model Options

Model selection is controlled by `model_type` in [config.py](/home/zmx/dev/split_trans/predictor_trainer/config.py).

### 1. GRU Predictor

Structure:

- `Linear(act_dim -> gru_model_dim)`
- `GRU(input_size=gru_model_dim, hidden_size=gru_hidden_dim, num_layers=gru_num_layers)`
- `Linear(gru_hidden_dim -> act_dim)`

### 2. Single-Layer Transformer Predictor

Structure:

- `Linear(act_dim -> transformer_model_dim)`
- learned positional embedding
- 1-layer causal Transformer encoder block
  - multi-head self-attention
  - residual + layer norm
  - feed-forward network
  - residual + layer norm
- take last token
- `Linear(transformer_model_dim -> act_dim)`

Constraint:

- `transformer_model_dim % transformer_num_heads == 0`

## Prediction Target

Controlled by `prediction_target` in [config.py](/home/zmx/dev/split_trans/predictor_trainer/config.py).

Supported modes:

- `delta`
  - target is `next_activation - last_input_activation`
- `next_activation`
  - target is the next activation directly

This affects both training target construction and validation loss computation.

## Data Format

Training and validation data are stored in `.safetensors` files.

Metadata maps `sample_id` to file membership. Expected metadata entries look like:

```json
{
  "sample_0": {
    "length": 128,
    "file": "activations_00000.safetensors",
    "original_sample_id": "..."
  }
}
```

The code supports metadata loading through [dataset.py](/home/zmx/dev/split_trans/predictor_trainer/dataset.py).

## Training Pipeline

Main entry: [train.py](/home/zmx/dev/split_trans/predictor_trainer/train.py)

High-level flow:

1. Load config.
2. Optionally resume from checkpoint.
3. Infer `act_dim` from real data if starting from scratch.
4. Build GRU or Transformer model.
5. Iterate over train `.safetensors` files one at a time.
6. For each file:
   - load file into memory
   - gather all `(sample_id, start_idx)` subsequences in that file
   - optionally shuffle subsequences
   - train with `DataLoader`
   - save `latest.pt`
   - release memory
7. Run validation at epoch end.
8. Save `best.pt`, optional `epoch_N.pt`, and final `latest.pt`.

Training uses teacher-forced fixed-window supervision:

- input is a length-`input_len` activation window
- target is the corresponding next-step target defined by `prediction_target`

## Validation Pipeline

Validation is file-streaming and does not prebuild a large global index map.

Current behavior:

- iterate each validation sample sequentially
- initialize context with the first `input_len` true activations
- at each step, feed the latest `input_len` true activations into the model
- predict the next step
- compute metrics
- append the true next activation into the running context

Important detail:

- validation uses a fixed-length sliding window over a growing teacher-forced prefix
- it does **not** feed model predictions back into context
- it does **not** keep GRU hidden state across validation steps

## Validation Metrics

Validation metric selection is controlled by `val_metrics` in [config.py](/home/zmx/dev/split_trans/predictor_trainer/config.py).

Available metric groups:

- `delta_mse`
- `cosine_similarity`
- `residual_energy_ratio`
- `residual_l1_ratio`
- `near_zero_fraction`
- `quantized_entropy`
- `bits_per_element`
- `reconstruction_mse`

Current summary output is written to:

- terminal
- `train_log.jsonl`
- `val_summary.log`

Metric naming in the text summary includes:

- `Loss`
- `Delta MSE`
- `Cosine Similarity`
- `Energy Ratio vs Raw`
- `L1 Ratio vs Raw`

## CPU / Threading Controls

CPU usage is not primarily from `DataLoader`, because `num_workers` is typically `0`.

Most CPU utilization comes from PyTorch and BLAS/OpenMP thread pools. This project now exposes:

- `torch_num_threads`
- `torch_num_interop_threads`

These are applied at startup in [train.py](/home/zmx/dev/split_trans/predictor_trainer/train.py) through:

- `torch.set_num_threads(...)`
- `torch.set_num_interop_threads(...)`

And also via environment variables:

- `OMP_NUM_THREADS`
- `MKL_NUM_THREADS`
- `OPENBLAS_NUM_THREADS`
- `NUMEXPR_NUM_THREADS`

## Checkpointing

Checkpoint files are standard PyTorch `.pt` files and contain:

- `model_state_dict`
- `optimizer_state_dict`
- `epoch`
- `global_step`
- `act_dim`
- `best_val_loss`
- `config`
- `next_file_index`

Checkpoint types:

- `latest.pt`
  - always updated
- `best.pt`
  - updated only when validation improves
- `epoch_N.pt`
  - saved only according to `checkpoint_save_interval`

`best.pt` is a real standalone file, not a symlink.

## Resume Behavior

Resume flag:

```bash
python train.py --resume-from checkpoints/.../latest.pt
```

Important behavior:

- when resuming, checkpoint `config` is loaded first
- then CLI arguments override selected fields

Supported CLI overrides currently include:

- `--metadata-path`
- `--safetensor-dir`
- `--val-metadata-path`
- `--val-safetensor-dir`
- `--save-dir`
- `--num-epochs`
- `--batch-size`
- `--learning-rate`
- `--torch-num-threads`
- `--torch-num-interop-threads`

Example:

```bash
python train.py --resume-from checkpoints/best.pt --learning-rate 1e-5
```

## Logging

Generated logs include:

- `train_log.jsonl`
  - structured event log
- `val_summary.log`
  - readable validation summary

There is also a helper script to inspect checkpoint config:

- [print_checkpoint_config.py](/home/zmx/dev/split_trans/predictor_trainer/print_checkpoint_config.py)

Usage:

```bash
python print_checkpoint_config.py checkpoints/best.pt
```

## Numerical Stability

The training and validation paths include fail-fast NaN/Inf checks in [trainer.py](/home/zmx/dev/split_trans/predictor_trainer/trainer.py).

Checks cover:

- input tensor
- target tensor
- model output
- loss

When non-finite values are detected, training raises immediately and prints tensor statistics for diagnosis.

## Files of Interest

- [config.py](/home/zmx/dev/split_trans/predictor_trainer/config.py)
  - all runtime configuration
- [dataset.py](/home/zmx/dev/split_trans/predictor_trainer/dataset.py)
  - metadata loading and training dataset
- [model.py](/home/zmx/dev/split_trans/predictor_trainer/model.py)
  - GRU and Transformer predictor implementations
- [trainer.py](/home/zmx/dev/split_trans/predictor_trainer/trainer.py)
  - training loop, validation metrics, checkpoint helpers, NaN/Inf checks
- [train.py](/home/zmx/dev/split_trans/predictor_trainer/train.py)
  - main orchestration

## Known Operational Notes

- Switching `model_type` between `gru` and `transformer` is not compatible with resuming from old checkpoints of the other model type.
- `best.pt` is chosen by the current validation main metric, which is `predictor_delta_mse` when available, otherwise validation `loss`.
- Validation can become CPU-heavy if compression-related metrics are enabled.
- Transformer training can be numerically sensitive; lowering learning rate is usually the first stabilization step.

## Minimal Start Commands

Start from scratch:

```bash
python train.py
```

Resume latest:

```bash
python train.py --resume-from checkpoints/latest.pt
```

Resume best with lower LR:

```bash
python train.py --resume-from checkpoints/best.pt --learning-rate 1e-5
```
