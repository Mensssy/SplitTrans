# Predictor Deployment Guide

## Checkpoint Fields To Use

Use these fields from the `.pt` checkpoint:

```python
checkpoint["model_state_dict"]
checkpoint["act_dim"]
checkpoint["config"]
```

`act_dim` is the last dimension of the activation tensor expected by the predictor.

`config` is needed to rebuild the same predictor architecture.

## Load Model

```python
import torch

from config import TrainingConfig
from train import build_model

checkpoint_path = "checkpoints/.../best.pt"
checkpoint = torch.load(checkpoint_path, map_location="cpu")

config = TrainingConfig(**checkpoint["config"])
act_dim = int(checkpoint["act_dim"])

model = build_model(config, act_dim)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

device = torch.device("cuda")
dtype = torch.bfloat16
model = model.to(device=device, dtype=dtype)
```

Every activation passed into the predictor must satisfy:

```python
activation.shape[-1] == act_dim
```

## Model Output

The model output is the predicted activation:

```python
pred_activation: [B, act_dim]
```

Use it directly:

```python
residual = true_activation - pred_activation
reconstructed_activation = pred_activation + decoded_residual
```

## GRU Predictor

The GRU predictor is stateful.

Warm up with historical activations:

```python
history: [B, input_len, act_dim]
```

```python
history = history.to(device=device, dtype=dtype)

with torch.inference_mode():
    _, hidden = model.encode(history)
```

Predict the next activation:

```python
with torch.inference_mode():
    pred_activation = model.predict_from_hidden(hidden)
```

After the current activation is available, update the GRU state:

```python
activation_for_state: [B, act_dim]
```

```python
activation_for_state = activation_for_state.to(device=device, dtype=dtype)

with torch.inference_mode():
    _, hidden = model.encode(activation_for_state.unsqueeze(1), hidden)
```

Repeat predict/update for each next activation.

## Transformer Predictor

The Transformer predictor uses a fixed input window.

Input:

```python
window: [B, input_len, act_dim]
```

Predict the next activation:

```python
window = window.to(device=device, dtype=dtype)

with torch.inference_mode():
    pred_activation = model(window)
```

Use the latest `input_len` activations as the next window for the following prediction.
