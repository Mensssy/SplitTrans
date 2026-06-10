# Cacheable Transformer Predictor Deployment

## Checkpoint Fields

Use these fields:

```python
checkpoint["model_state_dict"]
checkpoint["act_dim"]
checkpoint["config"]
```

`checkpoint["config"]["model_type"]` must be:

```python
"cacheable_transformer"
```

## Load Model

```python
import torch

from config import TrainingConfig
from train import build_model

checkpoint = torch.load("checkpoints/.../best.pt", map_location="cpu")
config = TrainingConfig(**checkpoint["config"])
act_dim = int(checkpoint["act_dim"])

model = build_model(config, act_dim)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

device = torch.device("cuda")
dtype = torch.bfloat16
model = model.to(device=device, dtype=dtype)
```

Every activation must satisfy:

```python
activation.shape == [B, act_dim]
```

## Warmup Cache

Warmup activations:

```python
history: [B, input_len, act_dim]
```

Build cache:

```python
cache = None
history = history.to(device=device, dtype=dtype)

with torch.inference_mode():
    for pos in range(history.shape[1]):
        cache = model.encode_step(history[:, pos, :], cache)
```

## Predict Next Activation

```python
with torch.inference_mode():
    pred_activation = model.predict_from_cache(cache)
```

Output:

```python
pred_activation: [B, act_dim]
```

## Update Cache

After the current activation is available:

```python
activation_for_state: [B, act_dim]
```

Update:

```python
activation_for_state = activation_for_state.to(device=device, dtype=dtype)

with torch.inference_mode():
    cache = model.encode_step(activation_for_state, cache)
```

Repeat:

```text
predict_from_cache(cache)
encode_step(activation_for_state, cache)
```

## Residual

```python
residual = true_activation - pred_activation
```

## Reconstruction

```python
reconstructed_activation = pred_activation + decoded_residual
```

