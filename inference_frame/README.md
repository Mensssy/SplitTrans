# split_infer

一个用于实验 split inference 的模块化 LLM 推理框架。

第一版支持：

- HuggingFace `AutoModelForCausalLM`
- 单 batch greedy decoding
- 多个 split point
- split point 上的 `send_fn -> recv_fn`
- WikiText-2 prompt 数据集
- KV cache 加速生成

## 安装

```bash
pip install -r requirements.txt
```

GLM-4 本地 checkpoint 的 `config.json` 通常需要较新的 `transformers`。如果看到 `model_type 'glm4'` 无法识别，先确认版本：

```bash
pip show transformers
pip install --upgrade "transformers>=4.52.0"
```

## 基础使用

```python
from split_infer import InferenceEngine, SplitPoint


def send_fn(hidden_states, **kwargs):
    kwargs["sent"] = True
    return hidden_states, kwargs


def recv_fn(hidden_states, **kwargs):
    return hidden_states, kwargs


engine = InferenceEngine(
    model_name_or_path="/path/to/local/model",
    device="cuda",
    dtype="bfloat16",
    use_cache=True,
    max_input_tokens=512,
    max_total_tokens=576,
    split_points=[SplitPoint(layer_idx=0, send_fn=send_fn, recv_fn=recv_fn)],
)

print(engine.generate("The capital of France is", max_output_tokens=32))

print(
    engine.generate(
        "What is the capital of France?",
        max_output_tokens=32,
        apply_chat_template=True,
        system_prompt="You are a helpful assistant.",
        chat_template_kwargs={"enable_thinking": False},
    )
)
```

`InferenceEngine` 每次加载模型后默认会运行一次简易 smoke test，prompt 为 `你是谁`，用于确认模型 forward/generate 链路可执行。可以用 `run_load_test=False` 关闭。

## 日志

默认日志会输出到终端，级别为 `INFO`。如果需要查看 split hook 和逐 token 生成细节，可以打开 `DEBUG`：

```python
import logging

from split_infer import configure_logging

configure_logging(logging.DEBUG)
```

Gemma4 会自动使用 `AutoProcessor` 构造纯文本 chat 输入，以便传入模型需要的 `mm_token_type_ids`。GLM 等普通文本模型仍然使用 `AutoTokenizer` 路径。

## 长度限制与 KV cache

`generate()` 支持：

- `max_input_tokens`：限制输入 prompt 的 token 数，默认从左侧截断，保留 prompt 末尾。
- `max_new_tokens`：限制新生成 token 数。
- `max_output_tokens`：`max_new_tokens` 的别名，便于按“输出长度”理解。
- `max_total_tokens`：限制输入和输出加起来的总 token 数。
- `use_cache`：是否启用 KV cache，默认继承 `InferenceEngine(use_cache=True)`。

一次 `generate()` 内，所有 token step 和所有 split point 共享同一份 split `kwargs` 上下文。`generate()` 开始时会清空上下文；随后每次 layer split 执行完都会把返回的 `kwargs` 保存下来，供后续 split point 和后续 token 继续使用。

当前版本不会自动把模型切分部署到多张 GPU 上；`device="cuda"` 会把完整模型放到一个 CUDA 设备。

模型加载默认设置 `local_files_only=True`，会传给 HuggingFace `from_pretrained()` 来禁止联网下载。

## WikiText-2

```python
from split_infer.datasets import WikiText2PromptDataset

dataset = WikiText2PromptDataset(
    split="test",
    data_file="/home/share/dataset/wikitext-2-raw-v1/test-00000-of-00001.parquet",
    cache_dir="/tmp/split_infer_datasets",
)
for prompt in dataset:
    print(prompt)
    break
```

## PPL Evaluation

```python
from split_infer import InferenceEngine
from split_infer.datasets import WikiText2PromptDataset

engine = InferenceEngine(
    model_name_or_path="/path/to/local/model",
    device="cuda",
    dtype="float16",
    run_load_test=False,
)
dataset = WikiText2PromptDataset(
    split="test",
    data_file="/home/share/dataset/wikitext-2-raw-v1/test-00000-of-00001.parquet",
)

result = engine.evaluate_ppl(
    dataset,
    max_length=2048,
    stride=2048,
    max_eval_tokens=8192,
    debug=True,
)
print(result.loss, result.ppl, result.num_tokens, result.num_windows)
```

如果需要先把输入套成最简单的 chat template，再只计算 assistant continuation 的 PPL：

```python
result = engine.evaluate_chat_template_ppl(
    dataset,
    window_length=512,
    prefix_length=256,
    target_length=256,
    stride=512,
    max_data_length=8192,
    debug=True,
)
print(result.loss, result.ppl, result.num_tokens, result.num_windows)
```
