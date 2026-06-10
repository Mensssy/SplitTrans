Write a very simple Python script that extracts intermediate activations from GLM-4-9B-0414 using HuggingFace Transformers.

The script must:
	•	read a jsonl dataset
	•	run inference
	•	capture hidden states from a specified layer
	•	save activations to multiple .safetensors files
	•	maintain a metadata file for indexing.

GLM models support returning hidden states from each layer by enabling output_hidden_states=True.  ￼

The implementation must prioritize simplicity and readability, not engineering complexity.

⸻

Requirements

Model

Load model and tokenizer:

AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)
AutoTokenizer.from_pretrained(...)

Model: GLM-4-9B-0414

Use:

torch_dtype=torch.bfloat16
device_map="auto"
model.eval()
torch.no_grad()

Capture hidden states using:

output_hidden_states=True

User specifies which layer to extract:

--layer L

Hidden size is expected to be 4096.

⸻

Input dataset

Input file is jsonl.

Each line:

{
  "sample_id": "...",
  "text": "..."
}

The script reads the first N valid samples.

Argument:

--max_samples


⸻

Activation capture rules

Maximum saved activation sequence length = 128

Let:

prompt_len = number of prompt tokens

Case 1

If

prompt_len > 32

then

keep last 32 prompt activations
decode up to 96 tokens

Case 2

If

prompt_len <= 32

then

keep all prompt activations
decode up to 128 - prompt_len tokens

If EOS occurs earlier, stop decode.

Final activation shape per sample:

[seq_len, 4096]
seq_len <= 128


⸻

Decode

Do manual decode loop:

generate 1 token each step
use KV cache
capture hidden state of the new token

Do NOT rely fully on model.generate() black box.

⸻

Activation storage

Do NOT store all activations in one file.

Maintain an in-memory buffer:

current_buffer = {sample_key: tensor}

Each tensor:

[seq_len, 4096]
bf16


⸻

Flush rule

After finishing each sample:
	1.	compute tensor size

bytes = seq_len * 4096 * 2

	2.	accumulate total buffer bytes
	3.	if

buffer_bytes > 3GB

then flush.

⸻

Flush behavior

Save buffer to file:

activations_00000.safetensors
activations_00001.safetensors
...

Use:

from safetensors.torch import save_file

Example saved structure:

{
  "sample_0": Tensor,
  "sample_1": Tensor,
  ...
}

Then clear buffer.

⸻

Sample naming

Samples are named sequentially:

sample_0
sample_1
sample_2
...

These are processing order indices, not original dataset ids.

⸻

Metadata file

Maintain a JSON file:

metadata.json

Structure:

{
  "sample_0": {
    "length": 87,
    "file": "activations_00000.safetensors",
    "original_sample_id": "xxx"
  },
  "sample_1": {
    "length": 128,
    "file": "activations_00000.safetensors",
    "original_sample_id": "yyy"
  }
}

Fields:

length = final activation sequence length
file = safetensors filename
original_sample_id = dataset id

When flushing a buffer, update the file field for all samples inside it.

⸻

Final flush

After all samples are processed:

if buffer not empty:
    flush once more


⸻

Reading usage (must work like this)

Example:

from safetensors.torch import load_file
import json

meta = json.load(open("metadata.json"))

info = meta["sample_3"]
file = info["file"]

t = load_file(file)

activation = t["sample_3"][1]

Meaning:

sample_3 second token activation


⸻

Command line arguments

The script must support:

--input_file
--output_dir
--model_name
--layer
--max_samples
--flush_threshold_gb (default 3)
--max_total_len (default 128)
--prompt_keep_len (default 32)
--long_prompt_decode_len (default 96)


⸻

Implementation constraints

The code must:
	•	be one simple script if possible
	•	avoid complex architecture
	•	avoid unnecessary classes
	•	avoid shard/index managers
	•	focus on correctness and clarity.

⸻
