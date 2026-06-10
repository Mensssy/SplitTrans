请为我实现一套完整、可运行的 PyTorch 训练代码，用于训练一个 GRU predictor。请严格按照以下需求实现，不要擅自改变任务定义。

【任务背景】
我有若干个 safetensors 文件，里面存储的是中间激活序列。每个 sample 对应一个 prompt 的激活序列。每个位置是一个激活向量。数据读取后可以按如下方式访问单个激活：

data["sample_0"][7]

表示 sample_0 的第 7 个激活向量。

此外还有一个 metadata.json 文件，可以告诉你每个 sample_i 属于哪个 safetensors 文件。

【训练目标】
我希望训练一个 predictor，模型结构严格为：

Linear_IN -> GRU -> Linear_OUT

输入是连续 input_len 个激活，目标是预测下一个激活相对前一个激活的差值，即：

target = seq[start_idx + input_len] - seq[start_idx + input_len - 1]

更一般地，对于某个起点 start_idx，训练样本为：

input = seq[start_idx : start_idx + input_len]
target = seq[start_idx + input_len] - seq[start_idx + input_len - 1]

其中：
- input_len 默认为 16
- 每个 sample 的序列总长度不要写死，必须从实际 tensor shape 动态获取
- 如果某个 sample 的序列长度为 seq_len，那么它可产生的训练样本数为：
  seq_len - input_len
- 只有当 seq_len > input_len 时，这个 sample 才能产生有效训练样本

【非常重要的约束】
1. 当前所有数据都只用于训练，不需要实现 validation / test。
2. 每个 safetensors 文件大约 3GB，不能一次把所有文件都加载到内存中。
3. 必须采用“单文件读取并训练”的模式：
   - 一次只加载一个 safetensors 文件
   - 用这个文件中的所有 sample 构造训练数据并训练
   - 当前文件训练完后释放内存
   - 再读取下一个文件
4. 数据组织方式必须是：
   - 先把当前文件内每个 sample 切成多个子序列样本
   - 用 (sample_id, start_idx) 表示一个子序列样本
   - 把当前文件内所有 sample 产生的全部子序列样本汇总成一个全局 index_map
   - 然后对这个“全体子序列样本列表”做 shuffle
5. 不要实现复杂的“同一个 sample 绝不连续”的 sampler。
6. 不要使用“先按 sample shuffle 再顺序展开窗口”的策略。
7. 不要把所有子序列真的提前展开成大 tensor；应只保存索引 `(sample_id, start_idx)`，在 `__getitem__` 中按需切片。
8. 请保持实现清晰、工程化、可直接运行，不要加入与当前任务无关的复杂功能。

【推荐默认超参数】
请在 config.py 中直接提供以下默认值，并允许后续方便修改：

- input_len = 16
- model_dim = 256
- hidden_dim = 512
- num_layers = 1
- dropout = 0.0
- batch_size = 32
- learning_rate = 1e-3
- weight_decay = 1e-4
- grad_clip = 1.0
- num_epochs = 5
- num_workers = 0
- pin_memory = True（仅在 CUDA 可用时启用）
- log_interval = 50
- save_every_epoch = True
- seed = 42

【GRU 结构要求】
请严格按以下方式实现 GRU：

- `batch_first=True`
- `bias=True`
- `bidirectional=False`
- `dropout` 作为配置项保留，但默认值为 0.0
- 由于默认 `num_layers=1`，此时 dropout 实际上不会生效，这是符合预期的，不需要额外魔改
- 输入给 GRU 的维度必须是 `model_dim`
- GRU 的隐藏维度必须是 `hidden_dim`

【优化器与损失函数要求】
请严格使用：

- optimizer: `torch.optim.AdamW`
- loss: `torch.nn.MSELoss()`

AdamW 默认参数要求：
- lr 使用 config 中的 `learning_rate`
- weight_decay 使用 config 中的 `weight_decay`
- betas、eps 使用 PyTorch 默认值即可，不需要额外改动

【希望你输出的项目结构】
请实现以下文件，并给出完整代码：

1. config.py
2. dataset.py
3. model.py
4. trainer.py
5. train.py

如果你认为需要 utils.py，也可以增加，但不要无意义拆分。

【各文件要求】

=== 1. config.py ===
定义训练配置，建议用 dataclass，例如 TrainingConfig。

至少包含以下字段：
- metadata_path
- safetensor_paths（或 safetensor_dir）
- batch_size
- num_workers
- pin_memory
- learning_rate
- weight_decay
- num_epochs
- input_len
- hidden_dim
- model_dim
- num_layers
- dropout
- grad_clip
- device
- save_dir
- log_interval
- save_every_epoch
- seed

要求：
1. 给出合理默认值，使用上面“推荐默认超参数”的值
2. device 默认可自动根据 CUDA 是否可用设置
3. 提供一个简单方式把 config 转成 dict，方便保存到 checkpoint 中

=== 2. dataset.py ===
需要实现两个核心部分：

（A）metadata 解析逻辑
- 读取 metadata.json
- 构造 sample_to_file 映射
- 再构造 file_to_samples 映射
- 提供辅助函数，方便 train.py 按文件拿到对应 sample 列表

请写得尽量鲁棒一点，但不要过度复杂。假设 metadata.json 至少能提供 sample_id 对应的文件名信息。

（B）SingleFileActivationDataset
这个 Dataset 只服务于“当前已经加载到内存中的一个 safetensors 文件”。

初始化输入建议包括：
- 当前文件加载出的 data
- 当前文件的 sample_id 列表
- input_len
- shuffle_subsequences=True/False
- random seed（可选）

Dataset 的构造逻辑必须是：
1. 遍历当前文件内所有 sample_id
2. 对于每个 sample：
   - 读取它的 tensor，shape 应为 [seq_len, act_dim]
   - 动态获取 seq_len，不允许写死 128
   - 如果 seq_len <= input_len，则跳过这个 sample
   - 否则为它生成所有窗口起点：
     0, 1, 2, ..., seq_len - input_len - 1
3. 将所有 sample 的所有窗口统一汇总到一个全局 index_map 中，格式类似：
   [
       ("sample_0", 0),
       ("sample_0", 1),
       ...
       ("sample_7", 3),
       ...
   ]
4. 如果 shuffle_subsequences=True，则直接对这个全局 index_map 做一次随机打乱
5. 这里 shuffle 的对象是“所有子序列样本”，不是 sample_id

`__getitem__` 要返回：
- x: shape [input_len, act_dim]
- y: shape [act_dim]
- sample_id
- start_idx

其中：
- `seq = data[sample_id][start_idx : start_idx + input_len + 1]`
- `x = seq[:input_len]`
- `y = seq[input_len] - seq[input_len - 1]`

要求：
1. 不要实现复杂 sampler
2. 普通 DataLoader 即可，且 `shuffle=False`
3. Dataset 内部已经完成了对全局子序列 index_map 的打乱
4. 尽量返回 torch.Tensor，不要多做无意义的数据复制
5. 可以提供一个简单的 `infer_act_dim(...)` 辅助函数，方便模型初始化前自动推断 act_dim

=== 3. model.py ===
实现一个模型类，例如 `GRUPredictor`，结构严格为：

Linear_IN -> GRU -> Linear_OUT

要求：
1. 输入 x shape 为 `[B, input_len, act_dim]`
2. `Linear_IN` 把 `act_dim` 投影到 `model_dim`
3. `GRU` 输入维度为 `model_dim`，隐藏维度为 `hidden_dim`
4. `GRU` 配置必须来自 config，包括：
   - num_layers
   - dropout
   - batch_first=True
   - bias=True
   - bidirectional=False
5. 取 GRU 最后一个时间步的输出，或者最终隐藏状态，二者任选一种，但代码要清晰
6. `Linear_OUT` 输出 shape `[B, act_dim]`
7. forward 返回预测的 delta

请写清楚张量 shape 注释。

=== 4. trainer.py ===
实现训练逻辑，不需要 val。

建议实现：
- `set_seed(...)`
- `move_batch_to_device(...)`
- `train_one_loader(...)`
- `save_checkpoint(...)`

训练时要求：
1. loss 使用 `nn.MSELoss()`
2. optimizer 使用 `AdamW`
3. 支持 grad clip
4. 正常打印日志
5. 日志里至少包含：
   - 当前 epoch
   - 当前文件名
   - 当前 step / 总 step
   - 当前 loss
   - 平均 loss
6. 支持保存 latest checkpoint
7. checkpoint 至少包含：
   - model_state_dict
   - optimizer_state_dict
   - epoch
   - global_step
   - config

`train_one_loader(...)` 的逻辑要求：
- `model.train()`
- 对每个 batch：
  - 把 batch 移到 device
  - `optimizer.zero_grad()`
  - forward
  - compute loss
  - backward
  - 如果 grad_clip > 0，则执行梯度裁剪
  - optimizer.step()
- 返回这一整个 loader 的平均 loss，以及更新后的 global_step

=== 5. train.py ===
这是主入口，要求：
1. 读取 config
2. 调用 `set_seed`
3. 读取 metadata.json，建立 file_to_samples
4. 模型初始化前，需要先从某个实际 sample 中自动推断 act_dim
5. 构建模型、optimizer、loss
6. 按 epoch 训练
7. 每个 epoch 中按文件循环：
   - 可选：先打乱文件顺序
   - 加载当前 safetensors 文件（使用 `safetensors.torch.load_file`）
   - 找到该文件对应的 sample_id 列表
   - 构建 `SingleFileActivationDataset`
   - 构建 `DataLoader`，其中：
     - `shuffle=False`
     - `batch_size` 来自 config
     - `num_workers` 来自 config
     - `pin_memory` 来自 config，但仅在 device 为 CUDA 时启用更合理
   - 调用 `train_one_loader(...)` 训练这个文件
   - 训练结束后显式释放当前文件相关对象
   - 必要时调用 `gc.collect()`
   - 如果使用 CUDA，可选调用 `torch.cuda.empty_cache()`
8. 每个 epoch 结束保存 checkpoint
9. 训练入口代码要完整可运行，包含 `if __name__ == "__main__":`

【实现细节要求】
1. safetensors 读取请使用 `safetensors.torch.load_file`
2. 假设每个 sample tensor shape 为 `[seq_len, act_dim]`，其中 `seq_len` 需要动态读取，不允许写死 128
3. `act_dim` 不要手写死，请从数据中自动推断
4. 不要加入 validation / test / early stopping
5. 不要把多个文件一起缓存到内存
6. 优先保证代码正确、逻辑清晰、易于后续修改
7. 代码尽量类型清晰，适当加注释，但不要写成教学作文
8. 不要输出伪代码，要输出完整代码
