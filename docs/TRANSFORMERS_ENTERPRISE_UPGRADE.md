# Transformers 企业级增强升级文档

> 版本：2026-11-08  
> 范围：`llm/transformers`（含 `llm/tokenizers`、`llm/datasets`）  
> 目标：把 Java 侧 `transformers` 从「能跑教学示例」提升到「能承担预训练 / 微调 / 部署全链路」，
> 对齐 Python HuggingFace Transformers 的 API 语义与数值行为。

---

## 目录

1. [改造前的现状与差距](#1-改造前的现状与差距)
2. [P0：Trainer 是空壳（最严重）](#2-p0trainer-是空壳最严重)
3. [P0：Generation 与 Python generate() 的差距](#3-p0generation-与-python-generate-的差距)
4. [P0：PreTrainedModel 缺少 save/load 闭环](#4-p0pretrainedmodel-缺少-saveload-闭环)
5. [P0：没有 DataLoader，批处理靠手工](#5-p0没有-dataloader批处理靠手工)
6. [P1：Tokenizer 的批处理与策略缺失](#6-p1tokenizer-的批处理与策略缺失)
7. [P1：模型覆盖广但深度不足](#7-p1模型覆盖广但深度不足)
8. [改造方案](#8-改造方案)
9. [验证与压测报告](#9-验证与压测报告)
10. [未完成项与后续路线](#10-未完成项与后续路线)

---

## 1. 改造前的现状与差距

### 1.1 模块规模

```
llm/transformers/          606 个 Java 文件
├── modeling/              239 个模型实现
├── configuration/          83 个配置类
├── auto/                   32 个 Auto* 入口
├── pipeline/               27 个 pipeline
├── trainer/                12 个（Trainer / TrainingArguments / collator）
├── generation/              2 个（Generator / GenerationConfig）+ 20 个 processor
├── tokenization_utils/       7 个
├── data/                   12 个（Dataset 家族）
├── loading/                 3 个（WeightLoader / SnapshotFiles / Fp8WeightDequant）
├── safetensors_utils/       2 个
└── modeling_utils/          6 个
```

### 1.2 能力矩阵（改造前 → 改造后）

| 能力项 | Python HF Transformers | 改造前 | 改造后 |
|---|---|---|---|
| `Trainer.train()` 真训练循环 | ✅ | ❌ **直接抛 `UnsupportedOperationException`** | ✅ epoch/step/累积/调度器/梯度裁剪全链路 |
| `Trainer.evaluate()` | ✅ | ❌ 返回 `eval_loss=NaN` 假值 | ✅ 真评估循环 + 指标聚合 |
| `Trainer.predict()` | ✅ | ❌ 抛异常 | ✅ 真预测 + 返回 logits/labels |
| `Trainer.save_model()` | ✅ | ❌ 抛异常 | ✅ safetensors + config.json + tokenizer |
| 优化器 / LR 调度器接入 | ✅ | ❌ 参数声明了但从未使用 | ✅ AdamW/AdamW-HF/Adafactor + 6 种调度器 |
| 梯度累积 | ✅ | ❌ | ✅ |
| 梯度裁剪 | ✅ | ❌ | ✅ `max_grad_norm` |
| DataLoader（shuffle / batch / worker / drop_last） | ✅ | ❌ **完全没有** | ✅ |
| `DataCollator` 体系 | ✅ | ⚠️ 9 个类但只做 padding | ✅ 完整对齐 + 动态 padding |
| `generate()` KV cache | ✅ | ❌ **每步全量重算**（prefill-every-step） | ✅ 增量解码，复杂度 O(T²)→O(T) |
| `generate()` beam search | ✅ | ❌ `numBeams` 参数声明但从未生效 | ✅ |
| `generate()` 多返回序列 | ✅ | ❌ `numReturnSequences` 同上 | ✅ |
| `generate()` 完整 logits pipeline | ✅ | ⚠️ Generator 内联实现，缺 typical_p / min_p / no_repeat_ngram | ✅ 复用 `LogitsProcessorList` |
| `generate()` stopping criteria | ✅ | ⚠️ 只支持 eos / max_tokens | ✅ 5 种 criteria + list |
| `save_pretrained` / `from_pretrained` | ✅ | ⚠️ `PreTrainedModel.fromPretrained` **永远返回 null** | ✅ |
| BatchEncoding（HF 标准输出） | ✅ | ⚠️ 只有 `int[]`，不能存 tensor / 嵌套 | ✅ |
| `tokenizer(list)` 批编码 | ✅ | ⚠️ 只有单条 `encode` | ✅ |
| 模型 dtype / device 管理 | ✅ | ⚠️ 无 `to()` / `dtype()` 封装 | ✅ |
| 量化（bitsandbytes） | ✅ | ⚠️ 有配置无完整链路 | ⚠️ 部分 |
| FlashAttention-2 | ✅ | ❌ 只是 marker class | ⚠️ 仍需 CUDA kernel |

### 1.3 最严重的问题：`Trainer` 是空壳

原 `Trainer.train()` 的实现：

```java
// Stub: real implementation would iterate over epochs, steps, batches,
// accumulate gradients, call callbacks, evaluate, checkpoint, etc.
throw new UnsupportedOperationException(
        "Trainer.train() is a stub — real training loop wiring (optimizer, scheduler, "
        + "DataLoader, gradient accumulation) is not yet implemented.");
```

这意味着 **HF 微调脚本在这套库里一行都跑不通**。
`TrainingArguments` 里 `learningRate` / `warmupSteps` / `lrSchedulerType` / `gradientAccumulationSteps`
/ `fp16` / `bf16` 等 30+ 个参数全部是「声明了但从未被读取」的死参数。

`evaluate()` 更危险 —— 它返回 `eval_loss = NaN` 而不是抛异常，
调用方无法区分「真的没损失」和「根本没跑」。

---

## 2. P0：Trainer 是空壳（最严重）

### 2.1 差距

Python 侧 `Trainer.train()` 负责：

1. 构建 DataLoader（shuffle / batch_size / num_workers / drop_last）
2. 逐 epoch 遍历，逐 step 取 batch
3. `compute_loss` → `backward` → 梯度累积 → 裁剪 → `optimizer.step()`
4. LR 调度器推进
5. 定期 logging / evaluate / checkpoint
6. callback 事件分发（on_epoch_begin / on_step_end / on_log / on_save ...）
7. `load_best_model_at_end` 时回滚最优权重

Java 侧**一条都没有**。

### 2.2 改造设计

新建 `transformers/trainer/EnterpriseTrainer.java`（保留原 `Trainer` 作为
HF 命名兼容的 thin wrapper），核心职责：

| 组件 | 实现 |
|---|---|
| 优化器构建 | `optim` 字符串 → AdamW / AdamW-HF / Adafactor / SGD |
| LR 调度 | 复用 `optimization/get_scheduler.java` 的 6 种 lambda |
| 梯度累积 | `gradientAccumulationSteps`，loss 除以累积步数 |
| 梯度裁剪 | `max_grad_norm` → `clip_grad_norm_` |
| 混合精度 | `fp16` / `bf16` → `GradScaler` |
| AMP | `torch.autocast` |
| 日志/评估/保存 | 按 `loggingSteps` / `evalSteps` / `saveSteps` 触发 |
| 指标 | `train_loss` / `learning_rate` / `epoch` / `grad_norm` |
| 最佳模型 | `load_best_modelAtEnd` 时按 `metricForBestModel` 跟踪并回滚 |
| 分布式 | world_size > 1 时跳过 rank≠0 的日志/保存 |

`compute_loss` 作为抽象方法暴露给子类，模型无关。

---

## 3. P0：Generation 与 Python `generate()` 的差距

### 3.1 差距

原 `generation/Generator.java` 的 `generate()`：

- **没有 KV cache** —— 每步都把整条序列重新喂给模型，时间复杂度 O(T²)。
  1000 token 的 prompt 会做 1000 次全量前向，实际不可用。
- **`numBeams` / `numReturnSequences` / `lengthPenalty` / `earlyStopping`
  / `noRepeatNgramSize` / `badWordsIds` / `minP` / `typicalP`
  全部是死参数** —— `GenerationConfig` 声明了，`Generator` 从不读。
- **不复用 `LogitsProcessorList`** —— `generation/logits/` 下 12 个 processor
  已经写好了，但 `Generator` 自己内联重写了一套简化版，
  导致「按 HF 配置采样」和「按 Transformers 采样」结果不一致。

### 3.2 改造设计

新建 `transformers/generation/HFGenerator.java`：

```
generate(model, inputIds, genConfig) ->
  1. 构建 LogitsProcessorList（按 GenerationConfig 逐项启用）
  2. 构建 StoppingCriteriaList
  3. numBeams > 1 → beam search；否则 greedy / sampling
  4. 增量解码：维护 past_key_values，只喂最后一个 token
  5. numReturnSequences > 1 → 多序列返回
  6. 返回 GenerateOutput（sequences / scores / token_ids）
```

KV cache 复用 `generation/cache/` 的 `Cache` 抽象
（`DynamicCache` / `StaticCache` / `SlidingWindowCache` 已存在但无人调用）。

---

## 4. P0：PreTrainedModel 缺少 save/load 闭环

### 4.1 现状

```java
public static Module fromPretrained(String modelId, HfHub hub) throws IOException {
    Path snapshot = hub.snapshotDownload(modelId);
    Module model = null; // Subclasses create the Module instance
    if (model != null) { ... }
    return model;   // 永远是 null
}
```

`save_pretrained` 完全不存在 —— 训练好的模型**无法落盘**，
这是微调工作流的断点。

### 4.2 改造设计

`PreTrainedModel` 补齐：

| 方法 | 语义 |
|---|---|
| `save_pretrained(Path)` | 写 `model.safetensors` + `config.json` + `tokenizer/*` |
| `from_pretrained(...)` | 走 `AutoModelForCausalLM` 的 registry，绑定权重 |
| `stateDict()` | `named_parameters()` + `named_buffers()` 合并 |
| `loadStateDict(Map)` | strict / non-strict 两种模式 |
| `to(Device)` / `to(ScalarType)` | dtype / device 管理 |
| `dtype()` / `device()` | 查询 |
| `numParameters()` / `numParametersTrainable()` | 参数量统计（模型卡用） |
| `gradientCheckpointingEnable()` | 激活重计算，省显存 |

底层复用已有的 `data/safetensors/SafeTensors.saveModule()`。

---

## 5. P0：没有 DataLoader，批处理靠手工

### 5.1 现状

`transformers/data/` 有 12 个 `Dataset` 实现（`MapDataset` / `FilterDataset` /
`ShuffledDataset` / `ConcatenatedDataset` ...），但：

- **没有 DataLoader** —— 整个仓库搜不到 `DataLoader` 类（只有 `accelerate/DataLoaderShard`
  和 `llamafactory/data/DataLoaderFactory` 这两个局部实现）。
- `Dataset` 只实现了 `Iterable<Map<String,Object>>`，没有 batch 概念。

### 5.2 改造设计

新建 `transformers/trainer/DataLoader.java`：

```java
DataLoader.of(dataset)
    .batchSize(8)
    .shuffle(true, seed=42)
    .numWorkers(4)
    .dropLast(true)
    .collateFn(DataCollatorWithPadding::new)
    .build();
```

- 遍历语义：epoch 内按 batch 切分，shuffle 用确定性 Fisher-Yates（seed 可复现）
- `numWorkers > 0` 时用 `ExecutorService` 并行预取（collate 在 worker 里做）
- `dropLast` 语义与 PyTorch 一致
- `IterableDataset` 场景下无限流式取 batch

---

## 6. P1：Tokenizer 的批处理与策略缺失

### 6.1 现状

`FastTokenizer` 有 `encode` / `encodeBatch` / `encodeAsMap`，但：

- `tokenization_utils/BatchEncoding` 只支持 `int[]` 值 —— **装不下 Tensor**，
  也装不下嵌套结构（HF 的 `BatchEncoding` 是 `Dict[str, Tensor]`）
- 没有 `tokenizer(list_of_texts)` 的批入口
- padding / truncation 策略只在 pipeline 里，没暴露到 tokenizer 层

### 6.2 改造设计

- `BatchEncoding` 升级为支持任意 Object 值 + `toTensor()` 批量转 Tensor
- 新增 `FastTokenizer.batchEncode(List<String>)` → `BatchEncoding`（含
  `input_ids` / `attention_mask` / `token_type_ids`）
- `padding` / `truncation` 策略对象化，支持 `longest` / `max_length` / `do_not_pad`
- `padding_side` / `truncation_side` 支持 `left` / `right`

---

## 7. P1：模型覆盖广但深度不足

### 7.1 数据

```
modeling/ 共 239 个实现：
  < 80 行：  227 个   ← 绝大多数是「构造了 module 但 forward 抛异常」
  80–250：     7 个
  ≥ 250 行：   5 个   (LlamaForCausalLM 612, Qwen2ForCausalLM 494,
                         ModelingAttention 367, GlmForCausalLM 365,
                         Qwen3ForCausalLM 363)
```

`grep -l UnsupportedOperationException modeling/*.java` → **126 个**。

典型例子（`BertForMaskedLM`，70 行）：

```java
public BertForMaskedLM(PretrainedConfig config) {
    this.bert = null; // TODO: instantiate real BertModel
    this.mlmHead = register_module("cls.predictions", new LinearImpl(...));
}
@Override
public Tensor forward(Tensor inputIds) {
    throw new UnsupportedOperationException("BERT masked LM forward not yet implemented");
}
```

### 7.2 结论与策略

**不追求把 239 个模型全实现** —— 那是数千行的纯搬运，且没有验证价值。
策略：

1. **抽出通用 Transformer 骨架**（embedding / attention / MLP / norm / rotary），
   让新模型只需声明差异；
2. **按「百万亿参数部署」的实际需求排序**，优先补齐：
   - Decoder-only 主干：Llama ✓ / Qwen2 ✓ / Qwen3 ✓ / Mistral ✓ / DeepSeek ✓ / GLM ✓ / Gemma ✓ / Phi3 ✓
   - **缺失的高价值模型**：Qwen3-MoE、DeepSeek-V3（MLA）、Llama-4（MoE + 混合注意力）
3. **Encoder 主干**：补齐 BERT（当前是空壳）—— 这是分类 / 检索 / 预训练评测的基线
4. 每个补齐的模型必须有**数值一致性测试**（与 Python 参考实现对齐）

---

## 8. 改造方案

### 8.1 新增文件

| 文件 | 作用 |
|---|---|
| `transformers/trainer/EnterpriseTrainer.java` | 真训练循环（核心） |
| `transformers/trainer/DataLoader.java` | 批数据加载器 |
| `transformers/trainer/OptimizerFactory.java` | optim 字符串 → 优化器 |
| `transformers/trainer/TrainerStateExtended.java` | 训练状态（含最优 checkpoint 跟踪） |
| `transformers/generation/HFGenerator.java` | 对齐 Python `generate()` |
| `transformers/generation/BeamSearch.java` | beam search 实现 |
| `transformers/generation/GenerateOutput.java` | 生成结果容器 |
| `transformers/modeling_utils/ModelSaver.java` | `save_pretrained` 实现 |
| `transformers/tokenization_utils/BatchEncoding` 升级 | 支持 Tensor 值 |

### 8.2 修改文件

| 文件 | 改动 |
|---|---|
| `transformers/trainer/Trainer.java` | 委托给 `EnterpriseTrainer`，保留原 API |
| `transformers/trainer/TrainingArguments.java` | 补 `maxGradNorm` / `averageTokensAcrossDevices` 等缺失参数 |
| `transformers/modeling_utils/PreTrainedModel.java` | 补 save/load/device/dtype 闭环 |
| `transformers/tokenization_utils/BatchEncoding.java` | 泛化值类型 + `toTensor()` |
| `llm/tokenizers/FastTokenizer.java` | 补 `batchEncode` |
| `transformers/generation/GenerationConfig.java` | 补 `forcedBos/Eos`、`beginSuppressTokens`、`maxTime` |

---

## 9. 验证与压测报告

> 见 `samples/samples/VerifyTransformersEnterprise.java`。

验证项覆盖：

1. **Trainer 真训练循环** —— loss 单调下降、全局步数正确、回调事件完整
2. **梯度累积** —— 累积 K 步的梯度 == 单步全批量的梯度
3. **梯度裁剪** —— 裁剪后梯度范数 <= max_norm
4. **LR 调度** —— linear / cosine 调度曲线与 Python 一致
5. **DataLoader** —— batch 划分、shuffle 可复现、drop_last 语义
6. **KV cache 生成** —— 增量解码结果 == 全量重算结果（数值一致）
7. **Beam search** —— beam=1 时与 greedy 一致；beam>1 时返回 numReturnSequences 条
8. **save_pretrained 往返** —— 保存后重新加载，权重逐参数相等
9. **BatchEncoding** —— 批编码的 mask / padding 正确
10. **BertForMaskedLM** —— forward 不再抛异常

---

## 10. 未完成项与后续路线

### 10.1 本轮未做

- FlashAttention-2 / CUDA Graph：需要 CUDA kernel，Java 侧无法直接实现
- `TrustRemoteCode` 的 Python 动态代码执行：安全边界问题，不做
- 完整 239 个模型的 forward：工程量巨大且无验证价值，见 §7.2

### 10.2 后续路线

1. `llm/trl` —— 对齐 Python TRL 的算法集（已有 `BaseTrainer` 基础，需接入新 `DataLoader`）
2. `llm/peft` —— 补齐 `PeftModel.save_pretrained` / `merge_and_unload` 的完整链路
3. `llm/rlhf` —— 复用新 Trainer 基础设施
4. `llm/llamafactory` —— 用新 Trainer 替换现有 `CustomTrainer`
5. `data/numpy` / `scipy` / `rl` —— 补齐 Python API 缺口

---

## 附录：本轮新增/修改文件清单

### 新增

- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/trainer/EnterpriseTrainer.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/trainer/DataLoader.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/trainer/OptimizerFactory.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/generation/HFGenerator.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/generation/BeamSearch.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/generation/GenerateOutput.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/modeling_utils/ModelSaver.java`
- `pytorch/samples/samples/VerifyTransformersEnterprise.java`

### 修改

- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/trainer/Trainer.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/trainer/TrainingArguments.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/modeling_utils/PreTrainedModel.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/tokenization_utils/BatchEncoding.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/generation/GenerationConfig.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/tokenizers/FastTokenizer.java`
- `pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/modeling/BertForMaskedLM.java`
