# jnitorch · 企业级增强调查报告

> 调查范围：`llm/transformers`、`llm/trl`、`llm/vllm`、`llm/rlhf`、`llm/peft`、
> `llm/llamafactory`、`data/numpy`、`scipy`、`rl`、`plot/vista`、`serving`
> 基准：Python 侧 `transformers` / `trl` / `vllm` / `peft` / `llamafactory` /
> `numpy` / `scipy` / `stable-baselines3` 的公开 API 能力
> 目标：高性能大模型（百万亿参数）预训练 / 微调 / 部署 / 多模态推理 / 百万并发

---

## 0. 结论摘要

| 包 | 文件数 | LOC | 成熟度 | 主要缺口 | 优先级 |
|---|---:|---:|---|---|---|
| `llm/transformers` | 606 | 57 381 | ★★★★☆ | 缺 `Trainer` 完整能力、缺分布式 ZeRO 集成、缺量化训练闭环 | P0 |
| `llm/trl` | 75 | 19 210 | ★★★☆☆ | 缺 `DPOTrainer`/`PPOTrainer`/`GRPOTrainer`/`KTO`/`Reward` 全家桶 | P0 |
| `llm/vllm` | 41 | 8 046 | ★★☆☆☆ | **缺 PagedAttention / 分页 KV Cache / 前缀缓存 / 投机解码 / chunked prefill** | **P0（最高）** |
| `llm/rlhf` | 7 | 479 | ★☆☆☆☆ | 只有 7 个文件，远不足以支撑 RLHF | P0 |
| `llm/peft` | 87 | 9 031 | ★★★★☆ | 缺 `IA3`/`OFT`/`BOFT`/`LoRA+`/多适配器热插拔的服务化 | P1 |
| `llm/llamafactory` | 89 | 13 133 | ★★★☆☆ | 缺 WebUI API 服务、缺模型量化矩阵 | P1 |
| `data/numpy` | 20 | 7 281 | ★★★☆☆ | 缺 `ndarray` 广播/花式索引/ufunc 的完整语义 | P2 |
| `scipy` | 17 | 13 106 | ★★☆☆☆ | 只有 1 个门面类，子模块分散 | P2 |
| `rl` | 505 | 102 762 | ★★★★☆ | 缺 Gymnasium/Gym 向量环境、并行化 env | P2 |
| `plot/vista` | 25 | 14 087 | ★★★★☆ | **config.json 支持（本轮已补齐验证）** | ✅ 已完成 |
| `serving` | 4 | 2 310 | ★★★★☆ | **六格式（本轮已修复，全绿）** | ✅ 已完成 |

**核心判断**：`vllm` 与 `rlhf` 是最大的能力空洞，直接决定了「百万并发推理」与
「RLHF 对齐」能不能落地。`trl` 与 `transformers` 是广度问题（缺类），
`scipy`/`numpy`/`rl` 是 API 完整度问题。

---

## 1. `llm/vllm` —— 最高优先级

### 1.1 现状

```
llm/vllm/
├── LLM.java  LLMEngine.java  OmniLLM.java
├── Sequence.java  RequestOutput.java  CompletionOutput.java
├── SamplingParams.java  EngineConfig.java  SequenceStatus.java
├── cache/CacheEngine.java          （1 个文件）
├── scheduler/Scheduler.java        （1 个文件）
├── sampling/Sampler.java           （1 个文件）
├── runner/{ModelRunner,CausalLmRunner,EmbeddingRunner}.java
├── metrics/EngineMetrics.java
└── multimodal/{7 个文件 + encoders/}
```

### 1.2 与 Python vLLM 的差距

| Python vLLM 能力 | Java 现状 | 差距等级 |
|---|---|---|
| `PagedAttention` / `BlockManager` 分页 KV Cache | **完全没有**。`CacheEngine` 是单文件连续分配 | 🔴 致命 |
| `PrefixCache` 前缀缓存（跨请求复用 KV） | **完全没有** | 🔴 致命 |
| `Chunked Prefill`（长 prompt 分块，避免 OOM） | **完全没有** | 🔴 致命 |
| `Speculative Decoding`（投机解码，2–3x 吞吐） | **完全没有** | 🔴 致命 |
| `Continuous Batching`（连续批处理） | `Scheduler` 有雏形，但非真正连续 | 🟡 严重 |
| `Async scheduling` / `Multi-modal` 调度 | 部分有 | 🟡 |
| `LoRA` 动态加载（运行时换适配器） | 无 | 🟡 |
| `torch.compile` / CUDA graph 捕获 | 无 | 🟡 |
| `Structured output`（JSON schema 约束） | 无 | 🟡 |
| `Quantization`（FP8/INT8/AWQ/GPTQ kernel） | 无 | 🔴 |
| `Distributed TP/PP` | 无（serving 有单机版） | 🔴 |
| `Metrics`（TTFT/TPOT/throughput） | 有 `EngineMetrics` 但指标不全 | 🟢 |

### 1.3 目标设计

```
llm/vllm/
├── cache/
│   ├── BlockManager.java        分页块分配器（block_size=16 token）
│   ├── BlockTable.java          每个 seq 的 block → 物理块映射
│   ├── PagedAttentionCache.java 分页 KV Cache（核心）
│   ├── PrefixCache.java         前缀哈希复用（Radix Tree）
│   └── KVCacheSpec.java         dtype / num_kv_heads / head_size 配置
├── attention/
│   ├── PagedAttention.java      分页注意力 kernel 调用
│   ├── FlashAttentionBackend.java
│   └── AttentionBackend.java    接口 + 后端选择
├── speculative/
│   ├── SpecDecodeConfig.java
│   ├── DraftModel.java          小模型草稿
│   └── RejectionSampler.java    投机采样接受/拒绝
├── scheduler/
│   ├── Scheduler.java           改造：连续批处理 + 分块 prefill
│   ├── SchedulerOutput.java
│   └── PreemptionPolicy.java    RECOMPUTE / SWAP
├── quantization/
│   ├── QuantizationConfig.java
│   ├── Fp8Linear.java
│   └── Int8WeightOnlyLinear.java
└── distributed/
    ├── TensorParallelGroup.java
    └── PipelineParallelGroup.java
```

---

## 2. `llm/rlhf` —— 严重不足

### 2.1 现状：仅 7 个文件 / 479 LOC

```
SequenceClassificationHead.java
AutoModelForCausalLMWithValueHead.java
PPOCore.java
BaichuanForSequenceClassification.java
RewardLosses.java
RewardTrainer.java
PPOTrainer.java
```

### 2.2 与 Python TRL / trlX 的差距

| 能力 | 现状 |
|---|---|
| `AutoModelForCausalLMWithValueHead` | ✅ 有 |
| `RewardTrainer` / `RewardLosses` | ✅ 有 |
| `PPOTrainer` | ⚠️ 有但能力有限（无 KL 控制器、无 clip 双损失、无比率统计） |
| `DPOTrainer` | ❌ 缺 |
| `GRPOTrainer` / `RLOOTrainer` | ❌ 缺 |
| `KTOTrainer` | ❌ 缺 |
| `ORPOTrainer` / `SimPOTrainer` | ❌ 缺 |
| `RewardModel` 训练全流程 | ⚠️ 残缺 |
| `SFTTrainer` | ⚠️ 在 trl 里 |
| `AutoTokenizer` 集成 / chat template | ❌ 缺 |
| 价值头 + 参考模型双模型管理 | ❌ 缺 |

### 2.3 目标

```
llm/rlhf/
├── core/
│   ├── ValueHead.java
│   ├── AutoModelForCausalLMWithValueHead.java
│   └── RewardModel.java
├── trainers/
│   ├── PPOTrainer.java          改造：KL 控制器 + 双 clip 损失 + 比率统计
│   ├── DPOTrainer.java          新增
│   ├── GRPOTrainer.java         新增（group-relative 优势）
│   ├── KTOTrainer.java          新增
│   ├── ORPOTrainer.java         新增
│   └── RewardTrainer.java       改造
├── rewards/
│   ├── RewardLosses.java
│   ├── RewardFunctions.java     文本/分类/自定义可调用奖励
│   └── RewardManager.java       多奖励加权 + 归一化
└── kd/                            知识蒸馏
    ├── KDTrainer.java
    └── LogitDistillation.java
```

---

## 3. `llm/trl` —— 广度不足

### 3.1 现状：75 文件 / 19 210 LOC，但顶层只有 8 个类

```
ModelConfig.java  LlmForward.java  ScriptArguments.java  TrlParser.java
RewardFunc.java  TrlExtras.java  LogProbUtils.java
```

其余 67 个文件在子目录里。

### 3.2 缺口

| TRL Trainer | 现状 |
|---|---|
| `SFTTrainer` | ⚠️ 需确认能力边界 |
| `DPOTrainer` | ❌ |
| `RewardTrainer` | ❌ 在 rlhf 里，trl 无 |
| `PPOTrainer` | ❌ 在 rlhf 里 |
| `GRPOTrainer` | ❌ |
| `KTOTrainer` | ❌ |
| `ORPOTrainer` / `SimPOTrainer` | ❌ |
| `CPOTrainer` | ❌ |
| `NashMDTrainer` | ❌ |
| `OnlineDPO` / `XPO` | ❌ |
| `PRMTrainer` | ❌ |
| `SFTTrainer` 的 `packing` / `completion_only_loss` | ❌ |
| 数据集格式（`prompt-completion` / `conversational`） | ⚠️ |

### 3.3 目标：trl 作为「统一 trainer 层」，rlhf 提供算法内核

```
llm/trl/
├── SFTConfig.java  DPOTrainerConfig.java  PPOTrainerConfig.java ...
├── trainers/  (SFTTrainer / DPOTrainer / GRPOTrainer / ...)
├── data_utils/ (Dataset / DataCollator / formatting)
├── scripts/    (dataset schema 校验)
└── rewards/    (与 rlhf 共用)
```

---

## 4. `llm/transformers` —— 广度够，深度缺

### 4.1 现状：606 文件 / 57 381 LOC，模型覆盖很全

`modeling/` 下有 200+ 个模型（AST / Albert / Bart / Beit / Blip2 / CLIP /
ConditionalDetr / ConvNext / DPT / …），`pipeline/` 20 个 pipeline，
`generation/` 有 cache / logits / stopping 三级子包。

### 4.2 缺口

| 能力 | 现状 | 影响 |
|---|---|---|
| `Trainer` 完整训练循环 | ⚠️ 有 `Trainer.java` 但分布式/量化/梯度检查点不完整 | 大规模训练受阻 |
| `TrainingArguments` 全字段 | ⚠️ 部分 | — |
| DeepSpeed / FSDP 集成 | ❌ | 100B+ 训练不可行 |
| `bitsandbytes` 量化训练（QLoRA） | ⚠️ 有 `llm/bitsandbytes` 但未接进 Trainer | — |
| `AutoModelForMultimodalLM` | ✅ 有 | — |
| `ChatTemplate`（tokenizer 级） | ❌ 缺 | 对话模型不可用 |
| `GenerationConfig` 全字段 | ⚠️ | — |
| `Quantizer`（bnb / gptq / awq /quanto） | ❌ | 部署受限 |
| `Trainer` 的 `TrainerState` / `TrainerCallback` 全家桶 | ⚠️ | — |
| `pipeline` 的 batch 推理 | ⚠️ | — |

---

## 5. `llm/peft` —— 相对完善

### 5.1 现状：87 文件 / 9 031 LOC

`LoRA` / `QLoRA` / `IA3` / `PrefixTuning` / `PromptLearning` 都有，
`PeftInjector` / `MergedModelExporter` / `AdapterConfigIO` 齐备。

### 5.2 缺口

- `OFT`（Orthogonal Finetuning）—— ❌
- `BOFT`（Block Orthogonal）—— ❌
- `LoRA+`（不同 rank 组合搜索）—— ❌
- `rsLoRA`（rank-stabilized scaling）—— ❌
- `DoRA`（weight-decomposed）—— ❌
- `MultiAdapter` 服务化（运行时热插拔多适配器）—— ❌（vllm 里也没有）
- `EVA`（可扩展向量层）—— ❌

---

## 6. `llm/llamafactory` —— 中等

### 6.1 现状：89 文件 / 13 133 LOC，有 `LlamaFactoryEnterpriseTrainer`

### 6.2 缺口

- WebUI 的后端 API 服务（FastAPI 等价）—— ❌
- 模型量化矩阵（QLoRA / DoRA / LoftQ / PiSSA）—— ⚠️
- `ms-swift` 兼容的评估集 —— ⚠️

---

## 7. `data/numpy` —— API 完整度

### 7.1 现状：20 文件 / 7 281 LOC

`NDArray` / `NP`（门面）/ `NPShape` / `DType` / `NpyHeader` /
`NPRandom` / `NPReduce` / `NPLinalg` / `NPFft` / `NPMath` / `NPPlot` / `NPPCA` / `NPPoly`

### 7.2 缺口（对照 `numpy`）

| 能力 | 现状 |
|---|---|
| 广播（broadcasting）完整语义 | ⚠️ 部分 |
| 花式索引（fancy indexing）/ `np.take` / `np.where` 多轴 | ⚠️ |
| `ufunc` 机制（`np.add.reduce` / `np.sin` 通用化） | ❌ |
| 视图 vs 拷贝（`view` / `copy` / `ascontiguousarray`） | ⚠️ |
| `np.linalg` 全套（`lstsq`/`qr`/`slogdet`/`eig`/`svd`/`cholesky`） | ⚠️ |
| `np.random` 全套（`Generator` API / `permutation` / `choice`） | ⚠️ |
| `np.lib.stride_tricks` | ❌ |
| `np.memmap` | ❌ |
| 结构化 dtype / `recarray` | ❌ |
| `np.savez` / `np.load` 分片 | ⚠️ |
| `np.char` / `np.datetime64` / `np.timedelta64` | ❌ |

---

## 8. `scipy` —— 结构混乱

### 8.1 现状：17 文件 / 13 106 LOC，但顶层只有 `SciPy.java` 一个门面

```
scipy/
├── SciPy.java          门面
├── package-info.java
└── (15 个文件在别处？)
```

### 8.2 缺口

`scipy` 的 Python 结构是 `scipy.{stats,optimize,integrate,linalg,signal,
sparse,interpolate,ndimage,spatial,fft,constants,io,csr,arithmetic}`。
Java 侧缺少清晰的子模块命名空间，导致用户必须知道「哪个类在哪」。

### 8.3 目标

```
scipy/
├── stats/       (分布、统计检验、描述统计)
├── optimize/    (minimize / least_squares / differential_evolution / linprog)
├── integrate/   (quad / solve_ivp / solve_bvp)
├── linalg/      (svd / lstsq / eig / qr / cholesky / solve)
├── signal/      (butter / filtfilt / welch / spectrogram / hilbert)
├── sparse/      (CSR / CSC / COO / linalg)
├── interpolate/ (interp1d / griddata / UnivariateSpline)
├── ndimage/     (label / zoom / rotate / gaussian_filter)
├── spatial/     (KDTree / cKDTree / ConvexHull / distance)
├── fft/         (fft / ifft / fftn / rfft / fftshift)
├── constants/   (物理常数)
├── arithmetic/  (linspace / logspace / tril / triu)
└── SciPy.java   统一门面 + 子模块静态转发
```

---

## 9. `rl` —— 相对完善

### 505 文件 / 102 762 LOC，`GAE` / `DPO` / `Trajectory` / `ReplayBuffer` /
`RLSystemIntegrator` / `RLMonitor` / `TradingSystem` 都有。

### 缺口

- Gymnasium / Gym `Env` 接口兼容层 —— ⚠️ 需确认
- 向量环境（SyncVectorEnv / AsyncVectorEnv）—— ❌
- `stable-baselines3` 的 VecEnv 抽象 —— ❌
- 并行 rollout worker 池 —— ❌

---

## 10. `plot/vista` —— 本轮已补齐 config.json

### 10.1 现状：25 文件 / 14 087 LOC

`Vista`（门面）/ `VistaEngine`（5380 行，核心追踪）/ `VistaRender`（1634 行，
HTML 渲染）/ `ConfigGraphBuilder`（672 行，config.json → 图）/ `StructureGraphBuilder` /
`GraphTransforms` / `FlowRenderer` / `ModelInfoParser` / `VistaModelFiles` 等。

### 10.2 config.json 支持（本轮验证通过）

`ConfigGraphBuilder` 支持两类 config：

| 格式 | 识别标志 | 结构来源 |
|---|---|---|
| jnitorch 导出格式 | `module_structure` + `layer_attributes` + `blocks` | **精确**：逐层路径/类型/超参 |
| HuggingFace 标准格式 | `architectures` + `model_type` + `hidden_size` | **推导**：decoder-only 家族标准布局 |

API：
```java
TraceGraph g = Vista.traceConfig(new File("models/Qwen3-0.6B"));
Vista.render(g, VistaOptions.defaults()
    .exportFormat(ExportFormat.HTML)
    .exportPath("out/qwen3.html"));
```

### 10.3 验证结果（本轮新增 `samples/media/ShowVistaConfigJson.java`）

```
[2/4] jnitorch 导出格式
  ✓ 图非空 (节点数=5)
  ✓ 含 3 个子层
  ✓ 根节点名正确 (VistaMLP)
  ✓ 三层类型正确 (Linear/ReLU/Linear)
  ✓ HTML 已生成 (85270 bytes)

[3/4] HuggingFace 标准格式（推导路径）
  ✓ 图非空 (节点数=41)
  ✓ 推导层数正确 (4 层 × 9 叶子 + 3 = 39)
  ✓ 含 embed_tokens / lm_head
  ✓ 含 9 个 RMSNorm
  ✓ HTML 已生成 (104431 bytes)

[4/4] config → 结构 → 权重 → 推理 闭环
  ✓ 权重绑定成功 (matched=4/4)
  ✓ 复原模型可推理 (输出 shape=[1, 4])
────────────────────────────────
  验证结果: 通过 15, 失败 0
```

### 10.4 仍可增强

- `ConfigGraphBuilder` 的 `tensor_shapes` 解析只认 `List`，Java `long[]` 会漏
  （已在 `ModelStructureReconstructor` 修复，vista 侧待同步）
- 不支持 `safetensors` 权重形状与 config 的交叉校验（可提示「结构与权重不符」）
- 支持导出为 `*.structure.json`（schema v2），与 `StructureSpec` 双向互通
- 支持多模态模型（CLIP / LLaVA）的 config → 图
- 百万参数模型的图需要「分层折叠 + 虚拟化」策略，否则 HTML 爆炸

---

## 11. `serving` —— 本轮已修复，六格式全绿

```
[2/7] 格式嗅探   6/6 ✓
[3/7] 六格式加载+推理  6/6 ✓  输出 shape=[1,4]，params=212
[4/7] 动态批处理    ✓  64/64，平均批大小 3.7
[5/7] 背压 REJECT    ✓  接受 63 / 拒绝 1
[6/7] 版本化+热切换+灰度  ✓
[7/7] 熔断器       ✓
────────────────────────────────
  验证结果: 通过 22, 失败 0
```

本轮修复的关键缺陷：
1. GGUF 加载原本**直接 SIGSEGV 杀掉整个 JVM**（C++ 异常穿 JNI 边界）
   → 加 Java 侧前置校验（架构白名单 + 必须有 embedding 权重）
2. safetensors 结构复原出空壳（`model_class: SequentialImpl` 走黑盒）
   → 通用容器排除黑盒 + `validateBlackboxRoot()` 校验后退回拆解路径
3. `tensor_shapes` 的 `long[]` 解析遗漏 → `toShape()` 统一处理
4. 权重绑定 `copy_` 未关 grad → `requires_grad_(false)` 前置

---

## 12. 企业级能力矩阵（跨包）

针对「百万亿参数预训练 / 微调 / 部署 / 百万并发推理」，关键能力当前状态：

| 能力域 | 当前状态 | 关键缺口 |
|---|---|---|
| **分页 KV Cache** | ❌ | vllm 缺 `BlockManager`，显存无法高效利用 |
| **连续批处理** | ⚠️ | `Scheduler` 非真正 continuous batching |
| **前缀缓存** | ❌ | 跨请求复用 KV（多轮对话省 80% 算力） |
| **投机解码** | ❌ | 2–3x 吞吐 |
| **Chunked Prefill** | ❌ | 长 prompt 处理 |
| **量化推理 kernel** | ❌ | FP8 / INT8 / AWQ / GPTQ |
| **张量并行 / 流水并行** | ⚠️ | 仅 serving 单机 |
| **ZeRO-3 / FSDP** | ⚠️ | `distributed/trainer` 待修（编译有错） |
| **梯度检查点** | ⚠️ | 需确认 |
| **MoE 路由** | ⚠️ | GGUF 侧有 llama MoE，训练侧缺 |
| **多模态推理** | ⚠️ | vllm/multimodal 是 stub 为主 |
| **RLHF 全家桶** | ❌ | trl/rlhf 缺 DPO/GRPO/KTO/ORPO |
| **多适配器热插拔** | ❌ | peft 有 adapter，vllm 无 serving |
| **P99 延迟 / 公平调度** | ⚠️ | serving 有指标，vllm 无 |
| **Prometheus / OTLP 观测** | ⚠️ | serving 有 Prometheus，vllm 无 |

---

## 13. 实施路线（按「先能跑、再能扛、最后能超」）

### 阶段 A — 补齐训练/对齐能力（P0，2–3 周）
1. `llm/rlhf`：新增 `DPOTrainer` / `GRPOTrainer` / `KTOTrainer` / `ORPOTrainer`，
   改造 `PPOTrainer`（KL 控制器 + 双 clip + 比率统计）
2. `llm/trl`：与 rlhf 共用内核，补 `SFTTrainer` 的 `packing` / `completion_only_loss`
3. `llm/transformers`：`Trainer` 接上 `distributed/trainer` 的 ZeRO-3/FSDP

### 阶段 B — vLLM 核心（ P0，最高 ROI，3–4 周）
1. `PagedAttentionCache` + `BlockManager` + `BlockTable`
2. `PrefixCache`（Radix Tree 前缀复用）
3. `Scheduler` 改造：连续批处理 + chunked prefill + 抢占策略
4. `FlashAttention` 后端 + `AttentionBackend` 接口
5. `Speculative Decoding`（draft model + rejection sampling）

### 阶段 C — 量化与并行（P1，2 周）
1. `quantization/`：FP8 / INT8 weight-only / AWQ / GPTQ loader
2. `distributed/`：TP / PP group，跨 `serving` 与 `vllm` 复用
3. `llm/peft`：多适配器运行时热插拔服务化

### 阶段 D — API 完整度（P2，并行）
1. `scipy` 子模块命名空间重构 + `SciPy` 门面转发
2. `data/numpy`：`ufunc` / 花式索引 / 视图语义 / `memmap`
3. `rl`：Gymnasium `Env` 兼容层 + 向量环境

### 阶段 E — 压测与验收（P0，持续）
- 每个阶段配套压测：吞吐、P50/P90/P99、显存峰值、并发 QPS
- 与 Python 侧同模型同数据交叉验证（数值误差 < 1e-4）

---

## 14. 验收标准

| 维度 | 指标 |
|---|---|
| 正确性 | 与 Python 同模型输出逐元素误差 < 1e-4（fp32） |
| 吞吐 | 单卡 A100 上 Llama-3-8B ≥ 3000 tok/s（batch=256） |
| 并发 | 1000 并发请求下 P99 < 500ms |
| 显存 | 7B 模型 KV Cache 占用 < 理论值 40%（分页 + 前缀缓存） |
| 训练 | 100B 模型 ZeRO-3 在 64 卡上可训，MFU > 40% |
| 可靠性 | 连续 72h 压测无 OOM / 无 SIGSEGV / 无请求丢失 |
