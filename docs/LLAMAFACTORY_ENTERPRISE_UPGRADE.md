# LLaMA-Factory 企业级增强规划

> **基线**：`pytorch/src/main/java/org/bytedeco/pytorch/llm/llamafactory`（89 个 Java 文件 / 13,133 行）
> **对照上游**：`hiyouga/LLaMA-Factory` **v0.9.5**（2026-05-30 发布，主支持 Qwen3.5/3.6、Gemma 4，兼容 Transformers v5）
> **文档状态**：规划中 — 待实施
> **关联文档**：`LLM_TRAINING_ENTERPRISE_UPGRADE.md`（M1–M7 训练栈增强）

---

## 目录

1. [执行摘要](#1-执行摘要)
2. [上游 v0.9.5 调研：从 v0.8 到 v0.9.5 的演进](#2-上游-v095-调研从-v08-到-v095-的演进)
3. [现状盘点：89 个文件的真实能力与缺口](#3-现状盘点89-个文件的真实能力与缺口)
4. [目标架构：从"组合层"到"一等公民训练台](#4-目标架构从组合层到一等公民训练台)
5. [LF-1 损失层打通](#5-lf-1-损失层打通)
6. [LF-2 阶段完备性](#6-lf-2-阶段完备性)
7. [LF-3 PEFT 工厂接线](#7-lf-3-peft-工厂接线)
8. [LF-4 数据管线工业化](#8-lf-4-数据管线工业化)
9. [LF-5 配置面重建](#9-lf-5-配置面重建)
10. [LF-6 分布式与混合精度](#10-lf-6-分布式与混合精度)
11. [LF-7 评测体系重建](#11-lf-7-评测体系重建)
12. [LF-8 推理服务与可观测性](#12-lf-8-推理服务与可观测性)
13. [实施路线图](#13-实施路线图)
14. [压测方案与验收标准](#14-压测方案与验收标准)
15. [风险登记册](#15-风险登记册)
16. [附录：文件清单与 API 契约](#16-附录文件清单与-api-契约)

---

## 1. 执行摘要

### 1.1 一句话结论

本 Java 移植版 **不是 LLaMA-Factory 的移植，而是一个空壳**：它有 LLaMA-Factory 的**目录结构**和**配置形状**，但**没有一个 LLaMA-Factory 的算法实现**。全部 89 个文件、13,133 行代码中，**新增的损失数学为零** —— 所有真正的算法都来自本仓库的 `llm/trl/` 层，而 llamafactory 层只是把它们**组装起来，却组装错了**。

### 1.2 十个最严重的缺口（按影响排序）

| # | 缺口 | 证据 | 后果 |
|---|---|---|---|
| **1** | **KTO 阶段静默退化为 SFT** | `TrainerFactory.java:88-94` 打印 "KTOTrainer not on classpath" 并 `yield new SFTTrainer(...)`，但 `trl/trainer/KTOTrainer.java:55` **确实存在** | 用户以为在跑 KTO，实际在跑 SFT。**静默的错误结果** |
| **2** | **RM 与 PPO 阶段无法运行** | `TrainerFactory.java:86` 给 `RewardTrainer` 传 `rewardForward=null`；`RewardTrainer.java:119-121` 在缺少预计算奖励时抛异常 | RM 阶段一启动就崩 |
| **3** | **DPO 永远拿不到参考模型** | `DpoTrainerBridge.createWithReference` **零调用者**；8 个 Bridge 类全部是死代码 | DPO 退化为无参考模式，隐式奖励模型（IPO/SimPO/KTO-pair）全部失效 |
| **4** | **上游 6 个 `pref_loss` 中 4 个不可用** | `DPOConfig.java:196` 对 `simpo` / `kto_pair` / `mpo` 抛 `IllegalArgumentException` | 配置文件写 upstream 官方 YAML 直接崩 |
| **5** | **`use_oft` 只是日志字符串** | `Tuner.buildLoraConfig`（`Tuner.java:48-72`）**永远返回 LoraConfig**；OFT/IA3/PROMPT/PREFIX 全部被当成 LoRA | OFT 是 v0.9.4 的重磅特性（#8623），本移植**根本没实现** |
| **6** | **约 30 个配置字段是"只写不读"** | GaLore / APOLLO / BAdam / Muon / PiSSA / LoFTQ / Adam-mini / llama-pro / MoD / pure-bf16 / pref_ftx / kto 权重 / simpo_gamma / ppo flags + 18 个 DataArgs | 用户改这些参数**没有任何效果**，且**没有任何警告** |
| **7** | **装箱是贪心而非 BFD** | `data/packing/SequencePacker.java:63-113` 是 first-fit；真正的 BFD 在 `trl/data/SequencePacker.java:77` **却从未被调用** | padding 浪费高；且输出 `attention_mask` 全为 1（`SequencePacker.java:125`），**跨文档注意力污染** |
| **8** | **长度分组被硬关闭** | `TrainerFactory.java:186` 写着 `.groupByLength(false)` | `trl/data/LengthGroupedSampler.java` 存在但闲置；实测可省 93% padding |
| **9** | **评测是 4 道题的冒烟测试** | `eval/MmluLikeHarness.java:59-79` 硬编码 4 题；`EvalRunner.java:91-96` 只生成 **4 个 token**；**生成失败时回退到"按选项字符串长度猜"**（`MmluLikeHarness.java:139-155`） | **模型完全没跑也能报出非零准确率** |
| **10** | **默认分词器是字节级** | `data/SimpleTokenizer.java:63-70` 注释直言 "Not a production BPE"；`DatasetBuilder.java:117-134` 硬编码 `SimpleTokenizer.defaults()`；`LlamaFactoryConfig.selectTokenizer` 造出的 `FastTokenizer` **无人消费** | 整条数据管线跑在玩具分词器上 |

### 1.3 额外发现的"自欺"缺陷

| 位置 | 问题 |
|---|---|
| `LlamaFactoryConfig.java:76-78` | `run()` 方法注释写着 *"Pretend to invoke the CLI"*，直接 `return true` |
| `LlamaFactoryConfig.java:23-24` | `doRA()` / `doRFT()` 写入 **拼错的键** `"do_raised"` / `"do_rft"`，无人读取 |
| `LlamaFactory.java:163-168` | 抛 `UnsupportedOperationException("...not on classpath yet")`，但 `api/OpenAiServer.java` **就在同包下**，该分支**永远不可达** |
| `model/patch/KTransformersPatch.java:46-56` | 找不到原生集成时仍然 `return true`（软成功），日志写 "flag only" |
| `model/patch/LigerKernelPatch.java:68` | 同样 `return true; // flag recorded either way` |
| `model/patch/FlashAttnPatch.java:52-56` | 只要类存在就返回成功 —— **但该类是否存在根本不说明 SDPA 被启用** |
| `hparams/FinetuningArgs.java` | `useDora` 只在 `FactoryArgs.java:98` 的互斥检查里被读，**从不传给 PEFT 层** |
| `train/CustomTrainer.java`、`CallbackHub.java` | 存在但被 `TrainWorkflow.java:179` 绕过 |
| `data/collator/RankingCollator.java`、`data/template/ToolUtils.java`、`extras/misc/NeftuneNoise.java` | **完全死代码**（89 + 108 + 76 行） |

### 1.4 目标

把 llamafactory 从**空壳**变成**一等公民训练台**：

- 全部上游 `pref_loss` / `stage` / `finetuning_type` **可用且语义正确**
- 全部配置字段**要么生效，要么报错**——**绝不静默忽略**
- 数据管线接上仓库已有的 **BFD 装箱 / 长度分组 / assistant-only 掩码**
- 评测换成**真实基准 + 无偏统计**
- 新增 **LF-1 ~ LF-8** 八个里程碑，全部有**数值对齐测试**作为门禁

---

## 2. 上游 v0.9.5 调研：从 v0.08 到 v0.9.5 的演进

### 2.1 版本时间线

| 版本 | 时间 | 关键变化 |
|---|---|---|
| v0.8.x | 2024 | 基础多模态、LoRA/QLoRA、DeepSpeed |
| v0.9.0 | 2024-09 | 模型支持大幅扩张 |
| v0.9.2 | 2025-03 | — |
| **v0.9.4** | **2025-12-31** | 🔥 **OFT 正交微调**（#8623）；🔥 **语义化新 token 初始化**（#9267）；🔥 **Megatron-LM via MCoreAdapter**（#9237）；🔥 **KTransformers 后端**（#9400）；**MPO 算法**（#8930）；**FP8 训练**（#8960）；**Transformers v5**（#9569）；**DeepSpeed AutoTP**（#9602）；**NPU 融合算子**（#9520）；**TRL 0.24**（#9617）；Python 3.9–3.10 弃用；pip → uv |
| **v0.9.5** | **2026-05-30** | 🔥 **Qwen3.5 / Qwen3.6 / Gemma 4 主支持**；**Transformers v5 兼容**；**Transformer Engine FP8 后端**（#9705）；🔥 **EAFT 损失**（#9720）；**FSDP2 训练**（#9773）；**Ray 分布式启动**（#10109）；**LFM2.5 / LFM2.5-VL**（#9726/#9729）；**Phi-4-mini**（#9734）；**HY-MT**（#9746）；**Hunyuan 系列**（#9750）；**Youtu-VL**（#10152）；**Xing4**（#10754）；**Qwen3.8**（#10749）；**Biren SUPA 加速器**（#10844） |

### 2.2 v0.9.5 新增的损失函数（本次移植完全缺失）

#### 2.2.1 DFT（Dynamic Fine-Tuning）

上游开关 `use_dft_loss: bool = False`，实现在 `train/sft/trainer.py:108-111` 调用 `trainer_utils.py:638-654` 的 `dft_loss_func`。

> **本仓库已有**：`trl/loss/kernel/SftKernel.java:200` 的 `dftLoss` 已经是 ICLR 2026 的正确实现（softmax 提取目标概率 + `.detach()` 阻断权重回传）。
> **缺失的是接线**：`TrainerFactory.sftConfig()` **从不调用 `.lossType(...)`**，于是 `SFTConfig` 默认落到 `"chunked_nll"`（`trl/config/SFTConfig.java:902-904`）。

#### 2.2.2 EAFT（Entropy-Adaptive Fine-Tuning）—— **本仓库完全没有**

上游 `trainer_utils.py:767-786` 的 `eaft_loss_func`。核心思想：**按 token 的预测熵自适应加权**——高熵（模型不确定）的 token 降权，低熵（模型已经学会）的 token 升权，从而把梯度预算从"已经学会的简单 token"转移到"还没学会的难 token"。

这与 DFT 的动机**方向相反但互补**：

| 方法 | 权重依据 | 解决的问题 |
|---|---|---|
| DFT | 目标 token 的**概率** $p(y_t)$ | 梯度过度集中在低概率（高难度）token 上 |
| EAFT | 预测分布的**熵** $H(p_t)$ | 梯度浪费在已经学会的低熵 token 上 |

> **本仓库完全没有 EAFT**（全树 grep `eaft` 零命中）。需要在 `SftKernel` 中新增。

#### 2.2.3 ASFT（Anchored SFT）—— **本仓库完全没有**

上游 `trainer_utils.py:685-716` 的 `asft_loss_func`：**DFT 加一个 KL 锚定项**，把策略拉向参考模型，防止 DFT 的重加权导致策略漂移出分布。

上游用法：`use_asft_loss: true` + `asft_alpha: 0.1`，且**需要加载参考模型**（`train/sft/workflow.py:56-57` 的 `create_ref_model`）。

> **本仓库完全没有 ASFT**。

#### 2.2.4 MPO（Multi-Objective Preference Optimization）—— **本仓库完全没有**

上游 PR #8930（2025-08 合并），通过 `pref_loss: mpo` 走 DPO 阶段实现。

> 本仓库 `PreferenceKernel.supportedLossTypes()` 有 `"mcpo"`（MC-PO，对比散度），但**没有 `"mpo"`**（Multi-Objective Preference Optimization）。二者是**不同算法**，不能混用。

#### 2.2.5 LD-DPO（Length-Desensitized DPO）—— **有实现无调用**

上游 `CustomDPOTrainer` 通过 `ld_alpha` 传给 `get_batch_logps`，**对共享的 prompt 前缀 token 降权**，避免把"prompt 被模型背下来了"当成偏好证据。

> **本仓库有** `PreferenceKernel.lengthDesensitized()`（`PreferenceKernel.java:385-392`）与 `LossContext.ldAlpha`（`LossContext.java:63,88,106`），但**全树零调用者**。`DPOConfig` 无 `ldAlpha` 字段，`FinetuningArgs` 无 `ldAlpha` 字段。

### 2.3 其他值得对标的能力

| 能力 | 上游实现 | 本移植状态 |
|---|---|---|
| **OFT 正交微调** | `OFTArguments`：`oft_rank` / `oft_block_size` / `oft_target` / `module_dropout` | ❌ 完全没有（本仓库 `peft/tuners/oft/` 有实现但接不上） |
| **语义化新 token 初始化** | #9267 | ❌ 没有 |
| **FP8 训练** | `Fp8Arguments`：`fp8` / `fp8_backend` / `fp8_enable_fsdp_float8_all_gather`；v0.9.5 加 Transformer Engine 后端 | ❌ 只有枚举值 `QuantizationMethod.FP8`（那是**权重量化**，不是训练 FP8） |
| **FSDP2** | #9773 | ⚠️ `TrainingArgs.fsdp` 只是配置路径字符串，`ParallelLauncher` 只出"计划"不出引擎 |
| **Ray 分布式启动** | `use_ray` / `ray_run_name` / `ray_resources_per_process` / `ray_num_gpus` / `ray_init_kwargs` | ❌ 没有；`ParallelLauncher` 直接读 `WORLD_SIZE` 环境变量 |
| **McoreAdapter（Megatron-LM）** | #9237 | ❌ 没有 |
| **KTransformers** | #9400 | ⚠️ 只有系统属性 flag |
| **MPO** | #8930 | ❌ 没有 |
| **Interleave datasets** | #10112 `all_exhausted_without_replacement` | ❌ 没有（`DataArgs.mixStrategy` / `interleaveProbs` 是只写字段） |
| **v1 新架构** | `v1 add sft` / `v1 add init plugin` / `v1 upgrade batching` / `v1 add cli sampler` | ❌ 没有对应概念 |
| **Biren SUPA 加速器** | #10844 | ❌ 没有 |
| **`enable_thinking` / `preserve_thinking`** | `DataArguments` | ❌ 没有 |

### 2.4 上游 `pref_loss` 完整矩阵

| `pref_loss` | 算法 | 需要参考模型 | 上游 v0.9.5 | 本移植 |
|---|---|---|---|---|
| `sigmoid` | 标准 DPO (Bradley-Terry) | 是 | ✅ | ✅ |
| `hinge` | Hinge DPO | 是 | ✅ | ✅ |
| `ipo` | IPO | 是 | ✅ | ✅ |
| `kto_pair` | KTO-pair | 是 | ✅ | ❌ **抛异常** |
| `orpo` | ORPO（几率比） | 否 | ✅ | ✅ |
| `simpo` | SimPO | 否 | ✅ | ❌ **抛异常** |
| `mpo` | Multi-Objective PO | 是 | ✅ (v0.9.4) | ❌ **抛异常** |

**本移植额外支持但上游没有**：`robust` / `exo_pair` / `nca_pair` / `sppo_huber` / `sppo_eps` / `apos` / `rnce` / `mcpo` / `sft` —— 这是本仓库 M1/M6 里程碑的成果，是**超集**，应当保留。

---

## 3. 现状盘点：89 个文件的真实能力与缺口

### 3.1 子目录清单

| 目录 | 文件数 | 行数 | 真实状态 |
|---|---|---|---|
| `.` (根) | 7 | 1,048 | 入口 + 配置 + 企业适配器。`LlamaFactoryConfig.run` 是"假装调用 CLI" |
| `api/` | 4 | 869 | OpenAI 兼容服务器。**可用**（`com.sun.net.httpserver`，含 SSE） |
| `chat/` | 4 | 473 | 多轮对话引擎。**可用** |
| `data/` | 3 | 731 | 数据管线。**字节级分词器 + 贪心装箱 + 硬编码 demo 数据** |
| `data/collator/` | 7 | 778 | 6 个可用 + 1 个死代码（`RankingCollator`） |
| `data/converter/` | 5 | 553 | 4 种数据格式转换。**可用** |
| `data/packing/` | 1 | 155 | **贪心 first-fit**，非 BFD；attention_mask 全 1 |
| `data/template/` | 4 | 721 | 21 个模板。**可用**；`ToolUtils` 是死代码 |
| `eval/` | 3 | 453 | **4 题冒烟测试 + 长度启发式回退** |
| `export/` | 1 | 135 | **只写 marker 文件，不写权重** |
| `extras/misc/` | 1 | 76 | `NeftuneNoise` 死代码 |
| `extras/monitor/` | 3 | 502 | TensorBoard/WandB/SwanLab/Board 监控。**可用** |
| `hparams/` | 12 | 1,941 | 配置定义。**~30 个只写不读** |
| `model/` | 7 | 1,019 | 加载/冻结/适配器/多模态。**可用** |
| `model/patch/` | 6 | 396 | 5 个 patch **全部软成功**（失败也返回 true） |
| `train/` | 14 | 1,661 | 8 个 Bridge **全部死代码**；`TrainerFactory` 是唯一实际路径 |
| `webui/` | 2 | 678 | 嵌入式看板。**可用** |

### 3.2 阶段 → 实际损失映射

| Stage | 实际构造的 Trainer | 实际执行的损失 | 判定 |
|---|---|---|---|
| PT | `SFTTrainer` | `SftKernel` NLL（chunked_nll） | ⚠️ 可用但丢失 DFT |
| SFT | `SFTTrainer` | 同上 | ⚠️ 同上 |
| RM | `RewardTrainer`（`rewardForward=null`） | `RewardModelLoss` —— **缺预计算奖励就抛异常** | ❌ **崩溃** |
| PPO | `PPOTrainer`（无 value model / reward model） | — | ❌ **不可用** |
| DPO | `DPOTrainer`（**永不挂参考模型**） | `DPOLoss` 分派 | ⚠️ 隐式变体失效 |
| KTO | **`SFTTrainer`** | **无 KTO 损失** | ❌ **静默错误** |
| ORPO | `ORPOTrainer` | `PreferenceKernel.orpoLoss` | ✅ 可用 |
| GRPO | `GRPOTrainer`（无奖励函数） | `GRPOLoss` —— 批次必须含 `rewards` | ❌ 不可用 |

### 3.3 与仓库已有资产的交叉引用（**最大的浪费**）

| 仓库已有资产 | 位置 | llamafactory 是否使用 |
|---|---|---|
| `SftKernel`（含 DFT） | `trl/loss/kernel/SftKernel.java:200` | ❌ 绕过（工厂不设 `lossType`） |
| `PreferenceKernel`（14 种偏好损失） | `trl/loss/kernel/PreferenceKernel.java:68` | ❌ 绕过（只能经 `prefLoss` 间接到达，且 4/6 不可用） |
| `PolicyKernel`（DAPO / Dr.GRPO / k3） | `trl/loss/kernel/PolicyKernel.java` | ❌ 绕过 |
| `ContrastiveDivergenceKernel`（RNCE / MC Kernel） | `trl/loss/kernel/ContrastiveDivergenceKernel.java` | ❌ 绕过 |
| `PreferenceKernel.lengthDesensitized` | `trl/loss/kernel/PreferenceKernel.java:385` | ❌ **零调用者** |
| `KTOTrainer` | `trl/trainer/KTOTrainer.java:55` | ❌ **被 SFT 顶替** |
| **BFD 装箱器** | `trl/data/SequencePacker.java:77` | ❌ **从未调用** |
| **长度分组采样器** | `trl/data/LengthGroupedSampler.java:65` | ❌ **从未调用** |
| **assistant-only collator** | `trl/data/DataCollatorForChatAssistant.java:48` | ❌ **从未调用** |
| `DataCollatorForCompletionOnlyLM` | `trl/data/DataCollatorForCompletionOnlyLM.java` | ❌ **从未调用** |
| `CapabilityBenchmark` / `PassAtK` / `RegressionGuardrail` | `llm/evaluation/` | ❌ **从未调用** |
| `DocumentDeduplicator` / `DataMixer` / `ScalingLawTracker` | `llm/data/pretrain/` | ❌ **从未调用** |

> **这张表是本次升级的核心论点**：llamafactory 层**没有复用**本仓库已经花大力气建成的训练基础设施。结果是同一套能力有**两份实现，质量差距巨大**——`trl/data/SequencePacker.java` 是真正的 BFD，`llamafactory/data/packing/SequencePacker.java` 是贪心；`trl/trainer/KTOTrainer.java` 存在，`TrainerFactory` 却说它"不在 classpath 上"。

### 3.4 只写不读的字段清单（约 30 个）

**`FinetuningArgs`（22 个）**：`useApollo`(+3)、`useLlamaPro`、`useMixtureOfDepths`、`pissaInit`(+`pissaIter`)、`loftqBits`、`createNewAdapter`、`pureBf16`、`prefFtx`、`ktoChosenWeight`、`ktoRejectedWeight`、`simpoGamma`、`useAdamMini`、`loraplusLrRatio`、`ppoScoreNorm`、`ppoWhitenRewards`、`useGalore`(+4)、`useBadam`(+4)、`useMuon`、`useOft`、`useDora`（仅互斥检查）

**`DataArgs`（18 个）**：`maskHistory`、`streaming`、`bufferSize`、`mixStrategy`、`interleaveProbs`、`overwriteCache`、`preprocessingNumWorkers`、`evalDataset`、`evalOnEachDataset`、`toolFormat`、`tokenizedPath`、`mediaDir`、`imageMaxPixels`、`videoMaxPixels`、`videoFps`、`videoMaxFrames`、`ignorePadTokenForLoss`、`defaultSystem`

**`TrainingArgs`（13 个）**：`overwriteOutputDir`、`dataloaderNumWorkers`、`dataloaderPinMemory`、`removeUnusedColumns`、`projectName`、`plotLoss`、`includeNumInputTokensSeen`、`maxNewTokens`、`predictWithGenerate`、`doTrain`、`doEval`、`doPredict`、`pushToHub`

**`ModelArgs`（8 个）**：`resizeVocab`、`mixedPrecision`、`lowCpuMemUsage`、`modelRevision`、`trustRemoteCode`、`vllmGpuMemoryUtilization`、`vllmMaxModelLen`、`ropeScalingFactor`

---

## 4. 目标架构：从"组合层"到"一等公民训练台"

### 4.1 三条铁律

1. **配置要么生效，要么报错。** 绝不静默忽略。实现方式是 `FactoryArgs.validate()` 遍历一张**声明式能力表**，任何"声明支持但未接线"的字段在**启动时**抛异常。
2. **算法只实现一次。** llamafactory 层**不得**自己写损失数学；一切走 `llm/trl/loss/kernel/`。已有的 BFD 装箱器、长度分组器、assistant collator 必须被**删除或委托**，杜绝双实现。
3. **每个能力都有数值对齐测试。** 没有对齐测试 = 未实现（同 M1–M7 的纪律）。

### 4.2 分层架构

```
┌──────────────────────────────────────────────────────────────────┐
│  llamafactory/                    ← 配置与编排层（不写算法）    │
│  ├── hparams/     FactoryArgs + 能力表 + 启动期校验              │
│  ├── train/       StageRouter → 正确的 Trainer + 正确的配置      │
│  ├── data/        DatasetBuilder → 委托 trl/data/* 的工业管线    │
│  ├── model/       Tuner → 真正的 PEFT 变体分派                  │
│  ├── eval/        委托 llm/evaluation/* 的真实基准              │
│  └── api/ webui/  推理服务与可观测性                              │
├──────────────────────────────────────────────────────────────────┤
│  llm/trl/                         ← 唯一的算法实现层             │
│  ├── loss/kernel/  SftKernel / PreferenceKernel / PolicyKernel  │
│  │                 ContrastiveDivergenceKernel  ← 需新增 EAFT/ASFT│
│  ├── trainer/      SFTTrainer / DPOTrainer / KTOTrainer / ...    │
│  ├── data/         SequencePacker(BFD) / LengthGroupedSampler    │
│  │                 DataCollatorForChatAssistant                  │
│  └── config/       SFTConfig / DPOConfig / KTOConfig / ...       │
├──────────────────────────────────────────────────────────────────┤
│  llm/peft/ llm/rlhf/ llm/evaluation/ llm/data/pretrain/          │
│  ← 已被 llamafactory 完全绕过的现有资产，本次全部接回            │
└──────────────────────────────────────────────────────────────────┘
```

### 4.3 关键设计决策

#### 决策 1：`llamafactory/data/packing/SequencePacker` **删除**

代之以 `trl/data/SequencePacker`（真 BFD + `documentBoundaries()`）。旧类保留一个 `@Deprecated` 薄转发，避免破坏 API。

#### 决策 2：`TrainerFactory` 改为**声明式 Stage 表**

```java
// 目标形态（示意）
private static final Map<Stage, StageSpec> SPECS = Map.of(
    Stage.SFT,  new StageSpec(SFTTrainer.class,  TrainerFactory::sftConfig),
    Stage.DPO,  new StageSpec(DPOTrainer.class,  TrainerFactory::dpoConfig),
    Stage.KTO,  new StageSpec(KTOTrainer.class,  TrainerFactory::ktoConfig),
    Stage.ORPO, new StageSpec(ORPOTrainer.class, TrainerFactory::orpoConfig),
    ...
);
```
每个 `StageSpec` 声明： trainer 类、配置构建器、**所需能力**（是否需要参考模型 / 奖励模型 / value model / 奖励函数）。缺能力时**在创建前报错**，而不是创建后崩溃。

#### 决策 3：能力表 + 启动期校验

```java
// hparams/FactoryCapability.java（新增）
public enum Capability {
    REFERENCE_MODEL, REWARD_MODEL, VALUE_MODEL, REWARD_FUNCTION,
    BFD_PACKING, LENGTH_GROUPING, ASSISTANT_MASKING, DFT_LOSS, ...
}
```
`FinetuningArgs` / `DataArgs` 的每个字段声明它**需要**哪个能力；`FactoryArgs.validate()` 检查 trainer 与数据管线**是否提供**该能力，缺则抛带诊断信息的异常。

这解决了"配置静默失效"这一类问题的**根因**——不是逐个去接线，而是**让不一致立刻可见**。

#### 决策 4：删除全部 Bridge 死代码

`train/*Bridge.java` 8 个类全部删除（或改为 `TrainerFactory` 的内部静态方法）。`TrainWorkflow` 只走一条路径。

---

## 5. LF-1：损失层打通

### 5.1 新增 EAFT 损失（Entropy-Adaptive FT）

**上游参考**：`trainer_utils.py:767-786`。

**数学定义**：

标准 SFT 的 token 交叉熵为 $\text{CE}_t = -\log \pi_\theta(y_t \mid y_{<t})$。

EAFT 用**预测分布的熵** $H_t = -\sum_v p_v \log p_v$ 构造权重：

$$w_t = \frac{\exp(-H_t / \tau)}{\sum_{t'} \exp(-H_{t'}/\tau)}$$

其中 $\tau$ 为温度（上游 `eaft_alpha`）。语义：

- **低熵 token**（$H_t \approx 0$，模型已确定）→ $\exp(-H_t/\tau) \approx 1$ → 权重**高**
- **高熵 token**（$H_t$ 大，模型困惑）→ 权重**低**

> **这与直觉相反，值得强调。** EAFT 的目标是**保护已经学会的简单 token**（它们的梯度已经接近 0，再练也没用，但也不能让它们"退步"——因为在高熵 token 上的大量梯度会把简单 token 冲掉），把梯度预算让给**尚未学好的中等难度 token**。
>
> 这与 DFT 形成互补：
> - DFT 降权**低概率**（高难度）token —— 因为它们梯度大、容易主导
> - EAFT 降权**高熵**（高难度）token —— 因为它们容易主导
>
> 两者都在"降权高难度"，但判据不同（目标概率 vs 预测熵），且 EAFT **保留**低熵 token 的梯度（DFT 是通过 $p$ 权重也保留低概率的……）。
>
> **实操建议**：默认 SFT 用 `nll`；数据集噪声大、简单样本占比高时用 `eaft`；样本难度分布极不均匀（大量简单样本 + 少量极难样本）时用 `dft`。三者**不叠加**。

**实现位置**：`trl/loss/kernel/SftKernel.java` 新增 `eaftLoss(...)`。

**关键实现细节**：
1. 熵必须从**同一个** `softmax(logits)` 上算，与目标概率共享计算图。
2. 权重必须 `.detach()`（与 DFT 同理），否则梯度会通过熵项回传，破坏 EAFT 的语义。
3. 熵的单位是 nat（自然对数），需除以 $\log V$ 归一化到 $[0,1]$，否则温度 $\tau$ 的量纲不可跨模型迁移。
4. 数值稳定：用 `logsumexp` 而非直接 `exp(log p)`。

### 5.2 新增 ASFT 损失（Anchored SFT）

**上游参考**：`trainer_utils.py:685-716`。

$$\mathcal{L}_{\text{ASFT}} = \mathcal{L}_{\text{DFT}} + \alpha \cdot \text{KL}\!\left(\pi_\theta(\cdot \mid y_{<t}) \,\|\, \pi_{\text{ref}}(\cdot \mid y_{<t})\right)$$

其中 $\alpha$ 为 `asft_alpha`（上游默认 0.1）。需要**参考模型**。

**实现位置**：`trl/loss/kernel/SftKernel.java` 新增 `asftLoss(logits, refLogits, labels, weights, alpha, ignoreIndex)`。

**KL 的 token 级形式**：

$$\text{KL}_t = \sum_v p_{\text{ref}}(v) \big(\log p_{\text{ref}}(v) - \log p_\theta(v)\big)$$

用 `log_softmax` 两侧相减求和即可，不需要显式构造 `softmax`（省一次 exp）。

### 5.3 新增 MPO 损失（Multi-Objective Preference Optimization）

上游 PR #8930，**不要**与本仓库的 `mcpo`（MC-PO，对比散度）混淆。

MPO 在 DPO 阶段同时优化多个偏好目标（如 helpfulness + harmlessness），每个目标有自己的 $\beta$，损失为各目标之**和**（或加权组合）：

$$\mathcal{L}_{\text{MPO}} = \sum_{k=1}^{K} \mathcal{L}_{\text{DPO}}^{(k)}(\pi_\theta, \pi_{\text{ref}}; \beta_k)$$

**实现位置**：`trl/loss/kernel/PreferenceKernel.java` 新增 `"mpo"` 损失类型 + `mpoLoss(rewardsPerObjective, betas)`。

**输入形状**：`rewardsPerObjective` 为 `[batch, numObjectives]`，每个元素是一个标量奖励（已算好的 $\Delta r$）。

**接线**：`DPOConfig` 新增 `mpoObjectives`（int）与 `mpoBetas`（double[]）；`FinetuningArgs` 新增 `prefMpoBetas`（逗号分隔字符串）。

### 5.4 补齐 `simpo` 与 `kto_pair`

| 损失 | 数学 | 需要的额外参数 |
|---|---|---|
| **SimPO** | $-\log \sigma\!\left(\dfrac{\beta}{|y_w|} - \dfrac{\beta}{|y_l|}\log\sigma\!\left(\dfrac{y_w - y_l}{|y_l|}\right) - \gamma\right)$ | `simpo_gamma`（上游 `FinetuningArgs.simpoGamma`，**本移植已有此字段但从未接线**） |
| **KTO-pair** | 与 KTO 同源，但在成对数据上使用 | `kto_chosen_weight` / `kto_rejected_weight`（**本移植已有但从未接线**） |

**关键点**：SimPO 的长度归一化必须用**响应长度**（response mask 之内），不是全序列长度——这与 M6 修复的 `PreferenceCollator` 响应掩码问题同源。

### 5.5 接线 LD-DPO（`ld_alpha`）

`PreferenceKernel.lengthDesensitized(...)` 已实现但零调用。本次接线：

```java
// DPOConfig 新增
private final double ldAlpha;   // 默认 0.0

// DPOTrainer 计算 log-prob 时
if (config.ldAlpha() > 0) {
    logps = PreferenceKernel.lengthDesensitized(logps, promptMask, config.ldAlpha());
}
```

语义：**对 prompt 部分的 token 降权**（乘以 $1-\alpha$ 或类似），因为 prompt 在 chosen/rejected 之间是共享的，它的 log-prob 差异不携带偏好信号，却会稀释 margin。

### 5.6 接线 DFT / EAFT / ASFT 到 SFT

**`SFTConfig` 新增**：
```java
private final String lossType;       // 已有，需工厂接线
private final double eaftAlpha;       // 新增，默认 1.0
private final double asftAlpha;       // 新增，默认 0.1
private final boolean useAsftLoss;    // 新增（asft 需要参考模型）
```

**`TrainerFactory.sftConfig()` 必须设置**：
```java
.lossType(resolveSftLossType(f))     // nll | dft | eaft | asft
.eaftAlpha(f.eaftAlpha())
.asftAlpha(f.asftAlpha())
.useAsftLoss(f.useAsftLoss())
```

### 5.7 LF-1 验收标准

| 项 | 标准 |
|---|---|
| EAFT 数值对齐 | 与手写 PyTorch 等价表达式 `maxAbsDiff < 1e-5`（至少 3 组随机输入） |
| EAFT 熵归一化 | 权重之和精确为 1；全均匀分布时权重均匀 |
| EAFT 语义 | 构造"已学会的简单 token" + "困惑的难 token"，验证权重**确实**偏向简单 token |
| ASFT 数值对齐 | 与手写 DFT + KL 表达式 `maxAbsDiff < 1e-5` |
| ASFT 退化行为 | `alpha=0` 时与 DFT **逐位相等** |
| MPO 数值对齐 | 单目标时与 DPO 相等；双目标时等于两者之和 |
| SimPO 数值对齐 | 与手写等价表达式 `maxAbsDiff < 1e-5` |
| SimPO 长度归一化 | 验证用响应长度而非全序列长度 |
| LD-DPO | `ldAlpha=0` 时与 DPO 相等；`ldAlpha>0` 时 prompt token 权重被降权 |
| 工厂接线 | `use_dft_loss: true` → SFT 实际走 `dftLoss`（用 spy 断言） |

---

## 6. LF-2：阶段完备性

### 6.1 KTO —— 修掉静默退化

**问题**：`TrainerFactory.java:88-94` 声称 `KTOTrainer` 不在 classpath，实际它**就在** `trl/trainer/KTOTrainer.java:55`。

**修复**：
```java
case KTO -> {
    yield new KTOTrainer(module, forward, optimizer, ktoConfig(args, steps));
}
```
并把 `KtoConfig` 的 `chosenWeight` / `rejectedWeight` 从 `FinetuningArgs.ktoChosenWeight` / `ktoRejectedWeight` 真正接上（上游 `CustomKTOTrainer` 的 `desirable_weight` / `undesirable_weight`）。

**新增测试**：`KtoStageUsesKtoTrainerTest` —— 断言 `TrainerFactory.create(..., stage=KTO)` 返回的是 `KTOTrainer` 而非 `SFTTrainer`，且 `chosenWeight`/`rejectedWeight` 已写入配置。

### 6.2 RM —— 接入价值头与奖励模型

**问题**：`TrainerFactory.java:86` 传 `rewardForward=null`，`RewardTrainer` 在缺预计算奖励时抛异常。

**修复路径（三选一，按可用性降级）**：
1. **有 `reward_model` 路径** → 加载奖励模型，提供 `RewardForward`
2. **无奖励模型但有 `ValueHead`** → 用 `model/ValueHead.java`（已存在，110 行）挂在基座模型上，产出标量奖励
3. **都无** → **启动期报错**（不是运行期崩溃）

`RmTrainerBridge.createWithValueHead`（已存在）应被 `TrainerFactory` 真正调用。

### 6.3 PPO —— 接入 value model / reward model

**问题**：`TrainerFactory.java:87` 不提供 value model / reward model。

**修复**：
- `reward_model` 路径 → `RewardForward`
- value model → `ValueHead` 或独立模型
- rollout 生成器 → 复用 `llm/vllm/` 的 `CausalLM` 生成能力
- **都无** → 启动期报错

### 6.4 GRPO —— 接入奖励函数

**问题**：`GRPOTrainer.java:163` 强制要求批次含 `rewards`，工厂不提供。

**修复**：接入 `llm/rlhf/` 的奖励体系：
- `RewardSuite`（4 个里程碑成果）作为默认奖励来源
- 或 `reward_model` 路径
- 或 `Verifier` 族（数学答案 / 代码测试 / 精确匹配）
- **都无** → 启动期报错

**同时接线 `PolicyKernel` 的 DAPO 特性**：`clip-higher` / 动态采样 / token-level 归一化 / Dr.GRPO / k3 KL —— 工厂目前只能配标准 GRPO。

### 6.5 DPO —— 接入参考模型

**问题**：`DpoTrainerBridge.createWithReference` 零调用者。

**修复**：
```java
// TrainerFactory
case DPO -> {
    DPOConfig cfg = dpoConfig(args, steps);
    if (cfg.requiresReferenceModel()) {
        // 1. 显式 ref_model 路径 → 加载
        // 2. LoRA + 无 ref_model → 基座模型作参考（上游行为）
        // 3. 全参 + 无 ref_model → 启动期报错（IPO/SimPO/KTO-pair 必须有参考）
        Module ref = resolveReferenceModel(args, loaded);
        yield new DPOTrainer(policy, policyFwd, ref, refFwd, opt, cfg);
    }
    yield new DPOTrainer(policy, policyFwd, opt, cfg);
}
```

**LoRA + 无参考模型**的处理：上游行为是 `ref_model = None`，TRL 用"禁用 adapter"的前向来算参考 log-prob。本移植需实现 `PeftModel.withDisabledAdapters()` 等价路径。

### 6.6 删除 Bridge 死代码

8 个 `*Bridge.java` 全部删除，`TrainerFactory` 内部提供静态方法。

### 6.7 LF-2 验收标准

| 项 | 标准 |
|---|---|
| KTO | `TrainerFactory.create(stage=KTO)` 返回 `KTOTrainer` 实例 |
| RM | 有 `reward_model` 或 `ValueHead` 时能构造出可运行的 trainer |
| PPO | 同上 |
| GRPO | 同上，且 `PolicyKernel` 的 DAPO 参数可配 |
| DPO | `pref_loss=ipo` + 全参 + 无 `ref_model` → **启动期**报错（不是运行期） |
| 死代码 | `grep -rn "Bridge" llamafactory/` 只剩注释 |
| 阶段全覆盖 | 8 个 stage 各有一个端到端冒烟测试（tiny 模型，10 步） |

---

## 7. LF-3：PEFT 工厂接线

### 7.1 问题

`model/Tuner.java:48-72` 的 `buildLoraConfig` **永远返回 `LoraConfig`**，与 `FinetuningType` 无关。后果：

- `use_oft: true` → 只是日志里多打一个字符串（`Tuner.java:105`），**实际仍是 LoRA**
- `FinetuningType.IA3` / `PROMPT` / `PREFIX` → 全部被当成 LoRA
- `use_dora` → 从不传给 PEFT 层
- `pissa_init` / `pissa_iter` / `loftq_bits` → 从不生效

### 7.2 修复：真正的变体分派

**上游 `finetuning_type` 语义（v0.9.5）**：

| 值 | 语义 | 本仓库对应 |
|---|---|---|
| `lora` | LoRA | `peft/tuners/lora/` |
| `qlora` | 4bit 量化 + LoRA | `llm/quantization/` |
| `oft` | **正交微调**（v0.9.4 新增） | `peft/tuners/oft/OftLinear.java:27`、`OftLayer.java:27` |
| `full` | 全参数 | — |
| `freeze` | 冻结部分层 | `model/FreezeTuner.java` |
| `ia3` | IA3 缩放向量 | `peft/tuners/ia3/`（若存在） |
| `prompt` / `prefix` | 提示/前缀微调 | `peft/tuners/prompt/`、`prefix/` |

**目标实现**：
```java
// model/Tuner.java
public static PeftConfig buildAdapterConfig(FactoryArgs args, LoadedModel loaded) {
    switch (args.finetuning().finetuningType()) {
        case FULL:  return null;   // 全参，不需要 adapter
        case FREEZE: return null;  // 走 FreezeTuner
        case LORA:
        case QLORA: {
            LoraConfig cfg = buildLoraConfig(...);
            cfg.useRslora(f.useRslora());
            cfg.useDora(f.useDora());
            cfg.pissaInit(f.pissaInit());
            cfg.pissaIterations(f.pissaIter());
            cfg.loftqBits(f.loftqBits());
            cfg.loraplusLrRatio(f.loraplusLrRatio());
            return cfg;
        }
        case OFT:  return buildOftConfig(...);   // ← 新增
        case IA3:  return buildIa3Config(...);   // ← 新增
        case PROMPT: return buildPromptConfig(...);
        case PREFIX: return buildPrefixConfig(...);
    }
}
```

### 7.3 OFT 参数对齐上游

上游 `OFTArguments`：

| 字段 | 语义 | 默认 |
|---|---|---|
| `oft_rank` | OFT 秩 | 16 |
| `oft_block_size` | 块大小（正交化的分组粒度） | — |
| `oft_target` | 目标模块 | `all-linear` |
| `module_dropout` | 模块 dropout | 0.0 |

`FinetuningArgs` 新增这 4 个字段。

### 7.4 其余只写字段的接线

| 字段 | 接线位置 |
|---|---|
| `useGalore` + 4 个参数 | 需要实现 GaLore 优化器（或明确报"未支持"而非静默） |
| `useApollo` + 3 个 | 同上 |
| `useBadam` + 4 个 | 同上 |
| `useMuon` | `TrainerFactory.buildOptimizer` 新增 Muon 分支 |
| `useAdamMini` | 新增 Adam-mini 优化器分支 |
| `useLlamaPro` | 需要 llama-pro 适配器扩展 |
| `useMixtureOfDepths` | MoD 训练循环（每层 dropout 概率调度） |
| `pureBf16` | `TrainingArgs` → 无 optimizer state 的纯 bf16 路径 |
| `prefFtx` | `DPOConfig.sftWeight`（已存在字段，未接线） |
| `ktoChosenWeight` / `ktoRejectedWeight` | `KTOConfig` |
| `simpoGamma` | SimPO 损失 |
| `ppoScoreNorm` / `ppoWhitenRewards` | `PPOConfig` |
| `createNewAdapter` | LoRA 初始化：新建随机 adapter 而非从基座权重切分 |
| `loftqBits` | `LoraConfig` |
| `pissaInit` / `pissaIter` | `LoraConfig` |

> **原则**：无法在本仓库实现的（如 GaLore 的低秩投影优化器），**在 `validate()` 阶段明确报"该特性在 Java 移植版未实现"**，而不是接受配置后不生效。**明确的"不支持"远好过沉默的"无效"。**

### 7.5 LF-3 验收标准

| 项 | 标准 |
|---|---|
| OFT | `finetuning_type: oft` → 构造出 `OftLinear` 适配器，`oft_rank` / `oft_block_size` 生效 |
| 类型分派 | 7 种 `finetuning_type` 各有一个断言"构造出预期类型"的测试 |
| 只写字段 | 全部 30 个字段要么有消费者，要么在 `validate()` 中报"未实现" |
| 能力表 | `FactoryArgs.validate()` 对每个"声明支持但未接线"的组合抛异常 |
| PiSSA | `pissa_init: true` → 权重初始化走真 SVD（对照 `peft/tuners/lora/LoraInitVariants.java`） |

---

## 8. LF-4：数据管线工业化

### 8.1 装箱：删除贪心版，委托 BFD

**动作**：
1. `llamafactory/data/packing/SequencePacker.java` → `@Deprecated` 薄转发到 `trl/data/SequencePacker`
2. `DatasetBuilder` 使用 `trl/data/SequencePacker` 的 `bfd` / `wrapped` / `first_fit`
3. **启用跨文档注意力隔离**：`trl/data/SequencePacker` 已输出 `documentBoundaries()` / `documentEnds()`，据此构造**块对角 attention mask** 或 **position_ids 重置**——当前 `llamafactory/data/packing/SequencePacker.java:125` 输出全 1 的 mask，等于让模型看到相邻文档的上下文

**收益**（实测数据来自 M6 里程碑）：
- BFD vs 贪心：5 文档 3 桶（理论下界 3），贪心可能用 4 桶
- 装箱后 padding 浪费从 49.2% → 3.7%（配合长度分组）

### 8.2 长度分组：启用

**动作**：
- `DataArgs` 新增 `groupByLength`（bool）与 `lengthGroupedStrategy`（`length_grouped` / `sortish` / `none`）
- `TrainerFactory.sftConfig()` 把 `.groupByLength(false)` 改成读取真实配置
- `DatasetBuilder` 用 `trl/data/LengthGroupedSampler` 组织 batch

### 8.3 assistant-only 掩码与多轮

**动作**：
- `DataArgs.maskHistory`（当前只写不读）→ 实现"只对最后一轮 assistant 计算损失"
- 接入 `trl/data/DataCollatorForChatAssistant.java:48`
- `DataCollatorForCompletionOnlyLM` 接入（response template 定位）
- `SimpleTokenizer.encodeSupervised` 的 prompt 掩码逻辑**移交**给 collator，避免两处各算一遍

**关键正确性要求**（呼应 M6 缺陷 #15）：
掩码必须**只覆盖 prompt 之后的目标回复 token**，且 prompt 与 response **分别编码**（防止 BPE 跨界合并导致 chosen/rejected 的 prompt token 不一致）。

### 8.4 真实数据加载

**问题**：`DatasetBuilder.buildFeatures` 只接受内存里的 `List<Map<String,Object>>`；`TrainWorkflow.java:142-148` 兜底用 `demoRowsFor(stage)` 的 **2–4 行硬编码数据**。

**动作**：
- 实现磁盘数据集加载（JSON / JSONL / Arrow）
- 接入 `llm/data/pretrain/DocumentDeduplicator`（MinHash+LSH 去重）
- 接入 `llm/data/pretrain/DataMixer`（温度加权采样配比）
- `DataArgs.mixStrategy` / `interleaveProbs` 真正生效（上游 #10112 `all_exhausted_without_replacement`）
- `preprocessingNumWorkers` 真正并发

### 8.5 真实分词器

**问题**：默认走字节级 `SimpleTokenizer`；`LlamaFactoryConfig.selectTokenizer` 造出的 `FastTokenizer` **无人消费**。

**动作**：
- `DatasetBuilder` 优先使用 `FastTokenizer`（从模型目录加载真实词表）
- `SimpleTokenizer` 降级为"无词表时的兜底"，并在启动日志明确警告
- `FastTokenizer` 的 `encode` 需正确处理 special token 与 ChatML 模板边界

### 8.6 多模态

**动作**：
- `DataArgs.imageMaxPixels` / `videoMaxPixels` / `videoFps` / `videoMaxFrames` 真正生效（当前 `DatasetBuilder.java:239` 硬编码 `(3, 224, 224)`）
- `mediaDir` 用于多模态数据目录
- `MultimodalCollator` 支持视频帧采样

### 8.7 LF-4 验收标准

| 项 | 标准 |
|---|---|
| BFD | 装箱结果桶数 == 理论下界；与 `trl/data/SequencePacker` 逐位一致 |
| 注意力隔离 | 打包后的 `attention_mask` / position_ids 反映文档边界（跨文档 token 不互相可见） |
| 长度分组 | padding 浪费 < 10%（对比现状 ~49%） |
| assistant 掩码 | 多轮对话下，只有最后一轮 assistant 的 token 有非 `-100` label |
| 真实分词 | 默认路径使用 `FastTokenizer`；启动日志显示词表来源 |
| 去重 | 重复文档被 `DocumentDeduplicator` 剔除（MinHash 阈值可配） |
| 配比 | `DataMixer` 实测配比与目标配比误差 < 1% |
| 数据集加载 | 从磁盘 JSONL 加载 ≥ 1000 行，端到端跑通 |

---

## 9. LF-5：配置面重建

### 9.1 能力表机制

新增 `hparams/FactoryCapability.java`：

```java
public enum FactoryCapability {
    REFERENCE_MODEL("参考模型"),
    REWARD_MODEL("奖励模型"),
    VALUE_MODEL("价值模型"),
    REWARD_FUNCTION("奖励函数"),
    BFD_PACKING("BFD 装箱"),
    LENGTH_GROUPING("长度分组"),
    ASSISTANT_MASKING("assistant 掩码"),
    DFT_LOSS("DFT 损失"),
    EAFT_LOSS("EAFT 损失"),
    ASFT_LOSS("ASFT 损失（需参考模型）"),
    MPO_LOSS("MPO 损失"),
    SIMPO_LOSS("SimPO 损失"),
    LD_DPO("LD-DPO"),
    OFT_ADAPTER("OFT 适配器"),
    GA_LORE("GaLore"),
    APOLLO("APOLLO"),
    BADAM("BAdam"),
    MUON("Muon"),
    ADAM_MINI("Adam-mini"),
    LLAMA_PRO("LLaMA-Pro"),
    MIXTURE_OF_DEPTHS("MoD"),
    PURE_BF16("纯 bf16"),
    FP8_TRAINING("FP8 训练"),
    RAY_LAUNCH("Ray 启动"),
    FSDP2("FSDP2"),
    DEEPSPEED("DeepSpeed"),
    MCORE("Megatron-LM"),
    KTRANSFORMERS("KTransformers"),
    INTERLEAVE_DATASETS("数据集交错"),
    ;
}
```

### 9.2 校验流程

```
FactoryArgs.validate()
  ├─ 收集每个配置字段声明的 Capability
  ├─ 收集 trainer / 数据管线 / 后端实际提供的 Capability
  ├─ 差集 = 用户请求了但系统不提供的能力
  └─ 差集非空 → 抛 UnsupportedFeatureException，列出：
       · 缺失的能力名
       · 触发它的配置项
       · 可行的替代方案（例如 "use_galore 在 Java 移植版未实现，
         请改用 use_rslora 或降低显存需求"）
```

### 9.3 新增的上游对齐字段

**`FinetuningArgs`**：
`useDftLoss`、`useEaftLoss`、`eaftAlpha`、`useAsftLoss`、`asftAlpha`、`ldAlpha`、`prefMpoBetas`、
`oftRank`、`oftBlockSize`、`oftTarget`、`moduleDropout`、
`prefBcoWeight`、`ppoTarget`、`refModelQuantizationBit`、`rewardModelQuantizationBit`、
`pissaConvert`、`loraplusLrEmbedding`、
`galoreProjType`、`galoreLayerwise`、`apolloTarget`、`apolloProj`、`apolloProjType`、`apolloScaleType`、`apolloLayerwise`、`apolloScaleFront`、
`badamStartBlock`、`badamMaskMode`、`badamVerbose`、
`freezeVisionTower`、`freezeMultiModalProjector`、`freezeLanguageModel`、
`computeAccuracy`、`disableShuffling`、`earlyStoppingSteps`、`includeEffectiveTokensPerSecond`

**`TrainingArgs`**：
`fp8`、`fp8Backend`、`fp8EnableFsdpFloat8AllGather`、
`rayNumWorkers`、`rayInitKwargs`、`masterAddr`、`masterPort`、
`enableTorchProfiler` + 8 个 profiler 字段、
`adamBeta1`、`adamBeta2`

**`DataArgs`**：
`preprocessingBatchSize`、`evalNumBeams`、`valSize`、`enableThinking`、`preserveThinking`、`dataSharedFileSystem`

**`ModelArgs`**：
`trustRemoteCode`（已有字段，需真正消费）、`useUnslothGc`、`ligerKernelSize`、`quantizationDataset`

### 9.4 LF-5 验收标准

| 项 | 标准 |
|---|---|
| 能力表 | 覆盖 ≥ 30 个能力 |
| 静默失效归零 | `grep` 全仓库，"声明支持但无消费者"的配置字段数 == 0 |
| 错误信息 | 每次不匹配都给出：缺什么能力 / 哪个配置触发 / 替代方案 |
| 配置往返 | YAML → `FactoryArgs` → YAML 语义等价（往返测试） |
| 上游 YAML 兼容 | 上游 v0.9.5 的官方示例 YAML（≥ 5 份）能被本移植解析且不报"未实现"（除显式不支持项） |

---

## 10. LF-6：分布式与混合精度

### 10.1 `ParallelLauncher` 从"出计划"到"出引擎"

**问题**：`train/ParallelLauncher.java`（135 行）只**决定** SINGLE/DDP/FSDP/DEEPSPEED 后端计划，**不启动任何引擎**。

**动作**：
- SINGLE → 直接跑（已可用）
- DDP → 复用 `llm/training/distributed/` 的实现
- FSDP → 接入 `ZeROStage1/2/3` 或 FSDP2
- DEEPSPEED → `TrainingArgs.deepspeed` 的配置路径真正被解析
- **都不支持** → 启动期报错

### 10.2 Ray 启动

上游 v0.9.5 新增 `use_ray` / `ray_run_name` / `ray_resources_per_process` / `ray_num_gpus`。

**动作**：Java 侧通过 `ray` 的 JVM API（若有）或等价的进程编排器实现；至少支持**外部 Ray 启动 + 本移植作为 worker** 的模式（读 `RAY_*` 环境变量）。

### 10.3 混合精度

| 项 | 状态 |
|---|---|
| fp16 | ✅ `TrainingArgs.fp16` → config |
| bf16 | ✅ `TrainingArgs.bf16` → config |
| `pure_bf16` | ❌ 只写字段 → 需实现"无 optimizer state 的纯 bf16"路径 |
| **FP8 训练** | ❌ 完全没有 → 需接入 `fp8` / `fp8_backend`（上游 v0.9.5 支持 Transformer Engine 后端） |
| `mixedPrecision` | ❌ `ModelArgs` 只写字段 |

### 10.4 分布式检查点

`train/CheckpointManager.java`（307 行）已有 `checkpoint-{step}/` 布局、`trainer_state.json`、`latest` 指针、断点续训扫描、pruning。

**缺口**：分布式下的**全局一致**检查点（各 rank 的 RNG 状态、shard 边界）。可复用 `llm/trainer/checkpoint/TrainingStateSnapshot.java`。

### 10.5 LF-6 验收标准

| 项 | 标准 |
|---|---|
| 后端选择 | SINGLE/DDP/FSDP 至少 2 个可实际启动（非仅出计划） |
| 不支持后端 | 启动期报错并列出可用后端 |
| FP8 | `fp8: true` 在支持的硬件上启用；不支持时明确报错 |
| 纯 bf16 | optimizer state 为空，显存占用显著低于混合精度（实测报告） |
| 检查点 | 分布式下续训后 loss 曲线与不中断一致（`maxAbsDiff < 1e-6`） |

---

## 11. LF-7：评测体系重建

### 11.1 问题

`eval/EvalRunner.java` 与 `eval/MmluLikeHarness.java` 的问题（**最严重的一个**）：

1. **模型被硬编码**：`EvalRunner.java:58-64` 硬编码 `modelNameOrPath("tiny-gpt2")`，`EvaluationArgs` 没有模型字段
2. **4 道硬编码题**：`MmluLikeHarness.java:59-79`
3. **只生成 4 个 token**：`EvalRunner.java:91-96` 的 `causal.generate(promptIds, 4, ...)`
4. **n-shot 无效**：few-shot 示例就是那 4 道题（`MmluLikeHarness.java:83-99`）
5. **⚠️ 生成失败静默回退到"按选项字符串长度猜"**：`MmluLikeHarness.java:139-155`
   ```java
   // use length-argmax among choices for a non-constant baseline
   int len = item.choices[i] == null ? 0 : item.choices[i].length();
   if (len > bestLen) { bestLen = len; best = i; }
   ```
   **模型完全没跑也能报出非零准确率。**
6. `batchSize` 从不使用；`downloadMode` 从不读取

### 11.2 修复

**动作**：
1. **删除长度启发式回退**。生成失败 → 该题记为**错误**并计入总数，同时在报告中单列"生成失败数"。**绝不**用启发式猜答案。
2. **接入仓库已有的评测资产**：
   - `llm/evaluation/metrics/PassAtK.java` — 无偏 pass@k 估计
   - `llm/evaluation/benchmarks/CapabilityBenchmark.java` — 逐能力与最差能力评估
   - `llm/evaluation/regression/RegressionGuardrail.java` — 回归门禁（含奖励-能力背离检测）
3. **真实任务加载**：从 JSONL / HF 格式读取 MMLU / GSM8K / HumanEval 风格任务
4. **`EvaluationArgs` 新增模型字段**，不再硬编码
5. **真正的 few-shot**：从任务自身取示例（或从指定的 dev 集取）
6. **批量生成**：按 `batchSize` 批量，而不是逐题
7. **`nShot` 真正生效**
8. **`downloadMode` 要么实现下载，要么在 validate 中报不支持**

### 11.3 评测维度

| 维度 | 指标 |
|---|---|
| 单选任务准确率 | accuracy + 95% 置信区间（Wilson） |
| 生成任务 | exact match / pass@k（无偏估计） |
| 逐能力 | `CapabilityBenchmark` 的 per-capability + worst-capability |
| 奖励-能力一致性 | `RegressionGuardrail` 的背离检测（防止"奖励涨了但能力没涨"） |
| 稳定性 | 多次运行的方差 |

### 11.4 LF-7 验收标准

| 项 | 标准 |
|---|---|
| 无启发式回退 | 删除 `heuristicChoice`；生成失败计为错误 |
| 真实模型 | `EvaluationArgs` 可指定模型路径，默认用当前训练的模型 |
| 真实任务 | 加载 ≥ 100 题的任务集，准确率有 Wilson 置信区间 |
| few-shot | `nShot=5` 时 prompt 确实含 5 个示例 |
| 批量 | `batchSize` 生效 |
| 门禁 | `RegressionGuardrail` 能阻断"能力下降 > 5%"的合并 |
| 背离检测 | 构造"奖励涨但能力不涨"的场景，护栏成功报警 |

---

## 12. LF-8：推理服务与可观测性

### 12.1 导出：写出真实权重

**问题**：`export/ModelExporter.java:95` 注释 *"Attach host saver or use safetensors dump of CausalLM state"*，实际只写 `pytorch_model_marker.json` + `export_report.json` + `factory_args.json`，**不写权重**。

**动作**：实现真实的 safetensors 写出（仓库已有 `llm/transformers/` 的 safetensors 读写能力）。

### 12.2 OpenAI 兼容服务

`api/OpenAiServer.java`（294 行）已可用。**缺口**：
- `ApiAuth` 支持 Bearer / `X-Api-Key`，但**没有速率限制**、**没有请求体大小限制**
- 无 `/v1/embeddings`
- 无 `tools` / `function_calling` 的完整支持（`data/template/ToolUtils.java` 是死代码）

**动作**：补齐限流、请求体上限、embeddings 端点、tool calling。

### 12.3 WebUI

`webui/LlamaBoard.java`（508 行）已可用。**缺口**：与 `llm/vllm/` 的并发压测面板未整合。

### 12.4 可观测性

`extras/monitor/` 已有 4 种后端。**缺口**：
- `TrainingArgs.plotLoss` / `projectName` / `includeNumInputTokensSeen` / `pushToHub` 是只写字段
- 无 tokens/s、显存占用的实时面板

### 12.5 LF-8 验收标准

| 项 | 标准 |
|---|---|
| 导出 | 导出后加载回来，权重逐位相等（`maxAbsDiff < 1e-6`） |
| 限流 | 超限请求返回 429 |
| 体量限制 | 超大请求体返回 413 |
| 监控 | tokens/s 与显存实时上报到 monitor |
| `plotLoss` 等 | 全部只写字段接线或报错 |

---

## 13. 实施路线图

| 里程碑 | 周期 | 交付物 | 验收标准 |
|---|---|---|---|
| **LF-0 能力表与校验** | W1 | ✅ `FactoryCapability`、`CapabilityRequirements`、`UnsupportedFeatureException`、`FactoryArgs.validate()` 改造 | ✅ **98/98 通过**；17 个静默失效键改为致命错误；约 50 个死键改为启动期告警 |
| **LF-1 损失层** | W1–W2 | `SftKernel.eaftLoss/asftLoss`、`PreferenceKernel.mpoLoss/simpo/kto_pair`、LD-DPO 接线 | 全部数值对齐 `maxAbsDiff < 1e-5` |
| **LF-2 阶段完备** | W2 | KTO/RM/PPO/GRPO/DPO 修复、删除 Bridge | 8 stage 端到端冒烟全绿 |
| **LF-3 PEFT 工厂** | W2–W3 | `Tuner` 变体分派、OFT、只写字段接线 | 7 种 `finetuning_type` 各自正确 |
| **LF-4 数据管线** | W3 | BFD 装箱、长度分组、assistant 掩码、真实分词、真实数据加载 | padding 浪费 < 10%；多轮掩码正确 |
| **LF-5 配置面** | W3–W4 | 上游字段对齐、配置往返、错误信息 | 上游示例 YAML ≥ 5 份可解析 |
| **LF-6 分布式** | W4–W5 | 后端引擎、FP8、纯 bf16、分布式检查点 | ≥ 2 个后端可实际启动 |
| **LF-7 评测** | W4–W5 | 真实基准、删除启发式、接入 `llm/evaluation` | 准确率有 CI；护栏能阻断回归 |
| **LF-8 服务** | W5 | 真实导出、限流、embeddings、tool calling | 导出权重逐位一致 |

### 13.1 优先级（若资源受限）

```
LF-0（能力表）  ← 必须最先做：它会让所有后续缺陷自动暴露
  ↓
LF-2（KTO 静默退化 = 数据完整性事故）
  ↓
LF-1（损失层）
  ↓
LF-4（数据管线）
  ↓
LF-7（评测）
  ↓
LF-3（PEFT） → LF-5（配置） → LF-6（分布式） → LF-8（服务）
```

### 13.2 每阶段都必须完成的四件事

1. **数值对齐测试**（与手写 PyTorch 等价表达式逐元素对比）
2. **端到端冒烟测试**（tiny 模型，10 步，能跑完）
3. **静默失效扫描**（`grep` 该阶段涉及的配置字段，确认都有消费者或已被 validate 拒绝）
4. **文档同步**（本文件 + `LLM_TRAINING_ENTERPRISE_UPGRADE.md` 的实施状态表）

---

## 14. 压测方案与验收标准

### 14.1 正确性压测

| 压测项 | 规模 | 通过标准 |
|---|---|---|
| 损失数值对齐 | 全部 kernel × 5 组随机输入 | `maxAbsDiff < 1e-5` |
| 阶段冒烟 | 8 个 stage × tiny 模型 × 10 步 | 全部完成，无异常 |
| 配置往返 | 100 组随机配置 | YAML → 对象 → YAML 语义等价 |
| 能力表完备性 | 全部配置字段 | 无"声明支持但未接线" |
| 装箱最优性 | 200 组随机长度 | 桶数 == 理论下界（BFD） |
| 掩码正确性 | 50 组多轮对话 | 只有最后一轮 assistant 有非 `-100` label |
| 导出一致性 | 3 个模型 | 权重 `maxAbsDiff < 1e-6` |
| 评测无偏性 | 已知答案的合成任务 | 准确率与真值一致（`±1e-9`） |

### 14.2 性能压测

| 场景 | 指标 | 目标 |
|---|---|---|
| 数据集加载 | rows/s | ≥ 50,000 |
| BFD 装箱 | windows/s | ≥ 10,000 |
| 长度分组 | samples/s | ≥ 1,000,000 |
| EAFT/ASFT 前向 | ms/step (batch=8, seq=2048) | 相对 NLL 开销 < 25% |
| 评测生成 | items/s | ≥ 基线 × 1.5（批量后） |

### 14.3 稳定性压测

- 8 个 stage 连续 100 步无 NaN/Inf
- BFD 装箱在 10,000 组随机长度下无异常（含超长文档、单文档超窗口）
- 能力表校验在 1,000 组非法配置下全部**抛异常**而非放行
- 评测在生成失败 100% 的情况下准确率**必须为 0**（验证启发式回退已删除）

### 14.4 回归护栏

- 每次提交：编译通过 + 全部单元测试 + 对齐测试 + 8 stage 冒烟
- 关键基准分数下降 > 5% → 阻断合并
- **新增护栏**：任何 `FinetuningArgs` / `DataArgs` / `TrainingArgs` / `ModelArgs` 字段若无消费者且未被 `validate()` 拒绝 → **构建失败**

---

## 15. 风险登记册

| ID | 风险 | 等级 | 缓解 |
|---|---|---|---|
| LF-R1 | 删除 Bridge 死代码破坏外部调用方 | 中 | 保留 `@Deprecated` 薄转发一个版本 |
| LF-R2 | 能力表过严导致合法配置被拒 | 中 | 能力表以"用户显式请求"为准；只在**用户请求了**不支持的能力时报错 |
| LF-R3 | 上游 YAML 兼容性无法全覆盖 | 中 | 维护一份"已知不兼容项"白名单，并在报错中列出 |
| LF-R4 | EAFT/ASFT 数学实现错误 | 高 | 逐元素对齐手写 PyTorch 等价表达式；熵的单位与归一化单独测试 |
| LF-R5 | BFD 装箱替换后 attention 隔离引入新 bug | 高 | 与旧实现逐位对比；边界（单文档超窗口）专项测试 |
| LF-R6 | OFT 接线后与 LoRA 行为混淆 | 中 | 类型分派单元测试覆盖 7 种 `finetuning_type` |
| LF-R7 | FP8 在当前硬件不可用 | 中 | 探测硬件能力，不支持时明确报错 |
| LF-R8 | 分布式检查点一致性 | 高 | 续训一致性测试作为强制门禁（`maxAbsDiff < 1e-6`） |
| LF-R9 | 评测改造后历史分数不可比 | 中 | 保留旧 harness 作为 `LegacyEvalHarness`，标注"已废弃" |
| LF-R10 | 范围蔓延（8 个里程碑做不完） | 高 | 严格按 13.1 优先级；LF-6/LF-8 可裁剪 |

**回滚策略**：每个里程碑独立提交；新算法以**新增**方式落地（不动既有路径）；能力表改造是唯一可能影响既有配置的改动，通过白名单控制爆炸半径。

---

## 16. 附录：文件清单与 API 契约

### 16.1 新增文件清单

**LF-0 配置与能力**
```
llamafactory/hparams/FactoryCapability.java       — 能力枚举
llamafactory/hparams/UnsupportedFeatureException.java — 带诊断信息的异常
llamafactory/hparams/ConfigRoundTripTest.java     — YAML 往返测试
```

**LF-1 损失**
```
llamafactory/loss/EaftKernel.java                 — EAFT 损失
llamafactory/loss/AsftKernel.java                 — ASFT 损失
llamafactory/loss/MpoKernel.java                  — MPO 损失
llamafactory/loss/SimpoKernel.java                — SimPO 损失
llamafactory/loss/LdDpoKernel.java                — LD-DPO
llamafactory/loss/LossKernelAlignmentTest.java    — 全部数值对齐
```

**LF-2 阶段**
```
llamafactory/train/StageRouter.java               — 声明式阶段表
llamafactory/train/StageSpec.java                 — 阶段规格
llamafactory/train/StageSmokeTest.java            — 8 阶段冒烟
```

**LF-3 PEFT**
```
llamafactory/model/OftConfigBuilder.java         — OFT 配置
llamafactory/model/AdapterDispatcher.java         — 变体分派
```

**LF-4 数据**
```
llamafactory/data/DatasetLoader.java              — 磁盘/Hub 数据集加载
llamafactory/data/DedupPipeline.java              — 接入 DocumentDeduplicator
llamafactory/data/MixPipeline.java                — 接入 DataMixer
llamafactory/data/AttentionIsolationBuilder.java  — 跨文档注意力隔离
llamafactory/data/DataPipelineAlignmentTest.java  — 管线对齐
```

**LF-7 评测**
```
llamafactory/eval/TaskSetLoader.java              — 真实任务集
llamafactory/eval/BatchedGenerator.java           — 批量生成
llamafactory/eval/WilsonInterval.java             — 置信区间
llamafactory/eval/EvaluationUpgradeTest.java      — 评测升级
```

**LF-8 服务**
```
llamafactory/api/RateLimiter.java                 — 限流
llamafactory/export/SafetensorsWriter.java        — 真实权重写出
```

### 16.2 API 契约

```java
// 能力枚举
public enum FactoryCapability {
    REFERENCE_MODEL, REWARD_MODEL, VALUE_MODEL, REWARD_FUNCTION,
    BFD_PACKING, LENGTH_GROUPING, ASSISTANT_MASKING,
    DFT_LOSS, EAFT_LOSS, ASFT_LOSS, MPO_LOSS, SIMPO_LOSS, LD_DPO,
    OFT_ADAPTER, GA_LORE, APOLLO, BADAM, MUON, ADAM_MINI,
    LLAMA_PRO, MIXTURE_OF_DEPTHS, PURE_BF16, FP8_TRAINING,
    RAY_LAUNCH, FSDP2, DEEPSPEED, MCORE, KTRANSFORMERS,
    INTERLEAVE_DATASETS;
}

// 带诊断的异常
public final class UnsupportedFeatureException extends RuntimeException {
    public UnsupportedFeatureException(
            FactoryCapability capability,
            String triggeringConfigKey,
            String remediation) { ... }
}

// 阶段规格
public final class StageSpec {
    private final Class<? extends BaseTrainer> trainerClass;
    private final BiFunction<FactoryArgs, Integer, TrainerConfig> configBuilder;
    private final Set<FactoryCapability> requiredCapabilities;
    private final BiFunction<FactoryArgs, LoadedModel, Object[]> extrasResolver;
}

// EAFT 损失
public static Tensor eaftLoss(Tensor logits, Tensor labels, Tensor weights,
                              double alpha, long ignoreIndex);

// ASFT 损失
public static Tensor asftLoss(Tensor logits, Tensor refLogits, Tensor labels,
                              Tensor weights, double alpha, double klAlpha,
                              long ignoreIndex);

// MPO 损失
public static Tensor mpoLoss(Tensor rewardsPerObjective, double[] betas);
```

### 16.3 验收清单（Definition of Done）

- [ ] 全部上游 `pref_loss` 可用且数值对齐
- [ ] 全部 `stage` 端到端可运行
- [ ] 全部 `finetuning_type` 构造出正确的适配器
- [ ] 零"声明支持但未接线"的配置字段
- [ ] 上游 v0.9.5 官方示例 YAML ≥ 5 份可解析且不报错
- [ ] BFD 装箱达到理论下界；注意力隔离正确
- [ ] 长度分组 padding 浪费 < 10%
- [ ] 评测准确率有置信区间；无启发式回退
- [ ] 导出权重逐位一致
- [ ] ≥ 150 个新测试用例全绿
- [ ] 压测报告含吞吐、显存、稳定性三项
- [ ] 本文档所有公式与代码实现一一对应

---

## 附录 A：关键参考文献

| 主题 | 文献 |
|---|---|
| 上游 v0.9.5 | *LlamaFactory v0.9.5: Qwen3.5/3.6, Gemma 4, Transformers v5* (2026-05-30) |
| 上游 v0.9.4 | *LlamaFactory v0.9.4: Goodbye 2025* (2025-12-31) |
| OFT | *Orthogonal Finetuning for Text-to-Image Diffusion Models* → LLaMA-Factory #8623 |
| EAFT | LLaMA-Factory PR #9720；`trainer_utils.py:767-786` |
| ASFT | LLaMA-Factory `trainer_utils.py:685-716` |
| MPO | LLaMA-Factory PR #8930 |
| LD-DPO | LLaMA-Factory `CustomDPOTrainer` 的 `ld_alpha` |
| DFT | *Dynamic Fine-Tuning* (ICLR 2026) |
| KTransformers | LLaMA-Factory PR #9400 |
| MCoreAdapter | LLaMA-Factory PR #9237 |
| FSDP2 | LLaMA-Factory PR #9773 |
| Ray 启动 | LLaMA-Factory PR #10109 |
| Transformer Engine FP8 | LLaMA-Factory PR #9705 |
| 数据集交错 | LLaMA-Factory PR #10112 |

## 附录 B：本移植与上游的对照总表

| 维度 | 上游 v0.9.5 | 本移植现状 | 目标 |
|---|---|---|---|
| 损失函数 | DFT / EAFT / ASFT + 6 种 pref_loss | DFT 有实现但接不上；EAFT/ASFT 完全没有；4/6 pref_loss 抛异常 | 全部可用且对齐 |
| 训练阶段 | PT/SFT/RM/PPO/DPO/KTO/ORPO/GRPO | 8 个都有构造器，但 RM/PPO/GRPO 不可用，**KTO 静默退化为 SFT** | 8 个全部端到端可跑 |
| 微调方式 | lora/qlora/oft/full/freeze/ia3/prompt/prefix | **全部产出 LoRA** | 各自正确 |
| 数据装箱 | BFD + 4D attention mask | 贪心 + 全 1 mask | BFD + 文档边界隔离 |
| 长度分组 | 支持 | **硬关闭** | 启用，padding 浪费 < 10% |
| 评测 | 真实 MMLU 评测器 | 4 题冒烟 + 长度启发式 | 真实基准 + 置信区间 |
| 导出 | safetensors | 只写 marker | 真实权重 |
| 分布式 | DDP/FSDP/FSDP2/DeepSpeed/MCore/Ray | 只出计划 | ≥ 2 个可实际启动 |
| 混合精度 | fp16/bf16/FP8/纯 bf16 | fp16/bf16 | + FP8 + 纯 bf16 |
| 配置面 | ~200 个字段 | ~30 个只写 | 零静默失效 |

---

*文档版本：v1.0（规划）　最后更新：2026-11-14　对应代码基线：`pytorch` `main` 分支，2026-11-14*


---

## 附录 C：实施进展日志

### LF-0 ✅ 已完成（2026-11-14）

**交付物**：

| 文件 | 行数 | 作用 |
|---|---|---|
| `hparams/FactoryCapability.java` | ~160 | 38 项能力枚举（含 4 项训练器能力 + 1 项 `DEAD_CONFIG_KEY` 伪能力） |
| `hparams/CapabilityRequirements.java` | ~520 | 配置 → 能力需求映射；`implemented()` / `requested()` / `reportDeadKeys()` |
| `hparams/UnsupportedFeatureException.java` | ~190 | 带诊断信息的异常；`Collector` 聚合致命与告警两类不匹配 |
| `hparams/FactoryCapabilityTest.java` | ~350 | **98 项断言** |
| `hparams/FinetuningArgs.java` | +180 | 新增 21 个上游 v0.9.5 字段（DFT/EAFT/ASFT/LD-DPO/MPO/OFT/冻结策略/早停等） |

**核心设计**：

1. **`implemented()` 故意悲观**。仓库里有真 BFD 装箱器、真 OFT 适配器、真 KTO 训练器、真 LoRA+ 优化器，但 llamafactory 层一个都够不到。把它们列为"已实现"会彻底架空能力表的意义——"仓库能做"与"用户能要求"之间的差距，正是要修的那个 bug。

2. **致命 vs 告警二分**：
   - **致命**（改变训练目标）：`use_galore` / `use_muon` / `use_oft` / `use_dora` / `pissa_init` / `finetuning_type=ia3` / `stage=kto` / `pref_loss=mpo` … → 启动即抛异常
   - **告警**（不改变训练目标）：`plot_loss` / `dataloader_num_workers` / `tool_format` / `max_samples` … → 记 WARNING，跑完但告知

3. **死键清单集中化**。约 50 个"解析了但没人读"的键全部列在 `reportDeadKeys()` 一处，删除一个就是一个可见的删除，计数可审计。

4. **聚合报错**。多个不匹配一次性列出（缺什么能力 / 哪个配置触发 / 替代方案），避免"改一个跑一次发现下一个"。

**新增的上游 v0.9.5 字段**（21 个，全部有 `fromMap` 解析 + `toMap` 序列化 + 往返断言）：

```
use_dft_loss       use_eaft_loss      eaft_alpha        use_asft_loss
asft_alpha         ld_alpha           pref_bco_weight   ppo_target
oft_rank           oft_block_size     oft_target        module_dropout
freeze_vision_tower                     freeze_multi_modal_projector
freeze_language_model                   compute_accuracy  disable_shuffling
early_stopping_steps                    include_effective_tokens_per_second
```

**测试结果**：`98 checks, 0 failures` — 全量回归 `494/494`（14 套件）。

### LF-2 ✅ 已完成（2026-11-14）

**交付物**：

| 文件 | 作用 |
|---|---|
| `train/StageRouter.java` | 声明式阶段表：阶段 → 训练器类 + 所需能力 + 资产解析器 |
| `train/StageRouterTest.java` | **41 项断言** |
| `model/ValueHeadModel.java` | 真值头模型：基座 hidden states → 标量 reward / value |
| `model/ModelLoader.java` | 新增 `loadReference()` 与 `LoadedModel.baseModule()` |
| `transformers/CausalLM.java` | 新增 `hiddenStates()` 与 `setAdaptersEnabled()` |
| `trl/trainer/DPOTrainer.java` 等 | 修复"参考模型 == 策略模型"时误冻结策略的缺陷 |
| `trl/trainer/RewardTrainer.java` | 新增 `rewardForward()` 访问器 |
| `train/TrainerFactory.java` | 阶段分发改由 StageRouter 驱动；新增 `ktoConfig()` |
| 删除 | 8 个死代码 `*TrainerBridge.java` |

**修复的关键缺陷**：

| # | 缺陷 | 后果 | 修复 |
|---|---|---|---|
| **23** | KTO 阶段伪造 "KTOTrainer not on classpath" | **训练了 SFT 目标却报告成功** | 改接真 `KTOTrainer`，`pref_beta`/`kto_chosen_weight`/`kto_rejected_weight` 全部接通 |
| **24** | RM 阶段 `rewardForward = null` | 首个 batch 必崩 | 接入真 `ValueHeadModel`（基座 hidden states → 标量） |
| **25** | PPO / GRPO 阶段 `rewardForward = null` | 首个 batch 必崩 | PPO 接真 critic + 独立 reward model；GRPO 接 reward model |
| **26** | DPO / KTO 阶段参考模型恒为 `null` | 参考策略缺失，KL 项恒为 0 | 适配器训练用基座模型做参考；全参训练无参考则**明确拒绝** |
| **27** | PEFT 参考策略**带着适配器**前向 | 策略与参考 log-prob 完全相同 → 偏好边际恒为 0 → 损失为常数、**零梯度** | 新增 `CausalLM.setAdaptersEnabled(false)`，参考前向前临时关闭适配器 |
| **28** | `reference == policy` 时 `freeze(reference)` | 冻结策略基座权重 + 切到 eval 模式（dropout 全失效） | 三处训练器改为 `reference != policy` 才冻结 |

**缺陷 #27 的严重性**：这是本轮发现的最隐蔽缺陷。它不会崩溃、不会报错，只会让 DPO/KTO **表面成功、实际零梯度**——训练损失是一条水平线，模型不更新。

**验证**：
- `StageRouterTest` 41 项断言全绿。其中「参考策略必须区别于策略」一项：先验证零初始化时 $\max|\Delta| = 0$（数学上正确），再扰动 LoRA B 矩阵模拟一步优化器更新，验证 $\max|\Delta| = 2.217 > 0$，并确认参考前向后适配器**已重新启用**。
- 全量回归：**535/535 全绿（15 套件）**。

**未完成（LF-2 的后续）**：
- `reportDeadKeys()` 里的 50 个死键在 LF-3/LF-4/LF-8 落地后逐个删除。
- PPO / GRPO 的**分布式**形态（rollout 生成器、组内采样）尚未实现。

**未完成（LF-0 的后续）**：
- `implemented()` 集合仍是空的（除 rsLoRA 与无参考偏好损失族）—— LF-1/LF-2/LF-3/LF-4 每落地一项，就往里加一项。这是升级进度的**可审计标尺**。
- `reportDeadKeys()` 里的 50 个死键在 LF-3/LF-4/LF-8 落地后逐个删除。
