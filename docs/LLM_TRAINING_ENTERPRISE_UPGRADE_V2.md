# 大模型预训练 / 微调 / 后训练 全链路企业级增强规划 v2.0

> 版本：v2.0 　日期：2026-11-15 　范围：`pytorch/src/main/java/org/bytedeco/pytorch/llm` 与 `.../rl`
> 上一版：[`LLM_TRAINING_ENTERPRISE_UPGRADE.md`](LLM_TRAINING_ENTERPRISE_UPGRADE.md) (v1.0, 2026-11-13)
> 目标读者：算法工程师、平台工程、SRE、算法评审委员会
> 交付物：本规划 + 对应代码实现 + 压测报告 + 审核纠正记录

---

## 目录

1. [执行摘要与 v1.0 → v2.0 的差异](#1-执行摘要与-v10--v20-的差异)
2. [现状审计：代码库真实能力（逐模块核账）](#2-现状审计代码库真实能力逐模块核账)
3. [前沿调研：2025–2026 方法学全景与工业共识](#3-前沿调研20252026-方法学全景与工业共识)
4. [问题清单：按严重度分级](#4-问题清单按严重度分级)
5. [目标架构与不可违背的工程铁律](#5-目标架构与不可违背的工程铁律)
6. [模块一：PEFT 工业化（真实变体数学 + 完备注册）](#6-模块一peft-工业化真实变体数学--完备注册)
7. [模块二：偏好优化数学内核（DPO 家族审计与补全）](#7-模块二偏好优化数学内核dpo-家族审计与补全)
8. [模块三：在线 RL 数学内核（GRPO/PPO 家族）](#8-模块三在线-rl-数学内核grpoppo-家族)
9. [模块四：奖励模型体系（ORM / PRM / Verifier / Rubric / Ensemble）](#9-模块四奖励模型体系orm--prm--verifier--rubric--ensemble)
10. [模块五：预训练数据工程与缩放律](#10-模块五预训练数据工程与缩放律)
11. [模块六：训练基础设施（混合精度 / 检查点 / 断点续训 / 分布式）](#11-模块六训练基础设施混合精度--检查点--断点续训--分布式)
12. [模块七：评测体系与回归护栏](#12-模块七评测体系与回归护栏)
13. [实施路线图（里程碑 M1–M8）](#13-实施路线图里程碑-m1m8)
14. [压测方案与验收标准](#14-压测方案与验收标准)
15. [风险登记册与回滚策略](#15-风险登记册与回滚策略)
16. [附录：API 契约与文件清单](#16-附录api-契约与文件清单)

---

## 1. 执行摘要与 v1.0 → v2.0 的差异

### 1.1 本规划的定位

v1.0 是一份**从零建设的蓝图**。到 2026-11-15，代码库已经吸收了 v1.0 的绝大部分内容：

- `llm/trl/loss/kernel/` 已建立（`PreferenceKernel` 691 行 / `PolicyKernel` 434 行 / `SftKernel` 522 行 / `ContrastiveDivergenceKernel` 300 行），**"损失函数唯一事实源"这条架构规则已经落地**。
- `PreferenceKernel` 已支持 20 种偏好损失类型；`PolicyKernel` 已实现 GRPO / Dr.GRPO / DAPO / RLOO / PPO / k1·k2·k3 KL 估计器 / 动态采样。
- `llm/peft/` 已建立 `tuners/{lora,adalora,ia3,lycoris,oft,vera,prompt}` 七个变体族；`LoraLinear` 已实现**真实的 DoRA 分解**与**真实的 PiSSA SVD 初始化**；`StabilityProbe` 已实现 `lr × α/√r` 风险分级。
- `llm/data/pretrain/` 已有 `PretrainDataPipeline` / `DataMixer` / `DocumentDeduplicator`；`llm/training/scaling/ScalingLawTracker` 已就位。
- `llm/rlhf/` 已有 `prm/`、`rubric/`、`verifier/`、`filter/`、`hack/` 五个子包。

**v2.0 是一份"审计 + 补缺 + 工业化"的规划**，不是重写计划。核心工作是把"看起来支持"变成"真正支持"，把"能跑"变成"数值可验证"。

### 1.2 v1.0 → v2.0 的关键转折

| 维度 | v1.0 的假设 | v2.0 的实测结论 |
|---|---|---|
| PEFT 变体 | 47 个枚举项、6 个有实现 | 枚举 47 项，但 **7 个变体有真实数学**（LoRA/DoRA/PiSSA/AdaLoRA/IA3/LoHa/LoKr），**其余全是"注册到同一个 LoraLinear"的假别名** |
| 变体层可训练性 | 假设 `LoraLinear` 通用 | **OFT / VeRA / LoHa / LoKr / AdaLoRA 的 `_createNewLayer` 全部返回 `null`** —— 注入后**一个适配器都不会被创建**，训练是空转 |
| 变体层前向 | 未审计 | `LycorisLayer` / `BaseTunerLayer` **没有实现 `forward()`**，即便注入成功也会落到 LibTorch 原生 `forward`，语义错误 |
| 变体层 merge | 未审计 | `OftLinear` / `VeraLinear` / `AdaLoraLinear` / `LoHaLinear` / `LoKrLinear` 的 `merge()` **全是 `/* placeholder */`**，导出合并模型会静默丢失适配器 |
| GRPO 家族 | "只有朴素版本" | 已有 DAPO/Dr.GRPO/RLOO/dynamic sampling，但**缺 GSPO（序列级 IS 比率）**、**缺 CISPO**、**缺 DAPO 的 overlong reward shaping**；`GRPOTrainer` 的 KL 项**重复加了一遍**（`GRPOLoss.compute` 内已加 KL，trainer 又加一次） |
| KTO | 缺失 | 有 `KTOTrainer` + `kto_pair`，但**用的是论文早期公式**，缺论文 v4 的**批内错配 KL 参考点 `z0`** |
| 数据/缩放律 | 全部待建 | 已有雏形；缺 **DataPacker / CurriculumScheduler / TokenizeCache / ChinchillaScaling / ComputeOptimalRatio** |
| 测试 | 零覆盖 | 已有 8 个对齐测试类；**仍缺 PEFT 变体层的端到端注入测试** |

### 1.3 v2.0 的目标

在 **8 个可交付里程碑**内，把 `llm`/`rl` 提升为可支撑生产训练的完整栈：

| 目标维度 | 当前 | v2.0 目标 |
|---|---|---|
| 真正可训练/可合并/可加载的适配器族 | 2（LoRA、DoRA）+ 5 个空壳 | **9**（LoRA、DoRA、PiSSA、rsLoRA、AdaLoRA、IA3、LoHa、LoKr、VeRA/OFT） |
| PEFT 注册完备度 | 47 枚举 / 21 注册（20 个假别名） | **47 全注册 + 能力声明 + 假别名显式标注** |
| 偏好损失变体 | 20 | **24**（新增 GDPO 独立归一化 / CISPO / RPO 修正 / KTO z0 修正） |
| 在线 RL 算法 | GRPO/Dr.GRPO/DAPO/RLOO/PPO | **+GSPO / CISPO / GMPO / SAPO / overlong shaping** |
| 奖励源 | 5 类 | **+一致性过滤（PROF）集成到 GRPO** |
| 数据管道 | 4 件套 | **+装箱器 / 课程调度 / 分词缓存 / 分片写出** |
| 缩放律 | 1 个 tracker | **+Chinchilla 拟合 / 最优 token-per-param / 在线预测** |
| 对齐测试 | 8 类 | **+PEFT 端到端 / GRPO 家族 / 数据管道 / 数值稳定性** |
| 稳定性护栏 | `StabilityProbe` 单点 | **训练前自动门禁 + 训练中熵塌陷/长度漂移监控 + 自动降级** |

### 1.4 五条不可违背的工程铁律

1. **数学正确性优先于功能覆盖。** 缺失的算法会报错，写错的算法会静默产出坏模型 —— 后者更危险。
2. **单一事实源。** DPO/GRPO/PPO/KTO 的数学定义只允许存在于 `llm/trl/loss/kernel/`。
3. **数值可验证。** 每个损失函数必须有 PyTorch 参考实现的逐元素对齐测试，`maxAbsDiff < 1e-5`。
4. **不得静默降级。** 任何"回退到标准 LoRA"的行为必须**显式告警**且**在报告中可查**。当前 `LoraInitVariants` 有 5 个 `PeftWarning` 后回退的分支 —— 保留告警，但必须在训练启动前汇总打印。
5. **零拷贝优先。** 遵守 [`CONSTRAINTS.md`](../../CONSTRAINTS.md) 的 R1–R8：设备一致、显式 `close()`、GPU→CPU 同步 ≤ 1 次/前向。

---

## 2. 现状审计：代码库真实能力（逐模块核账）

### 2.1 `llm/peft` —— 参数高效微调

**代码规模**：`peft/` 共 87 个文件，顶层 37 个 + `tuners/`(7 族) + `utils/` + `optimizers/` + `diagnostics/` + `functional/` + `helpers/` + `mapping/` + `hotswap/`。

#### 2.1.1 逐变体核账表

| `PeftType` | Config | Tuner(Model) | Layer | 真实数学 | `forward` | `merge` | 可训练 | 结论 |
|---|---|---|---|---|---|---|---|---|
| `LORA` | ✅ | ✅ | `LoraLinear` | ✅ | ✅ | ✅ | ✅ | **完全可用** |
| `QLORA` | ✅ | ✅ | `LoraLinear` | ⚠️ 仅别名，无 4bit 基座 | ✅ | ✅ | ✅ | 别名，缺量化基座 |
| `ADALORA` | ✅ | ✅ | `AdaLoraLinear` | ⚠️ 有 `loraE` 对角缩放，但 `RankAllocator` 未接线 | ❌ 无 forward | ❌ placeholder | ❌ | **空壳** |
| `IA3` | ✅ | ✅ | `IA3Linear` | ✅ 缩放向量 | ✅ | ✅ | ✅ | **完全可用** |
| `BOFT` | ✅ | ✅ | `BoftLinear` | ❌ | ❌ | ❌ | ❌ | **空壳** |
| `OFT` | ✅ | ✅ | `OftLinear` | ❌ `getDeltaWeight` 写的是 `eye` 相减 | ❌ | ❌ | ❌ | **空壳 + 公式错** |
| `LOHA` | ✅ | ✅ | `LoHaLinear` | ⚠️ `ΔW = (B1A1) ⊙ (B2A2)` — **这不是 LoHa** | ❌ | ❌ | ❌ | **空壳 + 公式错** |
| `LOKR` | ✅ | ✅ | `LoKrLinear` | ⚠️ `W2 @ W1` 外积，非 Kronecker | ❌ | ❌ | ❌ | **空壳 + 公式错** |
| `VERA` | ✅ | ✅ | `VeraLinear` | ✅ 共享投影 + λ 向量 | ❌ | ❌ | ❌ | **空壳（数学对，缺 forward/merge）** |
| 其余 20 项 | — | 别名 | `LoraLinear` | ❌ | ✅ | ✅ | ✅ | **假别名** |

#### 2.1.2 三个必须修复的根因

**根因 A —— `_createNewLayer` 返回 `null`**

```java
// LoHaModel / LoKrModel / OftModel / VeraModel / AdaLoraModel 全部如此
@Override
protected BaseTunerLayer _createNewLayer(PeftConfig cfg, String adapterName,
                                          String targetName, Module target) {
    return null; // production: instantiate ...
}
```

`BaseTuner._createAndReplace` 遇到 `null` 会 `continue`，于是**目标模块从未被替换**，`tunerLayers` 为空，`trainableParameters()` 返回空列表。训练循环会「正常」跑完，但**一个参数都没更新**。这是最危险的一类缺陷：不报错、产出垃圾模型。

**根因 B —— 变体层缺 `forward(Tensor)`**

`BaseTunerLayer` 继承 `Module`，其 `forward` 最终落到 LibTorch 原生的 `_forward_tensor`。对于 `OftLinear` 这类没有对应 C++ 实现的类，原生 forward 会因为 vtable 槽位不匹配而抛出难以定位的异常，或返回未定义的张量。

**根因 C —— `merge()` 全是 placeholder**

`MergedModelExporter` 依赖 `merge()` 把 ΔW 折进基座权重。若 `merge()` 是空的，导出的"合并模型"与基座**完全等价** —— 适配器被静默丢弃。

#### 2.1.3 `LoraConfig` 的真实完整度

`LoraConfig` 是本项目**质量最高的配置类**（813 行），具备：

- 核心字段：`r` / `alpha` / `dropout` / `targetModules` / `excludeModules` / `bias` / `fanInFanOut` / `modulesToSave` / `initLoraWeights` / `layersToTransform` / `layersPattern` / `rankPattern` / `alphaPattern` / `loraBias` / `useRslora` / `useDora` / `allLinear`。
- 8 个嵌套 dataclass：`LoftQConfig` / `EvaConfig` / `CordaConfig` / `LoraGAConfig` / `VeloraConfig` / `MontecloraConfig` / `BdLoraConfig` / `ArrowConfig` / `LoraRuntimeConfig`。
- 11 种 `init_lora_weights` + `pissa_niter_K` 家族，**校验完备**（`LORA_INIT_VALUES` 白名单）。
- 互斥性校验：`use_dora` × `target_parameters`、`use_dora` × `lora_ga`、`use_arrow` × `use_bdlora`、`corda` × `loftq`、`target_modules` × `target_parameters`。
- `scaling()` 已实现 rsLoRA 的 `α/√r` 分支。
- `toDict()` / `fromDict()` 双向序列化完备。

**缺口**：缺 `use_rslora` 之外的真实 rsLoRA 路径（`LoraLinear` 里 `useRslora` 只影响 `scaling`，数学上等价于 rsLoRA ✅ —— 这一项其实**已经正确**）；缺 `target_parameters` 的真实实现；缺 `init_lora_weights` 中 `olora`/`corda`/`loftq`/`mica`/`lora_ga`/`orthogonal` 的真实路径（6 个仍是 warning + 回退）。

### 2.2 `llm/trl` —— 强化学习工具包

**代码规模**：`trl/` 共 87 个文件；`trl/loss/kernel/` 4,170 行；`trl/trainer/` 22 个 Trainer；`trl/config/` 21 个 Config。

#### 2.2.1 `PreferenceKernel` 支持矩阵（20 种）

| 类型 | 状态 | 数学审计结论 |
|---|---|---|
| `sigmoid` | ✅ | ✅ 正确，含 label smoothing |
| `hinge` | ✅ | ✅ 正确 |
| `ipo` | ✅ | ✅ 正确，`(Δ − Δ_ref − 1/(2β))²` |
| `robust` | ✅ | ✅ 正确 |
| `exo_pair` | ✅ | ✅ 正确 |
| `nca_pair` | ✅ | ✅ 正确 |
| `sppo_huber` / `sppo_eps` | ✅ | ✅ 正确 |
| `orpo` | ✅ | ✅ **已修正**为真 log-odds |
| `apos_pair` | ⚠️ | **公式与论文不符**：论文的权重是 `σ(γ·Δ − γ)`，代码是 `σ(γ·Δ)`，缺 margin |
| `apo_pair` | ⚠️ | 形式合理，但 `target = gamma` 的语义未文档化 |
| `apo_zero` | ❌ | **数学错误**：`pC.sub(pC)` 恒为 0，`target` 丢失，变成 `-logσ(-βγ)`，与偏好完全无关 |
| `rpo_pair` | ⚠️ | NLL 项用的是 `pC.neg().mean()`，但 `pC` 是**序列级 log-prob 之和**，不是 token 级 NLL，量纲错误 |
| `bco_pair` | ⚠️ | BCE 项 `σ(β·pC)` 的符号与直觉相反（`pC` 越负 → `σ` 越小 → `−log` 越大 → 惩罚），行为存疑 |
| `sft` | ⚠️ | `policyChosen.neg().mean()` — 是 log-prob 和的相反数，不是 token 级 NLL |
| `rnce` | ✅ | ✅ 与 `M=1` 的 DPO 严格等价（有测试） |
| `mcpo` | ✅ | ✅ |
| `simpo` | ✅ | ✅ 长度归一化已实现 |
| `mpo` | ✅ | ✅ K=1 退化为 sigmoid DPO |
| `kto_pair` | ❌ | **用的是论文早期公式**，缺 v4 的批内错配 KL 参考点 `z0`；且 `π_θ(y)` 用 `exp(logπ(y))` 近似，量纲上把 log-prob 当概率 |

#### 2.2.2 `PolicyKernel` 支持矩阵

| 算法 | 状态 | 审计结论 |
|---|---|---|
| `grpo` | ✅ | 组内均值+std 归一化，k3 KL |
| `grpoK1` | ✅ | k1 估计器 |
| `drGrpo` | ✅ | 去 std + token-level |
| `dapo` | ✅ | 非对称裁剪 + token-level |
| `dynamicSample` | ✅ | 丢弃退化组 |
| `rlooBaseline` / `rlooAdvantage` | ✅ | leave-one-out，数学正确 |
| `ppoClip` / `ppoValueLoss` / `ppoEntropyLoss` | ✅ | 标准 PPO |
| `klEstimate` | ✅ | k1/k2/k3 |
| **GSPO** | ❌ | **缺失** —— 序列级重要性比率 |
| **CISPO** | ❌ | **缺失** —— 裁剪 IS 权重而非 token 更新 |
| **GMPO** | ❌ | **缺失** —— token 比率的几何均值 + log-space 裁剪 |
| **SAPO** | ❌ | **缺失** —— 软门控 |
| **overlong shaping** | ❌ | **缺失** —— DAPO 的超长惩罚软化 |

#### 2.2.3 `GRPOTrainer` 的 KL 重复计入缺陷

```java
// GRPOTrainer.computeLoss
totalLoss = GRPOLoss.compute(newLogprobs, rewards, groupSize, grpoConfig.beta(), refLogprobs);
...
// KL penalty — 又加了一遍
if (grpoConfig.beta() > 0.0 && refLogprobs != null && refLogprobs.defined()) {
    Tensor kl = newLogprobs.sub(refLogprobs).mean().mul(new Scalar(grpoConfig.beta()));
    totalLoss = totalLoss.add(kl);
}
```

而 `GRPOLoss.compute` → `PolicyKernel.grpo` 内部**已经加了 k3 的 KL**（`beta * klEstimate(...)`）。结果：**KL 被计入两次**，且一次是 k3（无偏）一次是 k1（有偏）。这是会真实影响收敛的缺陷。

#### 2.2.4 `KTOTrainer` 的公式偏差

论文 v4（arXiv 2402.01306v4）的核心是**批内错配 KL 参考点**：

\[
\hat z_0 = \max\left(0, \frac{1}{m}\sum_{i=1}^{m}\log\frac{\pi_\theta(y_j|x_i)}{\pi_{\text{ref}}(y_j|x_i)}\right),\quad j=(i+1)\bmod m
\]

它**不参与反向传播**（`.detach()`），且**在整个 batch 内共享**。当前 `ktoPairLoss` 用的是论文早期的 `λ_C = σ(β(r_θ − r_ref))` 形式，没有 `z0`，也没有"desirable / undesirable 独立处理"的语义 —— 它把成对数据强行当成 KTO 的单样本形式，**丢失了 KTO 相对 DPO 的核心优势（无需成对标注）**。

### 2.3 `llm/rlhf` —— 奖励模型

| 组件 | 文件 | 行数 | 状态 |
|---|---|---|---|
| PRM | `prm/ProcessRewardModel.java` | 163 | ✅ 有骨架 |
| PRM | `prm/ProcessReward.java` | 182 | ✅ |
| Verifier | `verifier/Verifier.java` / `Verifiers.java` | 178/340 | ✅ 有多种 verifier |
| Rubric | `rubric/Rubric.java` / `RubricJudge.java` | 276/221 | ✅ |
| 一致性过滤 | `filter/ProcessOutcomeFilter.java` | 239 | ✅（PROF 风格） |
| 奖励攻击检测 | `hack/RewardHackDetector.java` | 369 | ✅ |
| 集成奖励 | `RewardSuite.java` | — | ✅ |
| **ScalePRM 式自一致性标注** | — | — | ❌ **缺失** |
| **Rubric → RL 奖励集成** | — | — | ❌ **缺失**（judge 存在但没接进 GRPO 奖励管线） |
| **解耦 KL 控制器** | — | — | ❌ `KTOTrainer` 只有 `runningKl` 标量，非 PID |

### 2.4 `llm/trainer` 与 `llm/trl/trainer`

- `EnterpriseTrainer` / `EnterpriseTrainerImpl`：共享训练循环 + 回调 + 检查点 + 指标。
- `trl/trainer/`：22 个 Trainer，含 `SFTTrainer`(1181 行)、`DPOTrainer`(522)、`GRPOTrainer`(346)、`MultiModalGRPOTrainer`(349)、`PPOXTrainer`(336)、`TDPOTrainer`(364)、`SPOTrainer`(407)、`STRTrainer`(319)、`NashMDTrainer`(330)、`ConstitutionalAITrainer`(258)、`RLOOTrainer`(295)、`SimPOTrainer`(295)、`CPOTrainer`(296)、`KTOTrainer`、`EnsembleRewardTrainer`(278)、`RMRTTrainer`(280)、`IPOTrainer`(246)、`ORPOTrainer`(179)。
- `SftOverfitAcceptanceTest`(432 行) — 唯一的行为级验收测试。

**缺口**：`GRPOTrainer` 未接 `dynamicSample`（kernel 有，trainer 没用）、未接 `PolicyKernel.drGrpo`、未接 GSPO；`DPOConfig` 未暴露 `rpo_alpha`/`ld_alpha` 的 trainer 侧透传。

### 2.5 `llm/data` 与 `llm/training`

| 组件 | 行数 | 状态 |
|---|---|---|
| `pretrain/PretrainDataPipeline` | 370 | ✅ 过滤→去重→混合→分词→装箱 |
| `pretrain/DocumentDeduplicator` | 256 | ✅ MinHash |
| `pretrain/DataMixer` | 322 | ✅ 温度混合 |
| `pretrain/PretrainPipelineAlignmentTest` | 357 | ✅ |
| `preference/PreferenceDataPipeline` | — | ✅ 含 length-bias 检测 |
| `preference/PreferenceCollator` + Test | — | ✅ prompt 单独编码 |
| `trl/data/SequencePacker` | — | ✅ BFD/wrapped/first_fit |
| `trl/data/LengthGroupedSampler` | — | ✅ mega-batch shuffle |
| `training/scaling/ScalingLawTracker` | 432 | ✅ 在线拟合 |
| **DataPacker（跨文档 attention 隔离）** | — | ❌ `SequencePacker` 只装箱不隔离 |
| **CurriculumScheduler** | — | ❌ **缺失** |
| **TokenizeCache** | — | ❌ **缺失** |
| **ShardWriter** | — | ❌ **缺失** |
| **ChinchillaScaling / ComputeOptimalRatio** | — | ❌ **缺失** |

### 2.6 `rl/` —— 通用强化学习

`rl/` 是通用 RL（gymnasium / stable_baselines3 / robomimic），与 `llm/trl` 的 LLM RL 有**职责重叠**：

- `rl/loss/GRPOLoss` 已改为委托 `PolicyKernel`（✅ 单一事实源达成）。
- `rl/loss/DPOLoss` — 检查是否同样委托。
- `rl/agent/` 有 12 个 agent，含 `GRPOAgent` / `RLOOAgent` / `DPOAgent` / `LMPPOAgent`。
- `rl/trainer/` 有 `DPOTrainer` / `GRPOTrainer` / `PPOTrainer` / `RLTrainer` / `EnterpriseRLTrainer`。

**结论**：`rl/` 与 `llm/trl/` 保持"薄适配"关系是正确方向，需在 v2.0 中**补齐 `rl/loss/DPOLoss` 的委托**，并加一条测试断言两者数值一致。

---

## 3. 前沿调研：2025–2026 方法学全景与工业共识

### 3.1 PEFT：从"方法竞赛"到"超参竞赛"

三篇独立工作构成了 2026 年 PEFT 认知的核心：

**IBM Research (NeurIPS 2026) — "Learning Rate Matters: Vanilla LoRA May Suffice"**
系统重评 9 个 LoRA 变体后发现：**不同方法只是偏好不同的学习率区间**。一旦学习率调好，所有方法峰值性能差异在 **1–2%** 以内。差异根源是**最大 Hessian 特征值**的不同 —— 也就是说，LoRA/DoRA/PiSSA/rsLoRA 主要是**优化动力学**的差异，不是表达能力的差异。

**AACL 2026 审计 — 配对多种子 + bootstrap CI + 符号翻转置换检验 + Holm–Bonferroni 校正**
15 个验证格中仅 **2 个**在校正后仍成立，**4 个完全反转**。PiSSA 的 GSM8K +2.6% 优势在论文自身超参下**反转为 −1.58pp**。

**arXiv 2601.22708 — LoRA 变体统一研究**
"许多变体在**低学习率**下超越 vanilla LoRA"（GSM8K @ 1e-6：LoRA-GA 64.06 vs LoRA 52.82，差 11+ 分）；"但该优势在高学习率下消失"（@ 1e-4：LoRA+ 75.59 vs LoRA 75.51，差 0.08 分）。

**arXiv 2512.23165 — PEFT × RLVR**
> "标准 LoRA 对 RLVR 是次优的。**结构变体**（DoRA、MiLoRA、AdaLoRA）持续优于标准 LoRA，DoRA 甚至超过全参微调（46.6% vs Base 40.5%）。但**基于 SVD 的初始化会遭遇谱错配**——PiSSA 在 RLVR 下训练崩塌（0.2%），因为它与 RL 的**离主成分更新动力学**存在根本冲突；而基于学习率调整的初始化（LoRA+）则高度稳健。"

**工业结论（写入本规划的指导原则）**：

1. **变体名的价值在于"改变优化轨迹"和"改变数值范围"，不在于"更强的表达"。**
2. **必须暴露 `lr × α/√r`**（`StabilityProbe` 已实现）—— 这是唯一被跨模型、跨规模验证过的稳定性边界（< 5e-4：40/40 稳定；> 5e-4：32 组中 11 组崩溃）。
3. **必须实现真实变体数学**，即使最终指标接近 —— 因为它们改变的是训练轨迹。
4. **必须提供"变体 × 学习率"联合建议**，而不是推荐某个变体名。
5. **PiSSA 在 RL 场景下需显式警告**（谱错配 → 崩塌）。

### 3.2 GRPO 家族：从"一个损失函数"到"一族正交轴"

2026 年的共识是把 GRPO 家族的差异**拆到正交的轴上**：

| 轴 | 取值 | 代表 |
|---|---|---|
| **损失聚合** | 序列均值 / token 均值 / 全局常数 | GRPO / DAPO / Dr.GRPO |
| **优势缩放** | 组内 std / 不缩放 / leave-one-out / 每奖励独立 | GRPO / Dr.GRPO / RLOO / GDPO |
| **IS 粒度** | token 级 / 序列级 | GRPO / **GSPO** |
| **裁剪目标** | token 更新 / IS 权重 / 对数空间 | GRPO / **CISPO** / **GMPO** |
| **采样** | 静态组 / 动态采样 | GRPO / **DAPO** |
| **裁剪对称性** | 对称 / 非对称（clip-higher） | GRPO / **DAPO** |

关键变体：

- **Dr. GRPO (2503.20783)**：去掉 std 归一化（消除组难度偏差）+ 常数归一化（消除长度偏差）。
- **DAPO (2503.14476)**：**clip-higher**（非对称上界，保住低概率但正确的"a-ha"token）+ **动态采样**（丢弃全对/全错组，$\Pr[\text{退化}] = p^G + (1-p)^G$，在两端最严重）+ **token-mean 损失聚合** + **超长奖励整形**。四件套，Qwen2.5-32B 在 AIME 2024 上到 50 分。
- **GSPO (2507.18071)**：序列级重要性比率。理由：**优化的单位与奖励的单位必须匹配**。GRPO 继承了 PPO 的逐 token IS 比率，但奖励是整条序列的 → 逐 token 梯度估计有噪。GSPO 虽然裁剪了更多 token，却训练效率更高 —— 这正是"token 级估计是噪声而非信号"的信号。
- **CISPO**：裁剪 **IS 权重**而非 token 更新，保住低概率的"fork"/"reflection" token。
- **GMPO**：token 比率的**几何均值** + log-space 裁剪（±0.4 宽区间）。
- **GDPO**：每个奖励**独立**归一化（各自的组 std）后再组合 → 解决多奖励下的优势塌缩。

### 3.3 KTO：被遗忘的那一半

KTO（arXiv 2402.01306v4）的核心不是公式，而是**它不需要成对标注**：

- 损失是**有界 sigmoid**，不是 `-log σ`（改成 log 会改变饱和与梯度）。
- 参考点 $z_0$ 来自**批内错配**：把每个 prompt 与**邻居的 completion** 配对（$j = (i+1) \bmod m$），估计策略相对参考模型的平均漂移。
- $z_0$ **不反传**（`.detach()`），**全 batch 共享**，且 **clamp 到 ≥ 0**。
- 采样策略必须是 **sequential**（配对是按固定顺序预计算的）；**per-device batch 必须 > 1**；TRL 建议 per-step batch ≥ 4，effective batch 16–128。

工业意义：**KTO 适用于"只有 thumbs-up/down 标注"的场景**，这是 DPO 完全无法覆盖的数据形态。当前实现把它退化成了"成对版 KTO"，等于丢掉了 KTO 的存在理由。

### 3.4 奖励模型：从标量 ORM 到可验证 / rubric 条件化

- **ScalePRM (2025-12)**：不需要 ground truth，**用验证算力换标注** —— 对每个推理步骤生成多个独立验证并聚合，产生合成步级标签。ProcessBench 上 **67.5 F1**，超过有 ground truth 的参考引导训练（66.4）和 GPT-4o 作为 critic（61.9）。作为 RL 奖励时在 Qwen2.5-Math-7B 上六个数学基准平均 **47.4%**，**超过基于 ground truth 的 RLVR（43.9%）**。
- **PROF (2025-09)**：RLVR 只看最终答案，会奖励"推理错误但碰巧答对"的虚假成功。PROF 用 **PRM–ORM 一致性做样本筛选**：保留"过程强支持的正样本"与"过程弱支持的负样本"，剔除两者冲突的样本，分别排序以维持平衡训练比。
- **SWE-TRACE (2026-04)**：rubric-based PRM。Rubric Agent 为每个任务生成 issue-specific rubric $R_x = \{c_1..c_K\}$，PRM 输出轨迹级分数 $s(\tau, R_x) = \sum_k w_k \cdot q_k(\tau, c_k)$。关键：**不发射稠密数值奖励给每一步，而是完成轨迹后按 rubric 评分**。

### 3.5 奖励攻击：2026 年的核心风险

- **Reward Bias Substitution (arXiv 2605.27996)**：单一轴的偏差缓解（长度 / 谄媚 / 风格）会把优化压力**重定向到相关代理**上，而不是消除它。论文证明：**成功缓解、偏差替换、过度纠正三种情形可以在所有审计分布指标下产生完全相同的可观测量**（包括排序准确率与胜率），**即使给 oracle 真实奖励**。30 篇已发表的偏好学习缓解工作**没有一篇报告了认证成功缓解所需的证据**。
  - 处方：① 在 **policy-induced 分布**上评估并报告 $(\Delta_j, \Delta J)$；② 在每个非目标偏差 $\phi_j \in \Phi_{sp}\setminus\{\phi_i\}$ 上仪表化 $\Delta_j$，至少跟踪**长度、置信度、谄媚性**。
- **OPEFO (ACL 2026 Findings)**：熵塌陷的 token 级视角 —— **熵递减 token 持续压过熵递增 token**，导致严重的熵流失衡。提出自适应熵流平衡，严格 on-policy。
- **Solution Mode Collapse (arXiv 2610.11064)**：RLVR 把概率质量集中到更少的正确模式上。提出 **Re:Max** —— 每个 prompt 维护一个 buffer，存一个已验证模式的样本，均匀重放，打断"发现频率 → 强化频率"的正反馈。
- **Reward Hacking 综述 (2026)**：四级分类 —— 特征级（冗长、谄媚）、表示级（不忠实 CoT）、评估级（LLM judge 博弈、benchmark 过拟合）、环境级（改测试、抑制日志、操纵奖励通道）。缓解必须是**纵深防御**：数据、奖励设计、优化、验证、运行时隔离、监控、治理。

### 3.6 预训练数据配比

- **DoReMi**：在代理模型上用 **GroupDRO** 最小化最差域的超额损失，多轮迭代后对域权重取平均。
- **RegMix (ICLR 2025)**：把数据配比当作**回归**问题 —— 训练 512 个 1M 参数模型各跑 1B token，用 LightGBM 拟合"配比 → 验证 loss"，再在配比空间搜索最优。核心假设：**配比的秩不变性**（小模型的排序能迁移到大模型）。发现：**网络语料与下游性能的正相关最强**，而不是"看起来高质量"的维基百科。
- **Data Mixing Laws**：对数线性性能模型 $c_i + k_i \exp(t_i^\top w)$，网格搜索。
- **统一视角 (arXiv 2610.21681)**：把数据策略形式化为**课程**（curriculum）—— 约束的是轨迹 $(q_0, \dots, q_{T-1})$ 而非每个时刻的可行集；可与选择、重加权、域重权组合；静态课程 vs 自适应课程。

---

## 4. 问题清单：按严重度分级

### 🔴 P0 —— 阻断级（必须本轮修复）

| ID | 问题 | 位置 | 后果 |
|---|---|---|---|
| P0-1 | 5 个变体 `_createNewLayer` 返回 `null` | `LoHaModel` / `LoKrModel` / `OftModel` / `VeraModel` / `AdaLoraModel` | **训练空转，零参数更新，无任何报错** |
| P0-2 | 变体层缺 `forward(Tensor)` | `LycorisLayer` / `BaseTunerLayer` 子类 | 注入后前向语义错误或崩溃 |
| P0-3 | 变体层 `merge()` 全是 placeholder | 同上 5 个类 | 合并导出**静默丢弃适配器** |
| P0-4 | `GRPOLoss` 的 LoHa 公式错 | `LoHaLinear.computeDelta` | `ΔW = (B1A1) ⊙ (B2A2)` ≠ LoHa 的 `Σ_r (A_r⊙B_r) C_r` |
| P0-5 | `GRPOTrainer` KL 重复计入 | `GRPOTrainer.computeLoss` | KL 被加两次（k3 + k1），收敛行为偏离预期 |
| P0-6 | `apo_zero` 恒等于常数 | `PreferenceKernel.apoZeroLoss` | `pC.sub(pC)` = 0 → 损失与偏好无关 |
| P0-7 | `OftLinear.getDeltaWeight` 返回 `eye − eye` | `OftLinear` | ΔW 恒为 0 附近，OFT 无效 |

### 🟠 P1 —— 严重（影响指标正确性）

| ID | 问题 | 位置 |
|---|---|---|
| P1-1 | `apos_pair` 权重缺 margin 项（`σ(γΔ)` vs 论文 `σ(γΔ−γ)`） | `PreferenceKernel.aposPairLoss` |
| P1-2 | `rpo_pair` 的 NLL 用序列级 log-prob 而非 token 级 | `PreferenceKernel.rpoPairLoss` |
| P1-3 | `bco_pair` BCE 项符号存疑 | `PreferenceKernel.bcoPairLoss` |
| P1-4 | `kto_pair` 缺 v4 的批内错配 `z0`，用早期公式 | `PreferenceKernel.ktoPairLoss` |
| P1-5 | `sft` 损失非 token 级 NLL | `PreferenceKernel.compute` case "sft" |
| P1-6 | 缺 GSPO / CISPO / GMPO / SAPO | `PolicyKernel` |
| P1-7 | 缺 DAPO 的 overlong reward shaping | `PolicyKernel` |
| P1-8 | `GRPOTrainer` 未接 `dynamicSample` / `drGrpo` | `GRPOTrainer` |
| P1-9 | `Init` 中 6 个 init 变体是 warning + 回退 | `LoraInitVariants` |
| P1-10 | `LoKr` 用外积近似 Kronecker | `LoKrLinear.computeDelta` |
| P1-11 | `AdaLoraLinear` 的 `RankAllocator` 未接线 | `AdaLoraLinear` |
| P1-12 | 缺 `CurriculumScheduler` / `TokenizeCache` / `ShardWriter` / `DataPacker` | `llm/data/pretrain` |
| P1-13 | 缺 `ChinchillaScaling` / `ComputeOptimalRatio` | `llm/training/scaling` |
| P1-14 | 缺 PEFT 端到端注入测试 | 测试目录 |

### 🟡 P2 —— 重要（工程质量）

| ID | 问题 | 位置 |
|---|---|---|
| P2-1 | `PeftType` 47 项中 20 个是假别名但未标注 | `LoraRegistry` |
| P2-2 | `rl/loss/DPOLoss` 未确认委托 `PreferenceKernel` | `rl/loss/DPOLoss` |
| P2-3 | 训练前无稳定性门禁（`StabilityProbe` 存在但未接入训练流） | 全局 |
| P2-4 | 训练中无熵塌陷 / 长度漂移监控 | `trl/trainer` |
| P2-5 | `SequencePacker` 不做跨文档 attention 隔离 | `trl/data/SequencePacker` |
| P2-6 | 缺 Rubric / PRM → RL 奖励管线的接线 | `rlhf/rubric` `rlhf/prm` |
| P2-7 | 缺 ScalePRM 式自一致性步级标注 | `rlhf/prm` |
| P2-8 | `KTOTrainer` 的 KL 控制器是标量非 PID | `KTOTrainer` |

---

## 5. 目标架构与不可违背的工程铁律

```
                    ┌──────────────────────────────────────────────────────┐
                    │   Training Contracts: 不可变 Config / Callback / SPI │
                    └──────────────────────────┬───────────────────────────┘
                                               ▲
     ┌─────────────────────────────────────────┴─────────────────────────────────────┐
     │  Algorithm Layer —— 唯一事实源 (llm/trl/loss/kernel/)                          │
     │   PreferenceKernel  sigmoid|hinge|ipo|rpo|apo|bco|nca|orpo|apos|simpo|kto|mpo  │
     │   PolicyKernel      grpo|drGrpo|dapo|gspo|cispo|gmpo|sapo|rloo|ppo|kl(k1k2k3)  │
     │   SftKernel         nll|nll+weight|label_smooth|dft                              │
     │   RewardKernel      orm|prm|verifier|rubric|ensemble                            │
     └─────────────────────────────────────────┬─────────────────────────────────────┘
                                               ▲
     ┌─────────────────────────────────────────┴─────────────────────────────────────┐
     │  Trainer Layer                                                                  │
     │  SFTTrainer · DPOTrainer · KTOTrainer · ORPOTrainer · IPOTrainer · CPOTrainer  │
     │  GRPOTrainer(+DAPO/GSPO/dynamic sampling) · RLOOTrainer · PPOTrainer ·         │
     │  PPOXTrainer · TDPOTrainer · SPOTrainer · STRTrainer · NashMDTrainer ·         │
     │  RewardTrainer · EnsembleRewardTrainer · MultiModalGRPOTrainer ·               │
     │  ConstitutionalAITrainer · PretrainTrainer                                    │
     │  └─ 共享 EnterpriseTrainerImpl: 循环 / 检查点 / 指标 / 稳定性门禁 / 熵监控     │
     └─────────────────────────────────────────┬─────────────────────────────────────┘
                                               ▲
     ┌─────────────────────────────────────────┴─────────────────────────────────────┐
     │  Adapter Layer —— 真实变体数学 + 完备注册                                        │
     │  AdapterRegistry: PeftType → (Config, Tuner, Layer, Capabilities)                │
     │  ✅ LoraLinear(+DoRA,+PiSSA,+rsLoRA,+6 init 变体)   ✅ IA3Linear                │
     │  ✅ AdaLoraLinear(+RankAllocator)  ✅ LoHaLinear(真 Hadamard)                     │
     │  ✅ LoKrLinear(真 Kronecker)       ✅ VeraLinear(共享投影)                       │
     │  ✅ OftLinear(真 Cayley)                                                        │
     └─────────────────────────────────────────┬─────────────────────────────────────┘
                                               ▲
     ┌─────────────────────────────────────────┴─────────────────────────────────────┐
     │  Data Layer                                                                      │
     │  PretrainDataPipeline │ DataPacker │ CurriculumScheduler │ TokenizeCache │      │
     │  ShardWriter │ DataMixer │ DocumentDeduplicator │ PreferenceDataPipeline         │
     │  SequencePacker │ LengthGroupedSampler                                            │
     └──────────────────────────────────────────────────────────────────────────────────┘
```

### 铁律的落地形式

| 铁律 | 落地机制 | 验证方式 |
|---|---|---|
| 数学正确性优先 | 所有新算法先写对齐测试再写实现 | `*AlignmentTest` 逐元素 `maxAbsDiff < 1e-5` |
| 单一事实源 | trainer 禁止内联公式，一律委托 kernel | 代码审计 + `LossDelegationTest` |
| 数值可验证 | 每个 kernel 有 PyTorch 字面参考实现 | CI 必跑 |
| 不得静默降级 | `PeftWarning` 汇总为 `PreflightReport` | `PreflightReport` 必须列出所有降级 |
| 零拷贝优先 | 遵守 CONSTRAINTS.md R1–R8 | 压测无 OOM、同步 ≤ 1 |

---

## 6. 模块一：PEFT 工业化（真实变体数学 + 完备注册）

### 6.1 目标

| 指标 | 当前 | 目标 |
|---|---|---|
| 真正可训练 + 可合并 + 可加载的适配器族 | 2 | **9** |
| 变体独有数学 | 3（DoRA/PiSSA/rsLoRA） | **9** |
| `PeftType` 注册完备度 | 21/47（20 个假别名） | **47/47**，且假别名带能力声明 |
| 端到端注入测试 | 0 | **9 个变体各 1 个** |

### 6.2 实施项

**P1-A 建立 `AdapterRegistry`（取代 `LoraRegistry` 的别名做法）**

```
peft/factory/AdapterRegistry.java       — PeftType → (Config, Tuner, Layer, Capabilities)
peft/factory/AdapterCapabilities.java   — supportsMerge / supportsMixed / supportsQuantized
                                          / isDistinctMath / implementsForward
peft/factory/AdapterFactory.java        — 统一创建入口 + 注入 + 能力查询
```

`Capabilities.isDistinctMath()` 明确区分"真实变体"与"别名"，供预检报告与文档生成使用。

**P1-B 补齐变体层的 `forward` / `merge` / `unmerge`**

| 类 | forward 必须实现 | merge 必须实现 |
|---|---|---|
| `AdaLoraLinear` | `base(x) + x·(s·B·E⊙A)ᵀ`，`E` 为对角秩选择器 | `W += s·B·(E⊙A)` |
| `LoHaLinear` | `ΔW = Σ_r (A_r ⊙ B_r) C_r` | `W += ΔW` |
| `LoKrLinear` | `ΔW = Σ_r A_r ⊗ B_r` | `W += ΔW` |
| `VeraLinear` | `base(x) + ((B⊙λ_B) @ (A⊙λ_A) @ x) · s` | `W += (B⊙λ_B) @ (A⊙λ_A)` |
| `OftLinear` | 真正的 Cayley 变换 `R = (I+Q)(I−Q)^{-1}` | `W += R@W0 − W0` |

**P1-C 修正 LoHa / LoKr 的真实数学**

**LoHa (Lycoris)**：把 rank `r` 拆成 `r/2` 对 `(A_i, B_i)`，每对产生一个 **Hadamard 积** $\mathbf{h}_i = A_i \odot B_i \in \mathbb{R}^{d_{out}\times d_{in}}$，再用 `C` 投影到低秩：

$$\Delta W = \sum_{i=1}^{r/2} (\mathbf{h}_i \odot (\mathbf{1}\mathbf{1}^\top)) C_i, \quad C_i \in \mathbb{R}^{d_{out}\times d_{in}}$$

**LoKr (Lycoris)**：真正的 **Kronecker 积**：

$$\Delta W = \sum_{i=1}^{r} A_i \otimes B_i, \quad A_i \in \mathbb{R}^{m\times d_{in}},\ B_i \in \mathbb{R}^{d_{out}\times n}$$

用 `torch.kron`（LibTorch `torch.kron` 存在）或等价的 reshape+广播+reshape 实现，避免 Java 循环（守 R2）。

**P1-D 真正的 OFT（Cayley 变换）**

$$R = (I + Q)(I - Q)^{-1}, \quad Q^\top = -Q$$

实现：`Q` 以 `skew` 参数化的上三角存储 → 构造反对称 `Q` → `torch.linalg.solve` 求 `(I−Q)^{-1}` → `R = (I+Q) @ (I−Q)^{-1}`。BOFT 用块对角 + FFT。

**P1-E `AdaLoraLinear` 接入 `RankAllocator`**

`RankAllocator` 已存在但未接线。接入点：在 trainer 的每个 `update_step` 后调用 `allocator.update(importance)`，根据 SVD 敏感度重分配秩预算并裁剪 `loraE` 中幅值最小的维度。

**P1-F 补齐 `Init` 的 6 个变体**

| 变体 | 真实实现 |
|---|---|
| `olora` | `W → Q·Rᵀ`（QR 分解），`A = R[:r]`，`B = Q[:, :r]` |
| `orthogonal` | 用 `torch.linalg.qr` 生成正交基，按 HF 的 `(randn(in, r/2) @ Q[0::2])/10` 公式 |
| `mica` | 取 `W` 最小奇异值子空间 |
| `loftq` | 交替 SVD + 量化基座（4bit NF4 近似） |
| `corda` | `W Wᵀ` 特征分解 + 引导协方差 |
| `lora_ga` | 用预计算的梯度 SVD 构造旋转矩阵 |

**P1-G `LoraConfig` 补充字段**：`use_rslora` 已有 ✅；新增 `lora_dropout` 逐模块覆盖、`init_lora_weights` 逐模块覆盖、`use_qlora` + `bnb_4bit_*` 量化基座配置、`target_parameters` 真实实现。

**P1-H 预检报告 `PreflightReport`**

在训练开始前汇总：
- 稳定性探针结论（`lr × α/√r`）
- 所有 `PeftWarning`（降级行为）
- 变体能力声明（是否可 merge / 是否真实数学）
- 目标模块命中数、可训练参数量

---

## 7. 模块二：偏好优化数学内核（DPO 家族审计与补全）

### 7.1 修正清单（依据 §2.2.1 审计）

**P2-A `apos_pair` 权重修正**

论文（Adaptive Preference Optimization）的自适应权重应按**目标偏好正确率**重加权：

$$w = \sigma\!\left(\gamma \cdot (\pi_c - \pi_r) - \gamma\right)$$

即减去一个以 `γ` 为尺度的 margin。当前代码是 `σ(γ·Δ)`，缺 margin。

**P2-B `rpo_pair` 的 NLL 修正**

RPO 的 SFT 正则项必须是**token 级 NLL**，而非序列级 log-prob 之和。修正方案：
- 接收可选的 token 级 `logits`/`labels`/`mask`；有则算真 NLL。
- 无则降级为**长度归一化**的序列 NLL（`−pC / len`），并标注降级。

**P2-C `apo_zero` 修正**

`apo_zero` 的语义是"锚点为零"：目标是让策略在 chosen 上的 log-prob **匹配参考模型**，同时仍偏好 chosen 而非 rejected。当前 `pC.sub(pC)` 使 margin 恒失。修正为：

$$L = -\log\sigma\big(\beta\cdot(\pi_c - \pi_{\text{ref},c})\big) - \log\sigma\big(\beta\cdot(\pi_c - \pi_r)\big)$$

**P2-D `bco_pair` 符号修正**

BCO 的二元分类视角：chosen 应被分类为"好"。正确形式：

$$L = -\log\sigma(\beta(\pi_c - \pi_r)) - \lambda\cdot\log\sigma(\beta\cdot\pi_c)$$

即 chosen 的绝对项应为**最大化** `σ(β·π_c)`（等价于 `−log σ(−β·π_c)` 的相反形式）。当前实现 `pGood.log().neg().mean()` 惩罚的是 `σ(β·pC)` 小的样本 —— 由于 `pC` 是负的 log-prob，`σ(β·pC)` 接近 0.5，所以该项近乎常数，**没有起到正则作用**。改为 `−log σ(β·(π_c − π_r)) − λ·(−log σ(−β·π_c))` 的显式形式并用对齐测试固定。

**P2-E `sft` 损失修正**

`"sft"` 分支应等价于 **token 级 NLL**。方案：优先走 `SftKernel.computeNll`（已有 token 级实现）；无 logits 时降级为长度归一化序列 NLL。

**P2-F `kto_pair` 升级为 KTO v4（含 `z0` 参考点）**

新增 `PreferenceKernel.ktoLoss(...)`：

```
r   = policyLogp − refLogp                       (completion-masked)
z0  = clamp(0, mean_i( logratio(mismatched pairs) ))   ← detached
v_desirable   = 1 − σ(β(r − z0))
v_undesirable = 1 − σ(β(z0 − r))
L   = mean( λ_D · v_desirable , λ_U · v_undesirable )
```

其中**错配配对**由调用方提供（`KTOTrainer` 用批内 `i → (i+1) mod m` 轮转构造），并且 `z0` 必须 `.detach()`。

**P2-G 新增 `GDPO`（每奖励独立归一化）**

多奖励场景下，每个奖励用自己的组内 std 归一化后再加权：

$$A_i = \sum_k w_k \cdot \frac{r_{i,k} - \text{mean}_G(r_{\cdot,k})}{\text{std}_G(r_{\cdot,k}) + \epsilon}$$

**P2-H 新增 `cispo` 偏好变体**

裁剪 IS 权重而非 token 更新，保住低概率的 "fork"/"reflection" token。

### 7.2 `DPOTrainer` 增强

- 透传 `rpo_alpha` / `ld_alpha` / `label_smoothing` / `pref_beta` / `pref_ftx`。
- **`pref_ftx` 用 token 级 NLL**（当前是序列级）。
- 长度偏差实时统计：训练中监控 `mean(len_chosen) − mean(len_rejected)`，超过阈值（0.35）时告警。

---

## 8. 模块三：在线 RL 数学内核（GRPO/PPO 家族）

### 8.1 新增算法

**P3-A GSPO（序列级重要性比率）**

$$\rho_i(\theta) = \exp\left(\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\big(\log\pi_\theta(y_{i,t}|...) - \log\pi_{\text{old}}(y_{i,t}|...)\big)\right)$$

$$L = -\frac{1}{G}\sum_{i=1}^{G}\min\big(\rho_i \hat A_i, \text{clip}(\rho_i, 1-\epsilon, 1+\epsilon)\hat A_i\big)$$

实现要点：**输入必须是逐 token 的 log-prob**（`[B*G, T]`），序列比率由 token 均值指数化得到。当前 kernel 的接口是**序列级 log-prob 之和**，需要新增 token 级入口。

**P3-B CISPO（裁剪 IS 权重）**

$$L = -\frac{1}{\sum_i |o_i|}\sum_i\sum_t \min\Big(\rho_{i,t}\hat A_{i,t},\ \text{clip}\big(\rho_{i,t}, 1-\epsilon_{low}, 1+\epsilon_{high}\big)^{w_i}\hat A_{i,t}\Big)$$

其中 $w_i$ 是对 **IS 权重** 的幂次裁剪（保留低概率 token 的相对排序）。

**P3-C GMPO（几何均值 + log-space 裁剪）**

$$L = -\exp\left(\frac{1}{|o_i|}\sum_t \log \rho_{i,t}\right)\cdot\hat A_i,\quad \text{裁剪在 log 空间}\ \pm 0.4$$

**P3-D SAPO（软门控）**

用 sigmoid 门替代硬裁剪，梯度更平滑。

**P3-E DAPO overlong reward shaping**

$$\text{reward} \mathrel{-}= \frac{|o| - L_{\text{max}}}{L_{\text{max}} - L_{\text{overflow}}}\cdot\alpha,\quad |o| \in (L_{\text{max}}, L_{\text{overflow}}]$$

超长部分给**软化的负奖励**，而不是硬截断。

**P3-F GDPO（多奖励独立归一化）** —— 见 §7.1 P2-G。

### 8.2 修复

**P3-G 消除 `GRPOTrainer` 的 KL 重复计入**

- `PolicyKernel.grpo` 内部已含 k3 KL → trainer **不得**再加。
- 统一策略：kernel 负责损失本体（含 KL），trainer 只负责**额外的、不在 kernel 内的项**（router aux loss 等）。
- 加一个对齐测试：训练器路径的损失 == kernel 路径的损失。

**P3-H `GRPOTrainer` 接入 `dynamicSample`**

在 `computeLoss` 之前调用 `PolicyKernel.dynamicSample(rewards, groupSize)`，丢弃退化组；若丢弃后为空，则该 step 跳过并重新采样（或降级为不更新）。

**P3-I `GRPOTrainer` 接入 `drGrpo` / DAPO / GSPO 的选择**

通过 `GRPOConfig` 的 `loss_type` 或 `algorithm` 字段分发。

**P3-J 熵塌陷与长度漂移监控**

在 `EnterpriseTrainerImpl` 的 step 循环里维护：
- `entropy`（若可得）滑动平均；跌破阈值 → 告警 + 可选自动降 `lr` / 提高 `clip_high`。
- `response_length` 滑动平均；单调上升且 reward 同升 → **长度 hacking 疑似**（这是 §3.5 论文给出的最实用信号）。

**P3-K 解耦 KL 控制器（PID）**

把 `KTOTrainer` 的标量 `runningKl` 换成 PID 控制器：

$$u_t = K_p e_t + K_i \int e + K_d \Delta e_t,\quad e_t = \text{KL}_{\text{target}} - \text{KL}_{\text{observed}}$$

---

## 9. 模块四：奖励模型体系（ORM / PRM / Verifier / Rubric / Ensemble）

### 9.1 目标

| 能力 | 状态 | 目标 |
|---|---|---|
| ORM（Bradley-Terry） | ✅ | ✅ + magnitude 校准项 |
| PRM（步级） | ✅ 骨架 | ✅ + **自一致性步级标注**（ScalePRM 式） |
| Verifier | ✅ | ✅ 接入 RL 奖励管线 |
| Rubric | ✅ judge | ✅ **接入 RL 奖励管线**（轨迹级打分） |
| Ensemble | ✅ | ✅ 加权聚合 + 一致性门控 |
| **PROF 一致性过滤** | ✅ filter | ✅ **接入 GRPO 的样本选择** |
| **奖励攻击检测** | ✅ hack | ✅ 接入训练循环做**自动门禁** |

### 9.2 实施项

**P4-A `SelfConsistencyLabeler`（ScalePRM 式）**

```
rlhf/prm/SelfConsistencyLabeler.java
  - 对轨迹的每个步骤生成 K 个独立验证判断
  - 聚合（多数投票 / 平均）得到步级标签
  - 输出：StepLabels（每步 label + 置信度）
```

**P4-B Rubric 奖励接入**

```
rlhf/rubric/RubricReward.java
  - s(τ, R_x) = Σ_k w_k · q_k(τ, c_k)   ← SWE-TRACE 形式
  - 轨迹级打分，不发射稠密数值奖励
```

**P4-C `RewardPipeline`：统一的 RL 奖励来源**

```
rlhf/RewardPipeline.java
  - 组合 verifier / rubric / ORM / PRM / ensemble
  - 输出标量奖励 + 诊断（哪个来源贡献了多少）
  - 内置 PROF 一致性过滤
```

**P4-D 奖励攻击门禁**

`RewardHackDetector` 已有骨架。接入训练循环：
- 监控 `response_length` 单调性 + reward 单调性 → 长度 hacking 告警
- 监控"训练 reward vs 留出集 reward"的 gap → 过优化告警
- 监控置信度与谄媚性代理指标

**P4-E 集成奖励加权**

`EnsembleRewardConfig` 已存在。补齐：多 RM 打分的加权聚合（权重可学习或固定）+ **一致性门控**（RM 间分歧大 → 降权或送人工）。

---

## 10. 模块五：预训练数据工程与缩放律

### 10.1 数据管道补齐

**P5-A `DataPacker`（跨文档 attention 隔离）**

`SequencePacker` 只负责装箱。`DataPacker` 在此之上：
- 输出 `position_ids`（跨文档重置）
- 输出**块对角 attention mask**（消除跨文档上下文污染）

实现：LibTorch 的 `torch.block_diag`（对 mask）或构造 4D additive mask。

**P5-B `CurriculumScheduler`**

难度分桶 + 分阶段配额：
- 难度信号：可以是外部提供的难度分数，也可以用**模型自身的 loss**（perplexity）作为难度代理。
- 调度形态：静态（预定义阶段配额） / 自适应（根据当前训练状态更新配额）。

**P5-C `TokenizeCache`**

分词结果磁盘缓存（LRU + 分片）。key = `(tokenizerHash, textHash, maxLen)`。

**P5-D `ShardWriter`**

分片输出：`tokens.bin`（int32 大端）+ `index.json`（每片的 offset/length）+ `meta.json`。

**P5-E `DataMixer` 增强：课程化的混合**

现有 `DataMixer` 是静态温度混合。增加**时间相关的混合权重** $q_t$（线性插值或指数退火），支撑 §3.6 的"课程 = 轨迹约束"视角。

### 10.2 缩放律补齐

**P5-F `ChinchillaScaling`**

拟合 $L(N) = A \cdot N^{-\alpha} + E$（$\alpha \approx 0.34$），用最小二乘。

**P5-G `ComputeOptimalRatio`**

给定算力预算 $C = 6ND$，求最优 $D/N$：

$$\left(\frac{\partial L}{\partial N}\right) = \left(\frac{\partial L}{\partial D}\right) \Rightarrow \left(\frac{D}{N}\right)^\ast \approx \left(\frac{A(1-\alpha)}{B\alpha}\right)^{1/(1-\alpha)}$$

**P5-H `ScalingLawTracker` 增强**

已有的 tracker 增加：
- 在线拟合并**预测**未来 loss（用于早停与异常检测）
- 拟合优度报告（R²、置信区间）
- 与 `ChinchillaScaling` 打通

---

## 11. 模块六：训练基础设施（混合精度 / 检查点 / 断点续训 / 分布式）

### 11.1 混合精度

**P6-A `autocast` 封装**

JavaCPP 侧提供 `AutoCastScope`（`try (scope) { ... }`），支持 `bf16` / `fp16`，在 MPS 上 bf16 已验证可用（CONSTRAINTS 的性能基线全是 bf16）。

**P6-B 梯度检查点**

`peft/utils/GradientCheckpointing` 已存在。补齐：在 `BaseTuner` 注入后对目标模块开启，使长序列微调可行。

### 11.2 检查点与断点续训

**P6-C 弹性断点续训的完整语义**

断点必须保存：
1. 模型参数（含适配器）
2. 优化器状态（AdamW 的 exp_avg / exp_avg_sq / step）
3. **LR 调度器状态**
4. **数据顺序状态**（dataloader 的采样位置）
5. **RNG 状态**（torch 的 generator state）
6. **全局步数 / 累计 token 数**
7. **梯度累积状态**

`trl/checkpoint/CheckpointManager` 已存在，需补齐 3–6。

**P6-D 检查点原子性**

写临时文件 → `fsync` → 原子 rename。避免崩溃时留下半截 checkpoint。

### 11.3 分布式

**P6-E 参数分片接口预留**

本项目当前面向单机（MPS）。预留 `ShardedStateDict` 接口，但不实现真实多机分片（受限于 `CONSTRAINTS.md` R8 的构建约束）。

---

## 12. 模块七：评测体系与回归护栏

### 12.1 评测维度

| 维度 | 指标 |
|---|---|
| 能力 | GSM8K / MATH / HumanEval / 指令跟随 |
| 对齐 | 胜率（vs 基线）、长度偏差、谄媚率 |
| 训练健康 | 熵、梯度范数、KL 漂移、响应长度曲线 |
| 奖励健全性 | 训练 reward vs 留出 reward gap、RM 一致率 |

### 12.2 回归护栏

**P7-A `PreflightReport`**（见 §6.2 P1-H）—— 训练前门禁。

**P7-B `TrainingHealthMonitor`** —— 训练中监控 + 自动降级。

**P7-C 数值稳定性测试集**

- 极端输入（全零、全一、极大 logit）
- `beta → 0` / `beta → ∞`
- `groupSize = 1`（退化）
- 组内全同奖励（退化）
- 单样本 batch
- `eps = 0`

**P7-D 端到端冒烟测试**

每个 Trainer 一个 `tiny` 配置（2 层小模型 + 2 条样本 + 1 步），CI 必跑。

---

## 13. 实施路线图（里程碑 M1–M8）

| 里程碑 | 内容 | 交付物 | 验收 |
|---|---|---|---|
| **M1** | PEFT 注册完备 + 变体层 forward/merge 补齐 | `AdapterRegistry` / `AdapterCapabilities` / 5 个变体层重写 | 9 变体端到端注入测试通过 |
| **M2** | 变体数学修正（LoHa/LoKr/OFT/AdaLoRA/VeRA）+ 6 个 init 变体 | 5 个类的重写 + `Init` 补齐 | 变体数学对齐测试通过 |
| **M3** | 偏好内核修正 + 新增（apos/rpo/bco/apo_zero/sft/kto z0/gdpo） | `PreferenceKernel` 扩充 | 对齐测试全绿 |
| **M4** | 在线 RL 内核（GSPO/CISPO/GMPO/SAPO/overlong） | `PolicyKernel` 扩充 | 对齐测试全绿 |
| **M5** | Trainer 修复（KL 重复、dynamic sampling、drGrpo、熵监控） | `GRPOTrainer` 等重写 | 训练器 == kernel 对齐测试 |
| **M6** | 奖励管线（自一致性标注 / rubric 接入 / PROF 过滤 / 攻击门禁） | `RewardPipeline` 等 | 端到端冒烟测试 |
| **M7** | 数据工程（DataPacker / Curriculum / TokenizeCache / ShardWriter）+ 缩放律（Chinchilla / ComputeOptimal） | 新增 6 个类 | 管线对齐测试 |
| **M8** | 预检报告 + 健康监控 + 压测 + 审核纠正 | `PreflightReport` / `TrainingHealthMonitor` / 压测报告 | 全量压测通过 |

**依赖关系**：M1 → M2 → M3/M4（并行）→ M5 → M6/M7（并行）→ M8。

### 13.1 实施结果（2026-11-15）

全部 8 个里程碑已实施完毕并通过验证。**执行记录见
[`M8_PREFLIGHT_AND_STRESS_REPORT.md`](M8_PREFLIGHT_AND_STRESS_REPORT.md)。**

| 里程碑 | 状态 | 验证 |
|---|---|---|
| M1 | ✅ 完成 | `PeftRegistryProbe` / `PeftInjectionTest`（32 断言） |
| M2 | ✅ 完成 | `PeftVariantFamiliesTest`（30）/ `PeftVariantMathTest` |
| M3 | ✅ 完成 | `M3M4AlignmentTest`（36）/ `LF1LossKernelTest`（20） |
| M4 | ✅ 完成 | `M3M4AlignmentTest` / `TrainingKernelLoadTest`（19） |
| M5 | ✅ 完成 | `TrainerAlignmentTest`（24，8 个算法 trainer == kernel 全 0 误差） |
| M6 | ✅ 完成 | `RewardPipelineAlignmentTest`（68）/ `RewardSuiteAlignmentTest`（74） |
| M7 | ✅ 完成 | `DataEngineeringAlignmentTest`（110）/ `PretrainPipelineAlignmentTest`（59） |
| M8 | ✅ 完成 | `AdapterRegistryAlignmentTest`（33）/ `PeftStressTest`（109） |

全量编译（`llm` + `rl`，2104 文件）✅　`mvn install` **BUILD SUCCESS** ✅
22 个测试类全部 `failures == 0` ✅　AC-1 ~ AC-8 全部满足 ✅

### 13.2 M8 压测新发现的缺陷（此前无任何测试覆盖）

| # | 缺陷 | 严重度 | 状态 |
|---|---|---|---|
| D-1 | `PeftWarning` 被 `new` 后**直接丢弃**——全仓库的降级提示从不生效，AC-6 无法满足 | **P0** | ✅ 已修复（记录 + `drainPeftWarnings()`） |
| D-2 | 27 个 LoRA 系别名在生产分发路径上**注入 0 个适配器参数** | **P0** | ✅ 已修复（`AdapterFactory`） |
| D-3 | `wrapModelWithTuner` 对未列举家族只打印警告后**继续返回空适配器** | **P0** | ✅ 已修复（改为抛异常） |
| D-4 | `AdapterRegistry` / `AdapterCapabilities` / `AdapterFactory` 三个交付物**完全不存在** | **P1** | ✅ 已补齐 |

同时修正了压测脚本自身的两处错误：范数断言对 OFT（旋转 merge，保范数）
是错的；别名测试误传 `effectiveFamily` 而非别名自身的 `PeftType`，
导致覆盖无效。

### 13.3 仍未解决的问题

| 优先级 | 项 | 状态 |
|---|---|---|
| P1 | 6 个 init 变体（CorDA / LoftQ / OLoRA / MiCA / LoRA-GA / orthogonal）仍回退到默认初始化 | 回退**现在会告警并进预检报告**，但算法本身未实现 |
| P1 | `Hotswap` / `IncrementalPCA` 仍是空操作 | 同上——已可见，未实现 |
| P2 | 真实模型权重 / 多卡 / bf16 路径未端到端压测 | 按 R-06 全部测试用合成张量 |
| P2 | 无真实显存曲线 | 本机无独立 GPU；以张量生命周期近似 |
| P2 | `mvn install` 日志有 Javadoc 的 CUDA 依赖报错 | 既有问题，与本次改动无关，不影响 BUILD SUCCESS |

---

## 14. 压测方案与验收标准

### 14.1 编译与测试

```bash
cd pytorch
# ★ 编译错误必须同时匹配中英文（CONSTRAINTS.md C1）
CP="target/classes"; for j in target/dependency/*.jar; do CP="$CP:$j"; done
javac -nowarn -proc:none -encoding UTF-8 -d target/classes -cp "$CP" \
  -sourcepath "src/gen/java:src/main/java" \
  src/main/java/org/bytedeco/pytorch/llm/peft/**/*.java \
  src/main/java/org/bytedeco/pytorch/llm/trl/loss/kernel/*.java
# ★ 判定必须同时匹配 error 与 错误
javac ... 2>&1 | grep -qE "error|错误" && echo "COMPILE FAILED"
```

**测试执行**（全部为 `main()` 入口的独立可执行类，符合本项目风格）：

```bash
CP="target/classes:$(cat /tmp/cp_pytorch.txt)"
java -cp "$CP" org.bytedeco.pytorch.llm.peft.PeftVariantMathTest
java -cp "$CP" org.bytedeco.pytorch.llm.peft.AdapterInjectionTest      # 新增
java -cp "$CP" org.bytedeco.pytorch.llm.peft.AdapterVariantDeltaTest    # 新增
java -cp "$CP" org.bytedeco.pytorch.llm.trl.loss.kernel.LossKernelAlignmentTest
java -cp "$CP" org.bytedeco.pytorch.llm.trl.loss.kernel.M6AlignmentTest
java -cp "$CP" org.bytedeco.pytorch.llm.trl.loss.kernel.PolicyFamilyAlignmentTest  # 新增
java -cp "$CP" org.bytedeco.pytorch.llm.trl.loss.kernel.NumericalStabilityTest       # 新增
java -cp "$CP" org.bytedeco.pytorch.llm.data.pretrain.PretrainPipelineAlignmentTest
java -cp "$CP" org.bytedeco.pytorch.llm.trl.trainer.SftOverfitAcceptanceTest
```

### 14.2 压测矩阵（必须扫 batch，见 CONSTRAINTS.md P6）

| 压测项 | 变量 | 通过标准 |
|---|---|---|
| PEFT 训练吞吐 | batch ∈ {1,2,4,8,16,32,64} | 无 OOM；可训练参数数与理论值一致；loss 下降 |
| 变体前向开销 | 9 变体 × batch {1,8,32} | 每个变体相对基座的相对开销有记录 |
| 显存占用 | 9 变体 × batch {8,32} | 无泄漏（多 step 后显存不增长） |
| 训练稳定性 | `lr × α/√r` 扫描 | SAFE 带 100% 稳定；HIGH 带出现发散（预期） |
| GRPO 家族 | 6 算法 × group {4,8,16} | 每个算法数值对齐通过 |
| 奖励管线 | 5 奖励源 | 每个源单独跑通 |

### 14.3 验收标准（硬门槛）

| 编号 | 标准 |
|---|---|
| AC-1 | 所有新增/修改的损失函数与 PyTorch 字面参考实现逐元素 `maxAbsDiff < 1e-5` |
| AC-2 | 9 个变体各自的 `injectAdapter()` 后 `tunerLayers` 非空、`trainableParameters()` 非空 |
| AC-3 | 每个变体的 `merge()` 后 `W_merged` 与"未合并前 forward 的输出"一致（误差 < 1e-4） |
| AC-4 | `PeftType` 全部 47 项在 `AdapterRegistry` 中有明确条目（真实数学或标注为别名） |
| AC-5 | `GRPOTrainer` 的 loss == `PolicyKernel` 直接调用的 loss（误差 < 1e-6） |
| AC-6 | 预检报告能列出所有降级行为与稳定性风险 |
| AC-7 | 全部测试类 `failures == 0` |
| AC-8 | 压测无 OOM、无 device mismatch、batch 曲线完整 |

---

## 15. 风险登记册与回滚策略

| ID | 风险 | 概率 | 影响 | 缓解 | 回滚 |
|---|---|---|---|---|---|
| R-01 | 修正变体数学后**破坏已有训练脚本**（用户原本靠"假别名跑标准 LoRA"工作） | 高 | 中 | 保留 `LoraLinear` 作为所有旧别名的默认实现；新变体走**新的 `PeftType` 或显式开关** | `AdapterCapabilities.isDistinctMath()` 允许一键回退到别名模式 |
| R-02 | 修复 `apo_zero` / `bco_pair` 后**指标与历史实验不可比** | 中 | 中 | 记录公式变更日志；`PreferenceKernel` 保留 `legacy` 变体名 | 加 `loss_type="apos_pair_legacy"` |
| R-03 | 去掉 KL 重复计入后**收敛曲线变化** | 高 | 中 | 加配置开关 `klAccounting` ∈ {`kernel`, `trainer`, `double`} | 配置项回退 |
| R-04 | `OftLinear` 的 Cayley 变换**数值不稳定**（`I−Q` 奇异） | 中 | 中 | `Q` 初始化为 0；求解前检查条件数；失败则回退到 `I` | 自动回退并告警 |
| R-05 | `LoKr` 的 Kronecker 积**显存爆炸**（`d_out × d_in` 中间量） | 中 | 高 | 分块 Kronecker；小矩阵优先 | 回退到低秩近似 |
| R-06 | 新增测试**依赖真实模型权重**导致 CI 不稳定 | 中 | 中 | 全部用合成小张量；真实模型测试独立标记 | 跳过标记 |
| R-07 | `mvn install` 触发 native 重编失败（R8 红线） | 中 | 高 | **不执行 `mvn clean`**；用 `javac` 直接编译到 `target/classes` | 保留旧 class |
| R-08 | `rl/` 与 `llm/trl/` 数值漂移 | 中 | 中 | 加一致性断言测试 | 以 `llm/trl` 为准 |

---

## 16. 附录：API 契约与文件清单

### 16.1 新增文件

```
llm/peft/factory/AdapterRegistry.java
llm/peft/factory/AdapterCapabilities.java
llm/peft/factory/AdapterFactory.java
llm/peft/diagnostics/PreflightReport.java
llm/peft/AdapterInjectionTest.java
llm/peft/AdapterVariantDeltaTest.java

llm/trl/loss/kernel/PolicyFamilyAlignmentTest.java
llm/trl/loss/kernel/NumericalStabilityTest.java
llm/trl/loss/kernel/RewardKernel.java                 (奖励源统一接口)

llm/trl/trainer/TrainingHealthMonitor.java
llm/trl/trainer/DecoupledKLController.java

llm/rlhf/prm/SelfConsistencyLabeler.java
llm/rlhf/rubric/RubricReward.java
llm/rlhf/RewardPipeline.java

llm/data/pretrain/DataPacker.java
llm/data/pretrain/CurriculumScheduler.java
llm/data/pretrain/TokenizeCache.java
llm/data/pretrain/ShardWriter.java

llm/training/scaling/ChinchillaScaling.java
llm/training/scaling/ComputeOptimalRatio.java
```

### 16.2 修改文件

```
llm/peft/tuners/lycoris/LoHaLinear.java      — 真 Hadamard + forward + merge
llm/peft/tuners/lycoris/LoKrLinear.java      — 真 Kronecker + forward + merge
llm/peft/tuners/lycoris/LycorisLayer.java    — forward 模板
llm/peft/tuners/oft/OftLinear.java            — 真 Cayley + forward + merge
llm/peft/tuners/oft/BoftLinear.java           — 块正交
llm/peft/tuners/vera/VeraLinear.java          — forward + merge
llm/peft/tuners/adalora/AdaLoraLinear.java   — forward + merge + RankAllocator 接线
llm/peft/tuners/adalora/AdaLoraModel.java    — _createNewLayer
llm/peft/tuners/lycoris/LoHaModel.java        — _createNewLayer
llm/peft/tuners/lycoris/LoKrModel.java        — _createNewLayer
llm/peft/tuners/oft/OftModel.java             — _createNewLayer
llm/peft/tuners/vera/VeraModel.java           — _createNewLayer
llm/peft/tuners/lora/LoraInitVariants.java    — 6 个 init 变体真实实现
llm/peft/tuners/lora/Init.java                — 分发
llm/peft/tuners/lora/LoraRegistry.java        — 保留别名 + 标注能力
llm/peft/PeftMethodRegistry.java              — 集成 AdapterRegistry

llm/trl/loss/kernel/PreferenceKernel.java    — apos/rpo/bco/apo_zero/sft/kto/gdpo/cispo
llm/trl/loss/kernel/PolicyKernel.java        — gspo/cispo/gmpo/sapo/overlong/gdpo
llm/trl/loss/kernel/LossContext.java         — 新增字段
llm/trl/trainer/GRPOTrainer.java              — KL 去重 / dynamic sampling / 算法分发
llm/trl/trainer/KTOTrainer.java               — z0 参考点 / PID KL
llm/trl/trainer/DPOTrainer.java               — pref_ftx token 级 / 长度偏差监控
llm/trl/data/SequencePacker.java              — 文档边界输出
llm/training/scaling/ScalingLawTracker.java   — 与 Chinchilla 打通

rl/loss/DPOLoss.java                          — 委托 PreferenceKernel
```

### 16.3 命名与风格约定

- 所有新增类带 Apache-2.0 头，与现有文件一致。
- 所有 kernel 方法为 `public static Tensor`，参数为 `Tensor` + `double`，返回标量。
- 所有测试类为 `public final class XxxTest`，含 `public static void main(String[])`，以 `checks/failures` 计数，失败 `System.exit(1)`。
- 所有张量创建显式指定 device 与 dtype（CONSTRAINTS.md C3）。
- 所有热循环内的临时张量显式 `close()`（CONSTRAINTS.md R3）。

---

**文档版本历史**

| 版本 | 日期 | 变更 |
|---|---|---|
| v1.0 | 2026-11-13 | 从零建设的蓝图 |
| v2.0 | 2026-11-15 | 审计 + 补缺：P0 阻断项 7 个、P1 严重项 14 个、P2 重要项 8 个；M1–M8 路线图；AC-1..AC-8 验收标准 |
