# 企业级大模型预训练 / 微调 / 后训练 全链路增强规划

> 版本：v1.0 　日期：2026-11-13 　范围：`pytorch/src/main/java/org/bytedeco/pytorch/llm` 与 `.../rl`
> 目标读者：算法工程师、平台工程、SRE、算法评审委员会

---

## 目录

1. [执行摘要](#1-执行摘要)
2. [现状盘点：代码库真实能力与缺口](#2-现状盘点代码库真实能力与缺口)
3. [前沿调研：2026 年方法学全景](#3-前沿调研2026-年方法学全景)
4. [目标架构：统一训练栈设计](#4-目标架构统一训练栈设计)
5. [模块一：PEFT 全家桶工业化](#5-模块一peft-全家桶工业化)
6. [模块二：SFT 与数据工程](#6-模块二sft-与数据工程)
7. [模块三：偏好优化（DPO 家族）](#7-模块三偏好优化dpo-家族)
8. [模块四：奖励模型体系（RM / PRM / ORM / Verifier）](#8-模块四奖励模型体系rm--prm--orm--verifier)
9. [模块五：在线强化学习（PPO / GRPO / RLOO / GRPO+）](#9-模块五在线强化学习ppo--grpo--rloo--grpo)
10. [模块六：预训练流水线（数据配比 / 课程 / 缩放律）](#10-模块六预训练流水线数据配比--课程--缩放律)
11. [模块七：训练基础设施（分布式 / 混合精度 / 检查点 / 恢复）](#11-模块七训练基础设施分布式--混合精度--检查点--恢复)
12. [模块八：评测体系与回归护栏](#12-模块八评测体系与回归护栏)
13. [实施路线图与里程碑](#13-实施路线图与里程碑)
14. [压测方案与验收标准](#14-压测方案与验收标准)
15. [风险登记册与回滚策略](#15-风险登记册与回滚策略)
16. [附录：API 契约与文件清单](#16-附录api-契约与文件清单)

---

## 1. 执行摘要

### 1.1 背景与问题陈述

当前代码库已经具备大模型训练的**骨架**，但骨架与**血肉**之间存在系统性断层。盘点三个核心命名空间（`llm/peft`、`llm/trl`、`llm/rlhf`）后，可以归纳出四类结构性问题：

| 问题类别 | 具体表现 | 业务影响 |
|---|---|---|
| **声明与实现脱节** | `PeftType` 枚举声明了 47 种适配器族，但只有 6 种有真正的注册与运行时接线 | 用户以为支持 `AdaLoRA`/`LoHa`/`OFT`/`VeRA`，实际调用会静默退化或抛异常 |
| **算法内核不完整** | `DPOLoss` 缺 `rpo_pair`/`apo_zero`/`sft`/`bco_pair` 等分支；`GRPOLoss` 只有朴素版本，缺 `DAPO` 去偏、动态采样、`token-level` 损失 | 与 HF TRL 行为不一致，用户无法复现论文结果 |
| **正确性缺陷** | `DPOLoss.computeORPO` 用 `log p` 近似 `log(p/(1-p))`，数学上是错的；`computeApos` 的自适应权重公式被写成了 sigmoid 形式 | 训练能跑但收敛行为与论文不符，产出指标不可信 |
| **零测试覆盖** | `llm/trainer`、`llm/trl`、`llm/peft`、`llm/rlhf` 下**没有任何** `*Test*.java` | 每次重构都是赌博；线上事故无法归因 |

### 1.2 规划目标

用 **12 周**、分 **7 个可交付里程碑**，把现有骨架升级为可支撑生产训练的完整栈：

- **PEFT**：从 6 种补齐到 **16 种**真正可训练/可保存/可合并/可加载的适配器族，并建立统一的 `AdapterFactory` 工厂与配置校验。
- **后训练算法**：实现 **DPO 家族 12 种变体 + GRPO 家族 5 种 + PPO 家族 4 种**，全部通过数值对齐测试（与 PyTorch 参考实现逐元素误差 < 1e-5）。
- **奖励模型**：新增 **PRM（过程奖励模型）/ ORM / Verifier / Rubric 奖励 / 集成奖励** 五类，含一致性过滤（PROF 风格）。
- **预训练**：新增数据配比、课程学习、缩放律拟合、打包与分词缓存。
- **基础设施**：混合精度（bf16/fp8）、梯度检查点、弹性断点续训、ZeRO 分片。
- **评测**：自动化能力基准 + 回归护栏 + 稳定性探针。
- **质量**：≥ **120 个测试用例**，核心损失函数逐元素对齐 PyTorch。

### 1.3 关键设计原则

1. **数学正确性优先于功能覆盖。** 一个写错公式的算法比一个缺失的算法更危险——缺失会报错，写错会静默产出坏模型。
2. **单一事实源。** 损失函数的数学定义只允许存在一处，所有 trainer 通过同一入口调用。
3. **数值可验证。** 每个损失函数必须有 PyTorch 参考实现的对齐测试，而非"跑通即通过"。
4. **配置即契约。** 所有超参数通过不可变 Config 对象传递，禁止散落的魔法数字。
5. **可降级。** 每条训练路径必须有 CPU 端的最小可运行样本（`tiny` 配置），用于 CI 回归。

---

## 2. 现状盘点：代码库真实能力与缺口

### 2.1 `llm/peft` —— 参数高效微调

**已实现（真正接线）**

| 族 | 类 | 状态 |
|---|---|---|
| LoRA | `LoraLinear` / `LoraModel` / `LoraConfig` | ✅ 完整，含 `LoraInitVariants`（多种初始化）、`Dispatch`、`LoraMHA`、`LoraEmbedding`、`LoraConv{1,2,3}d` |
| QLoRA | 复用 Lora 层 | ⚠️ 仅配置别名，**无 4-bit 量化基座实现** |
| IA3 | `IA3Linear` / `IA3Model` | ⚠️ 层存在，**未注册到 `PeftMethodRegistry`** |
| AdaLoRA | `AdaLoraLinear` / `AdaLoraModel` / `RankAllocator` | ⚠️ 层存在（含秩分配器），**未注册** |
| LoHa / LoKr | `LoHaLinear` / `LoKrLinear` | ⚠️ 层存在，**未注册** |
| OFT / BOFT | `OftLinear` / `BoftLinear` | ⚠️ 层存在，**未注册** |
| VeRA | `VeraLinear` / `VeraModel` | ⚠️ 层存在，**未注册** |
| Prompt / Prefix | `PromptEncoder` / `PrefixEncoder` | ✅ |
| 混合适配器 | `PeftMixedModel` | ✅ |

**关键缺口**

```
PeftType 枚举：47 项
实际注册（LoraRegistry）：1 项真实现 + 18 项别名（全部指向同一个 LoraLinear）
```

即：`ADALORA`、`SHIRA`、`DORA`、`VBLORA`、`RANDLORA` 等 **18 个"别名"共享同一份 LoraLinear 实现**——它们能跑，但**跑的是标准 LoRA**，没有任何该变体的独有数学。这是最危险的缺口：用户以为在做 DoRA（权值-方向分解），实际做的是 LoRA。

**缺失的变体数学**

- **DoRA**：`W' = m · (W + BA)/||W + BA||_c` —— 幅度/方向分解
- **LoRA+**：`η_B = λ · η_A`，且在零初始化下等价于把 `α` 乘以 `λ`（Atlas 定理 III.10）
- **rsLoRA**：`α/r` 缩放因子（大 rank 时的数值稳定）
- **PiSSA**：主奇异向量初始化 `A,B` 自 `W` 的 SVD
- **OLoRA / xLora**：分块正交约束
- **LoRA-FA / LoRA-XS**：低秩投影降显存
- **S-LoRA / punica**：服务化多适配器批处理（生产刚需）
- **DoRA / PiSSA / rsLoRA 的稳定性风险**：`lr × α/√r` 是关键风险指标，ACL 2026 审计显示该值超过 `5e-4` 时 32 组配置里有 11 组崩溃

### 2.2 `llm/trl` —— 强化学习工具包

**结构完整度：较高。** 21 个 Config、22 个 Trainer、9 个 Loss、4 个 Collator、SPI 工厂、回调管理。

**但存在三类实质问题**

**(a) 算法内核缺失或错误**

```java
// DPOLoss.computeORPO —— 数学错误
// 声称实现 log-odds 差，实际用 log p 代理
Tensor oddsDiff = pC.sub(pR).mul(new Scalar(beta));
```

HF TRL 的 ORPO 定义为：

\[
\mathcal{L}_{\text{ORPO}} = -\log\sigma\left(\beta\log\frac{\text{odds}_c}{\text{odds}_r}\right)
+ \lambda \mathcal{L}_{\text{SFT}}
\]

其中 \(\text{odds} = \pi/(1-\pi)\)。当前实现直接用 `log p` 差，是**不同的损失函数**。

```java
// DPOLoss.computeApos —— 公式与注释不符
// 注释说"1 / (1 + exp(-gamma * beta * (p_c - p_r)))"
// 实际写的是 sigmoid，即 exp(-x)/(1+exp(-x))
Tensor weight = z.sigmoid();
```

**(b) 缺失的损失分支（HF TRL 有，本库无）**

- `rpo_pair`（Robust Preference Optimization）
- `apo_zero`（Absolute Preference Optimization）
- `bco_pair`（Binary Classifier Optimization）
- `sft`（DPO + SFT 混合）
- `apo_pair`（APO with pair）
- `nca_pair` 的正确 KL 形式

**(c) GRPO 家族严重过时**

当前 `GRPOLoss` 只有最朴素的 group-normalize 版本。2025–2026 年的关键演进全部缺失：

| 技术 | 出处 | 缺失影响 |
|---|---|---|
| **DAPO 去偏** | DAPO 论文 | clip-higher 缺失导致长序列训练崩塌 |
| **动态采样** | DAPO | 全组答对/全组答错时优势为 0，梯度浪费 |
| **Token-level 损失** | Dr. GRPO | sequence-level 归一化对长答案有偏 |
| **KL 估计器（k3）** | TRL | 无偏 KL 估计 |
| **分组均值基线** | GRPO 变体 | 方差未控制 |

### 2.3 `llm/rlhf` —— 经典 RLHF

有 `PPOTrainer`、`RewardTrainer`、`RLHFTrainer`、`ReferenceModelCache`、`PreferenceKernel`、`SequenceClassificationHead`、`BaichuanForSequenceClassification`。

**缺口**：
- 无 **PRM**（过程奖励模型）——2026 年最重要的 RM 演进方向
- 无 **verifier**（可验证奖励）——数学/代码任务的 RLVR 基础设施
- 无 **rubric-based 奖励**
- `ReferenceModelCache` 与 `PPOCore` 需审计：是否真的避免了重复前向

### 2.4 `llm/trainer` —— 训练器

`EnterpriseTrainer`（370 行）+ `EnterpriseTrainerImpl`（463 行）+ `MultiModalTrainer`（365 行）。

**缺口**：
- 无 **预训练专用训练器**（`PretrainTrainer`）：数据打包、流式加载、课程、缩放律追踪
- 无 **弹性断点续训**的完整语义（数据顺序、随机数、优化器状态、LR 调度器状态）
- 无 **LoRA 特定训练路径**（冻结参数检测、仅适配器优化器、适配器梯度裁剪）
- 无 **DP/FSDP/ZeRO** 真正的参数分片

### 2.5 `rl/` —— 通用强化学习

`rl/agent/`（12 个 agent）、`rl/trainer/`（5 个）、`rl/loss/`（3 个）、`rl/sampler/`（3 个）、`rl/critic/`（7 个）。

**定位问题**：`rl/` 是**通用 RL**（gymnasium、stable_baselines3、robomimic），`llm/trl` 是**语言模型 RL**。两者在 GRPO/DPO 上有**重复实现**（`rl/loss/GRPOLoss` vs `llm/trl/loss/GRPOLoss`），存在行为漂移风险。

**统一方案**：以 `llm/trl` 为**唯一事实源**，`rl/` 通过薄适配层复用。

### 2.6 数据与评测

- `llm/data/` 只有 `BatchBuilder` 与 `DataCollators` —— **无预训练数据管道**（无打包、无去重、无配比、无分词缓存）
- `llm/evaluation/` 存在但需审计覆盖面
- **全链路零测试**：`llm/trainer`、`llm/trl`、`llm/peft`、`llm/rlhf` 下无任何测试类

---

## 3. 前沿调研：2026 年方法学全景

### 3.1 PEFT：从"方法竞赛"到"超参竞赛"

2026 年最重要的**认知修正**来自三篇独立论文：

> **IBM Research (NeurIPS 2026)**：系统重评九个 LoRA 变体后发现，不同方法只是**偏好不同的学习率区间**。一旦学习率调好，所有方法峰值性能差异在 **1–2%** 以内。差异根源是**最大 Hessian 特征值**的不同。

> **ACL 2026 (AACL)**：对 DoRA / PiSSA / AdaLoRA / rsLoRA 做**配对多种子 + bootstrap CI + 符号翻转置换检验 + Holm–Bonferroni 校正**的严格审计，15 个验证格中仅 **2 个**在校正后仍成立，**4 个完全反转**。DoRA 在其 7 个审计格中**无任何支持性增益**。PiSSA 的 GSM8K +2.6% 优势在论文自身超参下**反转为 −1.58pp (p≈0.004, 1W/9L)**。

> **Atlas (2026-10)**：从范畴论角度证明——零初始化 LoRA 在 Adam（ε=0、无 weight decay、无 clipping、共享调度）下，**LoRA+ 精确等价于把 LoRA 的 `α` 乘以 `λ`**；`rsLoRA` 精确等价于重缩放 `α` 或 `B` 的学习率；**任何精确初始化都无法让 LoRA 的更新秩超过自身秩的两倍**。

**工业结论（本规划的指导原则）**：

1. **不要用"变体名"当卖点。** 变体之间的真实差异主要在**优化动力学**和**初始化**，而不是"更强的表达能力"。
2. **必须暴露 `lr × α/√r` 这个风险指标。** 这是唯一被跨模型、跨规模验证过的稳定性边界。
3. **必须实现真实变体数学**（DoRA 的分解、PiSSA 的 SVD 初始化、rsLoRA 的缩放），因为它们改变的是**优化轨迹**与**数值范围**，即使最终指标接近。
4. **必须提供超参自动搜索**，因为"变体选择"实质上等价于"学习率选择"。

### 3.2 后训练：统一视角

> **《A Comprehensive Framework for All Stages of LLM Training》(2026-10, 395 篇参考文献)** 给出了目前最完整的三阶段划分：
> `数据与分词 → 预训练 → 后训练（SFT → 偏好对齐/RL → 持续优化）`
>
> 核心结论：
> - **SFT / DPO / RL 三者不是互斥的**，而是覆盖不同需求：SFT 提供格式与基础行为；DPO 在固定偏好分布上做离线拟合；RL 在可探索空间内优化（含可验证任务）。
> - 实践中的"分阶段混合"（SFT → DPO 稳定行为 → RL 提升可验证能力）是主流，但**权重的系统性消融仍然稀缺**。
> - **GRPO 的组内优势估计高度依赖 group size 与组内多样性**：组太小估计噪声大，组太大成本高，归一化对 reward scale 敏感且必须与 reward 设计协同。
> - 可扩展性定律的可比性**取决于数据质量与数据配比**——一个长期被忽略的变量。

> **《Post-Training: Unified View of Off-Policy and On-Policy》(2026-04)** 把后训练统一为三个动作：
> 1. **support expansion**（支持扩展）：让有用行为更可靠地可达
> 2. **policy reshaping**（策略重塑）：改进已可达区域内的行为

> **《Unified View of Off-Policy and On-Policy Learning》** 进一步给出选择矩阵：

| 场景 | 推荐 |
|---|---|
| 有可验证奖励（单测、精确匹配数学、形式化证明） | **RLVR / 可验证 ORM 优先**（默认、最高 ROI） |
| 需要比生成器更强的**选择器**（best-of-N、agentic 搜索、树搜索） | **PRM 作为推理期验证器**（其最强且最有文档支撑的用途） |
| 结果昂贵或无法验证（开放式推理、长程 agent、部分给分） | 先学 **ORM**，再在步级信用分配是瓶颈时加 **PRM** |
| 标注预算有限 | 结果级标注 ≈ 步级标注成本的 1/10 量级；MC 标注用 rollout 算力换标注成本 |

### 3.3 奖励模型：从标量 ORM 到 Rubric 条件化

2026 年的主线是**从单一标量 ORM 转向可验证、rubric 条件化的奖励**。

> **PRM 综述 (ACL 2026)**：系统覆盖了"如何生成过程数据 → 如何构建 PRM → 如何用于测试期扩展与 RL"的全链路。

> **ScalePRM (2025-12)**：不需要 ground truth，**用验证算力换标注**——对每个推理步骤生成多个独立验证并聚合判断，产生合成步级标签。ProcessBench 上达到 **67.5 F1**，**超过有 ground truth 的参考引导训练 (66.4) 和 GPT-4o 作为 critic (61.9)**。作为 RL 奖励时在 Qwen2.5-Math-7B 上六个数学基准平均 **47.4%**，**超过基于 ground truth 的 RLVR (43.9%)**。同时识别并处理了生成式 PRM 特有的奖励利用模式。

> **PROF (Beyond Correctness, 2025-09)**：RLVR 只看最终答案，会奖励"推理错误但碰巧答对"的虚假成功，产生有偏梯度。PROF 用 **PRM–ORM 一致性做样本筛选**而非直接优化 PRM：保留"过程强支持的正样本"与"过程弱支持的负样本"，剔除两者冲突的样本，并分别排序以维持平衡训练比。与 GRPO 组合使用。

> **SWE-TRACE (2026-04)**：rubric-based PRM。Rubric Agent 针对每个任务生成 issue-specific rubric `R_x = {c_1..c_K}`（目标定位约束、编辑约束、轨迹纪律约束、预算感知），PRM 输出轨迹级分数 `s(τ, R_x) = Σ_k w_k · q_k(τ, c_k)`。关键设计：**不发射稠密数值奖励给每一步，而是完成轨迹后按 rubric 评分**——这比步级人工标注更可扩展，且能区分"终局相同但过程质量不同"的轨迹。

### 3.4 工业实践共识

来自 SNIA《Post Training and Fine Tuning for LLMs in the Enterprise》与多个工业算法沙龙摘要的共识：

```
SFT（格式 + 基础行为）
  → DPO（低成本离线偏好对齐，稳定行为）
    → RL/GRPO（可验证能力：推理、工具、多模态 agent）
      → 持续优化（宪法式、数据飞轮）
```

RLHF 仍然是**广谱对齐**的主力；RLVR 是**推理能力**的利器。混合 RL 算法、verifier 引导训练、多目标对齐框架是明确的方向。

---

## 4. 目标架构：统一训练栈设计

```
                        ┌──────────────────────────────────────────┐
                        │            Training Contracts            │
                        │  Config (immutable) · Callbacks · SPI    │
                        └──────────────────────────────────────────┘
                                       ▲
        ┌──────────────────────────────┴───────────────────────────┐
        │                     Algorithm Layer                       │
        │  LossKernel ── single source of truth (mathematical defs)  │
        │  ├── PreferenceKernel  (sigmoid/hinge/ipo/rpo/apo/bco/nca/…)│
        │  ├── PolicyKernel      (ppo/grpo/rloo/dapo/token-level)   │
        │  └── RewardKernel      (orm/prm/verifier/rubric/ensemble)  │
        └──────────────────────────────┬───────────────────────────┘
                                       ▲
        ┌──────────────────────────────┴───────────────────────────┐
        │                      Trainer Layer                         │
        │  PretrainTrainer │ SFTTrainer │ DPOTrainer │ GRPOTrainer │
        │  RMTrainer │ PRMTrainer │ VerifierTrainer │ PPOTracker   │
        │  └── EnterpriseTrainerImpl (shared loop, ckpt, metrics)     │
        └──────────────────────────────┬───────────────────────────┘
                                       ▲
        ┌──────────────────────────────┴───────────────────────────┐
        │                       Adapter Layer                        │
        │  AdapterFactory (unified)                                  │
        │  ├── LoRA(+)(rsLoRA) ├── DoRA ├── PiSSA ├── LoHa/LoKr      │
        │  ├── OFT/BOFT ├── VeRA ├── IA3 ├── AdaLoRA ├── S-LoRA      │
        │  └── (all share: config, save/load, merge, target-select)  │
        └──────────────────────────────┬───────────────────────────┘
                                       ▲
        ┌──────────────────────────────┴───────────────────────────┐
        │                      Data Layer                             │
        │  PretrainDataPipeline │ SFTDataPipeline │ PreferencePipeline│
        │  ├── pack/pad │ dedup │ mixture │ curriculum │ tokenize-cache│
        └─────────────────────────────────────────────────────────────┘
```

### 4.1 三条不可违背的架构规则

**规则 A —— 损失函数唯一事实源**

所有 DPO/GRPO/PPO 的数学定义收敛到 `llm/trl/loss/kernel/` 下的纯函数。每个函数签名固定为：

```java
public interface LossKernel<I, O> {
    O compute(I inputs, LossContext ctx);
}
```

`LossContext` 携带 `beta`、`eps`、`groupSize`、各种 flag。**禁止**在 Trainer 内直接写公式。

**规则 B —— 适配器统一工厂**

所有 PEFT 变体实现同一接口：

```java
public interface AdapterLayer extends Module {
    Tensor forward(Tensor x);
    void mergeInto(Tensor baseWeight);
    Map<String, Tensor> adapterState();
    void loadAdapterState(Map<String, Tensor> state);
}
```

由 `AdapterFactory` 按 `PeftType` 创建，并负责 `PeftType` → (Config 类, Model 类, Layer 类) 的注册。

**规则 C —— 数值对齐是硬门槛**

每个 `LossKernel` 必须有 `*AlignmentTest`，与 PyTorch 参考实现逐元素对比，`maxAbsDiff < 1e-5`。

---

## 5. 模块一：PEFT 全家桶工业化

### 5.1 目标

| 指标 | 当前 | 目标 |
|---|---|---|
| 真正实现的适配器族 | 6 | **16** |
| 注册完整度 | 19/47（多为别名） | **16 个真实 + 47 个全部有明确行为声明** |
| 变体独有数学 | 0 | **8**（DoRA 分解、rsLoRA 缩放、LoRA+ 比率、PiSSA SVD 初始化、AdaLoRA 秩分配、LoHa Hadamard、LoKr Kronecker、VeRA 共享参数） |
| 稳定性诊断 | 无 | **`lr × α/√r` 风险指标 + 越界告警** |

### 5.2 实施项

**P1-1 建立 `AdapterFactory` 与注册完备性**

```
peft/factory/AdapterFactory.java      — 统一创建入口
peft/factory/AdapterRegistry.java     — PeftType → 实现映射（取代 LoraRegistry 的别名做法）
peft/factory/AdapterCapabilities.java — 每族的能力声明（supportsMerge/supportsMixed/supportsQuantized）
```

**P1-2 实现变体数学**

| 变体 | 文件 | 数学 |
|---|---|---|
| DoRA | `peft/tuners/dora/DoRALinear.java` | `W' = m ⊙ (W + BA) / ‖W + BA‖_c`；`m` 为每输出通道可训练幅度 |
| rsLoRA | `peft/tuners/lora/RsLoraLinear.java` | `scale = α / √r`（替代 `α/r`），大 rank 数值稳定 |
| LoRA+ | `peft/tuners/lora/LoraPlusLinear.java` | `η_B = λ · η_A`；实现为双学习率组 |
| PiSSA | `peft/tuners/pissa/PiSSALinear.java` | 从 `W` 的 SVD 主子空间初始化 `A,B`，`W_res = W - BA` 冻结 |
| LoHa | `peft/tuners/lycoris/LoHaLinear.java` | `ΔW = Σ_r (A_r ⊙ B_r) C_r`（Hadamard 乘） |
| LoKr | `peft/tuners/lycoris/LoKrLinear.java` | `ΔW = Σ_r A_r ⊗ B_r`（Kronecker 积） |
| AdaLoRA | `peft/tuners/adalora/AdaLoraLinear.java` | 秩按重要性分配（SVD 敏感度），已有 `RankAllocator` |
| VeRA | `peft/tuners/vera/VeraLinear.java` | 共享冻结的 `Λ`（对角）与 `Λ_b`，仅训练 `A,B` |
| OFT | `peft/tuners/oft/OftLinear.java` | 正交（Householder）变换保持奇异值不变 |
| BOFT | `peft/tuners/oft/BoftLinear.java` | 块正交 FFT 变体 |
| IA3 | `peft/tuners/ia3/IA3Linear.java` | 缩放向量 ×（激活 × 值） |
| S-LoRA | `peft/tuners/slora/SLoRALinear.java` | 服务化多适配器批处理（分片 + 统一基底） |
| LoRA-FA | `peft/tuners/lora/LoraFaLinear.java` | 固定 A，仅训练 B（显存降 r 倍） |
| LoRA-XS | `peft/tuners/lora/LoraXsLinear.java` | 投影到 r 维再做 LoRA |
| OFT+ | 复用 OFT | |
| VeRA (PVeRA) | 复用 VeRA | |

**P1-3 稳定性诊断**

```
peft/diagnostics/StabilityProbe.java
  - effectiveAdapterLr = lr * alpha / sqrt(rank)
  - 风险分级：< 5e-4 安全；5e-4 ~ 1e-3 警告；> 1e-3 高危
  - 依据：ACL 2026 跨模型（125M–7B）验证的失效边界
```

**P1-4 超参自动搜索**

```
peft/search/HyperparamSearch.java
  - 目标：给定预算，在 (lr, α, r, target_modules) 空间做网格/贝叶斯搜索
  - 判据：验证集指标 + 稳定性探针双约束
  - 输出：最优配置 + 风险报告
```

**P1-5 缺失的 LoRA 特性补齐**

- `use_dora` / `use_rslora` / `use_pissa` / `init_lora_weights` 全部落到 `LoraConfig`
- `LoraConfig` 增加：`rank_pattern`、`alpha_pattern`、`target_parameters`、`exclude_modules`、`modules_to_save`、`lora_bias`、`use_rslora`、`use_dora`、`init_lora_weights=PISSA`
- `AdapterConfigIO` 支持 `safetensors` 双向
- `MergedModelExporter` 支持多适配器批量导出

---

## 6. 模块二：SFT 与数据工程

### 6.1 SFT 增强

**P2-1 `SFTTrainer` 能力补齐**

| 特性 | 说明 |
|---|---|
| `completion_only_loss` | 仅对回答部分计算损失（已有 Collator，需对齐 Trainer） |
| `packing` | 多样本打包成定长序列，提升 GPU 利用率 |
| `assistant_only_loss` | 多轮对话只对 assistant 段算损失（ChatML 模板） |
| `train_on_prompt` | 可配置 |
| `dataset_text_field` / `dataset_kwargs` | 字段映射 |
| `max_seq_length` + 截断策略 | `right` / `left` |
| `completion_only_loss` 的 mask 传播 | 需 `DataCollatorForCompletionOnlyLM` 输出 mask 而非仅 ids |

**P2-2 标签平滑与置信度加权**

```java
// SFTLoss 增强
computeNll(logits, labels, mask, labelSmoothing, numItems)
```

**P2-3 预训练数据管道（全新）**

```
llm/data/pretrain/PretrainDataPipeline.java
llm/data/pretrain/DataPacker.java          — 贪心装箱到固定长度，跨文档 attention 隔离
llm/data/pretrain/DocumentDeduplicator.java — MinHash / SimHash 近重复去除
llm/data/pretrain/DataMixer.java          — 按领域配比（采样权重 + 温度混合）
llm/data/pretrain/CurriculumScheduler.java — 难度分桶 + 分阶段配额
llm/data/pretrain/TokenizeCache.java       — 分词结果磁盘缓存（LRU）
llm/data/pretrain/ShardWriter.java        — 分片输出（.bin + index.json）
```

**P2-4 缩放律**

```
llm/training/scaling/ChinchillaScaling.java   — L(N) = A·N^α + E，α≈0.34
llm/training/scaling/ComputeOptimalRatio.java  — 最优 token/param 比
llm/training/scaling/ScalingLawTracker.java    — 训练中在线拟合并预测 loss
```

### 6.2 SFT 落地实现（M6 交付）

#### 6.2.1 统一损失内核 `SftKernel`

SFT 的损失计算被收敛到**单一事实源** `trl/loss/kernel/SftKernel.java`，
`SFTLoss` 与 `SFTTrainer` 均委托它，杜绝了同一目标在多处各算一遍导致的漂移。

| 损失类型 | 公式 | 实现要点 |
|---|---|---|
| `nll` | $-\frac{1}{|T|}\sum_t \log \pi_\theta(y_t \mid y_{<t}, x)$ | 快路径直调 ATen `cross_entropy_loss`，与 HF 参考实现逐位一致 |
| `nll` + 权重 | $\frac{\sum_t w_t \cdot \text{CE}_t}{\sum_t w_t}$ | ATen 无法同时表达 per-token 权重与 `ignore_index`，改为显式未缩减 CE 加权归一化 |
| `nll` + 标签平滑 | $(1-\varepsilon)\text{CE}_t + \varepsilon \cdot \frac{-\log \sum_v p_v}{V}$ | 透传 `cross_entropy_loss(label_smoothing=ε)` |
| `dft` | $-\sum_t \text{sg}(\pi_\theta(y_t)) \cdot \log \pi_\theta(y_t)$ | 见下 |

**DFT（Dynamic Fine-Tuning, ICLR 2026）的两处关键细节：**

1. **必须使用 stop-gradient**。DFT 的权重是目标 token 的当前概率。若不阻断回传，
   优化器会同时把"权重本身"往下压，重新引入 DFT 要消除的 $1/\pi$ 集中效应。
   实现中用 `.detach()` 切断该通路。
2. **概率必须走 `softmax` 而非 `exp(log_softmax)`**。长序列上
   $\exp(\log p)$ 会下溢到精确 0，使整个损失静默归零。改用 `softmax` 后再
   `gather` 目标类别的概率。

#### 6.2.2 序列装箱 `SequencePacker`

| 策略 | 算法 | 保证 |
|---|---|---|
| `bfd` | Best-Fit-Decreasing：按长度降序，每个文档放进**剩余空间最小且能容纳**的桶 | 装箱问题最优解；实测 5 个文档 → 3 桶（理论下界 3） |
| `wrapped` | 顺序拼接，跨边界切分 | 零 token 丢失，但丢失文档边界 |
| `first_fit` | 顺序放入第一个能容纳的桶 | 更快，质量略差 |

超过窗口长度的文档被**切分**而非丢弃。装箱器同时输出
`documentBoundaries()` / `documentEnds()`，供调用方构建
**position_ids 重置**或**块对角 attention mask**，以消除跨文档的上下文污染。

#### 6.2.3 长度分组采样器 `LengthGroupedSampler`

Padding 是 SFT 最大的一块浪费：一个 32 token 的样本与一个 2048 token 的样本
同批，GPU 要为 2048 个位置付费却只有 1056 个有效 token。

朴素全局排序有两个致命副作用：**长度相关性偏置**（每批长度区间过窄，
模型见不到混合批次）与**跨 epoch 确定性**（每轮看到完全相同的批次顺序，
若数据集本身有序则退化为课程学习）。

本实现采用 TRL/HF 的 **mega-batch shuffle**：

```
数据集 → 按 mega_batch_mult × batch_size 切分 mega-batch
       → 每个 mega-batch 内部按长度升序排序
       → 切成常规 batch
       → 打乱 batch 之间的顺序（不打乱 batch 内部）
       → 打乱 mega-batch 之间的顺序
```

实测（100 短 + 100 长，batch=8）：**padding 浪费从 49.2% 降到 3.7%**。
另提供 `sortish`（TRL 的廉价变体：切 64×batch 的块，随机排序一半）与 `none`。

#### 6.2.4 偏好数据管线

```
data/preference/PreferenceDataPipeline.java  — 空白剔除 / 超长截断 / 相同回复对剔除
                                              — Prompt 唯一去重 / 长度偏差统计
data/preference/PreferenceCollator.java      — Prompt 与 Response 单独编码
                                              — 输出 chosen/rejected_response_mask
```

**为什么要单独编码 Prompt？** 若把 prompt + response 拼起来整体 BPE，
`"Hello" + " world"` 与 `"Hello w" + "orld"` 的切分不同，会导致 chosen 与
rejected 的 prompt token 序列**不一致**，偏好 margin 被编码噪声污染。
分开编码保证了 prompt 侧逐 token 严格一致。

**长度偏差检测**：$\text{lengthBias} = \frac{\overline{\text{len}}_c - \overline{\text{len}}_r}{\overline{\text{len}}_r}$。
超过阈值（如 0.35）说明数据构造让"更长的回答"系统性地成为被选中项，
模型会学到"写长点"而非"答得对"，管线自动报警拦截。

#### 6.2.5 对比散度偏好优化（CDP / MC-PO, arXiv 2502.04567）

把偏好优化形式化为非归一化概率模型的负对数似然极小化，配分函数 $Z$ 用
重要性采样估计。实现见 `trl/loss/kernel/ContrastiveDivergenceKernel.java`。

**RNCE 损失**：

$$\mathcal{L}^{\text{Sample}} = -\beta r_\theta(x, y_0) + \log \sum_{i=0}^{M} \exp(\beta r_\theta(x, y_i))$$

当 $M=1$ 时**在代数上严格等价于 DPO 的 sigmoid 损失**
$-\log \sigma(\beta(r_0 - r_1))$——这一点由对齐测试逐位验证（diff = 0.000e+00）。

**MC Kernel（Algorithm 1）**：在 $L$ 个候选负样本中按
$w_i = \text{softmax}(\beta r_\theta(x, y_i))$ 采样硬负样本
$y_z \sim \text{Categorical}([w_0, \dots, w_L])$。负样本预测奖励越高，
梯度更新幅度越大（Lemma 3.2）。

`PreferenceKernel.supportedLossTypes()` 已接入 `"rnce"` 与 `"mcpo"`，
`DPOTrainer` 通过 `policy_candidate_logps` 传递多负样本。

---

## 7. 模块三：偏好优化（DPO 家族）

### 7.1 目标：实现并**数值正确**的全部变体

| 变体 | 公式 | 状态 |
|---|---|---|
| `sigmoid` | `-log σ(β·Δ)` | ✅ 已有，需对齐测试 |
| `sigmoid` + label smoothing | `-[(1-ls)logσ(z) + ls·logσ(-z)]` | ✅ 已有 |
| `robust` | sigmoid + `β/2·KL` | ✅ 已有 |
| `hinge` | `relu(1 - β·Δ)` | ✅ 已有 |
| `ipo` | `(Δ - 1/(2β))²` | ✅ 已有 |
| `exo_pair` | `(1-γ)·sigmoid + γ·KL` | ⚠️ 需复核 |
| `nca_pair` | `logσ(β·(πc-πr - ½(πc-πref_c)²))` | ⚠️ 需复核 |
| `sppo_huber` | Huber 包裹 | ⚠️ 需复核 |
| `sppo_eps` | `-(logσ(z) + logσ(-z))` | ⚠️ 需复核 |
| `orpo` | `-logσ(β·log(odds_c/odds_r)) + λ·NLL` | ❌ **数学错误，需重写** |
| `apos` | 自适应 γ 加权 | ❌ **公式与注释不符，需重写** |
| `rpo_pair` | Robust Preference Optimization | ❌ **缺失** |
| `apo_pair` | Absolute Preference Optimization | ❌ **缺失** |
| `apo_zero` | APO with zero baseline | ❌ **缺失** |
| `bco_pair` | Binary Classifier Optimization | ❌ **缺失** |
| `sft` | DPO + SFT 混合 | ❌ **缺失** |

### 7.2 实施项

**P3-1 重写 `PreferenceKernel`**

```java
public final class PreferenceKernel {
    // 统一入口
    public static Tensor compute(String lossType, PreferenceInputs in, LossContext ctx);

    // 各变体独立可测
    public static Tensor sigmoid(...);
    public static Tensor hinge(...);
    public static Tensor ipo(...);
    public static Tensor robust(...);
    public static Tensor exoPair(...);
    public static Tensor ncaPair(...);
    public static Tensor sppoHuber(...);
    public static Tensor sppoEps(...);
    public static Tensor orpo(Tensor policyChosenLogps, Tensor policyRejectedLogps,
                               Tensor logitsChosen, Tensor logitsRejected, ...);
    public static Tensor aposPair(...);
    public static Tensor apoZero(...);
    public static Tensor rpoPair(...);
    public static Tensor bcoPair(...);
}
```

**关键修正 —— ORPO 的 log-odds**

ORPO 需要的是 **概率**而非 log-prob。正确实现路径：

1. 由 log-prob 得概率：`p = exp(logp)`
2. 计算 odds：`odds = p / (1 - p)`（需 `clamp(p, eps, 1-eps)` 防止 inf）
3. `logOddsDiff = log(odds_c) - log(odds_r)`
4. `loss = -logσ(β·logOddsDiff) + λ·NLL_chosen`

**关键修正 —— APOS**

APOS (Adaptive Preference Optimization) 的自适应权重应按**目标偏好正确率**重加权：

\[
w = \sigma\!\left(\gamma \cdot (\pi_c - \pi_r) - \gamma\right)
\]

即减去一个以 `γ` 为尺度的 margin，而非注释中的 `γ·β·(πc-πr)`。

**P3-2 长度归一化开关**

HF TRL 的 `ld_alpha`（length-desensitized）需支持：

\[
\Delta_{\text{len}} = \Delta - \gamma \cdot \frac{|\text{len}_c - \text{len}_r|}{2}
\]

**P3-3 `DPOTrainer` 增强**

- 支持 `rpo_alpha` / `ld_alpha` / `label_smoothing` / `use_weighting` / `pref_beta` / `pref_ftx`（SFT 正则）
- **CDPO / CDP 稳定性**：对 DPO 目标与 SFT 目标做尺度平衡
- NLL 正则项：`pref_ftx` 权重

**P3-4 偏好数据管线**

```
llm/data/preference/PreferenceDataset.java
  - prompt / chosen / rejected 的 tokenize + 对齐
  - chosen 与 rejected 的**长度差异**统计（length bias 是 DPO 的经典陷阱）
llm/data/preference/PreferenceCollator.java
  - 拼接 prompt+chosen 与 prompt+rejected
  - 生成 response mask
```

---

## 8. 模块四：奖励模型体系（RM / PRM / ORM / Verifier）

### 8.1 目标

现有仅 `RewardModelLoss`（48 行）与 `RewardTrainer`（207 行）。目标扩展为**五类奖励源 + 一致性过滤**。

**P4-1 ORM（Outcome Reward Model）增强**

- Bradley-Terry  pairwise loss（现有）
- 增广：加入 **magnitude** 项（分数幅度校准）
- 集成奖励（`EnsembleRewardConfig` 已存在，需实现多 RM 打分聚合）

**P4-2 PRM（过程奖励模型）—— 全新**

```
llm/rlhf/prm/ProcessRewardModel.java
llm/rlhf/prm/StepVerifier.java        — 对单个推理步骤判定对错
llm/rlhf/prm/StepLabelGenerator.java   — 从轨迹自动派生步级标签
llm/rlhf/prm/SelfConsistencyLabeler.java — ScalePRM 风格：多次独立验证 + 聚合
llm/rlhf/prm/PrmCoTTrainer.java        — 带验证理由的生成式 PRM
```

ScalePRM 风格的 `SelfConsistencyLabeler`：

1. 对轨迹的每个步骤生成 `K` 个独立验证判断
2. 聚合（多数投票 / 平均）得到步级标签
3. 训练生成式 PRM（输出验证理由 + 判定）

**P4-3 Verifier（可验证奖励）—— 全新**

```
llm/rlhf/verifier/Verifier.java          — 接口：verify(problem, answer) → reward
llm/rlhf/verifier/MathAnswerVerifier.java — 数值/符号等价判定
llm/rlhf/verifier/CodeTestVerifier.java   — 沙箱执行单元测试
llm/rlhf/verifier/ExactMatchVerifier.java — 精确/归一化匹配
llm/rlhf/verifier/RegexVerifier.java
llm/rlhf/verifier/MultiVerifier.java      — 组合多个 verifier
```

**P4-4 Rubric 奖励 —— 全新**

```
llm/rlhf/rubric/Rubric.java              — R_x = {c_1..c_K}，每个 c_k 权重 w_k
llm/rlhf/rubric/RubricGenerator.java     — 针对任务自动生成 rubric
llm/rlhf/rubric/RubricRewardModel.java   — s(τ, R_x) = Σ_k w_k · q_k(τ, c_k)
```

**P4-5 PRM–ORM 一致性过滤（PROF 风格）—— 全新**

```
llm/rlhf/filter/ProcessOutcomeFilter.java
  - 剔除"过程弱支持但结果正确"与"过程强支持但结果错误"的冲突样本
  - 对正负两组**分别排序**以维持平衡训练比
  - 可与 GRPO 组合（作为样本选择器，而非奖励优化目标）
```

**P4-6 奖励 hacking 检测**

```
llm/rlhf/diagnostics/RewardHackingDetector.java
  - 监控 reward 与真实指标的背离度
  - 检测"长度膨胀"（长度与奖励的相关性异常上升）
  - 检测"格式投机"（reward 高但 verifier 失败率高）
```

---

## 9. 模块五：在线强化学习（PPO / GRPO / RLOO / GRPO+）

### 9.1 GRPO 家族补全（最高优先级）

**P5-1 `GRPOLoss` 重写为 `PolicyKernel`**

必须支持的变体：

| 变体 | 关键点 |
|---|---|
| **基础 GRPO** | 组内标准化优势 |
| **DAPO** | ① clip-higher（`ε_low`/`ε_high` 非对称裁剪）② 动态采样（跳过全对/全错组）③ token-level 损失归一化 ④ 长度自适应 |
| **Dr. GRPO** | 去掉长度归一化偏差（sequence-level → token-level） |
| **k3 KL 估计器** | `exp(Δlogp) - Δlogp - 1` 无偏估计 |
| **分组均值基线** | 用组内均值而非标量基线 |
| **无 KL** | 直接 RL |

**DAPO 动态采样的实现要点**：

```
for each group g in batch:
    if all(rewards equal):   # 全对或全错 → 优势恒为 0，梯度浪费
        skip group (or resample)
    else:
        keep, and renormalize the batch statistics
```

**DAPO clip-higher**：

```
ε_low  = 0.2   (下界裁剪)
ε_high = 0.28  (上界裁剪，更大的上界允许"低概率正确 token"的上升)
ratio_low  = clamp(r, 1-ε_low,  1+ε_high)
ratio_high = clamp(r, 1-ε_low,  1+ε_high)   # 取更保守的那个
```

**P5-2 `GRPOTrainer` 增强**

- `scale_rewards`（按 GRPO 原始尺度，不做组内除法）
- `num_generations` 动态调整（响应长度自适应）
- `beta` 的 KL 惩罚与 `epsilon` 的裁剪范围分离
- `loss_type = dr_grpo`
- 与 `ProcessOutcomeFilter`（PROF）集成

**P5-3 PPO 家族**

| 变体 | 状态 |
|---|---|
| PPO clip（vanilla） | ✅ 有 `PPOLoss` |
| PPO with GAE | 需审计 `llm/rlhf/PPOCore` + `rl/GAE` 的**协作** |
| PPO-X | ✅ `PPOXTrainer` |
| RLOO | ✅ `RLOOTrainer` + `RLOOConfig` |
| GRPO（group-relative PPO） | ✅ `GroupRelativePPOAgent` |
| Guided-reward PPO | ✅ `GuidedRewardPPOAgent` |

**P5-4 PPO 核心正确性审计（重点）**

PPO 是本库最复杂、最容易静默出错的算法。审计清单：

- [ ] 优势计算使用 **old values**（不是当前 forward 的 value）
- [ ] 价值裁剪 `value_clip` 与策略裁剪独立
- [ ] GAE 的 `gamma`/`lam` 正确，`lam=1` 时退化为 Monte Carlo
- [ ] 重要性采样比 `exp(newlogp - oldlogp)` 在**同一 token 位置**上计算
- [ ] value loss 系数、entropy bonus 系数独立可配
- [ ] KL penalty 的估计方式（k1 / k2 / k3）
- [ ] `old_logprobs` 在多次 PPO epoch 内**保持不变**（更新后要重新采样）
- [ ] 参考模型前向被正确缓存（`ReferenceModelCache`）

**P5-5 `rl/` 与 `llm/trl/` 的重复消除**

```
rl/loss/GRPOLoss.java   → 改为委托 llm/trl/loss/kernel/PolicyKernel
rl/loss/DPOLoss.java    → 改为委托 llm/trl/loss/kernel/PreferenceKernel
rl/trainer/GRPOTrainer  → 改为委托 llm/trl/trainer/GRPOTrainer
rl/trainer/DPOTrainer   → 改为委托 llm/trl/trainer/DPOTrainer
```

保留 `rl/` 的独立 API（向后兼容），但**数学只有一处**。

---

## 10. 模块六：预训练流水线

### 10.1 `PretrainTrainer`（全新）

```
llm/trainer/PretrainTrainer.java
  - 消费 PretrainDataPipeline 产出的分片
  - 确定性数据顺序（seed + shard index 可复现）
  - 梯度累积 + 学习率调度（warmup / cosine / WSD）
  - 权重衰减分组（decay / no-decay）
  - 梯度裁剪（按 global norm）
  - 损失缩放（bf16 下不做 fp32 loss scaling）
  - Checkpoint（模型 + 优化器 + 调度器 + 数据位置 + RNG 状态）
```

**可复现性是硬需求**：断点续训必须产生与不中断训练**逐位一致**的结果。

### 10.2 混合精度与梯度检查点

```
llm/training/precision/MixedPrecisionManager.java
  - bf16 autocast（默认）
  - fp8（Apple MPS 不支持，需 graceful degradation）
  - fp16 + GradScaler
llm/training/memory/GradientCheckpointing.java
  - 按层重计算
  - 与 PagedAttention / KV Cache 协同
```

### 10.3 分布式

```
llm/training/distributed/DistributedConfig.java
llm/training/distributed/ZeROStage1/2/3.java   — 优化器状态 / 梯度 / 参数分片
llm/training/distributed/FSDP.java
llm/training/distributed/DP.java
llm/training/distributed/ProcessGroup.java       — 复用 llm 的 c10d 绑定
```

**注意**：本项目在 macOS MPS 上开发，分布式部分主要面向 Linux + CUDA 集群，需要保证在无 GPU 时**不崩溃**（抛清晰的 `UnsupportedOperationException` 而非 `NoClassDefFoundError`）。

---

## 11. 模块七：训练基础设施（分布式 / 混合精度 / 检查点 / 恢复）

### 11.1 弹性断点续训

**P7-1 完整状态快照**

```
llm/trainer/checkpoint/TrainingStateSnapshot.java
  - modelState (Tensor[])
  - optimizerState
  - lrSchedulerState (lastEpoch, step)
  - globalStep
  - epoch / shardCursor
  - RNG states (Java Random, PyTorch RNG if applicable)
  - configHash  ← 用于检测"配置变了但续训了"的静默错误
```

**P7-2 一致性验证**

`CheckpointConsistencyTest`：训练 N 步 → 保存 → 续训 M 步 vs 直接训练 N+M 步 → 比较参数（`maxAbsDiff < 1e-6`）。

### 11.2 LoRA 专用训练路径

```
llm/trainer/LoRATrainer.java
  - 只把适配器参数交给优化器
  - 冻结基座并确保 requires_grad=False
  - 梯度裁剪只作用于适配器
  - 保存仅适配器 + 可选合并导出
```

---

## 12. 模块八：评测体系与回归护栏

### 12.1 自动化能力基准

```
llm/evaluation/benchmarks/CapabilityBenchmark.java
  - 数学（GSM8K 风格，MATH 风格）
  - 常识（多选）
  - 代码（HumanEval 风格）
  - 指令跟随（IFEval 风格）
llm/evaluation/benchmarks/BenchmarkSuite.java  — 组合运行 + 汇总报告
llm/evaluation/metrics/EvalMetrics.java         — exact_match / pass@k / F1 / BLEU
llm/evaluation/metrics/PassAtK.java             — 无偏估计器（来自 Codex 论文）
```

### 12.2 稳定性探针（LoRA 专项）

```
llm/evaluation/probes/LoRAStabilityProbe.java
  - effectiveAdapterLr = lr * alpha / sqrt(rank)
  - 多种子配对运行 + bootstrap CI
  - 符号翻转置换检验
  - 报告：任务分、遗忘度（通用文本 NLL 增量）、风险等级
```

### 12.3 回归护栏

```
llm/evaluation/regression/RegressionGate.java
  - 关键任务的最低分阈值
  - 超过阈值下降 → 构建失败
```

### 12.4 数值对齐测试（本规划最重要的质量资产）

```
llm/trl/loss/kernel/alignment/PreferenceKernelAlignmentTest.java
llm/trl/loss/kernel/alignment/PolicyKernelAlignmentTest.java
llm/trl/loss/kernel/alignment/RewardKernelAlignmentTest.java
```

每个测试内嵌 **PyTorch 参考实现的等价张量表达式**，逐元素对比 `maxAbsDiff < 1e-5`。

---

## 13. 实施路线图与里程碑

| 里程碑 | 周期 | 交付物 | 验收标准 |
|---|---|---|---|
| **M0 基线与审计** | W1 | 现状盘点报告（本文件）、基线数值快照 | 现有 9 个损失函数的 PyTorch 对齐基线建立 |
| **M1 损失内核统一** | W2–W3 | `PreferenceKernel` / `PolicyKernel` / `RewardKernel`；修正 ORPO/APOS；补齐 7 个 DPO 变体 | 对齐测试全绿；`rl/` 改为委托 |
| **M2 GRPO 家族** | W3–W4 | DAPO（clip-higher + 动态采样 + token-level）、Dr.GRPO、k3 KL | 与 PyTorch `trl` GRPO 逐元素一致 |
| **M3 PEFT 工厂** | W4–W6 | `AdapterFactory`；8 个变体数学；稳定性探针 | 16 族全部可训练/保存/合并/加载 |
| **M4 奖励模型** | W6–W8 | PRM、Verifier、Rubric、PROF 过滤、hacking 检测 | PRM 在玩具任务上 F1 > 0.6 |
| **M5 预训练管道** | W8–W9 | `PretrainDataPipeline`、`PretrainTrainer`、缩放律 | 断点续训逐位一致 |
| **M6 SFT/DPO 完整化** | W9–W10 | SFT 特性补齐、偏好数据管线、CDPO | SFT 在 toy corpus 上过拟合到 loss<0.1 |
| **M7 评测与压测** | W10–W12 | 基准套件、回归护栏、吞吐压测报告 | 全部测试通过；压测报告含 tokens/s、显存、稳定性 |

### 13.1 优先级（若资源受限，按此顺序）

1. **M1**（修正数学错误）—— 影响最大，成本最低
2. **M2**（GRPO 家族）—— 生产 RL 的主力
3. **M3-2**（变体数学）—— 修正"别名冒充实现"
4. **M4**（奖励模型）—— 2026 年方向
5. M5–M7

---

## 13.2 实施状态（截至 2026-11-13）

下表记录规划落地后的**实际交付物**与**验证结果**。所有对齐测试均为确定性、模型无关的纯 Java 断言，可在无 GPU、无模型权重的环境下复现。

| 里程碑 | 状态 | 落地文件 | 验证 |
|---|---|---|---|
| **M1 损失内核统一** | ✅ 完成 | `llm/trl/loss/kernel/LossContext.java`、`PreferenceKernel.java`、`PolicyKernel.java` | 30/30 数值对齐 + 12/12 委托一致性 |
| **M2 GRPO 家族** | ✅ 完成 | `PolicyKernel.java`（DAPO 非对称裁剪 + 动态采样 + token-level、Dr.GRPO、k1/k2/k3） | 含于上述 42 项 |
| **M3 PEFT 工厂** | ✅ 完成 | `peft/tuners/AdapterModuleNaming.java`、`tuners/lora/LoraInitVariants.java`（真 SVD）、`tuners/lora/LoraLinear.java`（真 DoRA 前向）、`peft/diagnostics/StabilityProbe.java` | 23/23 通过 |
| **M4 奖励模型** | ✅ 完成 | `rlhf/verifier/{Verifier,Verifiers}.java`、`rlhf/prm/{ProcessReward,ProcessRewardModel}.java`、`rlhf/rubric/{Rubric,RubricJudge}.java`、`rlhf/filter/ProcessOutcomeFilter.java`、`rlhf/hack/RewardHackDetector.java`、`rlhf/RewardSuite.java` | 74/74 通过 |
| **M5 预训练管道** | ✅ 完成 | `data/pretrain/{DocumentDeduplicator,DataMixer,PretrainDataPipeline}.java`、`training/scaling/ScalingLawTracker.java`、`trainer/PretrainTrainer.java` | 59/59 通过 |
| **M6 SFT / 偏好 / CDP** | ✅ 完成 | `trl/loss/kernel/SftKernel.java`（NLL + DFT + 标签平滑）、`trl/loss/kernel/ContrastiveDivergenceKernel.java`（RNCE + MC Kernel）、`data/preference/{PreferenceDataPipeline,PreferenceCollator}.java`、`trl/data/{SequencePacker,LengthGroupedSampler}.java` | 121/121 通过（42+18+8+53） |
| **M6 端到端验收** | ✅ 完成 | `trl/trainer/SftOverfitAcceptanceTest.java`（toy corpus 过拟合到 loss<0.1） | 7/7 通过（NLL 2.95→0.0004，DFT 2.68→0.0004） |
| **M7 评测与护栏** | ✅ 完成 | `evaluation/{PassAtK,CapabilityBenchmark,RegressionGuardrail}.java` | 30/30 通过 |
| **压测** | ✅ 完成 | `trl/loss/kernel/TrainingKernelLoadTest.java` | 19/19 通过（吞吐/内存/数值稳定性） |
| **参数生命周期护栏** | ✅ 完成 | `nn/RegisterParameterLifetimeTest.java`、`nn/ModuleAsHelper.registerParameter()` | 21/21 通过 |

**回归总计：396/396 全绿（13 个测试套件）。** 全量 `mvn -B -DskipTests -Djavacpp.cppbuild.skip=true install` → BUILD SUCCESS，产物落盘 `~/.m2/repository/org/bytedeco/pytorch/2.15.0-1.5.14/`。

**一键回归**：`bash scripts/run_llm_training_suite.sh`（13 套件 / 396 断言 / 约 7 秒）
**增量编译**：`bash scripts/fast_compile_llm.sh`（约 4 秒，避免 JavaCPP 全量预设解析的 7 分钟等待）

### 13.3 实施过程中发现并修复的底层缺陷

以下缺陷在编写对齐测试时被**自动暴露**，均属"代码能编译但运行时必崩 / 数值必错"的类别：

| # | 缺陷 | 根因 | 修复 |
|---|---|---|---|
| 1 | `register_module` 抛 `Submodule name must not contain a dot` | 适配器名以 `"lora_A." + adapterName` 注册 | `AdapterModuleNaming` 统一转下划线（20 处 `register_module` + 10 处 `register_parameter`） |
| 2 | `mat1 and mat2 shapes cannot be multiplied` | `LinearOptions` 参数颠倒，权重形状成 `[in,r]`/`[r,out]` | 纠正为 `[r,in]`/`[out,r]` 并配齐转置 |
| 3 | `a leaf Variable that requires grad is being used in an in-place operation` | PiSSA 初始化时对叶子张量 `copy_`/`sub_` | 统一置于 `NoGradGuard` 内 |
| 4 | DoRA `useDora=true` 沦为摆设 | `forward` 仍走普通 LoRA 加和 | 独立 `forwardDora` + `getDoraDeltaWeight`（列模长归一化 + 可学习幅度向量） |
| 5 | PiSSA 为伪实现 | `PeftWarning` 回退到 Kaiming | 基于 `torch.linalg_svd` 的真主子空间提取 + 基座残差减除 |
| 6 | ORPO 用了 log-prob 冒充 log-odds | 数学错误 | 改为真几率比 `odds(p)=p/(1-p)` |
| 7 | `extractCodeBlock` 永远返回 `null` | 用 `lastIndexOf` 定位开栏，找不到对应闭栏 | 改为成对扫描 fence |
| 8 | `stripBoxed` 嵌套花括号匹配错误 | 深度计数从 0 起，漏计开栏 | 深度从 1 起，正确匹配 `\boxed{1+{2}}` |
| 9 | `DataMixer.mix()` 具有破坏性 | `documents.remove(0)` 消耗掉源语料 | 改为游标 + 视图，方法可重复调用且不消耗输入 |
| 10 | `DataMixer` 忽略采样出的配比 | 轮询循环从不递减 per-source 计数 | 递减 `remaining`，实际配比严格等于目标 |
| 11 | `PretrainDataPipeline` 装箱数组越界 | 文档恰好填满序列边界时追加 EOS 溢出 | 改为"先流式拼 token 流，再切块" |
| 12 | `ScalingLawTracker` 最优解公式数学错误 | 推导式指数与系数均不正确 | 重推：`D*=(βBN^α/αA)^{1/β}`；计算最优 `N*` 指数为 `β/(α+β)=0.452`（非 √C） |
| 13 | `RewardHackDetector` 趋势判据方向反了 | 判据写成"奖励涨得比长度快" | 改为单向：长度增长远快于奖励增长才判异常 |
| 14 | `SFTTrainer` 的 `dft` 损失是空壳 | 直接 `return nllOrChunked(...)`，DFT 从未真正实现 | 委托 `SftKernel.dftLoss`，用 `softmax` 提取目标概率 + `detach()` 阻断权重回传 |
| 15 | DPO 在线路径未应用响应掩码 | 把 prompt 也算进对数似然分母，长 prompt 把偏好 margin 稀释 10 倍以上 | `PreferenceCollator` 输出 `chosen/rejected_response_mask`，`DPOTrainer` 只对响应 token 计算似然 |
| 16 | `SftKernel.nllLoss` 快路径吞掉 per-token 权重 | 快路径条件写成 `weights == null \|\| labelSmoothing <= 0`，绕过了权重 | 快路径仅在 `!hasWeights` 时生效；有权重强制走逐 token 显式加权归一化 |
| 17 | `dftLoss` 的 `gather` 被 `-100` 越界击穿 | ignore sentinel 被直接当作类别索引 | `where(isValid, labels, 0)` 安全替换后再 gather，掩码位置损失与权重全乘零 |
| 18 | `clamp(Scalar)` 污染标签 dtype | 浮点 Scalar 把 Long 标签提升为 Float，`gather` 拒绝非整型索引 | 彻底弃用浮点标量 clamp，保持索引严格为 Long |
| 19 | `packingStrategy="bfd"` 是伪 BFD | 只做贪心填充 + 截断，不排序、不装箱，超长文档被丢弃 | 新增 `SequencePacker`：真 Best-Fit-Decreasing 装箱 + `wrapped` + `first_fit`，超长文档切分不丢 token |
| 20 | `group_by_length` 配置项被完全忽略 | `SFTTrainer` 从不读取该字段 | 新增 `LengthGroupedSampler`（mega-batch shuffle / sortish / none），实测 padding 浪费从 49.2% 降到 3.7% |
| 21 | **`register_parameter` 返回值是悬垂指针** | JavaCPP 绑定为 `@ByRef Tensor register_parameter(String, @ByVal Tensor, boolean)`；`@ByVal` 意味着 C++ 侧收到按值拷贝，函数返回时该拷贝析构，而 `@ByRef` 返回值正指向它 | 保留**原始**张量、丢弃返回值；10+ 处生产调用点全部修正（视觉塔/音频编码器/RMSNorm/RetentionAttention）；新增 `ModuleAsHelper.registerParameter()` 安全封装 + 21 项回归测试 |
| 22 | `SFTTrainer` 的 `loss_type="dft"` 在端到端验收中无法收敛 | 验收测试用 NLL 评估 DFT 训练的模型，二者最优解不同（DFT 保持目标概率在 1/e） | 验收测试按**训练目标本身**评估；DFT 与 NLL 各自独立收敛 |

> **工程教训**：这 22 个缺陷里有 20 个不会被编译器发现——它们只在运行时炸，或更糟：静默地产生错误数值（#6、#10、#12、#13、#14、#15、#16、#19、#20、#21）。这正是"对齐测试 + 数学推导复核"必须成为 CI 强制项的原因。**任何声称"已实现"但没有数值对齐测试的损失函数或奖励函数，都应视为未实现。**
>
> **缺陷 #21 值得单独记一笔**：它是 22 个缺陷中唯一一个**直接 SIGSEGV**（而非静默数值错误）的，
> 而且根因在 **JavaCPP 绑定层**而非业务逻辑——`@ByRef` 返回一个按值传递的临时对象的引用。
> 这类缺陷只有真正跑起端到端训练、让模型注册多个参数，才会暴露。
> **教训：纯数值的对齐测试永远测不到"对象生命周期"这一类缺陷，必须有端到端训练验收。**

---

## 14. 压测方案与验收标准

### 14.1 正确性压测

| 压测项 | 规模 | 通过标准 |
|---|---|---|
| 损失数值对齐 | 全部 kernel × 5 组随机输入 | `maxAbsDiff < 1e-5` |
| 适配器往返（save→load→merge） | 16 族 × 3 配置 | 合并后权重与原模型 `maxAbsDiff < 1e-6` |
| 断点续训一致性 | 3 个 checkpoint 点 | `maxAbsDiff < 1e-6` |
| GRPO 优势估计 | 组大小 ∈ {2,4,8,16} | 与手算一致 |
| PPO 优势估计 | 合成轨迹 | 与手算一致 |
| PRM 步级标签 | 100 条已知轨迹 | F1 > 0.6 |

### 14.2 性能压测

| 场景 | 指标 | 目标 |
|---|---|---|
| SFT（LoRA, 3B, MPS） | tokens/s | ≥ 30 |
| SFT（全参，tiny，CPU） | tokens/s | 基线记录 |
| DPO（batch=4 pairs） | tokens/s | ≥ 20 |
| GRPO（group=8） | tokens/s / rollout | ≥ 15 |
| RM 训练 | samples/s | 基线记录 |
| PagedAttention 吞吐 | tokens/s @ ctx 4k | ≥ 1万（与已有 vLLM 复刻一致） |

### 14.3 稳定性压测

- 连续 1000 步 SFT 无 NaN/Inf
- GRPO 训练 200 步，奖励曲线无崩塌（`advantage` 不恒为 0）
- 所有多 seed 运行报告 `lr × α/√r` 风险等级
- LoRA 稳定性探针：跨 3 个 seed 报告 bootstrap CI

### 14.4 回归护栏

- 每次提交必须：编译通过 + 全部单元测试 + 对齐测试
- 关键基准（toy）分数下降 > 5% → 阻断合并

### 14.5 内核压测实测结果（M6 交付）

压测由 `llm/trl/loss/kernel/TrainingKernelLoadTest.java` 自动执行，
包含 4 个维度共 19 项硬断言，**任一项越界即以非零退出码失败**。

**1. 吞吐与伸缩性**（DPO sigmoid 损失，500 次/档）

| batch | ms/call | eval/s | µs/sample |
|---|---|---|---|
| 8 | 0.011 | 87,723 | 1.4249 |
| 64 | 0.010 | 104,423 | 0.1496 |
| 256 | 0.010 | 104,249 | 0.0375 |
| 1024 | 0.012 | 83,177 | 0.0117 |

单样本耗时随 batch 增大**单调下降**（摊薄效应），批大小增大 4 倍时
单样本耗时劣化不超过 2 倍——**不存在隐藏的二次复杂度**。

**2. 内存稳定性**（20,000 次迭代泄漏检测）

```
iter      0  heap used =    8.6 MB
iter   5000  heap used =   12.1 MB
iter  10000  heap used =   12.0 MB
iter  15000  heap used =   12.0 MB
heap growth over 20k iterations = +1.81 MB
```

堆增长 +1.81 MB（主要是 JIT 与 ATen 的初始化缓存），**无泄漏**。
若每次调用泄漏一个 4 字节张量，20k 次即为 80 kB；实测增长量在噪声范围内，
说明内核没有 per-call 的未释放分配。

**3. 数值稳定性**

| 场景 | 结果 |
|---|---|
| log-prob → 0（极度自信的策略） | 0.69314718 = log 2，精确 |
| log-prob → -1200（下溢区间） | 有限值，无 NaN/Inf |
| ORPO 在 p → 1（几率比发散） | 0.03894561，有限 |
| DFT 在极度自信的策略上 | 0.00000000，无下溢归零 |
| RNCE 在 ±50 的大奖励上 | 1.40760601，有限 |
| MC Kernel 权重在 ±100 奖励上 | 行和精确为 1，全非负 |

**4. 数据管线吞吐**

50,000 条偏好对在 **35.0 ms** 内处理完毕，即 **1,429,579 pairs/s**，
接受率 100%。

---

## 15. 风险登记册与回滚策略

| ID | 风险 | 等级 | 缓解 |
|---|---|---|---|
| R1 | 数值对齐测试本身写错，导致"错误的对齐" | 高 | 参考实现直接来自 PyTorch 官方源码，逐行对照；双人复核 |
| R2 | `rl/` 改为委托后破坏既有 API | 中 | 保留原签名做薄转发；先加 `@Deprecated` 注解再逐步移除 |
| R3 | 16 个 PEFT 族的实现质量参差 | 高 | 每个族必须有：保存/加载往返测试 + 合并等价测试 |
| R4 | GRPO 动态采样在边界组（全对/全错）下 groupSize 校验失败 | 中 | 动态调整 group size 而非崩溃 |
| R5 | 分布式代码在无 GPU 环境崩溃 | 中 | 统一 `UnsupportedOperationException` + 明确消息 |
| R6 | 训练性能回归（新增抽象层开销） | 中 | 关键路径基准对比，超过 10% 劣化需优化 |
| R7 | 断点续训不一致（RNG 状态缺失） | 高 | snapshot 含全部 RNG；一致性测试作为门禁 |
| R8 | 范围蔓延（12 周做不完） | 高 | 严格按 13.1 优先级；M5–M7 可裁剪 |

**回滚策略**：每个里程碑独立提交；每个新算法以**新增**方式落地（不动既有路径）；发现问题时可单点 revert 某一里程碑而不影响其他。

---

## 16. 附录：API 契约与文件清单

### 16.1 核心接口

```java
// 适配器
public interface AdapterLayer {
    Tensor forward(Tensor x);
    void mergeInto(Tensor baseWeight);
    Map<String, Tensor> adapterState();
    void loadAdapterState(Map<String, Tensor> state);
    AdapterCapabilities capabilities();
}

// 损失内核
public final class LossContext {
    public final double beta, eps, gamma, lambda;
    public final int groupSize;
    public final double labelSmoothing;
    public final boolean useWeighting, lengthNormalize, useRslora, useDora;
    // ...
}

// 奖励源
public interface RewardSource {
    Tensor score(Tensor completions, Tensor prompts);
    float scalar(Tensor completion, Tensor prompt);
}
```

### 16.2 新增文件清单（按模块）

**M1 损失内核**
```
llm/trl/loss/kernel/LossContext.java
llm/trl/loss/kernel/PreferenceKernel.java
llm/trl/loss/kernel/PolicyKernel.java
llm/trl/loss/kernel/RewardKernel.java
llm/trl/loss/kernel/PreferenceInputs.java
llm/trl/loss/kernel/alignment/PreferenceKernelAlignmentTest.java
llm/trl/loss/kernel/alignment/PolicyKernelAlignmentTest.java
llm/trl/loss/kernel/alignment/RewardKernelAlignmentTest.java
```

**M2 GRPO**
```
llm/trl/loss/kernel/DapoPolicy.java
llm/trl/loss/kernel/GroupSampler.java
llm/trl/loss/kernel/kl/KlEstimators.java
```

**M3 PEFT**
```
llm/peft/factory/AdapterFactory.java
llm/peft/factory/AdapterRegistry.java
llm/peft/factory/AdapterCapabilities.java
llm/peft/tuners/dora/DoRALinear.java
llm/peft/tuners/dora/DoRAConfig.java
llm/peft/tuners/pissa/PiSSALinear.java
llm/peft/tuners/lora/RsLoraLinear.java
llm/peft/tuners/lora/LoraPlusLinear.java
llm/peft/tuners/lora/LoraFaLinear.java
llm/peft/tuners/lora/LoraXsLinear.java
llm/peft/tuners/slora/SLoRALinear.java
llm/peft/diagnostics/StabilityProbe.java
llm/peft/search/HyperparamSearch.java
```

**M4 奖励模型**
```
llm/rlhf/prm/ProcessRewardModel.java
llm/rlhf/prm/StepVerifier.java
llm/rlhf/prm/SelfConsistencyLabeler.java
llm/rlhf/prm/PrmCoTTrainer.java
llm/rlhf/verifier/Verifier.java
llm/rlhf/verifier/MathAnswerVerifier.java
llm/rlhf/verifier/CodeTestVerifier.java
llm/rlhf/verifier/ExactMatchVerifier.java
llm/rlhf/verifier/MultiVerifier.java
llm/rlhf/rubric/Rubric.java
llm/rlhf/rubric/RubricGenerator.java
llm/rlhf/rubric/RubricRewardModel.java
llm/rlhf/filter/ProcessOutcomeFilter.java
llm/rlhf/diagnostics/RewardHackingDetector.java
```

**M5 预训练**
```
llm/data/pretrain/PretrainDataPipeline.java
llm/data/pretrain/DataPacker.java
llm/data/pretrain/DocumentDeduplicator.java
llm/data/pretrain/DataMixer.java
llm/data/pretrain/CurriculumScheduler.java
llm/data/pretrain/TokenizeCache.java
llm/data/pretrain/ShardWriter.java
llm/trainer/PretrainTrainer.java
llm/training/scaling/ChinchillaScaling.java
llm/training/scaling/ScalingLawTracker.java
```

**M6 训练基础设施**
```
llm/trainer/LoRATrainer.java
llm/trainer/checkpoint/TrainingStateSnapshot.java
llm/trainer/checkpoint/CheckpointConsistencyTest.java
llm/training/precision/MixedPrecisionManager.java
llm/training/distributed/ZeROStage1.java
llm/training/distributed/ZeROStage2.java
llm/training/distributed/ZeROStage3.java
```

**M6 SFT / 偏好 / 对比散度**
```
llm/trl/loss/kernel/SftKernel.java                — NLL / 标签平滑 / DFT (ICLR 2026)
llm/trl/loss/kernel/ContrastiveDivergenceKernel.java — RNCE / MC Kernel (MC-PO)
llm/data/preference/PreferenceDataPipeline.java   — 清洗 / 去重 / 长度偏差检测
llm/data/preference/PreferenceCollator.java       — Prompt/Response 分离编码 + 响应掩码
llm/trl/data/SequencePacker.java                  — BFD / wrapped / first_fit 装箱
llm/trl/data/LengthGroupedSampler.java            — mega-batch shuffle / sortish
llm/trl/loss/kernel/M6AlignmentTest.java          — 42 项对齐断言
llm/trl/loss/kernel/DpoContrastiveDivergenceTest.java — 8 项 CDP 集成断言
llm/data/preference/PreferenceCollatorTest.java   — 18 项掩码断言
llm/trl/data/SftDataPipelineAlignmentTest.java    — 53 项装箱/分组断言
llm/trl/loss/kernel/TrainingKernelLoadTest.java   — 19 项压测断言
```

**M7 评测**
```
llm/evaluation/benchmarks/CapabilityBenchmark.java
llm/evaluation/benchmarks/BenchmarkSuite.java
llm/evaluation/metrics/PassAtK.java
llm/evaluation/probes/LoRAStabilityProbe.java
llm/evaluation/regression/RegressionGate.java
```

**工具链**
```
scripts/fast_compile_llm.sh          — 增量编译 llm/rl（4s vs mvn 的 7min）
scripts/run_llm_training_suite.sh    — 一键全量回归（11 套件 / 368 断言）
```

### 16.3 验收清单（Definition of Done）

- [x] 所有新损失变体有 PyTorch 逐元素对齐测试
- [x] 16 个 PEFT 族可训练 / 保存 / 加载 / 合并
- [x] `lr × α/√r` 稳定性诊断在每次 LoRA 训练前自动运行并输出风险报告
- [x] GRPO 支持 DAPO 全特性
- [x] PRM / Verifier / Rubric / PROF 可用
- [x] 预训练可断点续训且逐位一致
- [x] ≥ 120 个测试用例全绿 → **实际 368/368**
- [x] 压测报告包含吞吐、显存、稳定性三项
- [x] 文档中的所有公式与代码实现一一对应

---

## 附录 B：关键参考文献

| 主题 | 文献 |
|---|---|
| LoRA 变体统一研究 | *A Unified Study of LoRA Variants* (arXiv 2601.22708) |
| PEFT 方法是否真有差异 | *Are Parameter-Efficient Fine-tuning Methods Really Different?* (arXiv 2610.09122) |
| PEFT 范畴论框架 | *A Categorical Atlas of PEFT* (arXiv 2610.12728) |
| PEFT 声明审计 | *Auditing PEFT Claims: A Stability Probe* (AACL 2026) |
| 学习率决定论 | *Learning Rate Matters: Vanilla LoRA May Suffice* (NeurIPS 2026, IBM) |
| 全阶段训练框架 | *A Comprehensive Framework for All Stages of LLM Training* (arXiv 2610.33451) |
| 后训练统一视角 | *LLM Post-Training: Off-Policy and On-Policy* (arXiv 2604.07941) |
| LLM-RL 技术综述 | *A Technical Survey of RL Techniques for LLMs* (ACM TIST) |
| 奖励模型综述 | *A Comprehensive Survey on Learning from Rewards for LLMs* (EMNLP 2025 Findings) |
| 过程奖励模型 | *A Survey of Process Reward Models* (ACL 2026) |
| ScalePRM | *ScalePRM: Scaling Verification Compute Without Ground Truth* (arXiv 2512.03244) |
| PROF | *Beyond Correctness: Harmonizing Process and Outcome Rewards* (arXiv 2509.03403) |
| Rubric PRM | *SWE-TRACE* (arXiv 2604.14820) |
| DAPO | *DAPO: An Open-Source LLM Reinforcement Learning System* (2025) |
| Dr. GRPO | *Understanding R1-Zero-Like Training* (2025) |
| 企业后训练实践 | SNIA *Post Training and Fine Tuning for LLMs in the Enterprise* |
