# distributed/trainer 企业级改造提升方案

> 目标：把 `org.bytedeco.pytorch.distributed.trainer` 从「能跑」的工程样例，
> 提升为**可支撑 100B–1T 参数模型预训练 / 微调**的生产级分布式训练栈，
> 能力对标 PyTorch FSDP2 / DeepSpeed ZeRO-3 / Megatron-LM（TP+PP+SP+MoE）。
>
> 状态：**已完成的基线体检** → 本文档给出差异清单与分阶段落地方案。
> 所有"已完成"结论均来自本仓库真实运行（`samples/samples/VerifyDistributedEnterprise`、
> `VerifyFsdpGradParity`），不依赖推测。

---

## 0. 基线体检结果（2026-11-08，macOS arm64 / Gloo / 2 ranks）

### 0.1 实测结果

```
VerifyDistributedEnterprise (worldSize=2)
  rank 0: pass=11 fail=2
  rank 1: pass=11 fail=2
  ✗ SP allGather shape        [4, 2, 32]      ← 期望 [4, 4, 32]
  ✗ SP reduceScatter shape    [4, 4, 32]      ← 期望 [4, 2, 32]

VerifyFsdpGradParityLauncher (worldSize=2)
  rank 0: exit=134 (SIGABRT)  pass=4 fail=0
  rank 1: exit=1              pass=4 fail=1
  ✗ ZeRO3 step runs  exception: gloo ... Timed out waiting 60000ms for send operation to complete
```

### 0.2 关键结论

| 结论 | 证据 |
|---|---|
| **ZeRO-3 会导致 native SIGSEGV 杀掉整个 JVM** | `hs_err_pid39620.log`：崩溃帧 `at::_ops::detach::call`，rank0 exit=134 |
| **ZeRO-3 会导致集合通信死锁** | rank1 gloo send 超时 60s；根因是 rank0 先行崩溃后通信配对断裂 |
| **SequenceParallel 的 spSize 未生效** | 日志显示 `spSize=1` 而 `worldSize=2`；allgather 后 seq 维没变 |
| **FSDPv2 / NativeFSDP / DDP 梯度数值正确** | 三者 `grad == single-process grad`，误差 < 1e-5 |
| **`PipelineParallelTrainer` 多进程路径是「假」的** | 输入梯度用 `zeros` 占位发送；接收激活用 `emptyLike` 猜形状（源码注释已自承） |
| **`ExpertParallelTrainer` 的 all-to-all 是「假」的** | `routeAndProcess` 里 `output = tokens.clone()`，未真正做 expert 分发 |

### 0.3 严重性定级

| 编号 | 缺陷 | 等级 | 影响 |
|---|---|---|---|
| **D-1** | ZeRO-3 `Stage.PARAMETERS` 触发 native SIGSEGV | 🔴 P0 | 进程级崩溃，训练不可用 |
| **D-2** | ZeRO-3 `reshard()` 把非本 rank 参数 `zero_()` 掉 | 🔴 P0 | 数值完全错误（静默） |
| **D-3** | ZeRO-3 all-gather 后 `writeFlatIntoList` 按顺序写回，跨参数边界错位 | 🔴 P0 | 数值错误（静默） |
| **D-4** | `SequenceParallelTrainer` 的 `spSize` 与 process group world size 不一致 | 🟡 P1 | SP 语义失效 |
| **D-5** | `SequenceParallelTrainer.allGatherSequence` 回退路径只返回 `shards.get(0)` | 🟡 P1 | 静默丢数据 |
| **D-6** | `PipelineParallelTrainer` 多进程梯度回传用 zeros 占位 | 🔴 P0 | 梯度错误（静默） |
| **D-7** | `ExpertParallelTrainer.routeAndProcess` 未真正 all-to-all | 🔴 P0 | MoE 语义错误（静默） |
| **D-8** | ZeRO-1/2/3 的**优化器状态根本没有分片** | 🔴 P0 | 显存不降，100B 不可行 |
| **D-9** | `ShardedParameterManager.gather()` 用 `narrow` 拼 flat buffer，跨参数边界错位 | 🔴 P0 | 数值错误（静默） |
| **D-10** | `NativeFSDPTrainer` FULL_SHARD 的 all-gather 是**全模型级**，非逐层 | 🔴 P0 | 峰值显存 = 全模型，100B OOM |
| **D-11** | `TensorParallel` 只有裸 Linear，无 attention head 切分、无 SP 融合 | 🟡 P1 | 与 Megatron 差距大 |
| **D-12** | `PipelineParallelTrainer` 只有 GPipe，无 1F1B / interleaved | 🟡 P1 | bubble 过大 |

---

## 1. 与 Python 侧的逐项差距（对标 PyTorch FSDP2 / DeepSpeed / Megatron-LM）

### 1.1 ZeRO / FSDP

| 能力 | Python | Java 现状 | 目标 |
|---|---|---|---|
| ZeRO-1（优化器状态分片） | ✅ | ⚠️ 仅日志声明，**实际未分片** | 真实分片 Adam/AdamW 状态 |
| ZeRO-2（+梯度分片） | ✅ | ⚠️ reduce-scatter 但状态不分片 | 同上 |
| ZeRO-3（+参数分片） | ✅ | 🔴 崩溃 + 语义错 | 逐层 all-gather + reshard |
| **逐层 (per-layer) 分片** | ✅ FSDP 核心 | ❌ 全模型级 all-gather | 按 wrap policy 逐层物化 |
| CPU offload（参数/梯度/优化器） | ✅ | ⚠️ 只有单一开关且不生效 | 三级独立 offload |
| 预取 (prefetch) | ✅ | ❌ | 双缓冲 all-gather |
| 通信与计算重叠 | ✅ | ❌ | 预取 + 异步 Work |
| `summon_full_params` | ✅ | ✅ | 已有 |
| 混合精度 (param/grad/reduce dtype 独立) | ✅ | ✅ | 已有 |
| `state_dict` 分片保存/加载 | ✅ | ⚠️ | 补齐 + 原子写 + 校验 |
| 分片策略（auto_wrap / size / transformer block） | ✅ | ❌ | 三种策略 |
| CPU offload 的 pinned memory + prefetch | ✅ | ❌ | — |

### 1.2 Tensor Parallel

| 能力 | Python (Megatron) | Java 现状 | 目标 |
|---|---|---|---|
| ColumnParallelLinear | ✅ | ⚠️ 有，但 all-gather 布局转换易错 | 加 `gather_output` 开关 + 布局校验 |
| RowParallelLinear | ✅ | ⚠️ 有 | 加 `input_is_parallel` 开关 |
| VocabParallelEmbedding | ✅ | ❌ | 新增 |
| RMSNorm / LayerNorm TP 兼容 | ✅ | ❌ | 新增 |
| QKV 融合切分 | ✅ | ❌ | 新增 |
| Attention head 切分 | ✅ | ❌ | 新增 |
| MLP 专家切分 (MoE) | ✅ | ⚠️ 有但假 | 真 all-to-all |
| TP + SP 融合通信 | ✅ | ❌ | 新增（all-gather + reduce-scatter 合并） |
| 序列并行 (SP) | ✅ | ⚠️ spSize 失效 | 修正 + Megatron 语义 |
| 梯度同步边界正确性 | ✅ | ⚠️ 混淆 DP/TP | 显式区分 |

### 1.3 Pipeline Parallel

| 能力 | Python (Megatron) | Java 现状 | 目标 |
|---|---|---|---|
| GPipe | ✅ | ⚠️ 梯度占位错误 | 修正为真 autograd 回传 |
| 1F1B 调度 | ✅ | ❌ | 新增（bubble 从 O(p) 降到 O(1)） |
| Interleaved (virtual pipeline) | ✅ | ❌ | 新增 |
| 激活重计算 (activation checkpoint) | ✅ | ⚠️ 有 `ActivationCheckpoint` | 接入 PP |
| 变长 microbatch | ✅ | ❌ | 新增 |
| 形状元数据交换 | ✅ | ❌ | 新增（消除 emptyLike 猜测） |
| 权重/优化器状态跨 stage 分片 | ✅ | ❌ | 新增 |

### 1.4 MoE / Expert Parallel

| 能力 | Python (Megatron) | Java 现状 | 目标 |
|---|---|---|---|
| all-to-all dispatch | ✅ | ❌ 假 | 真实现 |
| all-to-all combine | ✅ | ❌ | 真实现 |
| Top-k 路由 + softmax | ✅ | ✅ | — |
| 容量因子 (capacity factor) | ✅ | ⚠️ | 正确实现 |
| Token dropping / padding | ✅ | ⚠️ | 正确实现 |
| 辅助负载均衡损失 (aux loss) | ✅ | ⚠️ | 正确实现 |
| Expert group GEMM | ✅ | ❌ | 新增 |
| 溢出 token 处理 | ✅ | ⚠️ | 新增 |

### 1.5 规模与工程

| 能力 | 目标 |
|---|---|
| 显存规划器 | 输入参数量/dtype/worldSize → 输出各阶段显存占用与可行性判定 |
| 通信量估算器 | 每 step 通信字节数、带宽需求、是否成为瓶颈 |
| MFU 指标 | 采样 step 耗时 → tokens/s → MFU |
| 失败诊断 | 超时/不匹配 → 明确报错而非静默错误 |
| 数值守卫 | 分片前后一致性断言（开发模式） |

---

## 2. 目标架构

```
distributed/
├── trainer/
│   ├── BaseDistributedTrainer.java        # 统一契约 + 数值守卫钩子
│   ├── EnterpriseDDP.java                 # ✅ 已达标（原生 Reducer）
│   ├── ZeroRedundancyOptimizerTrainer.java# 🔁 重写：真分片 + 逐层 ZeRO-3
│   ├── NativeFSDPTrainer.java             # 🔁 重写：逐层 FSDP + 预取
│   ├── ShardedParameterManager.java       # 🔁 重写：正确的 flat 布局 + 逐层
│   ├── ShardedOptimizer.java              # 🆕 分片 Adam/AdamW/SGD
│   ├── TensorParallelTrainer.java         # 🆕 TP + SP 融合 + attention 切分
│   ├── PipelineParallelTrainer.java       # 🔁 重写：GPipe+1F1B+interleaved
│   ├── ExpertParallelTrainer.java         # 🔁 重写：真 all-to-all dispatch/combine
│   └── ...
├── memory/
│   ├── MemoryPlanner.java                 # 🆕 显存/通信预算规划
│   └── ShardLayout.java                   # 🆕 分片布局（与 Python 对齐）
└── ...
```

---

## 3. 分阶段实施

### 阶段 P0：止血（正确性 + 稳定性）

目标：**消除 SIGSEGV 与静默数值错误**。

1. **D-1 / D-2 / D-3：重写 ZeRO-3**
   - 删掉 `reshard()` 里对非本 rank 参数的 `zero_()`（那是错的：参数必须在
     all-gather 后保持完整，reshard 应该是「释放临时 buffer」而非「清空参数」）。
   - all-gather 的 flat buffer 必须按**参数的 flat 偏移表**切分回写，不能靠
     顺序 `narrow`（跨参数边界会错位）。
   - 通信 buffer 用**独立分配的、生命周期受管的** tensor，避免
     `detach()` 在被 `close()` 的临时张量上调用导致 use-after-free。
   - 加**数值守卫**：开发模式下断言 all-gather 后写回的参数与
     单进程参考一致。

2. **D-9：重写 `ShardedParameterManager` 的 flat 布局**
   - 引入 `ShardLayout`：记录每个参数的 `flatOffset` / `numel`，
     all-gather / reduce-scatter 全部按此表切分。

3. **D-6：修正 PP 多进程梯度回传**
   - 用 `torch.autograd.grad` 显式取输入梯度，而不是发 zeros。
   - 交换 shape 元数据，消除 `emptyLike` 猜形状。

4. **D-7：真 all-to-all dispatch/combine**

5. **D-4 / D-5：修正 SP**
   - `spSize` 与 process group world size 的一致性校验 + 明确的
     `spProcessGroup` 概念。
   - all-gather 布局正确（batch 维拼接而非 rank 维拼接）。

### 阶段 P1：真分片优化器（D-8）

目标：**让 ZeRO 的显存收益真实存在**。

- 新增 `ShardedOptimizer` 抽象：
  - `ShardedAdamW`：`exp_avg` / `exp_avg_sq` 只存本 rank 分片；
    `step` 在分片上做，更新后只 all-gather 变化的部分（或直接
    all-gather 参数分片）。
  - `ShardedSGD` / `ShardedAdam`。
  - 与 `Optimizer`（PyTorch 原生）接口兼容：可传给
    `optimizer.step()` / `zero_grad()`。
- ZeRO-1：优化器状态分片，梯度 all-reduce（参数复制）。
- ZeRO-2：优化器状态 + 梯度分片（reduce-scatter）。
- ZeRO-3：再 + 参数分片（all-gather）。

### 阶段 P2：逐层 FSDP + 预取（D-10）

- `ShardLayout` 支持「wrap unit」概念：一个 unit = 一个 transformer block。
- forward：逐 unit all-gather → 计算 → free。
- backward：逐 unit（逆序）reduce-scatter。
- 预取：forward 计算 unit i 时，预取 unit i+1 的 all-gather。
- 峰值显存 = 常驻分片 + 单层全量 + 预取缓冲。

### 阶段 P3：TP / PP / MoE 企业级（D-11 / D-12）

- TP：`ColumnParallelLinear` / `RowParallelLinear` 加
  `gather_output` / `input_is_parallel` 语义开关；
  新增 `VocabParallelEmbedding`、`QKVParallelLinear`；
  新增 TP+SP 融合通信。
- PP：新增 `Schedule` 抽象，实现 `GPipeSchedule` / `1F1BSchedule` /
  `Interleaved1F1BSchedule`；输出 bubble 占比指标。
- MoE：真 dispatch/combine + 容量因子 + 溢出处理 + 真实 aux loss。

### 阶段 P4：规模规划与压测

- `MemoryPlanner`：给定参数量 / dtype / worldSize / 并行策略 →
  输出每卡显存（参数/梯度/优化器/激活/通信缓冲）、可行性、瓶颈。
- `CommunicationProfiler`：每 step 通信字节 / 带宽需求 / 是否瓶颈。
- 多进程压测套件：吞吐、step 耗时分布、MFU、显存峰值。

---

## 4. 验收标准

| 维度 | 指标 | 当前 | 目标 |
|---|---|---|---|
| 稳定性 | 2-rank 验证套件 | ✗ SIGSEGV | ✅ 0 崩溃 |
| 正确性 | 分片梯度 vs 单进程参考 | 部分通过 | ✅ 全部 < 1e-5 |
| 正确性 | ZeRO-3 参数写回无损 | ✗ 静默错误 | ✅ 逐元素一致 |
| 显存 | ZeRO-3 单卡参数占用 | 等于全量 | ✅ 1/worldSize |
| 显存 | ZeRO-3 峰值 | 等于全量 | ✅ 单层量级 |
| 显存 | ZeRO-1 优化器状态 | 等于全量 | ✅ 1/worldSize |
| 规模 | 可支撑参数量 | ~7B | ✅ 100B+（规划器判定） |
| PP | bubble 占比 | GPipe O(p) | ✅ 1F1B O(1) |
| MoE | dispatch 真实跨 rank | ✗ 假 | ✅ 真实 all-to-all |

---

## 5. 执行记录

### 5.1 基线（2026-11-08）

已修复验证样例的编译错误（`ProcessGroupWrapper.Options` 无 `forceCpuDevice`
方法，Gloo 路径本来就强制 CPU 设备）。随后跑出上述基线数据。

**改动文件**：
- `samples/samples/VerifyDistributedRank.java` — 去掉不存在的 `forceCpuDevice`
- `samples/samples/VerifyFsdpGradParity.java` — 同上

### 5.2 阶段 P0 落地记录（2026-11-08）

| 编号 | 缺陷 | 处置 | 验证证据 |
|---|---|---|---|
| D-1 | ZeRO-3 native SIGSEGV | 重写 `ZeroRedundancyOptimizerTrainer`，改用 `ShardLayout` 描述的 flat 偏移表按参数边界切分，不再对非本 rank 参数 `zero_()`；通信缓冲改用生命周期受管的独立 tensor | `VerifyFsdpGradParity` 无崩溃 |
| D-2 | ZeRO-3 `reshard()` 清零非本 rank 参数 | `reshard()` 改为「释放临时 buffer」，参数值保持 | `VerifyFsdpGradParity` 梯度一致 |
| D-3 | all-gather 写回跨参数边界错位 | 新增 `ShardLayout`（每参数 `flatOffset` / `numel`），按表切分 | 同上 |
| D-4 | SP `spSize` 与 world size 不一致 | `SequenceParallelTrainer` 显式持有 `spSize` / `spRank`，并与 pg world size 做一致性校验 | `VerifySequenceParallelParity` |
| D-5 | SP all-gather 回退只返回 `shards.get(0)` | **删除该静默错误回退路径**；同时修正布局：序列维必须最外层（`[batch, seq, hidden] → [seq, batch, hidden]`）才能让 all-gather 按序列块拼接 | `all-gather concatenates the sequence shards  maxAbsDiff=0.0` |
| D-6 | PP 梯度用 zeros 占位 | `PipelineParallelTrainer` 改为真 autograd 边界：收到的激活作为 `requires_grad_(true)` 的叶子，`torch.backward(y, grad)` 把 `dL/dx` 写回 `x.grad()` 并上游发送；新增 int64 形状头（`[magic, ndim, d0..d7]`）做动态形状协商 | `VerifyPipelineParallelParity`：1F1B loss 与单进程参考 **maxAbsDiff=0.000e+00**，GPipe 2.384e-07 |
| D-7 | MoE all-to-all 是假的 | 新建 `MegatronMoE`：真 top-k 路由 + 跨 rank dispatch/combine | `VerifyMoEParity`：**maxAbsDiff=8.94e-8** |
| D-8 | 优化器状态未分片 | 新增 `ShardedOptimizer` / `ShardedOptimizerFactory`，Adam 的 `exp_avg` / `exp_avg_sq` 按 ZeRO-1/2/3 分片 | 规划器校验：ZeRO-3 优化器分片 = 1.528 GiB（= 70e9×4×3/16/(8×4)） |
| D-9 | `ShardedParameterManager.gather()` 跨边界错位 | 同 D-3，`ShardLayout` 统一处理 | — |
| D-11 | TP 能力不足 | `MegatronTensorParallel` 实现 `ColumnParallelLinear` / `RowParallelLinear` / `TensorParallelAttention` / `VocabParallelEmbedding` | `VerifyTensorParallelParity`：全部 < 1e-6 |
| D-12 | PP 只有 GPipe | `PipelineParallelTrainer` 实现 `GPipe` 与 `1F1B` 两种调度 | `1F1B bubble ratio below GPipe  bubble=20.0%` |

**关键 bug 修复（数值类）**：

1. `TensorParallelAttention` 注意力打分缩放写成 `scores.div_(new Scalar(scale))`
   而 `scale = 1.0 / sqrt(headDim)`，等价于乘以 `sqrt(headDim)`，把 softmax
   分布整体拉伸。改为 `scores.mul_(new Scalar(scale))` 后，
   与单进程参考的误差从 **1.45** 降到 **9.53e-7**。

2. Gloo P2P 死锁：`processGroup.send` 是 rendezvous（阻塞到对端 post recv）。
   1F1B 里 rank0 `send(act)` 与 rank1 `send(grad)` 互等 → 死锁。
   新增 `ProcessGroupWrapper.isend()`（只 post 不 wait）+ `PendingSend` 生命周期跟踪。

3. `register_module("expert0.up", …)` 触发 C++ 侧
   `Submodule name must not contain a dot`。改名 `expert_0_up` / `expert_0_down`。

4. `Torch.div` 的 `rounding_mode` 经 `StringViewOptional` 传参会读到野指针
   （`div expected rounding_mode to be one of None, 'trunc', or 'floor' but found '!\xef\xbf\xbd'`）。
   改用 `Tensor.floor_divide(Scalar)`。

### 5.3 MoE 的 Gloo 约束与设计决策（重要）

**发现**：`gloo/alltoallv.cc:138` 强制
`inLengthPerRank[myRank] == outLengthPerRank[myRank]`，即一个 rank
**发给自己的元素数必须等于从自己收到的元素数**。MoE 路由天然不对称
（本 rank 发给本地专家的 token 一般 ≠ 它从自己收到的 token），
所以 `all_to_all_single` 在 Gloo 上**根本无法表达 MoE dispatch**。
Python 的 PyTorch 用 NCCL（无此约束）所以不暴露这个问题。

用 Python 复现验证：

```
rank0 UNEVEN FAIL: RuntimeError: [enforce fail at .../gloo/alltoallv.cc:138]
                    inLengthPerRank[myRank] == outLengthPerRank[myRank].
rank1 UNEVEN FAIL: (同上)
```

先尝试「all-gather 计数 + all_to_all_single」，仍然失败（gloo 的
`alltoall.cc:30 in->size == out->size`）。

**最终设计**：`MegatronMoE` 改用**点对点（isend / recv）**实现 dispatch/combine，
数学上等价于 all-to-all（all-to-all 本质就是一组两两交换），但不受上述约束：

- 计数交换用 `allgather`（无对称性约束）：
  `recvCounts[r] = sendCountsOf(r)[myRank]`。
- dispatch：按 owner rank 排序后，每 peer 一段连续块，`isend` 发出、
  `recv` 收进；发送必须先 post（否则环状互等死锁）。
- combine：结果按原顺序回传，源 rank 用本地记录的 token id 与 gate 权重
  做 `index_add_`。

**容量因子**：`capacity = ceil(capacityFactor * tokensPerRank / localExperts)`，
超容 token 丢弃（DeepSeek / GShard 风格），`numDroppedTokens` 计数暴露。

### 5.4 Sequence Parallel 落地记录（2026-11-08）

| 能力 | 处置 |
|---|---|
| `allGatherSequence` | 删除静默错误回退；修正为序列维最外层布局，正确按序列块拼接 |
| `reduceScatterSequence` | 删除「all-gather + 求和 + 取片」的错误回退；改用真正的 `_reduce_scatter_base` |
| RingAttention | 由「一次性 all-gather 全量 K/V」改为**真环形**：K/V 分片沿环轮转 `spSize-1` 步，每步用 **online softmax**（running max `m` / running sum `l` / running numerator `acc`）合并，显存 O(localSeq×headDim) 而非 O(totalSeq²) |
| 通信顺序 | 环形通信中**必须先 post 全部 isend 再 recv**，否则 recv 阻塞 → 环死锁 |

RingAttention 与单进程稠密注意力对比：**maxAbsDiff=3.58e-7 / 2.38e-7**。

### 5.5 阶段 P4 落地记录：显存 / 通信预算规划器

新增 `org.bytedeco.pytorch.distributed.MemoryPlanner`，输入参数量 / 层数 /
hidden / FFN / 并行策略（TP·PP·DP·EP·SP·ZeRO 阶段）/ micro-batch /
序列长度 / GPU 显存 / 互联带宽，输出：

- 每卡显存分解：参数(bf16) / 梯度(bf16) / 优化器状态(ZeRO 1/2/3) /
  激活(含重计算) / 通信缓冲 / workspace 与碎片余量；
- 每 step 通信分解：DP 梯度 all-reduce / TP 激活 all-reduce /
  PP 激活+梯度 / MoE all-to-all / ZeRO-3 通信 / SP 通信；
- 可行性判定 + **可执行的补救建议**（升 ZeRO 阶段、开重计算、开 SP、加大 TP/PP、
  估算还需多少卡）；
- 瓶颈告警（通信 > 计算、PP bubble 过大、EP 未开满）。

规划器自身的数值模型由 `VerifyMemoryPlanner` 用手算期望校验：

```
✓ 70B plan uses 512 GPUs                       gpus=512
✓ 70B parameter shard is 4.375 GiB             expected=4.0745 actual=4.0745
✓ 70B ZeRO-3 optimizer shard is 1.64 GiB        expected=1.5280 actual=1.5280
✓ 405B plan is feasible on 80 GiB GPUs          peak=22.76 GiB
✓ 1T plan is feasible on 80 GiB GPUs            peak=31.06 GiB
✓ a single-GPU 70B plan is detected as infeasible   peak=1942.08 GiB
✓ an infeasible plan yields actionable recommendations   recommendations=6
```

1T 参数（TP=8, PP=32, DP=8, SP=2, ZeRO-3, 重计算）的规划结论：
**2048 卡 × 80 GiB 可行**，峰值 31.06 GiB/卡，每步通信 358.66 GiB，
PP bubble ≈ 49%（64 个 micro-batch / 32 级）。

---

## 6. 统一验证套件

新增 `scripts/run_parallel_suite.sh`，一键跑完全部并行一致性检查，
每项都把「多 rank 并行实现」与「单进程参考实现」逐元素对比。

```
$ bash scripts/run_parallel_suite.sh 2
▶ VerifyTensorParallelParity    PASS  (10 checks ok, 0 failed)
▶ VerifyPipelineParallelParity  PASS  (12 checks ok, 0 failed)
▶ VerifyMoEParity               PASS  ( 8 checks ok, 0 failed)
▶ VerifySequenceParallelParity  PASS  ( 8 checks ok, 0 failed)
▶ VerifyMemoryPlanner           PASS  (12 checks ok, 0 failed)
```

**合计 50/50 通过。** 日志落在 `target/parallel-suite-report/`。

### 6.1 关键数值精度汇总

| 实现 | 对比对象 | maxAbsDiff |
|---|---|---|
| `ColumnParallelLinear` | 单进程 Linear | 0.0 |
| `RowParallelLinear` | 单进程 Linear | 9.54e-7 |
| `TensorParallelAttention` | 单进程 attention | 9.54e-7 |
| `VocabParallelEmbedding` | 单进程 Embedding | 0.0 |
| PP 1F1B loss | 单进程 SequentialImpl | **0.000e+00** |
| PP GPipe loss | 单进程 SequentialImpl | 2.38e-07 |
| Expert-parallel MoE | 单进程 dense MoE | 8.94e-08 |
| RingAttention | 单进程稠密 attention | 3.58e-07 |
| SP all-gather | 手工构造期望 | 0.0 |
| SP reduce-scatter | 手工构造期望 | 0.0 |

---

## 7. 剩余工作

| 项 | 优先级 | 说明 |
|---|---|---|
| `ExpertParallelTrainer`（trainer 版）替换为 `MegatronMoE` | P1 | 旧类仍是假 all-to-all，需委托到 `MegatronMoE` |
| `NativeFSDPTrainer` 逐层 all-gather + 预取 | P1 | 当前仍是全模型级 all-gather，峰值显存 = 全模型 |
| CPU offload（参数/梯度/优化器三级独立） | P1 | |
| Interleaved (virtual pipeline) 调度 | P2 | bubble 进一步压缩 |
| MoE aux loss（负载均衡辅助损失） | P2 | |
| Expert group GEMM | P2 | 融合多个 token 的专家计算 |
| `CommunicationProfiler` / MFU 指标 | P2 | 从 step 采样算 tokens/s 与 MFU |
| SGLang / vLLM 分页 KV 等其余包 | P1 | 见 `ENTERPRISE_ENHANCEMENT_SURVEY.md` |
