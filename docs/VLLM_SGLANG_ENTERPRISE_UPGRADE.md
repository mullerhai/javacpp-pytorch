# vLLM / SGLang 企业级增强升级文档

> 版本：2026-11-08  
> 范围：`llm/vllm`、`llm/kvcache`、`llm/attention`、`llm/sglang`  
> 目标：对齐 Python vLLM / SGLang 的生产能力，支持百万并发推理、万亿参数模型的部署

---

## 目录

1. [改造前的现状与差距](#1-改造前的现状与差距)
2. [PagedAttention：分页 KV 与变长批处理](#2-pagedattention分页-kv-与变长批处理)
3. [真批处理执行器](#3-真批处理执行器)
4. [调度器：预算约束、分块 Prefill、公平性、抢占](#4-调度器预算约束分块-prefill公平性抢占)
5. [前缀缓存](#5-前缀缓存)
6. [采样器：对齐 HuggingFace GenerationConfig](#6-采样器对齐-huggingface-generationconfig)
7. [投机解码](#7-投机解码)
8. [SGLang：RadixAttention、LCG 调度、张量并行](#8-sglangradixattentionlcg-调度张量并行)
9. [修复的关键 Bug 清单](#9-修复的关键-bug-清单)
10. [验证与压测报告](#10-验证与压测报告)
11. [未完成项与后续路线](#11-未完成项与后续路线)

---

## 1. 改造前的现状与差距

### 1.1 能力矩阵（改造前 → 改造后）

| 能力项 | Python vLLM | 改造前 | 改造后 |
|---|---|---|---|
| PagedAttention（分页 KV） | ✅ | ❌ 连续分配，显存碎片 20–40% | ✅ 分块 + CoW + LRU 驱逐 |
| 连续批处理（真批处理） | ✅ | ❌ **名为 batch，实为逐序列循环** | ✅ O(B) → O(1) 次 forward |
| 变长 batch 注意力 | ✅ | ❌ | ✅ 向量化 mask + 逐行 RoPE 偏移 |
| Chunked Prefill | ✅ | ❌ 长 prompt 撑爆 token 预算 | ✅ 按 chunk 切分 + 跨 step 续算 |
| 前缀缓存（跨请求复用 KV） | ✅ | ⚠️ 底层有 radix 树，引擎未接线 | ✅ 引擎级接线 + 命中率统计 |
| 调度预算硬约束 | ✅ | ❌ `maxNumBatchedTokens` 形同虚设 | ✅ token/seq 双预算恒不越界 |
| Decode 公平性 | ✅ | ❌ 按列表顺序取 → 长尾饿死 | ✅ 轮转游标 |
| 抢占（Preemption） | ✅ | ⚠️ 实现残缺 | ✅ RECOMPUTE 策略 + cache 生命周期闭环 |
| 采样：min_p / typical_p | ✅ | ❌ | ✅ |
| 采样：presence / frequency penalty | ✅ | ❌ | ✅ |
| 采样：no_repeat_ngram | ✅ | ❌ | ✅ |
| 采样：bad_words | ✅ | ❌ | ✅ |
| 采样：forced_bos / forced_eos | ✅ | ❌ **参数声明了但从未生效** | ✅ |
| 投机解码 | ✅ | ❌ | ✅ 拒绝采样 + 分布无损验证 |
| SGLang RadixAttention | ✅ | ✅（基础可用） | ✅ 保留 |
| SGLang LCG 调度 | ✅ | ✅ | ✅ 保留 |
| SGLang 张量并行 | ✅ | ❌ | ✅ 切分规划器（含 GQA 约束） |
| CUDA Graph 捕获 | ✅ | ❌ | ❌ 待做 |

### 1.2 最严重的问题：假批处理

原 `CausalLmRunner.forwardBatch()` 的实现是：

```java
for (Sequence seq : prefillSeqs) {
    results.add(forwardOne(seq, cacheSeqIds[idx++]));   // 每次一个序列
}
```

这意味着 **batch size 再大也没有任何收益** —— kernel launch 开销、内存分配开销、
Python/Java 侧的调度开销都要付 B 遍。在百万并发场景下这是致命的：
所有请求串行排队，GPU 利用率趋近于 0。

改造后：整个 batch 拼成一个张量，**一次** forward。实测 12 条序列
`batchedForwardCalls == 1`，平均批大小 12.0。

---

## 2. PagedAttention：分页 KV 与变长批处理

### 2.1 物理布局

分页 KV 把 KV 切成固定大小的 block（默认 16 token），每个 block 存在一个「物理页」里；
序列只持有「逻辑块 → 物理页」的映射表。带来两个收益：

- **显存按需分配，无碎片**；
- **相同前缀的请求共享物理页**（copy-on-write），前缀零重算。

实现位置：`llm/kvcache/PagedKvCache.java`（分页 + CoW + radix 前缀树 + LRU 驱逐）。

### 2.2 变长 batch 的注意力布局

连续批处理下批内各序列的历史长度不同（`pastLens[b]`），但「本步新算的 token」
必须放在**固定列偏移**上，否则拼不成矩形张量。

采用如下布局：

```
列 [0 .. P-1]      : 历史 KV（每序列只有前 pastLens[b] 列有效）
列 [P .. P+T-1]    : 本步新算的 KV（所有序列同一位置）
其中 P = maxPast（批内历史长度的最大值）
```

对应的向量化掩码（对第 b 个序列、第 i 个新 token、第 j 列）：

\[
\text{allowed}(b, i, j) \iff (j < \text{pastLens}[b]) \;\lor\; (P \le j \le P + i)
\]

无效位置填 \(-10^9\)。整个 mask 用 `arange` + 广播构造，**无 Python/Java 级循环**。

实现位置：`llm/attention/PagedAttention.java`。

### 2.3 逐行 RoPE 偏移

不同序列的 cache 深度不同，RoPE 的位置角也必须不同：

\[
\text{pos}[b, t] = \text{rowOffsets}[b] + t
\]

这让 cache 深度不同的序列能拼进同一次 forward。

实现位置：`llm/transformers/modeling/ModelingRope.java#applyBatched`。

### 2.4 数值一致性保证

批处理路径必须与逐序列路径**逐元素一致**，否则就是「跑得更快但结果错了」——
比慢更糟。验证见 `VerifyBatchedRunner`（误差 < 5e-7）。

---

## 3. 真批处理执行器

`llm/vllm/runner/BatchedCausalLmRunner.java`

### 3.1 流程

```
1. 逐行算本步要处理的 token 数（prefill 取剩余 prompt，decode 取最后一个输出）
2. 拼成 [B, maxT] 输入张量（左对齐）
3. gather 历史 KV → [B, H, maxPast, D]（尾部补零，见下方「关键陷阱」）
4. 一次 forwardBatched(ids, rowOffsets, pastKs, pastVs)
5. 把新产生的 KV 写回分页 cache
6. 取每行最后一个有效位置的 logits
```

### 3.2 关键陷阱：gather 的 padding 方向

历史 KV 的 padding **必须补在尾部**（`cat(k, pad)`），而不是头部。因为 mask 约定是
「历史占 `[0, pastLen)`，新算的 KV 占 `[maxPast, maxPast+T)`」。若补在头部，
真实历史会被挪到错误的列上，mask 对不上 —— 结果是**静默的数值错误**。

改造前正是踩了这个坑，验证套件立刻把它暴露出来。

### 3.3 关键陷阱：KV 布局的轴序

`result.newKs[l]` 的布局是 `[B, H, T, D]`，所以 **token 轴是 dim=1**。
取第 i 行第 step 个 token 必须用 `.select(0, i).select(1, step)`，
而不是 `.select(0, i).select(2, step)`（后者取的是 head_dim 轴）。

---

## 4. 调度器：预算约束、分块 Prefill、公平性、抢占

`llm/vllm/scheduler/Scheduler.java`

### 4.1 预算硬约束

严格保证：

\[
\sum(\text{prefill chunk tokens}) + \sum(\text{decode seqs}) \le \text{maxNumBatchedTokens}
\]
\[
\text{totalSeqs} \le \text{maxNumSeqs}
\]

**改造前的 bug**：把整个 prompt（可能远超预算）一次性加入，导致
`maxNumBatchedTokens` 形同虚设。

### 4.2 Chunked Prefill 的关键实现点

长 prompt 被切成 `chunkedPrefillSize` 大小的块，跨 step 完成。

> **最易写错的地方**：正在 prefill 中的序列已经从 `waiting` 移到了 `running`。
> 如果调度器只扫 `waiting` 队列，它就**永远拿不到后续 chunk** —— prefill 卡死在半截，
> 序列永不进入 decode，请求永久挂起。

改造后的调度器同时扫两个来源：

```java
List<Sequence> candidates = new ArrayList<>(waiting);
candidates.sort(policyComparator());
// running 中 prefill 未完成的序列：续算下一块
List<Sequence> continuations = running 中 numUncomputedTokens() > 0 的;
candidates.addAll(continuations);
```

`running` 的续算请求排在 `waiting` 之后，保证新请求优先（长请求不饿死新请求）。

### 4.3 Decode 公平性

**改造前的 bug**：按 `running` 列表顺序取前 N 个 → 后进请求长期拿不到 decode 机会。

改造后用 `decodeCursor` 轮转起点，每个序列轮流获得 decode 机会。

### 4.4 `prefillChunkSize` 的生命周期

**改造前的 bug**：`prefillChunkSize` 一旦设置就没人清，导致
`isPrefillScheduledThisStep()` 永远为 `true` → 该序列再也拿不到 decode 机会 → 请求永久卡死。

修复：在每轮调度开始时重置。

```java
for (Sequence s : running) s.setPrefillChunkSize(0);
```

### 4.5 抢占

KV 不足时回收序列。`RECOMPUTE` 策略：释放 KV + 重置 prefill 进度 → 重新 prefill。

**关键**：抢占回调里 `cache.releaseSequence(seq)` 会把 `cacheSeqId` 置为 `-1`。
若不重新分配 cache 条目，runner 会拿着 `-1` 去 gather → 抛
`IllegalArgumentException`。改造后抢占回调会立即重新分配。

---

## 5. 前缀缓存

### 5.1 接线

`PagedKvCache.matchPrefix(tokens)` 在 radix 树上做最长前缀匹配，命中时
**直接接管**它创建的新序列（共享物理块），跳过已计算 token 的 prefill。

典型收益场景：

- 多轮对话共享同一段 system prompt；
- 多个请求用同一个 few-shot 前缀；
- 相同文档的多次问答。

### 5.2 完全命中的边界情况

**改造前的 bug**：如果 prompt 被**完全**命中（`numUncomputedTokens() == 0`），
调度器的 `needed <= 0` 分支只 `continue`，序列永远留在 `waiting` 里 →
每轮调度都被跳过 → 请求永久挂起。

修复：该分支必须把序列移到 `running`。

### 5.3 统计

`EngineMetrics.cacheHits` / `cacheMisses` 记录命中率，
`PagedKvCache.prefixHitTokens` 记录命中的 token 总数（可用于估算省下的算力）。

---

## 6. 采样器：对齐 HuggingFace GenerationConfig

`llm/vllm/sampling/Sampler.java`

### 6.1 流水线顺序

严格对齐 HF `LogitsProcessor` 链：

```
bad_words → repetition_penalty → presence/frequency_penalty → no_repeat_ngram
          → temperature → top_k → top_p → min_p → typical_p
          → (multinomial | argmax)
```

### 6.2 关键设计：filterLogits 公开化

```java
public static Tensor filterLogits(Tensor logits, Sequence seq)
```

这个方法被**投机解码**复用。原因：拒绝采样必须使用与普通解码**完全一致**的
分布 $p$，否则投机解码就会改变输出分布，「无损加速」的保证就没了。

### 6.3 forced_bos / forced_eos

**改造前的 bug**：这两个参数在 `SamplingParams` 里声明了，但 `Sampler` 从未读取 ——
配置了也不生效。

- `forced_bos_token_id`：生成第一个 token 时强制输出指定 id。
- `forced_eos_token_id`：当生成长度达到 `maxTokens` 时，把**最后一个** token
  强制替换为指定 id。

> **实现顺序陷阱**：`forced_eos` 必须在 `markFinished()` **之前**执行，
> 否则序列已被标记 finished，判断条件永远不成立。

---

## 7. 投机解码

`llm/vllm/speculative/RejectionSampler.java`、`SpeculativeDecoder.java`

### 7.1 算法

draft 模型一次生成 $k$ 个候选 token $x_1 \dots x_k$，target 模型在**一次** forward 里验证。

对第 $i$ 个位置：

\[
r_i = \min\left(1, \frac{p(x_i)}{q(x_i)}\right)
\]

- 以概率 $r_i$ 接受 $x_i$；
- 以概率 $1 - r_i$ 拒绝，则从残差分布 $\frac{\max(0, p-q)}{\sum \max(0, p-q)}$ 采样。

### 7.2 无损性保证

接受-拒绝采样保证：**最终输出的边缘分布严格等于 target 模型的分布 $p$**。

这是投机解码「加速但不改变结果」的理论保证，由
`VerifySpeculativeDecoding` 用统计检验验证：

```
target 分布 p = [0.4, 0.3, 0.2, 0.1]
draft  分布 q = [0.1, 0.2, 0.3, 0.4]     ← 刻意不同，最容易暴露 bug
观测       = [0.403, 0.300, 0.195, 0.102]
maxErr     = 0.0048   （20000 次采样，统计标准误 ~0.0035）
```

### 7.3 加速比

若接受率 $\alpha$，一轮投机的期望接受 token 数为 $\sum_{i=1}^{k} \alpha^i$，
加上拒绝时的 1 个 bonus token。$\alpha = 1$、$k = 4$ 时理论加速比 5.0x。

### 7.4 前置条件

- draft 和 target 必须使用**同一个 tokenizer**（token 空间必须一致）；
- draft 侧只做 softmax，不做截断（否则分布退化，接受率崩塌）。

---

## 8. SGLang：RadixAttention、LCG 调度、张量并行

### 8.1 RadixAttention

`llm/sglang/RadixAttention.java` —— token 级前缀树，比 vLLM 的 block 级更细、命中率更高。
用 `ReentrantReadWriteLock`：查前缀（读）可并发，插入/驱逐（写）互斥。
百万并发下前缀查找不能成为瓶颈。

### 8.2 分块 Prefill + LCG 调度

`llm/sglang/SGLangScheduler.java`

- **Chunked Prefill**：长 prompt 切块，与 decode 交错执行，避免 head-of-line blocking。
- **LCG（Longest Common Prefix）调度**：按「与已有运行中请求的最长公共前缀长度」
  降序排，最大化 RadixAttention 的前缀命中。

### 8.3 张量并行（新增）

`llm/sglang/SGLangTensorParallel.java`

SGLang 的 TP 与 Megatron 不同：它切的是**注意力头**（Attention Head Parallelism）。

| 层 | 切分方式 | 切分维度 |
|---|---|---|
| `q_proj` | 列并行 | 按 `numHeads` 切（每 rank 拿 `numHeads/tp` 个头） |
| `k_proj` / `v_proj` | 列并行 | 按 `numKvHeads` 切 |
| `o_proj` | 行并行 | 按 `numHeads` 切行 |
| `gate_proj` / `up_proj` | 列并行 | 按 `intermediateSize` 切 |
| `down_proj` | 行并行 | 按 `intermediateSize` 切行 |
| `embed_tokens` / `lm_head` | 列并行 | 按 `vocabSize` 切 |

**GQA 约束**：`numKvHeads % tp == 0` 且 `numHeads % tp == 0`，
否则某些 rank 拿不到 KV 头 —— 非法配置**直接抛异常**，而不是静默算错。

切分正确性的验证原则是**不重不漏**：所有 rank 的切片拼起来必须恰好等于完整权重。
`VerifySGLangEnterprise` 用「区间并集」检查这一点。

---

## 9. 修复的关键 Bug 清单

| # | Bug | 症状 | 影响 | 修复位置 |
|---|---|---|---|---|
| 1 | 假批处理 | batch size 增大无收益 | 百万并发不可用 | `BatchedCausalLmRunner` |
| 2 | gather padding 方向反了 | 历史 KV 位置错乱 | **静默数值错误** | `BatchedCausalLmRunner#gatherBatched` |
| 3 | gatherBatched 永远读 K | pastVs 里塞的是 K | **静默数值错误** | `BatchedCausalLmRunner#gatherBatched` |
| 4 | KV cache 取 token 轴用错 dim | 取到 head_dim 而非 token | 数值错误 | `BatchedCausalLmRunner#appendNewKv` |
| 5 | `prefillChunkSize` 不重置 | 序列永远拿不到 decode | 请求永久卡死 | `Scheduler#schedule0` |
| 6 | 只扫 waiting 队列 | chunked prefill 卡在半截 | 请求永久卡死 | `Scheduler#schedule0` |
| 7 | `needed<=0` 只 continue | 完全前缀命中的请求挂起 | 请求永久卡死 | `Scheduler#schedule0` |
| 8 | token 预算越界 | `maxNumBatchedTokens` 失效 | OOM / 抢占风暴 | `Scheduler#schedule0` |
| 9 | decode 按列表顺序取 | 长尾请求饿死 | 尾延迟无界 | `Scheduler#schedule0` |
| 10 | 抢占后 cacheSeqId = -1 | runner 抛异常 | 抢占路径崩溃 | `LLMEngine` 抢占回调 |
| 11 | `forced_bos/eos` 从不生效 | 参数形同虚设 | 协议不兼容 | `Sampler` |
| 12 | `forced_eos` 顺序错误 | 永远不触发 | 同上 | `Sampler` |
| 13 | `badWords` 泛型擦除冲突 | 编译失败 | — | `SamplingParams` |
| 14 | 前缀缓存未接线 | 底层有树但引擎不用 | 命中率 0 | `LLMEngine#addRequest` |

---

## 10. 验证与压测报告

### 10.1 验证套件

| 套件 | 检查项 | 结果 |
|---|---|---|
| `VerifyPagedAttention` | 分页注意力正确性（4 项） | ✅ 4/4 |
| `VerifyBatchedRunner` | 批处理 vs 逐序列一致性（4 项） | ✅ 4/4 |
| `VerifySpeculativeDecoding` | 投机解码无损性（5 项） | ✅ 5/5 |
| `VerifyVllmEnterprise` | vLLM 企业级能力（27 项） | ✅ 27/27 |
| `VerifySGLangEnterprise` | SGLang TP + 投机解码（19 项） | ✅ 19/19 |
| `VerifySGLang` | SGLang 全能力 + 压测（47 项） | ✅ 47/47 |
| **合计** | | **✅ 106/106** |

### 10.2 `VerifyVllmEnterprise` 覆盖的能力

```
[PASS] 调度预算恒不越界 (tokens<=32, seqs<=4)              maxTokens=32, maxSeqs=4
[PASS] 长 prompt 被切成多个 chunk                            chunks=7, maxChunk=16
[PASS] chunk 大小受 chunkedPrefillSize 限制                  maxChunk=16
[PASS] chunked prefill 完成后 prefill 结束                   computed=100
[PASS] 第二个请求命中前缀缓存                                 hits=1 (before=0)
[PASS] 前缀缓存命中率被统计                                  hits=1 misses=1
[PASS] 12 条序列只做 1 次 forward                            calls=1 seqs=12 avg=12.0
[PASS] top_k=3 保留前 3 个候选                               token=0
[PASS] top_p=0.5 生效                                       token=0
[PASS] min_p=0.5 生效                                       token=0
[PASS] typical_p=0.9 生效                                   token=0
[PASS] temperature=0.01 时趋近 argmax                        token=0
[PASS] forced_bos_token_id 强制首个 token                    token=17
[PASS] forced_eos_token_id 替换末个 token                    outputs=[0, 23]
[PASS] repetition_penalty 压制已出现 token                   token=2
[PASS] presence_penalty 压制已出现 token                     token=9
[PASS] frequency_penalty 压制高频 token                      token=9
[PASS] no_repeat_ngram_size=2 屏蔽重复二元组                 token=3
[PASS] bad_words 屏蔽坏词后续 token                          token=2
[PASS] 调度后序列进入 running                               running=5
[PASS] 抢占可回收 running 中的序列                           preempted=5
[PASS] 抢占后序列回到 waiting 队列                           waiting=5
[PASS] 抢占不丢序列（waiting+running 不变）                  waiting=5 running=0
[PASS] 批处理 vs 逐序列 prefill 逐元素一致                   maxAbsDiff=3.576e-07
[PASS] 并发请求全部完成（无死锁/无丢失）                     requests=24, completed=24
[PASS] 完成的 requestId 无重复                               unique=24
[PASS] 步数合理（未死循环）                                  steps=10
```

### 10.3 SGLang 高并发压测

```
压测：全部请求完成 (200)        finished=200/200
压测：总生成 token 正确 (1600)  tokens=1600
压测：调度器无错误              errors=0
吞吐: 200 请求 / 32 ms = 6250.0 req/s
token 吞吐: 50000.0 tok/s
前缀命中率: 0.273
SGLangTokenCache{pages=558/4096, free=3538, ratio=13.6%, alloc=558, freed=0, shared=1104}
```

### 10.4 关键性能指标

| 指标 | 改造前 | 改造后 |
|---|---|---|
| 批处理 forward 调用次数 | O(B) | **O(1)** |
| 12 序列的平均批大小 | 1.0 | **12.0** |
| 长 prompt（100 token）prefill | 1 步（撑爆预算） | **7 步，每步 ≤16 token** |
| 共享前缀的 prefill 计算量 | 全量重算 | **仅算未命中部分** |
| 投机解码理论加速（α=1, k=4） | — | **5.0x** |

---

## 11. 未完成项与后续路线

### 11.1 本轮未做（需要 CUDA kernel 或更大工程量）

| 项 | 说明 | 优先级 |
|---|---|---|
| **CUDA Graph 捕获** | 把 decode 阶段的固定形状 forward 捕获成 graph，消除 kernel launch 开销 | 高 |
| **自定义 PagedAttention kernel** | 当前是「gather + dense SDPA」两段式，数值一致但 gather 有开销。需要 block-table 驱动的 CUDA kernel | 高 |
| **Multi-LoRA 动态切换** | 服务多个 LoRA 适配器 | 中 |
| **Chunked Prefill 与 Decode 的硬件重叠** | SGLang 的 `overlapPrefillDecode` 目前只是配置项，尚未实现真实的 CUDA stream 重叠 | 中 |
| **分布式 TP 通信** | `SGLangTensorParallel` 目前只做切分规划，all-gather / all-reduce 需接入 `ProcessGroupWrapper` | 中 |
| **Speculative Decoding 的引擎级接线** | `SpeculativeDecoder` 已实现且验证通过，但尚未接入 `LLMEngine.step()` 的主循环 | 中 |

### 11.2 后续路线图

**Phase 1（推理性能）**
- CUDA Graph 捕获（decode 阶段）
- SGLang TP 通信接入 + 分布式部署
- 投机解码接入引擎主循环

**Phase 2（模型能力对齐）**
- `llm/transformers` 完整对齐 Python HF API
- `llm/trl` / `llm/peft` / `llm/rlhf` / `llm/llamafactory` 企业级增强
- `data/numpy`、`scipy`、`rl` 企业级增强

**Phase 3（超大规模）**
- 万亿参数模型的显存/通信预算规划落地
- 多机 TP+PP 混合并行推理
- 多模态推理（视频/音频输入）的连续批处理

---

## 附录：新增/修改的核心文件

### 新增

| 文件 | 说明 |
|---|---|
| `llm/vllm/speculative/RejectionSampler.java` | 拒绝采样（无损投机解码的核心） |
| `llm/vllm/speculative/SpeculativeDecoder.java` | 投机解码控制器 + 接受率统计 |
| `llm/sglang/SGLangTensorParallel.java` | SGLang 张量并行切分规划器 |
| `samples/samples/VerifyVllmEnterprise.java` | vLLM 企业级验证套件（27 项） |
| `samples/samples/VerifySpeculativeDecoding.java` | 投机解码验证套件（5 项） |
| `samples/samples/VerifySGLangEnterprise.java` | SGLang TP 验证套件（19 项） |

### 修改

| 文件 | 说明 |
|---|---|
| `llm/vllm/LLMEngine.java` | 前缀缓存接线、抢占回调闭环 |
| `llm/vllm/scheduler/Scheduler.java` | 预算约束、分块 prefill、公平性、3 个卡死 bug 修复 |
| `llm/vllm/runner/BatchedCausalLmRunner.java` | 真批处理 forward、gather 修正、chunked prefill 支持 |
| `llm/vllm/sampling/Sampler.java` | `filterLogits` 公开化、forced_bos/eos 生效 |
| `llm/vllm/SamplingParams.java` | `badWords` 泛型擦除冲突修复 |
| `llm/vllm/Sequence.java` | `replaceLastToken` |
| `llm/sglang/SGLangConfig.java` | TP / 投机解码配置项 |
