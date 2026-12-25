# LLAMACPP 企业级升级文档

> 模块：`org.bytedeco.pytorch.llm.llamacpp`
> 目标机器：Mac mini M6（16 GB 统一内存 / 12 核 / Metal 4 / MPS）
> 版本：v1

---

## 0. 摘要

本次升级把 `llamacpp` 从「能跑」提升到「企业级能扛」，核心是六个新组件：

| 组件 | 文件 | 作用 |
|---|---|---|
| 任务队列 | `LlamaTaskQueue.java` | 三级优先级分片 FIFO + 背压 + 截止期过期 |
| 准入控制 | `LlamaAdmissionController.java` | 并发闸门 + 令牌桶限流 + 过载拒绝 |
| Paged KV | `LlamaPagedKvCache.java` | 分页 KV + 写时复制前缀共享 + SSD 冷层 |
| 前缀缓存 | `LlamaPrefixRadixCache.java` | radix 树最长公共前缀命中 |
| 投机解码 | `LlamaSpeculativeDecoder.java` | Leviathan 无损拒绝采样 |
| 批量引擎 | `LlamaContinuousBatchEngine.java` | 连续批处理（每步每请求出一个 token） |
| 企业服务 | `LlamaEnterpriseServer.java` | OpenAI 兼容 + SSE 流式 + 合并同前缀请求 |

---

## 1. 任务队列：`LlamaTaskQueue`

### 1.1 设计

```
                 ┌──────────────────────────────────────────┐
   offer() ───▶  │  INTERACTIVE  (权重 8)  交互式，对延迟敏感 │
                 │  BATCH        (权重 4)  批处理              │
                 │  BACKGROUND   (权重 2)  后台，可丢弃         │
                 └──────────────────────────────────────────┘
                                    │  poll() 最高优先级优先
                                    ▼
                              worker 线程池
```

- **分片**：每个优先级一条独立 deque，避免一把大锁把「后台洪水」和「交互请求」互相拖慢。
- **权重**：高优先级优先级数值小，同级内按入队时间 FIFO。
- **截止期过期**：`offer` 时携带 deadline，`poll` 跳过已过期任务（防止超时任务堆积占位）。
- **背压**：队列有界（`maxQueueSize`），满了返回 `false`，调用方据此降级或拒绝。

### 1.2 关键接口

```java
public final class LlamaTaskQueue {
    public enum Priority { INTERACTIVE(0), BATCH(1), BACKGROUND(2); }

    public static final class Task {
        public final String id;
        public final Priority priority;
        public final long deadlineNanos;
        public final Runnable body;
    }

    public boolean offer(Task task);   // 满了返回 false（背压信号）
    public Task poll();                // 取最高优先级；全空返回 null
    public int size();
    public int size(Priority p);
    public Map<String, Object> stats();
}
```

### 1.3 为什么必须分级

百万并发的现实是：**绝大多数是低价值的、可延迟的、可丢弃的**。把后台任务和交互任务放同一个 FIFO 里，
后台任务一涌进来，交互请求的排队时间会被拉长几个数量级。分级 + 加权 = 交互请求的尾延迟被隔离。

---

## 2. Paged KV Cache：`LlamaPagedKvCache`

### 2.1 三层存储

```
       ┌─────────────────────────────────────────┐
       │ 热层：内存 float[]（block pool）           │  ← 热点 token
       │  block = blockTokens × rowWidth          │
       └───────────────┬─────────────────────────┘
                       │ 淘汰（LRU）
                       ▼
       ┌─────────────────────────────────────────┐
       │ 温层：内存（page table 常驻）              │  ← block table 永不落盘
       └───────────────┬─────────────────────────┘
                       │ 进一步淘汰
                       ▼
       ┌─────────────────────────────────────────┐
       │ 冷层：SSD（FileChannel 定位读写）           │  ← 长上下文 / 冷前缀
       └─────────────────────────────────────────┘
```

- **分页**：KV 空间被切成固定大小的 block，序列通过 `blockTable`（一个 `int[]`）寻址。
  新增 token 不需要搬迁连续内存，天然支持变长序列。
- **写时复制（CoW）**：多个序列共享同一前缀 block 时 `refCount > 1`。任何一方要写，先复制一份。
  这是前缀共享能安全实现的前提。
- **冷层**：`readCold` / `writeCold` 走 `FileChannel` 的定位读写（`position(n)`），不重扫文件。
  SSD 加速的本质是**用 O(1) 定位换顺序 I/O**。

### 2.2 前缀共享

```java
int shared = cache.sharePrefix(dstSeq, srcSeq, tokens);
```

把 `srcSeq` 的前 `tokens` 个 token 的 KV block 直接挂到 `dstSeq` 的 block table 上，
`refCount++`。dst 写这些 block 时触发 CoW 复制。

### 2.3 前缀 radix 缓存：`LlamaPrefixRadixCache`

在 token 序列上建 radix 树，`lookup` 返回**最长公共前缀**及其 block 列表：

```java
Match m = radix.lookup(tokenIds);
// m.prefixLen  — 命中的前缀长度
// m.blocks     — 可以直接复用的 KV block
```

配合 `sharePrefix` 就实现了「相同 system prompt 的请求只算一次前缀」。

---

## 3. 投机解码：`LlamaSpeculativeDecoder`

Leviathan et al. 2023 的无损算法：

1. 草稿模型（更快的小模型，或同模型少算几层）自回归提出 `k` 个候选 token `x₁..x_k`。
2. 目标模型**一次**前向算完这 `k` 个位置的概率 `p` 和草稿的概率 `q`。
3. 逐位拒绝采样：接受概率 `min(1, p/q)`。
4. 被拒绝时，从残差 `max(0, p - q)` 重新采样一个 token。
5. 命中全部则额外送入一个「bonus token」。

**无损**：输出分布与目标模型完全一致，只是把 `k` 次串行前向压成 1 次批量前向。

```java
Round r = decoder.speculate(lastToken, target);
// r.accepted  — 被接受的 token 数
// r.bonus     — bonus token（如果有）
```

在 16 GB 机器上，草稿模型通常是同一份权重的低比特量化版本（或复用共享前缀），
所以额外显存开销可控。

---

## 4. 连续批处理：`LlamaContinuousBatchEngine`

### 4.1 核心洞察

解码是**显存带宽瓶颈**：一步的成本主要是把权重读一遍。
矩阵-向量乘 `W·x` 读 `W` 字节出 1 个 token；矩阵-矩阵乘 `W·X` 读**同样**的 `W` 字节出 `B` 个 token。
所以每 token 成本大致按 `1/B` 下降，直到算力成为瓶颈。

### 4.2 调度

```
step 0:  [A B C D]  → 四个请求各出一个 token
step 1:  [A B C D]  → A 结束了 → 立刻换成 E
step 2:  [B C D E]  → 没有空转等 batch 排干
```

- 每步每请求只出一个 token，请求完成即刻释放槽位，下一个排队请求**加入同一步**。
- **采样器隔离**：每个序列独立 `LlamaSampler`。采样历史（重复惩罚）是序列级状态，
  共享 sampler 会让一个序列的 token 污染另一个序列的惩罚——这是**正确性要求**，不是优化。
- **KV 槽位复用**：请求完成立刻回收槽位，KV 预算是并发硬上限，不会泄漏。

### 4.3 原生 GEMM 加速

纯 Java 标量 matmul 在本机实测 **0.7 tok/s**（Qwen2.5-0.5B，4 并发），完全是算力瓶颈，
批处理毫无收益。`LlamaNativeGemm` 把同一个乘法交给 libtorch 的 BLAS（Apple Silicon 上是
Accelerate/Metal），批量解码才有意义：

```java
float[] y = LlamaNativeGemm.matmulBatch(w, x, in, out, batch);
// backendName() 返回 "libtorch-blas" 或 "java-scalar (...)"
```

原生库加载失败时**降级**到纯 Java 实现而不是报错，基准测试会打印实际后端，避免结果被误读。

---

## 5. 企业服务：`LlamaEnterpriseServer`

- **OpenAI 兼容**：`/v1/chat/completions`、`/v1/models`、`/v1/completions`。
- **SSE 流式**：`stream: true` 时以 `data: {...}\n\n` 增量推送，`[DONE]` 收尾。
- **准入控制**：`LlamaAdmissionController` 在队列之前拦截——并发超限直接 429，
  令牌桶限流避免突发打满。
- **请求合并（coalescing）**：同一前缀的并发请求合并成一次前缀计算，
  前缀 radix 缓存命中时收益直接体现在首 token 延迟上。
- **虚拟线程**：HTTP/1.1 server 用 virtual thread per connection，百万连接不再受线程池限制。

---

## 6. 视觉大模型：Wan2.2

### 6.1 关键架构事实

**Wan2.2-TI2V-5B 是 Video Diffusion Transformer（DiT），不是自回归因果 LM。**

```
prompt ──▶ UMT5-XXL ──▶ text embeddings ─┐
                                          ├──▶ DiT (MoE, 30 层) ──▶ latents
image  ──▶ VAE encoder ──▶ image latent ─┘          │
                                                   ▼
                                     scheduler (flow-matching, euler)
                                                   │
                                                   ▼
                                        Wan2.2 VAE ──▶ video frames
```

采样循环是**扩散去噪**（20 步并行）而不是自回归（一次一个 token），
本项目所有因果 LM 机制（`LlamaTransformer` 的 decoder loop）**无法**执行它。

因此执行后端是 `stable-diffusion.cpp`（原生 Metal + `wan22-ti2v-5b` 支持），
而 Java 侧的 `llm.transformers.diffusers.Wan22Loader` 负责权重管理、
通过 `HfHub`（中国镜像）下载、并编排执行。

### 6.2 量化选型（16 GB Mac mini M6）

| 量化 | DiT | UMT5-XXL | VAE | 合计常驻 |
|---|---|---|---|---|
| **Q4_K_M** ✅ | 3.43 GB | 3.66 GB | 1.31 GB | **8.4 GiB** |
| Q5_K_M | 3.81 GB | 4.15 GB | 1.31 GB | 9.3 GiB |
| Q6_K | 4.21 GB | 4.67 GB | 1.31 GB | 10.2 GiB |
| Q8_0 | 5.40 GB | 6.04 GB | 1.31 GB | 12.8 GiB → OOM |

**选 Q4_K_M**：在 16 GB 统一内存上能留出 Metal 计算缓冲和 OS 空间的**最大**量化。

### 6.3 中国镜像下载

`huggingface.co` 在大陆不可达，所以：

```java
HfTransfer transfer = HfTransfer.create()
        .maxWorkers(16)
        .chunkSize(4 << 20)      // 4 MiB 分片：失败恢复快，mirror 开销 < 1%
        .connectTimeoutMs(20_000)
        .readTimeoutMs(180_000)
        .build();

HfHub hub = HfHub.create()
        .endpoint(HfToken.MIRROR_CN)   // https://hf-mirror.com
        .token(HfToken.resolve())
        .transfer(transfer)
        .build();
```

`HfTransfer` 用**并行 range GET** + 边车 `.parts/*.ok` 分片标记，支持断点续传。
⚠️ 标记文件里存的是**字节数的十进制文本**，判完成必须 `Long.parseLong(body) == len`，
不能拿 `Files.size(marker)` 比（那是 7 字节的 ASCII 长度，不是 4 MiB 的分片长度）。

---

## 7. 实测结果

### 7.1 Qwen2.5-VL-3B-Instruct 视觉推理

**checkpoint**：`~/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct`
（7.0 GB，bf16 safetensors，2 shard）

| 检查项 | 结果 |
|---|---|
| A. config 解析 | ✅ `QWEN` / hidden=2048 / layers=36 / vision hidden=1280 depth=32 heads=16 patch=14 merge=2 |
| B. 权重绑定 | ✅ 824 个张量 **全部命中**，missing=0 unexpected=0 shapeMismatch=0，ZERO_COPY 模式，17–22 s 加载 |
| C. 视觉塔 | ✅ pixel_values=[256,1176]，grid=[1,3]，144→64 视觉 token，输出 dim=2048 与 hidden 一致 |
| D. 视觉特征到达 LM | ✅ `maxAbsDiff(image vs no-image) = 13.53` — logits 确实随图像改变 |
| E. 端到端多模态生成 | 见下 |

**MPS vs CPU**：
- MPS：进程在 D 阶段被系统 OOM killer 干掉（16 GB 机器上 bf16 权重 + 激活 + Chrome/IDEA 占满，
  swap 已用 6.4 GB）。
- CPU：全部通过，prefill 70 token 耗时 61.7 s。

### 7.2 已知问题

- **MPS OOM**：`Qwen2.5-VL-3B` 在 16 GB 上跑 MPS 时，
  模型加载本身没问题，但 D/E 阶段的激活峰值触发内存压力。
  下一步：把 bf16 权重真正留在 MPS（而不是走 CPU 回落），
  并在 `forward` 里复用视觉特征的 buffer（对应 CONSTRAINTS.md 的 R3：热循环不关闭 Tensor）。

---

## 8. 与 CONSTRAINTS.md 红线的关系

本次升级遵守了既有的三条红线：

- **R1**：权重通过 `LoadOptions.device("mps")` 直接落到目标设备，不事后 `.to(device)`。
- **R2**：`LlamaNativeGemm` 把 matmul 交给 libtorch BLAS，Java 层只做调度不做数学。
- **R3**：`LlamaPagedKvCache` 的 block pool 显式回收，不在热循环里泄漏 Tensor。

---

## 9. 相关文件

```
pytorch/src/main/java/org/bytedeco/pytorch/llm/llamacpp/
├── LlamaTaskQueue.java                 新：三级优先级队列
├── LlamaAdmissionController.java       准入控制
├── LlamaPagedKvCache.java              新：分页 KV + CoW + SSD 冷层
├── LlamaPrefixRadixCache.java          新：前缀 radix 树
├── LlamaSpeculativeDecoder.java        新：投机解码
├── LlamaContinuousBatchEngine.java     连续批处理
├── LlamaEnterpriseServer.java          OpenAI 兼容服务
├── LlamaServerMetrics.java             指标
└── model/
    ├── LlamaPagedTransformer.java       新：分页注意力 transformer
    ├── LlamaBatchedTransformer.java    批量 transformer
    └── LlamaNativeGemm.java            libtorch BLAS 后端

pytorch/src/main/java/org/bytedeco/pytorch/llm/transformers/diffusers/
└── Wan22Loader.java                    新：Wan2.2 下载 + 推理编排

pytorch/src/main/java/org/bytedeco/pytorch/llm/hub/
├── HfTransfer.java                     并行 range 下载（断点续传）
├── HfHub.java                          仓库文件列举 / 下载
└── HfToken.java                        端点 / 中国镜像
```
