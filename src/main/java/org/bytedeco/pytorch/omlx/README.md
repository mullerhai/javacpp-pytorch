# oMLX 1:1 企业级复刻（Mac MPS 高效推理）

本包是上游 [jundot/omlx](https://github.com/jundot/omlx) 的 Java 侧 1:1 复刻，
用本项目已有的 **JavaCPP + libtorch + MPS** 体系实现，目标是在 Mac Apple Silicon 上
达到与官方 omlx 对齐的推理性能。

> 上游 omlx 是 **Python + MLX** 实现；本复刻是 **Java + libtorch/MPS** 实现。
> 架构、算法、指标定义严格一一对应，性能目标对齐。

---

## 一、模块对照表（上游 → 本项目）

| 上游 omlx | 本项目 | 一致性 |
|---|---|---|
| `omlx/scheduler.py::SchedulerConfig` | `OMLXConfig` | 字段逐一对齐，默认值一致 |
| `omlx/scheduler.py::Scheduler` | `OMLXScheduler` | 准入门控 / chunked prefill / decode 公平性 |
| `omlx/scheduler.py::SchedulingPolicy` | `OMLXConfig.SchedulePolicy` | FCFS / SHORTEST_PREFILL / LPM |
| `omlx/engine/batched.py::BatchedEngine` | `OMLXBatchedEngine` | 编排 + 统计 |
| `omlx/request.py::Request` | `OMLXRequest` | 状态机 / token 推进 |
| `omlx/cache/paged_cache.py::PagedCacheManager` | `OMLXPagedCacheManager` | 块分配 / 引用计数 / LRU |
| `omlx/cache/paged_cache.py::CacheBlock` | `OMLXCacheBlock` | 元数据 + 空闲链表指针 |
| `omlx/cache/paged_cache.py::FreeKVCacheBlockQueue` | `OMLXFreeBlockQueue` | LRU 双向链表，O(1) |
| `omlx/cache/paged_cache.py::compute_block_hash` | `OMLXBlockHash` | SHA-256 链式哈希，**逐字节对齐 Python** |
| `omlx/cache/prefix_cache.py::BlockAwarePrefixCache` | `OMLXBlockAwarePrefixCache` | fetch / store / 精确前缀 |
| `omlx/cache/paged_ssd_cache.py::PagedSSDCacheManager` | `OMLXTieredKvCache` | 内存热层 + SSD 冷层 |
| `omlx/speculative/` | `OMLXSpeculativeDecoder` | 草稿 / 验证 / 重采样 |
| `omlx/admin/benchmark.py` | `OMLXBenchmark` | `pp_tps` / `tg_tps` / `avg_ttft_ms` |

---

## 二、核心设计要点

### 1. 块哈希（`OMLXBlockHash`）

上游用 `hashlib.sha256` 构造链式内容哈希：

```python
hasher.update(model_name.encode("utf-8"))   # 模型隔离
hasher.update(parent_hash or b"omlx-root")   # 链式父哈希
hasher.update(bytes(str(tuple(token_ids)), "utf-8"))   # token 内容
hasher.update(bytes(str(extra_keys), "utf-8"))         # 附加键
```

Java 侧**逐字节复刻** Python 的 `str(tuple(...))` 格式（`(1, 2, 3)`），
确保跨语言缓存可互通 —— 否则同一前缀在 Python 与 Java 侧会算出不同哈希，
前缀复用直接失效。

### 2. 分页缓存的双引用计数

块的引用计数分两份：

- **请求引用** —— 请求持有，结束时释放；
- **缓存引用** —— 前缀缓存索引持有，让块在请求结束后仍不被回收，可被后续请求复用。

只有两份都归零，块才真正回到空闲队列。这是 vLLM / omlx 共享语义的核心。

### 3. decode 公平性（`decode_fairness`）

oMLX 的关键调度创新：prefill 占用 GPU 时会累积「decode 时间负债」，
下一次取 prefill chunk 前必须先偿还 —— 让正在 decode 的请求不被长 prefill 饿死。
这显著改善了并发场景下的 TPOT（每输出 token 时间）。

### 4. 分层缓存（`OMLXTieredKvCache`）

omlx 最具特色的能力 —— KV 跨会话持久化：

```
热层（内存/MPS）  ←→  冷层（SSD）
   LRU 驱逐时下沉      按内容哈希命名，天然幂等
```

这让「上下文长度变了之后，之前的 KV 仍然可复用」，使本地 LLM 真正适合
长线编码工作流。

---

## 三、运行基准

```bash
cd pytorch

# 调度面压测（万级并发 + 吞吐）
java -Dnanovllm.device=mps -Xmx4g \
  -cp "target/classes:$(cat /tmp/cp_pytorch.txt)" \
  org.bytedeco.pytorch.omlx.benchmark.OMLXBenchmark \
  --mode scheduler --concurrency 10000 --duration-sec 20

# 参数说明
--concurrency     并发客户端数（闭环模型）
--duration-sec    压测时长
--prompt-len      prompt 长度
--max-new-tokens  每请求生成 token 数
--max-seqs        单批最大并发请求数
--batch-tokens    单步最大处理 token 数
--block-size      分页缓存块大小
--prefill-step    chunked prefill 步长
```

指标与上游 `omlx/admin/benchmark.py` 同名同义：

| 指标 | 含义 |
|---|---|
| `pp_tps` | prefill 吞吐（prompt token/s） |
| `tg_tps` | 生成吞吐（output token/s） |
| `avg_ttft_ms` | 平均首 token 延迟 |
| `e2e_latency_s` | 端到端延迟 |
| `peak_memory_bytes` | 峰值内存 |

---

## 四、与 vLLM / SGLang 的关系

三个引擎共用本项目的 MPS / JavaCPP / PyTorch 底座，但调度策略不同：

| | vLLM | SGLang | oMLX |
|---|---|---|---|
| 强项 | 通用 PagedAttention、分布式 | RadixAttention 前缀树、chunked prefill | Mac MPS 极致优化、分层 KV 持久化 |
| 排队结构 | `ConcurrentLinkedDeque` | `ConcurrentLinkedDeque` | `ConcurrentLinkedDeque` |
| 前缀缓存 | Radix 树 | Radix 树 | 块哈希链（可跨进程/跨会话） |
| 准入控制 | `maxWaitingRequests` 背压 | `maxWaitingRequests` 背压 | `maxWaitingRequests` 背压 |
| 公平性 | 缓存感知重排 | LCG 最长前缀 | **decode 时间负债** |

---

## 五、许可证

上游 omlx 采用 Apache-2.0。本复刻为独立实现，遵循相同许可。
