# vLLM-Omni 一比一复刻：多模态推理引擎规划

> 目标：用 Java + PyTorch(Javacpp) 复刻 `vllm-project/vllm-omni` 的**企业级多模态推理架构**，
> 以本地 `Qwen/Qwen2.5-VL-3B-Instruct` 为主模型，支撑**上万并发**与**上万 token/s 吞吐**，
> 并扩展到音视频生成。

---

## 0. 上游架构逆向结论（已读源码）

对 `/Users/muller/Downloads/vllm-omni-main` 的 6015 个文件做了结构测绘，核心结论：

| 层 | 上游模块 | 行数 | 职责 |
|---|---|---|---|
| **编排层** | `vllm_omni/engine/orchestrator.py` | 4309 | 请求跨 Stage 路由、生命周期、abort、metrics 聚合 |
| **Stage 池** | `vllm_omni/engine/stage_pool.py` | 1963 | 多副本负载均衡、请求→副本绑定、亲和路由 |
| **调度层** | `vllm_omni/core/sched/omni_ar_scheduler.py` | 2422 | AR 调度：chunked prefill、抢占、KV 传输 |
| | `vllm_omni/core/sched/omni_generation_scheduler.py` | 1213 | DiT/扩散（非自回归）调度 |
| | `vllm_omni/core/sched/omni_scheduling_coordinator.py` | 484 | 跨阶段 chunk/全量载荷协调 |
| **前缀缓存** | `vllm_omni/core/prefix_cache/*` | 3400+ | radix 前缀缓存、块池、组视图 |
| **Runner v2** | `vllm_omni/worker_v2/*` | 5200+ | 数据面、采样、流式音频、分阶段写 |
| **模型执行** | `vllm_omni/model_executor/models/*` | 653 文件 | 653 个模型适配 |
| **Stage 输入** | `vllm_omni/model_executor/stage_input_processors/*` | 46 文件 | 各模型跨阶段输入变换 |
| **连接器** | `vllm_omni/distributed/omni_connectors/*` | 28 文件 | AR↔DiT KV/载荷跨阶段传输 |
| **入口** | `vllm_omni/entrypoints/openai/*` | 92 文件 | OpenAI 兼容 API |

### 关键设计模式（必须复刻的 7 条）

1. **Stage 化流水线**：一个请求可以横跨多个 Stage（如 `Qwen-Omni` 的 Thinker→Talker，
   `MiniMax-H3` 的 AR→DiT），每个 Stage 是独立引擎进程/副本组。
2. **异构 Stage 类型**：`AR`（自回归文本/音频 token）与 `GENERATION`（扩散并行去噪）
   走**不同的调度器**，不能共用。
3. **编排器解耦**：Orchestrator 不做推理，只做**路由 + 生命周期 + 背压**。
   这是高并发下的关键——推理引擎的抖动不会传染到编排器。
4. **请求→副本亲和绑定**：`StagePool.bind_request_to_replica`，
   保证同一会话的多帧/多 chunk 落到同一副本，**保住 KV cache 局部性**。
5. **跨阶段 KV 传输**：AR 阶段的 KV cache 通过 OmniConnector 交给 DiT 阶段，
   避免 DiT 重复 prefill。
6. **分阶段写（Staged Writes）**：`worker_v2/staged_writes.py` —— 采样结果先落在
   staging 区，再原子提交，避免下游读到半成品。
7. **全双工会话**：`engine/duplex/`（40 文件）+ `protocol/realtime/`，
   会话级状态机 + Server VAD。

---

## 1. 复刻范围与优先级

### P0 — 必做（打基础，支撑吞吐）

| # | 交付物 | 对应上游 | 状态 |
|---|---|---|---|
| P0-1 | `Qwen2_5_VisionTransformer` 真实权重加载 + 前向 | `vllm/model_executor/models/qwen2_5_vl.py` | ⬜ |
| P0-2 | `Qwen2_5_VLForConditionalGeneration`（ViT + Merger + mRoPE LM） | 同上 | ⬜ |
| P0-3 | 图像预处理（动态分辨率 → patch → 视觉 token） | `Qwen2VLImageProcessor` | ⬜ |
| P0-4 | mRoPE（3D 位置编码：t/h/w 分段） | `Qwen2_5_VL` rope | ⬜ |
| P0-5 | Omni Stage 编排器（请求路由/生命周期/abort） | `engine/orchestrator.py` | ⬜ |
| P0-6 | Stage 池 + 副本亲和绑定 + 负载均衡 | `engine/stage_pool.py` | ⬜ |

### P1 — 吞吐关键

| # | 交付物 | 对应上游 |
|---|---|---|
| P1-1 | 前缀 radix 缓存（多模态 payload hash） | `core/prefix_cache/manager.py` |
| P1-2 | 分阶段写 + 采样提交 | `worker_v2/staged_writes.py` |
| P1-3 | OpenAI 兼容多模态 API（`/v1/chat/completions` 带 image_url） | `entrypoints/openai/` |
| P1-4 | 并发压测 + 吞吐指标（TTFT/TPOT/吞吐） | `benchmarks/` |

### P2 — 音视频生成

| # | 交付物 | 对应上游 |
|---|---|---|
| P2-1 | 音频输入（ASR 编码器 + 特征提取） | `inputs/audio.py`, `encoders/WhisperEncoder` |
| P2-2 | 视频输入（抽帧 + 时序 patch） | `inputs/video.py`, `encoders/VideoEncoder` |
| P2-3 | 扩散调度器（DiT 并行去噪 + CFG companion） | `core/sched/omni_generation_scheduler.py` |
| P2-4 | 音视频输出（流式音频分片、视频帧组装） | `worker_v2/streaming_audio.py` |

---

## 2. 架构设计（Java 侧）

```
┌──────────────────────────────────────────────────────────────────────┐
│  OpenAI 兼容层  OpenAICompatServer  (已有, 需扩展多模态入参)         │
└───────────────┬──────────────────────────────────────────────────────┘
                │  ChatCompletionRequest{text, image[], audio[], video[]}
┌───────────────▼──────────────────────────────────────────────────────┐
│  OmniOrchestrator            ← 复刻 vllm_omni/engine/orchestrator.py  │
│  · 请求状态机 (RUNNING/ABORTED/FINISHED)                             │
│  · 跨 Stage 路由 (stage 0 → stage 1 → …)                             │
│  · 背压: 队列上限 + 准入控制                                         │
│  · Abort 传播 / 资源回收                                             │
└───────────────┬──────────────────────────────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────────────┐
│  StagePool<Stage>      ← 复刻 vllm_omni/engine/stage_pool.py         │
│  · N 副本, round-robin + 最少在途请求优先                             │
│  · 请求→副本亲和绑定 (会话局部性)                                     │
└───────────────┬──────────────────────────────────────────────────────┘
                │
     ┌──────────┴──────────┐
     ▼                     ▼
┌─────────────────┐  ┌─────────────────┐
│ ARStage         │  │ GenerationStage │
│ OmniARScheduler │  │ OmniGenScheduler│   ← 非自回归（扩散）
│ chunked prefill │  │ 并行去噪         │
│ 抢占 + 公平轮转  │  │ CFG companion   │
└────────┬────────┘  └────────┬────────┘
         ▼                    ▼
┌─────────────────┐  ┌─────────────────┐
│ BatchedRunner   │  │ DiffusionRunner │
│ PagedKvCache    │  │ 分阶段写         │
│ PrefixRadixCache│  └─────────────────┘
└────────┬────────┘
         ▼
┌─────────────────────────────────────────────┐
│ MultimodalProcessor                          │
│ image → patches → ViT → merger → visual emb │
│ 视觉 token 按 grid_thw 回填到 input_ids      │
└─────────────────────────────────────────────┘
```

---

## 3. Qwen2.5-VL 模型细节（从本地 config 读出）

```
model_type: qwen2_5_vl
hidden_size: 2048, intermediate_size: 11008
num_hidden_layers: 36
num_attention_heads: 16, num_key_value_heads: 2   (GQA 8:1)
vocab_size: 151936, tie_word_embeddings: true
rope_theta: 1e6, rms_norm_eps: 1e-6
max_position_embeddings: 128000

rope_scaling: { type: mrope, mrope_section: [16, 24, 24] }
  → 头维度 = 16+24+24 = 64；attn 头数 16 → 隐藏 2048/16 = 128
  → mRoPE 的 t/h/w 三段分别占 16/24/24 维（interleaved 布局）

vision_config:
  depth: 32, hidden_size: 1280, num_heads: 16, intermediate_size: 3420
  patch_size: 14, spatial_patch_size: 14, temporal_patch_size: 2
  spatial_merge_size: 2        → 1 个视觉 token 代表 2×2 patch
  out_hidden_size: 2048        → 与 LM hidden 对齐
  window_size: 112, fullatt_block_indexes: [7,15,23,31]
  tokens_per_second: 2         → 视频的帧率换算

特殊 token:
  vision_start 151652, vision_end 151653, vision_token 151654
  image_token 151655, video_token 151656
```

### 视觉 token 数计算（关键吞吐因子）

```
图像 H×W → smart_resize 到 (h, w)，h,w 必须是 28 (=14×2) 的倍数
patch 数 = (h/14) × (w/14) × (t/2)
视觉 token 数 = patch 数 / (2×2) = (h/28) × (w/28) × (t/2)
```

例：1024×1024 → (h/28)×(w/28) ≈ 36×36 = 1296 个视觉 token。
**这是 prefill 预算的主要消耗**，必须与 chunked prefill 预算协同。

---

## 4. 高并发与吞吐设计

### 4.1 并发模型

- 单 Stage 多副本；每副本一个 `BatchedCausalLmRunner`。
- 请求进入 `StagePool`，按「最少在途请求」挑选副本（`pick`），
  然后**亲和绑定**直到请求结束。
- 副本数 = min(GPU 数 × 每卡副本数, 目标并发 / 单副本并发能力)。

### 4.2 预算约束（硬性）

```
每 step: scheduledTokens ≤ maxNumBatchedTokens
         scheduledSeqs    ≤ maxNumSeqs
```

长 prompt 必须 chunked prefill，否则：
- 显存峰值不可控
- 长尾请求饿死其他请求（TTFT 恶化）

### 4.3 吞吐关键路径

| 优化 | 做法 | 预期收益 |
|---|---|---|
| 前缀缓存 | 多模态 payload hash（图像内容 hash，不只是引用） | 重复图片/多轮对话省 prefill |
| 视觉 token 缓存 | 同一图片多次调用直接复用 merger 输出 | 省整段 ViT |
| CUDA Graph | decode 阶段固定形状捕获 | 消除 kernel launch 开销 |
| 分阶段写 | 采样落 staging 再原子提交 | 下游不阻塞 |
| 投机解码 | 已有 `SpeculativeDecoder` | 1.5–2× decode 吞吐 |

### 4.4 指标埋点

对齐上游 `metrics/definitions.py`：TTFT、TPOT、ITL、请求吞吐、token 吞吐、
前缀缓存命中率、排队时延、GPU 利用率。

---

## 5. 实施流程（分阶段，每阶段有验收门）

```
S1  模型层    Qwen2.5-VL 真实实现 + 权重加载 + 数值对齐
    验收: 与 Python transformers 同一输入，logits 最大误差 < 1e-3 (fp32)

S2  多模态层  图像预处理 + 视觉 token 回填 + 多图/视频
    验收: 视觉 token 数与 HF processor 完全一致；图文生成语义正确

S3  引擎层    Omni Stage 编排器 + StagePool + 亲和绑定
    验收: 单副本下 1000 并发请求无丢失/无重复/无泄漏

S4  缓存层    前缀 radix 缓存 + 视觉 embedding 缓存
    验收: 命中率 > 80% 的场景，prefill token 数下降 > 80%

S5  吞吐层    CUDA Graph + 投机解码 + 分阶段写
    验收: 单副本输出 token 吞吐 > 500 tok/s；集群 > 10000 tok/s

S6  音视频    音频/视频输入 + 扩散 Stage + 流式输出
    验收: ASR/TTS/图生视频端到端跑通

S7  服务层    OpenAI 兼容 API + 压测 + 监控
    验收: 10000 并发压测，P99 < 5s
```

---

## 6. 审查：现有工程可复用清单

**已有、可直接复用（省掉大量工作）**：

| 组件 | 路径 | 说明 |
|---|---|---|
| 连续批处理调度器 | `llm/vllm/scheduler/Scheduler.java` | 已含 chunked prefill、轮转公平、抢占 |
| Paged KV Cache | `llm/kvcache/PagedKvCache.java` + 17 个变体 | 已有 H2O/Snap/Quantized/Compressed |
| 前缀缓存 | `llm/kvcache/PrefixRadixCache.java` | radix 前缀已实现 |
| 块池 | `llm/vllm/cache/BlockPool.java` | 块分配/回收 |
| FastTokenizer | `llm/tokenizers/FastTokenizer.java` | BPE，含 Qwen merges |
| safetensors 加载 | `llm/transformers/loading/WeightLoader.java` | 真实权重绑定 + 报告 |
| 采样器 | `llm/vllm/sampling/Sampler.java` | |
| 投机解码 | `llm/vllm/speculative/SpeculativeDecoder.java` | |
| 并发引擎 | `llm/vllm/enterprise/ConcurrentLLMEngine.java` | |
| OpenAI 服务 | `llm/vllm/enterprise/OpenAICompatServer.java` | 需扩展多模态入参 |
| 准入控制 | `llm/vllm/enterprise/AdmissionController.java` | |
| 编码器基座 | `llm/vllm/multimodal/encoders/` | 15 个编码器（含 `Qwen3VLEncoder`） |
| 图像预处理 | `llm/transformers/image_processing/QwenVLImageProcessor.java` | |
| Qwen2.5-VL config | `llm/transformers/configuration/Qwen2_5VLConfig.java` | 已存在 |
| 视觉塔 | `llm/transformers/vision/QwenVisionTower.java` | 1049 行，有雏形 |

**缺失、需要新建（本次重点）**：

- ❌ `Qwen2_5_VLForConditionalGeneration` 的**真实**实现（当前 `Qwen2VLForConditionalGeneration`
  是占位：没有权重加载、没有 merger、没有 mRoPE）
- ❌ mRoPE 位置编码
- ❌ Omni Stage 编排器 / StagePool（当前只有单引擎 `LLMEngine`）
- ❌ 多模态 OpenAI 入参
- ❌ 扩散 Stage 调度器

---

## 7. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 本机是 macOS（无 CUDA） | 无法验证真实吞吐 | 架构与算法正确性优先；吞吐用 CPU 模拟器验证逻辑，用 profiling 报告推断 GPU 表现 |
| 3B 模型 fp32 显存 | 本机内存吃紧 | bf16 权重 + 按需上载；单副本加载 |
| 图像预处理精度差异 | 视觉 token 错位 | 严格对齐 HF `smart_resize` 与 `resample` 插值 |
| 多模态 prefix hash | 缓存命中率低 | hash 图像**内容**而非路径 |
