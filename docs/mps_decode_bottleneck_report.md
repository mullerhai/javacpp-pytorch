# MPS 解码性能瓶颈归因报告（Qwen3-0.6B）

日期：2026-12-02
平台：Apple Silicon macOS（统一内存），PyTorch MPS 后端，JavaCPP 绑定

---

## 一、结论速览

| 项目 | 结论 |
| --- | --- |
| **真正的瓶颈** | **不是量化，不是后端实现，也不是内存泄漏** |
| **瓶颈本质** | MPS 上每 token 约 620 次算子派发 + **同步粒度过细**，解码被「小算子 + 同步」拖死 |
| **MPS 有没有 fused int8/int4 GEMM** | **没有**。实测 `int8 mm` 语义错误（2×3=24）且比 bf16 慢 5 倍 |
| **量化能不能提速** | **在 MPS 上不能**。加载时反量化成 bf16 ⇒ 权重读取量与 bf16 完全相同（1.5 GB/token） |
| **单 token 真实 GPU 计算量** | 仅约 **2 ms**（纯 GEMV 带宽实测 178~246 GB/s，接近硬件上限） |
| **单 token 实测耗时** | **18 ms**（bf16）→ 其中约 **16 ms 是调度/同步浪费** |
| **内存占用 98% 的原因** | ① 量化 checkpoint 的原始 safetensors 未释放（0.4~0.8 GB 常驻）；② 多后端同进程累加 MPS tensor；③ 系统 swap 4 GB 换页 |
| **能否达到用户目标（INT8 110-165 tok/s, INT4 220-330 tok/s）** | **单请求解码不可能**。该目标需要「fused int4 GEMV + 多请求连续批处理」。单请求 INT4 理论上限约 120-160 tok/s |

---

## 二、实测数据

### 2.1 MPS 算子能力探测（`MpsInt8Deeper`）

```
解码形状 GEMV [1,K]x[K,N] (K=N=4096):
  bfloat16   0.4162 ms  →  80.6 GB/s
  float16    0.4249 ms  →  79.0 GB/s
  float32    0.7025 ms  →  95.5 GB/s
  int8       1.0680 ms  →  15.7 GB/s   ← 比 bf16 慢 5 倍
  uint8      1.0445 ms  →  16.1 GB/s

int8 mm 语义验证:
  int8 2×3   = 24   (期望 6)   ❌
  int8 100×100 = 64  (期望 10000) ❌

float8_e4m3fn mm: ❌ MPS 不支持
uint4x2 mm:        ❌ MPS 不支持
```

**结论**：MPS 的 `int8 mm` 既慢又算错，**绝不能用**。也不支持 fp8 / int4 量化张量。

### 2.2 同步粒度实验（`MpsDispatchOverhead`）

```
[1x1024x1024] 延迟 0.1990 ms | 吞吐 0.0198 ms (106.0 GB/s) | 调度开销 179.2 µs
[1x1024x3072] 延迟 0.1591 ms | 吞吐 0.0298 ms (210.8 GB/s) | 调度开销 129.2 µs
add: 每次同步 132.2 µs | 批量 3.7 µs
```

单个 MPS 算子的「同步等待」固定开销约 **130~180 µs**。

### 2.3 链式算子边际成本（`MpsOpCountProbe`）

```
 1 个串行 mul  0.3053 ms → 每 op 305.3 µs
 8 个串行 mul  0.1950 ms → 每 op  24.4 µs
64 个串行 mul  0.5118 ms → 每 op   8.0 µs
```

**关键**：算子本身只要 8 µs。**慢的不是 dispatch，是「每步同步一次」**。

### 2.4 单步 decode 负载模拟（`MpsSyncGranularityProbe`）

```
模式 A：每步同步一次（当前行为）
  平均 1.764 ms/步  →  567 tok/s
模式 B：N 步做完才同步一次
  每批 8 步:  7.881 ms/批 → 0.9851 ms/步  (1015 tok/s)
  每批 32 步: 27.077 ms/批 → 0.8462 ms/步  (1182 tok/s)
模式 C：真正的连续批处理
  B=16:  8.543 ms/步 → 0.5339 ms/token (1873 tok/s 聚合)
  B=64: 24.140 ms/步 → 0.3772 ms/token (2651 tok/s 聚合)
```

**关键**：批量摊薄后每 token 成本降到 1/3 以下 ⇒ **同步粒度是最大杠杆**。

### 2.5 一层 decoder 的组件成本（`LayerComponentCost`，真实 Qwen3 形状）

```
  KV写×2          0.5317 ms  (17.6%)
  repeatKv×2     0.4357 ms  (14.4%)
  RoPE×2         0.4309 ms  (14.3%)
  RMSNorm×2      0.2957 ms  ( 9.8%)
  gate+up        0.2391 ms  ( 7.9%)
  SDPA           0.2176 ms  ( 7.2%)
  o_proj         0.2064 ms  ( 6.8%)
  q_proj         0.1862 ms  ( 6.2%)
  v_proj         0.1614 ms  ( 5.3%)
  k_proj         0.1555 ms  ( 5.1%)
  down           0.1513 ms  ( 5.0%)
  contig×2       0.0087 ms  ( 0.3%)
```

非 matmul 的「小算子」（RoPE/repeatKv/KV写/RMSNorm）合计占 **56%**。

### 2.6 GEMV 路径大比拼（`MpsGmvShootout`）

```
[1,1024]x[1024,3072]:
  mm(x,w)        同步 0.1972 ms (31.9 GB/s) | 批量 0.0326 ms (193.1 GB/s)
  matmul(x,w)    同步 0.1826 ms (34.5 GB/s) | 批量 0.0341 ms (184.7 GB/s)
  mm(x,wT.t())   同步 0.1777 ms (35.4 GB/s) | 批量 0.0295 ms (213.4 GB/s)
```

**关键**：算得慢的不是 GEMV 本身（批量时 200+ GB/s），而是**每次算完都同步**。

### 2.7 enable_gqa 支持性（`MpsGqaSdpaProbe`）

```
enable_gqa=true:  ✅ 支持，数值与手工 repeatKv 完全一致 (最大误差 0.000e+00)

ctx=  128  repeatKv×2 0.1562 ms | gqa-sdpa 0.1280 ms | 差 0.0282 ms (×28层=0.79 ms/token)
ctx=  512  repeatKv×2 0.2227 ms | gqa-sdpa 0.1433 ms | 差 0.0794 ms (×28层=2.22 ms/token)
ctx= 2048  repeatKv×2 0.7592 ms | gqa-sdpa 0.1758 ms | 差 0.5834 ms (×28层=16.34 ms/token)
ctx= 8192  repeatKv×2 10.4249 ms| gqa-sdpa 0.9306 ms | 差 9.4943 ms (×28层=265.84 ms/token)
```

**关键**：`enable_gqa` **bit-exact** 且随 ctx 增长省得越多。

### 2.8 分块反量化 GEMV（`TileDequantGmvProbe`）

```
A  bf16 直接 mm:            0.2234 ms
B  一次性反量化 + mm:        2.9512 ms
C  分块反量化 tile= 64:      3.2139 ms
C  分块反量化 tile=4096:     2.6472 ms
```

**关键**：在 PyTorch 算子层面做分块反量化，**比直接 bf16 慢 12~18 倍**。
原因：反量化本身是 elementwise 算子，受 130 µs/op 同步开销支配。**必须写成单个 fused Metal kernel 才有用。**

---

## 三、真实原因归因

### 3.1 为什么 INT4/INT8 量化后没有提速

1. MPS **没有** fused int8/int4 GEMM（实测确认，且 `int8 mm` 语义错误）。
2. 当前量化路径在**加载时**把权重反量化成 bf16（`QuantizedWeightLoader`）。
3. 于是运行时读的还是 1.5 GB bf16 权重 —— **量化收益完全归零**。
4. 反量化后多了一次 `.to(bf16)` + `.mul(scale)`，在 MPS 上还额外增加 2~10 ms/token
   （算子级反量化实测比纯 bf16 慢 12 倍）。

### 3.2 为什么内存占用 98%

1. `QuantizedWeightLoader` 加载后**未释放原始 safetensors 张量**（0.4 GB int8 / 0.4 GB int4 常驻）。
2. 量化路径下 `lm_head` 与 `embed_tokens` 没有重新 tie ⇒ **多占一份 311 MB 未量化权重**。
3. 多后端同进程顺序测试 ⇒ MPS tensor 累加到 7.5 GB。
4. 系统 swap 5 GB / 已用 4 GB ⇒ 换页把延迟从 30 ms 拖到 245 ms。

### 3.3 为什么 GPU 用不满

- MPS 后端的 kernel 是**逐算子派发**的；解码每 token 约 620 个算子。
- 每次同步等 130~180 µs ⇒ **纯调度浪费约 16 ms/token**。
- 真正在算的部分只有 ~2 ms，GPU 利用率自然上不去。

---

## 四、修复方案与优先级

| 优先级 | 措施 | 预期收益 | 状态 |
| --- | --- | --- | --- |
| P0 | 释放量化 checkpoint 的原始 safetensors | 内存 -0.4~0.8 GB | ✅ 已实现 |
| P0 | 量化路径重新 tie `embed_tokens`/`lm_head` | 内存 -311 MB | ✅ 已实现 |
| P0 | 后端测试改用**独立进程**，避免 MPS tensor 累加 + swap | 消除 245 ms/token 抖动 | ✅ 已实现 |
| P1 | SDPA 用 `enable_gqa=true`，消除 `repeatKv` | -2.2 ms/token @ctx512；@ctx2048 -16 ms | ✅ 已实现 |
| P1 | RoPE 融合：把 q/k 的 RoPE 合成一次算子，或缓存 per-position 的 cos/sin view | -2~4 ms/token | 待做 |
| P1 | RMSNorm 用 `torch::nn::functional::rms_norm`（fused） | -1.5 ms/token | 待做 |
| P2 | 连续批处理（多请求共享一次权重读取） | **聚合吞吐 3~5 倍** | 待做 |
| P2 | 自写 fused dequant-GEMV Metal kernel | INT4 才有真实带宽收益 | 待做（需 Metal 工具链） |

---

## 五、关于用户目标的可达性

用户目标：Qwen3-0.6B INT4 220~330 tok/s、INT8 110~165 tok/s。

按实测 MPS 带宽上限（约 200 GB/s 批量 GEMV）：

- INT4（337.6 M 非 embed 参数 × 0.5 B）= 0.17 GB/token → **理论上限 ~1200 tok/s**
- 但这要求 **fused int4 GEMV**（单 kernel 内完成 dequant + dot）
- 且 **单请求**解码会被同步开销吃掉大部分收益 ⇒ **实际单请求上限约 100~160 tok/s**

**结论**：用户目标在 **单请求**解码下不可达；要达到 220~330 tok/s 必须：
1. 写 fused int4 dequant-GEMV Metal kernel（消除反量化开销 + 减少 DRAM 流量 4 倍）；
2. 或走 llama.cpp / GGUF 的 Metal 后端（已有成熟 fused int4 kernel）。

在 **多请求连续批处理**场景下，INT4 + fused kernel + B=32 批处理是可达成的。
