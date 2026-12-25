# AMP 混合精度 & 分布式训练 —— 企业级增强设计文档

> 目标包：`org.bytedeco.pytorch.amp`、`org.bytedeco.pytorch.distributed`
> 目标：与 Python PyTorch (`torch.amp.autocast` / `torch.cuda.amp.GradScaler` /
> `torch.distributed`) 的 API 与**语义**保持一致，修复已定位的数值/状态机缺陷，
> 补齐企业级生产所必需的观测性、生命周期与分布式一致性能力。
> 版本：v1（2026-12-03）

---

## 0. 结论摘要

本次审计在两个包中共定位 **34 个缺陷**，其中 **9 个为 P0（会导致训练结果错误 /
静默失效 / 死锁）**，17 个 P1，8 个 P2。核心结论：

| 类别 | 关键结论 |
|---|---|
| **数值正确性** | `GradScaler.update()` 的 scale 更新时机与 PyTorch 完全相反，导致训练在 BF16 下**持续性错误放大梯度**。 |
| **梯度裁剪** | 3 处独立实现的 clip 逻辑全部使用 `sum()` 而非 `sqrt(sum(x²))`，裁剪阈值语义错误。 |
| **分布式一致性** | 溢出检测**从未跨 rank 同步**，一个 rank 溢出时其它 rank 仍执行 `step()`，DDP 参数发散。 |
| **API 对齐** | `GradScaler` 缺少 PyTorch 的 `scale/unscale_/step/update/state_dict/load_state_dict` 全套语义；`unscale_` 与 `step` 的「幂等 + 状态机」缺失。 |
| **资源泄漏** | `AutocastContext.close()` 关闭的是**调用方拥有**的 tensor；`GradScaler.scale()` 每步泄漏一个临时 tensor。 |
| **可观测性** | `AmpManager` 的 forward/backward/scale 计时器**永远为 0**，统计接口形同虚设。 |

---

## 1. 现状盘点

### 1.1 `org.bytedeco.pytorch.amp`

| 类 | 行数 | 职责 | 状态 |
|---|---|---|---|
| `AmpManager` | 640 | AMP 主编排 + 内建 GradScaler + clip | 逻辑与 `GradScaler` 重复且互相矛盾 |
| `GradScaler` | 590 | 动态 loss scaling | update 语义错误 |
| `AutocastContext` | 298 | 精度切换上下文 | **未接入原生 `at::autocast`** |
| `DistributedAmp` | 350 | 分布式 AMP | 同步逻辑是空壳 |
| `AmpPrecision` | 155 | 精度枚举 | OK |
| `FP8Scaler` | 405 | FP8 量化 | amax 缩放逻辑有误 |
| `config/AmpConfig` | 386 | 配置 | OK |
| `trainer/BaseAmpTrainer` | 340 | AMP trainer 基类 | autocast 生命周期错误 |
| `examples/AmpTrainingExample` | — | 示例 | — |

### 1.2 `org.bytedeco.pytorch.distributed`

| 类 | 行数 | 职责 | 状态 |
|---|---|---|---|
| `ProcessGroupWrapper` | 853 | c10d 门面 | 较完善，`trySplitGroup` 是死代码 |
| `MixedPrecisionManager` | 600 | 分布式 loss scaling | 与 `GradScaler` 语义冲突 |
| `trainer/EnterpriseDDP` | 860 | DDP 实现 | 内联了第三套 scaler |
| `trainer/EnterpriseHybridTrainer` | 1100 | 混合并行 | — |
| `trainer/NativeFSDPTrainer` | — | FSDP | — |
| `DistributedStore` / `TrainerOps` / `TrainerStats` | — | 基础设施 | — |

**架构性问题**：目前存在 **4 套互相独立的 loss scaling 实现**
（`AmpManager`、`GradScaler`、`DistributedAmp` 内部、`MixedPrecisionManager`），
外加 `EnterpriseDDP` 内联的**第 5 套**。它们的 scale 更新策略、溢出判定、
裁剪行为各不相同，API 表面相似但语义互不兼容 —— 这是企业级使用最大的隐患。

---

## 2. 缺陷清单

### 2.1 P0 —— 必须修复（正确性 / 静默失效）

#### P0-1 `GradScaler.update()` 缩放方向与 PyTorch 相反

**位置**：`amp/GradScaler.java:290-301`

```java
if (skipped > 0) {
    scaleFactor = Math.max(minScale, scaleFactor * backoffFactor);   // 溢出 -> 降
} else if (unskipped > 0 && unskipped % growthInterval == 0) {
    scaleFactor = Math.min(maxScale, scaleFactor * growthFactor);    // 成功 -> 升
}
```

**问题**：PyTorch `GradScaler.update()` 的语义是「**先重置计数器，再根据
本轮结果决定**」，且**只有当本轮没有溢出时才可能增长**。当前实现：

1. `skippedSteps` / `unskippedSteps` 是**累积**计数器，永不重置（仅在
   `unskipped > growthInterval*10` 时一并清零）。于是**一旦历史上出现过任何一次
   溢出**，`skipped > 0` 永远成立 → scale 被**永久锁死在 minScale**。
2. `unskipped % growthInterval == 0` 用累积计数取模，而 `unskipped` 在
   `unskipped == growthInterval*10` 时被清零，导致大部分 step 永远不会命中取模
   等于 0 的条件 → scale **几乎永不增长**。
3. `update()` 每次调用都会执行上述逻辑，而 `unscaleAndCheck()` 已经把
   `unskippedSteps` 累加 → **同一个 step 会被重复计数**。

**后果**：FP16 训练中，scale 长期停在 1.0（minScale），梯度被缩放后
**下溢为 0** → 训练完全失效且不报错。这是**最严重的缺陷**。

**修复**：改为 PyTorch 状态机 —— `update()` 中重置计数器，
依据「本轮是否溢出」单次决策。

---

#### P0-2 `AmpManager` 内建 scaler 的 scale 更新时机错误

**位置**：`amp/AmpManager.java:228-231, 253-256`

```java
unskippedSteps++;
scaleFactor = Math.min(scaleFactor * scalerConfig.growthFactor, scalerConfig.maxScale);  // 每次都涨
...
// step() 末尾
if (scalerConfig.growthInterval > 0 && unskippedSteps >= scalerConfig.growthInterval) {
    scaleFactor = Math.min(scaleFactor * scalerConfig.growthFactor, scalerConfig.maxScale);
    unskippedSteps = 0;
}
```

**问题**：每次成功 unscale 都无条件乘 `growthFactor`，`growthInterval` 形同虚设。
同时 `unskippedSteps` 只增不减，`>=` 条件在第一次达到阈值后就永久成立，
**每个后续 step 都会再涨一次** → scale 指数爆炸。

**后果**：FP16 下 scale 迅速冲上 `maxScale` 并长期贴顶；BF16 下
（本不需要 scaler）梯度被放大 65536 倍 → **梯度溢出、loss 变 NaN**。

---

#### P0-3 分布式 AMP 的溢出检测从未跨 rank 同步

**位置**：`amp/DistributedAmp.java:130-149`

```java
boolean hasOverflow = !gradScaler.unscaleAndCheck(params);
if (hasOverflow) {
    overflowDetected.set(true);
    // Optionally sync overflow status across workers
    // This would require all-reduce in production   <-- 注释承认没做
    gradScaler.update();
    return false;
}
```

**问题**：溢出是**本 rank 局部**的。如果 rank 0 溢出但 rank 1 没有：

- rank 0 跳过 `optimizer.step()`，rank 1 执行 → **参数发散**（DDP 的前提是
  所有 rank 每步执行相同的更新）。
- 注释里承诺的 all-reduce 同步**从未实现**。
- `allReduceCount` / `allReduceTimeMs` 统计字段**永远是 0**，是死代码。

**后果**：分布式 FP16 训练在偶发溢出时**静默发散**。这是分布式场景的头号 P0。

---

#### P0-4 `MixedPrecisionManager.updateScale()` 缩放时机与逻辑错误

**位置**：`distributed/MixedPrecisionManager.java:300-341`

```java
int step = totalSteps.get();
boolean shouldCheckGrowth = step % growthInterval == 0;
if (shouldCheckGrowth) {
    boolean hasFiniteGradients = checkGradientFiniteness();
    if (hasFiniteGradients) { /* 增长 */ } else { /* 退避 */ }
}
```

**问题**：

1. **只在每 `growthInterval` 步检查一次**是否溢出。若第 5 步溢出，
   要等到第 2000 步才被发现并退避 —— 中间 1995 步全部用**被污染的梯度**
   更新了参数。
2. `checkGradientFiniteness()` 只读 `consecutiveNonfiniteSteps` 这个**计数器**，
   而该计数器由 `handleInfNan()` 写入 —— 但 `handleInfNan()` 已经**立即退避过**，
   于是 `consecutiveNonfiniteSteps > 0` 恒成立 → 永远走「退避」分支。
3. `handleInfNan()` 已经退避过一次 scale，随后 `updateScale()` 又退避一次
   → **单步退避两次**（0.5 × 0.5 = 0.25），比 PyTorch 的单次退避激进得多。
4. `totalSteps` 是**累积**计数器，`step % growthInterval == 0` 的语义依赖
   调用频率 —— 若 `updateScale()` 每步调用一次，行为又与「每 N 步调用一次」
   完全不同，**语义依赖于调用约定**，极其脆弱。

**修复**：改为**每步**检查溢出，单次决策，语义与 PyTorch 一致。

---

#### P0-5 三处梯度裁剪实现全部使用 `sum()` 而非 L2 范数

**位置**：
- `amp/AmpManager.java:305` → `g.pow(2).sum()`
- `distributed/MixedPrecisionManager.java:271` → `torch.norm(grad, 2)` 后 `Math.pow(...,2)` 累加
- `distributed/trainer/EnterpriseDDP.java:596` → `g.pow(2).sum()` ✅（这一处是对的）

**问题**：`AmpManager` 与 `MixedPrecisionManager` 的写法等价于
`sqrt(Σ_所有元素 gᵢ)`，而 PyTorch `clip_grad_norm_` 的语义是
`sqrt(Σ_所有参数 Σ_所有元素 gᵢ²)` = **全局 L2 范数**。

**数值示例**：单个参数 `g = [3, 4]`。
- 正确：`||g||₂ = 5`
- 错误实现：`sqrt(3 + 4) = 2.646`

`max_norm=1.0` 时两者裁剪系数分别为 `0.2` 与 `0.378` → **梯度被放大 1.89 倍**，
等价于把有效学习率放大了近 2 倍。`MixedPrecisionManager` 里
`Math.pow(torch.norm(grad, 2).item(), 2)` 虽然形式上是对的，但**每个参数
单独调用一次 `torch.norm`** → N 次 kernel launch + N 次 device→host 同步，
在千参数模型上是**严重性能问题**。

**修复**：统一改用原生 `torch::nn::utils::clip_grad_norm_`（该 API 已绑定，
签名与 Python 完全一致），或复用 `EnterpriseDDP` 中已正确的实现。

---

#### P0-6 `GradScaler.unscale_` 缺失导致「重复反缩放」

**场景**：PyTorch 的 `GradScaler` 保证 `unscale_()` **幂等**，
且 `step()` 内部会检查 `unscale_()` 是否已调用（未调用则报错）。
当前 Java 实现中：

- `AmpManager.step()` → `unscaleGradients(params)` → 逐个 `g.mul_(1/scale)`
- `BaseAmpTrainer.ampStep()` → `gradScaler.unscaleAndCheck(params)` → 同样逐个 `g.mul_(1/scale)`
- `EnterpriseDDP.applyOptimizerStep()` → `unscaleGradients(params)` → 同样

三者**都可以被独立调用**，且**没有任何幂等保护**。若用户同时使用
`AmpManager` 与 `GradScaler`（完全合理的组合），梯度会被**反缩放两次**
→ 梯度缩小 `scale²` 倍（65536² = 4.3e9）→ **梯度归零，训练不收敛**。

**修复**：引入 `_unscale_called` 标志 + 幂等保护；`step()` 检查
「已 unscale」状态，语义对齐 PyTorch。

---

#### P0-7 `AutocastContext` 关闭调用方拥有的 tensor

**位置**：`amp/AutocastContext.java:277-286`

```java
public void close() {
    ...
    // Close cached tensors
    for (Tensor t : cachedTensors) {
        try { t.close(); } catch (Exception ignored) {}
    }
    cachedTensors.clear();
}
```

`cache(Tensor)` 是**公开 API**，用户可以 cache 任意 tensor
（包括模型权重）。`close()` 时统一 `close()` → **释放了用户仍然持有的对象**。

更严重的是：`BaseAmpTrainer.close()` 会关闭 `autocast`，而
`BaseAmpTrainer.initializeAmp()` 在构造时就创建了 autocast 上下文并**一直持有**，
导致：

1. 整个 trainer 生命周期内，`AutocastContext.isEnabled()` **恒为 true**
   （因为上下文从构造到 close 一直挂在 ThreadLocal 栈上）。
2. 如果 trainer 在**主线程**创建又在**其他线程**使用，ThreadLocal 不共享 →
   autocast **完全不生效**。
3. 多 trainer 嵌套时，栈里会残留多个 autocast，**永远无法正确弹出**。

**后果**：autocast 行为完全不可预测，且会**释放用户的 tensor**（use-after-free）。

---

#### P0-8 `AutocastContext` 未接入原生 `at::autocast`，实际不产生任何精度效果

**问题**：`AutocastContext` 只是一个 Java 侧的 ThreadLocal 栈，
`cast()` 只是一个**手动**的 `tensor.to(dtype)` 工具方法。它**不会**让
PyTorch 算子在 forward 中自动使用低精度。

而 libtorch **已经提供**了原生 autocast：

```java
// torch.java:70403-70413 —— 已绑定但完全未被使用
@Namespace("at::autocast") public static native boolean is_autocast_enabled(DeviceType);
@Namespace("at::autocast") public static native void set_autocast_enabled(DeviceType, boolean);
@Namespace("at::autocast") public static native ScalarType get_autocast_dtype(DeviceType);
@Namespace("at::autocast") public static native void set_autocast_dtype(DeviceType, ScalarType);
@Namespace("at::autocast") public static native void clear_cache();
@Namespace("at::autocast") public static native int increment_nesting();
@Namespace("at::autocast") public static native int decrement_nesting();
```

**后果**：用户以为在用 `autocast`（拿到 FP16/BF16 加速），
实际上 **forward 全程 FP32**，没有任何性能收益 —— 且从统计上看不出来。
这是**最隐蔽的性能缺陷**。

---

#### P0-9 `ProcessGroupWrapper.trySplitGroup()` 永远是死代码

**位置**：`distributed/ProcessGroupWrapper.java:677-704`

```java
Backend split = collectiveBackend.split(store.getNativeStore(), iv, bopts);
if (split == null || split.isNull()) { return null; }
// Logical wrapper: same store/options, but rank remapped inside DeviceMesh.
return null;      // <-- split 成功了也返回 null
```

**问题**：即使 backend 支持 split 且 split 成功，**依然 `return null`**。
split 出来的 backend 对象被**直接丢弃**（未 close → **native 资源泄漏**）。

**后果**：`DeviceMesh` 永远拿不到 subgroup → 所有 TP/SP/PP 的
「组内通信」实际上退化成了**全 rank 通信** → **正确性错误**（不是性能问题）。

---

### 2.2 P1 —— 重要缺陷

| # | 位置 | 问题 |
|---|---|---|
| P1-1 | `AmpManager.java:89-95, 370-384` | `totalForwardTimeMs` / `totalBackwardTimeMs` / `totalCasts` **永远为 0** —— `forward` 从未被记录，`totalCasts` 从未被 `addAndGet`。统计接口完全失效。 |
| P1-2 | `AmpManager.java:366-384` | `AmpStats.avgForwardTimeMs()` / `avgBackwardTimeMs()` **除以 1000 却命名为 ms** → 单位错误（实际是秒）。 |
| P1-3 | `GradScaler.java:290-301` | `update()` 中 `unskipped > growthInterval*10` 才清零计数器，且**清零时把 skipped 也清掉** → 溢出历史丢失。 |
| P1-4 | `GradScaler.java:366-379` | `checkNonFinite` 对**每个参数**单独 `isfinite().all().item_bool()` → **N 次 device→host 同步**。千参数模型上这是主要瓶颈。 |
| P1-5 | `AmpManager.java:352-364` | 同 P1-4。 |
| P1-6 | `GradScaler.java:240-247` | 溢出时**不更新 scale**（依赖 `update()`），但 `update()` 的语义是错的 → 溢出后 scale 不降。 |
| P1-7 | `MixedPrecisionManager.java:249-264` | `containsInfOrNan` 用 `abs().max()` + `abs().min()` → **`min()` 恒为 0**（abs 后最小值必为 0），只检查了 max，**漏检 NaN**（NaN 参与 max 运算结果不确定）。 |
| P1-8 | `MixedPrecisionManager.java:227-244` | `unscaleGradients` **先除后检测** → 若梯度为 `inf`，`inf / scale = inf`；但更糟的是 **`inf * 0` 会产生 NaN**，污染后续计算。应先检测再缩放。 |
| P1-9 | `DistributedAmp.java:157-168` | `averageGradientsAcrossWorkers` 在 `reduceScatter=true` 时**什么都不做** —— 逻辑分支空实现。 |
| P1-10 | `DistributedAmp.java:174-182` | `synchronizeBatchNorm` **完全空实现**（只有注释），却是 `syncBatchNorm` 默认 `true`。用户以为 SyncBN 生效了。 |
| P1-11 | `DistributedAmp.java` | **没有任何 `ProcessGroupWrapper` 集成** → 无法做真实的 all-reduce 同步。整个类的分布式能力是空的。 |
| P1-12 | `amp/BaseAmpTrainer.java:119` | `Device device = new Device("cuda");` —— **硬编码 cuda**，在无 CUDA 环境（如本机 Mac）会直接失败；且 `device` 变量**未被使用**（autocast 来自 manager）。 |
| P1-13 | `amp/BaseAmpTrainer.java:163` | `scaledLoss.backward()` —— `scaleLoss` 返回的临时 tensor **从未 close** → 每步泄漏一个 native tensor。 |
| P1-14 | `GradScaler.java:203-211` | `scale()` 每步 `loss.mul(new Scalar(scaleFactor))` 产生临时 tensor，**从不 close** → **每步泄漏一个 native tensor**。 |
| P1-15 | `FP8Scaler.java:159-166` | `quantize()` 中 `scaled.close()` 关闭了**自己创建**的临时 tensor（OK），但 `dequantize()` 中 `f32.close()` 同样 OK；真正的问题是 `computeAmax` 中 `abs.close()` 会关闭 `torch.abs(input)` 的结果 —— 但 `torch.abs` 可能返回**同一对象**（原地复用），此时会**破坏输入 tensor**。 |
| P1-16 | `FP8Scaler.java:249-264` | `updateScale()` 用历史窗口的 **max** amax 计算 scale，且 `currentScale = maxValue / maxAmax` —— 这是 **scale-up**（放大）而非 scale-down；FP8 标准做法是 `scale = maxValue / amax` 后量化时 `x*scale`，再 `x/scale` 还原，**当前实现在 `dequantize` 用 `1/currentScale` 还原是对的**，但 `updateScale` 里**每步都用历史最大值**会让 scale 持续偏小 → 量化值远小于 FP8 动态范围 → **精度浪费**。 |
| P1-17 | `amp/AutocastContext.java:76-81` | `DISABLED` 单例在构造时 `disabled=true`，但 `close()` 里 `stack.remove(this)` 有 `!disabled` 保护 —— OK；但 `DISABLED` 被 `getCurrent()` 返回时，调用 `ctx.cast(...)` 会因 `disabled` 短路 —— OK。**真正问题**：`DISABLED` 的 `device`/`forwardPrecision` 为 `null`，调用 `toScalarType(null)` 返回 Float —— OK。风险在于 `DISABLED` 是**共享可变单例**，`cache()` 会污染它。 |
| P1-18 | `amp/AmpManager.java:340-346` | `setScaleFactor` 直接赋值，**不检查 FP16/BF16 语义**，也不通知分布式 peer → 各 rank scale 不一致。 |

### 2.3 P2 —— 健壮性 / 可维护性

| # | 位置 | 问题 |
|---|---|---|
| P2-1 | 全部 | 缺少 `state_dict()` / `load_state_dict()` → 断点续训无法恢复 scale 状态。PyTorch `GradScaler` 两者都有。 |
| P2-2 | `AmpManager` / `GradScaler` / `MixedPrecisionManager` | 4 套 scaler 实现，API 表面相似语义不同 → 用户无法确定该用哪个。 |
| P2-3 | `DistributedAmp` | `worldSize` / `rank` 与真实 `ProcessGroup` 可能不一致，无校验。 |
| P2-4 | `amp/GradScaler.java:481` | `Builder.device` 默认 `new Device("cuda")` → 无 CUDA 环境构造即失败。 |
| P2-5 | `amp/AmpManager.java:390-397` | `autoDevice()` 在 CPU 上返回 CPU device，OK；但 `GradScaler.Builder` 硬编码 cuda（见 P2-4）。 |
| P2-6 | `DistributedAmp` / `MixedPrecisionManager` | 统计字段（`allReduceCount` 等）为死数据。 |
| P2-7 | 全部 AMP 类 | 无 `equals`/`hashCode`，无 `Serializable`，无法在配置中心传递。 |
| P2-8 | `distributed/ProcessGroupWrapper.java:817` | `Options.timeout` 默认 300s，`masterPort` 硬编码 29500 → 多实例并发冲突。 |

---

## 3. 目标设计

### 3.1 统一架构：单一可信实现

```
                      ┌─────────────────────────────────────────┐
                      │      GradScaler  (唯一可信实现)          │
   Python 对齐 ──────▶│  · state_dict / load_state_dict         │
                      │  · scale / unscale_ / step / update       │
                      │  · 幂等 + 状态机 + 溢出同步 hook          │
                      └──────────────┬──────────────────────────┘
                                     │ 复用
        ┌────────────────────────────┼────────────────────────────┐
        │                            │                            │
 ┌──────▼────────┐          ┌────────▼─────────┐        ┌───────▼────────┐
 │  AmpManager   │          │ DistributedAmp   │        │MixedPrecisionMgr│
 │ (autocast 编排)│          │ (跨 rank 同步)    │        │ (兼容层→委托)   │
 └──────┬────────┘          └────────┬─────────┘        └───────┬────────┘
        │                            │                            │
 ┌──────▼────────┐          ┌────────▼─────────┐        ┌───────▼────────┐
 │AutocastContext│          │ ProcessGroupWrapper│       │ EnterpriseDDP  │
 │  → 原生 at::autocast │      │ → all_reduce(MAX) │       │ → 复用 GradScaler│
 └────────────────┘          └──────────────────┘        └────────────────┘
```

**原则**：
1. `GradScaler` 是 loss scaling 的**唯一实现**，其余类全部委托。
2. `AutocastContext` 必须驱动**原生 `at::autocast`**，与 Python
   `torch.autocast(device_type, dtype=...)` 语义一致。
3. 分布式溢出同步通过 `ProcessGroupWrapper` 的
   `all_reduce(MAX)` on a 0-dim int tensor 实现。

### 3.2 `GradScaler` —— Python 语义对齐

对齐 `torch.cuda.amp.GradScaler` 的状态机：

```java
public class GradScaler implements AutoCloseable {
    // ── PyTorch 状态机 ──
    private volatile float scale;          // current scale
    private volatile float growthTracker;  // 连续成功步数
    private volatile boolean _found_inf;   // 本轮是否发现 inf/nan
    private volatile boolean _unscale_called; // 幂等保护
    private volatile boolean _scale_called;   // 幂等保护

    // ── Python API ──
    public Tensor scale(Tensor outputs);           // 返回缩放后的 outputs
    public void unscale_(TensorVector params);     // 幂等；抛异常若已 step
    public void step(Optimizer opt, TensorVector params, double maxGradNorm);
    public void update();                          // 依据本轮结果更新 scale
    public float getScale();
    public void setScale(float);
    public GradScalerState stateDict();
    public void loadStateDict(GradScalerState);
}
```

**`update()` 的正确语义**（对齐 PyTorch `GradScaler.update`）：

```java
public void update() {
    // 1) 若本轮发现过 inf/nan → 退避，重置 tracker
    // 2) 否则 → growthTracker++，达到 growth_interval 则增长，重置 tracker
    // 3) 清除 _found_inf 标志（注意：不清 _unscale_called）
}
```

**关键点**：`update()` **不重置** `_unscale_called`；而 `scale()` 每轮
重置 `_unscale_called = false` 与 `_found_inf = false`。

### 3.3 `AutocastContext` —— 驱动原生 autocast

```java
public class AutocastContext implements AutoCloseable {
    // 进入时：
    //   at::autocast::set_autocast_enabled(deviceType, true)
    //   at::autocast::set_autocast_dtype(deviceType, dtype)
    //   at::autocast::increment_nesting()
    // 退出时（严格 LIFO）：
    //   at::autocast::decrement_nesting()
    //   恢复进入前的 enabled/dtype
}
```

**嵌套安全**：保存进入前的状态快照，退出时恢复；用 `try/finally` 保证
异常路径也正确还原。

### 3.4 分布式溢出同步

```java
// PyTorch DDP + GradScaler 的等价物：
// 所有 rank 都要知道「本轮是否有 rank 溢出」
Tensor flag = torch.tensor(hasOverflow ? 1 : 0, dtype=Int);
// all_reduce(MAX) → 只要有一个 rank 溢出，全员都跳过 step
pg.allreduce(flag, ReduceOp.RedOpType.MAX);
```

**关键**：必须用 **MAX** 而非 SUM，且必须在**所有 rank 上都调用**
（否则 NCCL 死锁）。

### 3.5 统一梯度裁剪

优先使用原生绑定：

```java
// torch.java:83865 —— 签名与 Python torch.nn.utils.clip_grad_norm_ 完全一致
@Namespace("torch::nn::utils") public static native double clip_grad_norm_(
    @Const @ByRef TensorVector parameters,
    double max_norm,
    double norm_type/*=2.0*/,
    @Cast("bool") boolean error_if_nonfinite/*=false*/);
```

回退到本地实现（`EnterpriseDDP` 中已有的正确版本），
但**必须**使用 `sqrt(Σ g²)` 语义。

---

## 4. 实施计划

### 阶段 1：AMP 核心修复（`org.bytedeco.pytorch.amp`）

| 文件 | 变更 |
|---|---|
| `GradScaler.java` | 重写状态机；`scale/unscale_/step/update` 幂等；`state_dict/load_state_dict`；批量非有限检测（单次同步）；溢出同步 hook；关闭临时 tensor |
| `AmpManager.java` | 委托给 `GradScaler`；修复统计计时；修复 clip 范数；`state_dict` 透传 |
| `AutocastContext.java` | 接入原生 `at::autocast`；修复 `close()` 不再关闭用户 tensor；嵌套 LIFO 还原 |
| `DistributedAmp.java` | 接入 `ProcessGroupWrapper`；实现真实 all-reduce 溢出同步；实现 gradient averaging；`syncBatchNorm` 真实实现或明确降级 |
| `FP8Scaler.java` | 修复 amax 历史窗口语义；修复 `abs` 可能的 in-place 破坏 |
| `trainer/BaseAmpTrainer.java` | 设备自动探测（不硬编码 cuda）；修复 autocast 生命周期；临时 tensor 释放 |

### 阶段 2：分布式修复（`org.bytedeco.pytorch.distributed`）

| 文件 | 变更 |
|---|---|
| `ProcessGroupWrapper.java` | 修复 `trySplitGroup` 死代码；`Options` 增加 `masterPort` 随机化；增加 `allreduce` 便捷的 `max` 支持（已有） |
| `config/MixedPrecisionConfig.java` | 对齐 Python `MixedPrecision` 的 param/grad/reduce dtype 分离 |
| `trainer/EnterpriseDDP.java` | 复用 `GradScaler`（删除内联第 5 套实现） |
| `distributed/MixedPrecisionManager.java` | 改为委托 `GradScaler`；保留旧 API 作为兼容层 |
| `distributed/TrainerOps.java` | 新增批量非有限检测辅助 |

### 阶段 3：验证与压测

新增 `pytorch/src/main/java/org/bytedeco/pytorch/demo/AmpEnterpriseBenchmark.java`：

1. **正确性用例**
   - GradScaler 状态机：注入 inf/nan → 验证 scale 退避、step 被跳过
   - scale 增长：连续成功 N 步 → 验证 scale 按 `growth_interval` 增长
   - 幂等性：`unscale_` 调用两次 → 验证梯度只被缩放一次
   - clip 范数：`g=[3,4]` → 验证全局范数为 5（不是 2.646）
   - autocast：进入上下文 → 验证 `at::autocast::is_autocast_enabled` 为 true，
     退出后恢复
   - 分布式：2 rank，其中 rank0 注入 inf → 验证**两个 rank 都跳过 step**

2. **性能用例**
   - FP32 vs BF16 vs FP16 forward/backward 吞吐
   - 单参数 vs 1000 参数下 `unscale_` 的同步开销对比（修复前后）
   - clip_grad_norm_ 原生 vs 手动实现的耗时对比
   - 溢出率与 scale 收敛曲线

---

## 5. 验收标准

| 项 | 标准 |
|---|---|
| GradScaler 状态机 | 溢出后退避 1 次（非 2 次）；连续成功 `growth_interval` 步增长 1 次；计数器每轮重置 |
| 幂等性 | `unscale_` 重复调用不改变梯度；`scale` 后 `unscale_` 结果 == 原始梯度 |
| 梯度裁剪 | 全局范数与 `torch.nn.utils.clip_grad_norm_` 一致（误差 < 1e-5） |
| Autocast | 上下文内 `at::autocast::is_autocast_enabled(device)==true`；退出后恢复原值；嵌套 LIFO |
| 分布式溢出 | 任一 rank 溢出 → 全部 rank 跳过 `optimizer.step()` |
| 资源 | 无 native tensor 泄漏（每步 RSS 增长 < 1MB） |
| 性能 | 1000 参数模型 `unscale_` 耗时相比修复前降低 ≥ 80% |

---

## 6. 风险与兼容性

| 风险 | 缓解 |
|---|---|
| `GradScaler` 行为变更影响既有用户 | 保留旧方法名（`unscaleAndCheck`）作为 deprecated 委托，语义收敛到新实现 |
| `AutocastContext` 接入原生 autocast 后行为变化 | 原生 autocast 是 PyTorch 标准行为，本项目的 Java 模拟本就「看起来生效但实际无效」，属**修复**而非破坏 |
| `MixedPrecisionManager` 委托化 | 保留原 public API，内部改为委托 `GradScaler` |
| 分布式 all-reduce 引入同步开销 | 仅在检测到溢出**或**配置开启时同步；提供 `overflowSync` 开关 |
| CPU-only 环境 | 所有 CUDA 依赖改为运行时探测 + 优雅降级 |

---

## 7. 附录：关键代码位置索引

| 主题 | 文件:行 |
|---|---|
| GradScaler update 语义错误 | `amp/GradScaler.java:290-301` |
| AmpManager scale 双重增长 | `amp/AmpManager.java:228-231, 253-256` |
| 分布式溢出未同步 | `amp/DistributedAmp.java:130-149` |
| MixedPrecisionManager updateScale | `distributed/MixedPrecisionManager.java:300-341` |
| 梯度裁剪范数错误 | `amp/AmpManager.java:305`、`distributed/MixedPrecisionManager.java:271` |
| 临时 tensor 泄漏 | `amp/GradScaler.java:203-211`、`amp/trainer/BaseAmpTrainer.java:163` |
| Autocast 未接原生 | `amp/AutocastContext.java`（全文） |
| 原生 autocast 绑定 | `src/gen/java/org/bytedeco/pytorch/global/torch.java:70403-70413` |
| 原生 clip_grad_norm_ 绑定 | `src/gen/java/org/bytedeco/pytorch/global/torch.java:83865-83887` |
| trySplitGroup 死代码 | `distributed/ProcessGroupWrapper.java:677-704` |
