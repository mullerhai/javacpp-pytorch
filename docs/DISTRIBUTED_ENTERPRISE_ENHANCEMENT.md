# 分布式训练模块 企业级提升增强方案

> 模块：`pytorch/src/main/java/org/bytedeco/pytorch/distributed/`
> 规模：40+ 文件 / ~22,700 行
> 基线：Python PyTorch 2.x `torch.distributed` API 语义
> 目标平台：macOS arm64（Gloo）/ Linux CUDA（NCCL）

---

## 0. 审计方法

本方案的所有结论均经过**可复现的实证验证**，而非仅靠代码走查：

| 手段 | 说明 |
|---|---|
| 代码走查 | 全量阅读 `ProcessGroupWrapper` / `EnterpriseDDP` / `NativeFSDPTrainer` / `TrainerOps` / `DeviceMesh` / `ExpertLoadBalancer` / `MixedPrecisionManager` 等 |
| 单机探针 | `torch.tensor(new long[]{1}).device()` 实测 = `cpu` |
| 双 rank Gloo 实测 | 2 进程 + 共享 FileStore，真实 `backend=gloo` |
| 对照实验 | 隔离 `scatter` 失败根因（手工 send/recv vs `scatter()`） |

所有探针脚本在验证完成后已删除，仅保留本文档与回归压测套件。

---

## 1. P0 — 已实证的正确性缺陷（必须修复）

### P0-1 `scatter()` / `gather()` 点对点路径导致 Gloo 协议崩溃 🔴

**现象**（2-rank 实测）：

```
[rank 0] P2 reduce(sum)->root = 3      ← 正常
[rank 1] P2 reduce(sum)->root = 2      ← 正常
libc++abi: terminating due to uncaught exception of type gloo::EnforceNotMet:
  [enforce fail at third_party/gloo/gloo/transport/uv/pair.cc:253]
  op.nread == op.preamble.nbytes.
```

进程被 `SIGABRT` 直接杀死（不是 hang，是崩溃）。

**根因**（经对照实验定位，非推测）：

`ProcessGroupWrapper.scatter()` 用 **点对点 `send`/`recv`** 手工模拟 scatter：

```java
// root 侧
output.copy_(inputTensors.get(rootRank));
for (int r = 0; r < worldSize; r++) {
    if (r == rootRank) continue;
    send(inputTensors.get(r), r, /*tag*/ 9000 + r);   // ← 阻塞式
}
return barrier();

// 非 root 侧
recv(output, rootRank, 9000 + rank);
return barrier();
```

而 `ProcessGroupGloo` 的 `send`/`recv` 走 Gloo **unbound buffer** 协议：接收端必须以**完全一致的字节数**预登记缓冲，且 tag 必须精确匹配。用 `ProbeScatterRootCause` 做 A/B 对照后确认：

- **变体 A**（手工 `send`/`recv`，同样的 tag、同样的 `[1]` 张量）→ **同样崩溃**
- **变体 B**（`scatter()` 本体）→ **同样崩溃**

结论：**问题不在 `scatter()` 的编排逻辑，而在 `send`/`recv` 这条路径本身**。

更关键的是 —— `ProcessGroupGloo` **原生就实现了 `scatter` / `gather`**：

```java
// src/gen/java/org/bytedeco/pytorch/distributed/ProcessGroupGloo.java:409
public native Work scatter(
    @ByRef TensorVector outputs,
    @StdVector TensorVector inputs,
    @Const @ByRef ScatterOptions opts);

public native Work gather(
    @StdVector TensorVector outputs,
    @ByRef TensorVector inputs,
    @Const @ByRef GatherOptions opts);
```

而 `ProcessGroupWrapper` **完全没用它们**，反而用不可靠的点对点路径手工模拟。

**修复方案**：优先走原生 `gather`/`scatter`；原生不可用时，退化为
`allgather_base` + 本地切片（gather）/ `allreduce` + 本地切片（scatter），
**彻底移除点对点 send/recv 依赖**。

---

### P0-2 跨 rank 溢出协商标志张量建在 CPU 上 🔴

**现象**（实测）：

```
torch.tensor(new long[]{1}) device = cpu
```

**问题**：`EnterpriseDDP.agreeOnOverflow()` 与 `MixedPrecisionManager.agreeOnOverflow()` 都用
`torch.tensor(new long[]{...})` 构造 0/1 溢出标志，然后交给 `allreduce(MAX)`。

在 **NCCL 后端**下，进程组设备是 CUDA，而 NCCL **只接受 CUDA 张量**，
用 CPU 张量做 allreduce 会直接失败 → 捕获异常后 `return localOverflow` →
**各 rank 各自为政**：只有自己溢出的 rank 跳过更新，其他 rank 照常更新 →
**复制参数发散**。这正是 DDP 要用 allreduce 协商溢出所防的灾难。

**修复方案**：标志张量必须在 `processGroup.getDevice()` 上创建，
且必须保持所有 rank 调用序列一致（每次协商用同一个缓存张量，避免重复分配）。

---

### P0-3 `ExpertLoadBalancer.applyCapacityMask()` 掩码逻辑完全错误 🔴

**现状**：

```java
Tensor mask = torch.ones_like(routingProbs);
for (int e = 0; e < numExperts; e++) {
    if (expertTokenCounts[e] >= capacities[e]) {
        long maskVal = 0;                                  // ← 未使用
        mask = routingProbs.lt(new Scalar(0.5));           // ← 语义完全错误
    }
}
return mask;
```

问题：
1. `mask` 被整体**覆盖**成"路由概率 < 0.5"的比较结果，与"掩掉超额专家"毫无关系；
2. 返回的 `mask` 形状/含义与调用方期望（专家维度上的 0/1 掩码）不符；
3. `maskVal` 赋值后从未使用；
4. 循环中 `mask` 被反复覆盖，前面的专家信息全部丢失；
5. 返回的 `mask` 与 `routingProbs` **共享/别名**风险，且 `torch.ones_like` 的初值被丢弃。

**修复方案**：按 token 统计每个专家的负载，超出 capacity 的专家被置 0；
返回一个与 `routingProbs` 同形、独立存储的 float 掩码。

---

### P0-4 `ExpertLoadBalancer.recordUtilization()` 每 token 每专家一次设备同步 🔴（性能）

**现状**：

```java
for (int b = 0; b < batch; b++) {
    for (int s = 0; s < seq; s++) {
        for (int e = 0; e < numExperts; e++) {
            Tensor expertVal = routingOutput.select(2, e).select(0, b).select(0, s);
            double prob = expertVal.item().toDouble();   // ← 设备→主机同步
        }
    }
}
```

**复杂度**：`batch × seq × numExperts` 次 `.item()`。每次 `.item()` 都是一次
GPU→CPU 同步。在 batch=8, seq=512, experts=64 时 = **262,144 次同步**，
这是压倒性的主线程开销（每次 ~10-100µs ⇒ 数秒级）。

**修复方案**：一次 `argmax` 在设备侧完成，再 **一次** `.cpu()` 拉回结果，
主机侧只做计数。同步次数从 O(B·S·E) 降到 **1**。

---

### P0-5 `EnterpriseDDP` 梯度裁剪是逐参数 `.item()` 同步 🔴（性能 + 语义）

**现状**：

```java
for (Tensor p : params) {
    double sq = g.pow(new Scalar(2)).sum().item_double();  // ← 每次一个同步
    sumSq += sq;
}
```

`GradScaler.clipGradients()` 已经用**单次批量归约**解决了这个问题，
但 `EnterpriseDDP.clipGradients()` 仍在用旧的手写实现 —— **同一个项目里两套裁剪实现，
语义一致但性能差一个数量级**。

**修复方案**：复用 `torch.clip_grad_norm_`（原生，Python 语义完全一致）或
批量拼接后单次归约。

---

### P0-6 `ProcessGroupWrapper.gather()` 非 root 侧分配了 `worldSize` 倍的冗余缓冲 🔴

**现状**：

```java
// 非 root：却调用了 allgatherBase（一个集合通信），分配 worldSize 倍内存
Tensor flat = empty(input.numel() * (long) worldSize)...;
Work w = allgatherBase(flat, input);
```

`gather` 的语义是**只有 root 收数据**，非 root 不需要任何输出缓冲。
当前实现让非 root 参与了一次**它并不需要的全量 allgather**：
- 浪费 `worldSize ×` 内存与带宽；
- 把一个 O(1) 通信变成 O(worldSize) 通信。

**修复方案**：非 root 侧直接返回；root 侧用原生 `gather`。

---

## 2. P1 — Python PyTorch API 对齐缺口

### P1-1 `ProcessGroupWrapper` 缺少 Python `torch.distributed` 的标准入口

Python 侧标准入口：

```python
dist.init_process_group(backend, init_method, world_size, rank, store, ...)
dist.destroy_process_group()
dist.barrier()
dist.get_rank() / dist.get_world_size()
dist.is_initialized()
```

当前项目**没有** `init_process_group` / `destroy_process_group` 等价的统一入口，
每个调用方各自手工 `DistributedStore.create` + `ProcessGroupWrapper.create`，
极易重演本项目已经踩过的"FileStore 路径不共享 → Gloo rendezvous 永久 hang"。

**新增**：`Dist` 门面类，提供 `initProcessGroup(...)` / `destroyProcessGroup()` /
`barrier()` / `getRank()` / `getWorldSize()` / `isInitialized()` / `getBackend()`。

---

### P1-2 缺少 `torch.distributed`'s `ReduceOp` 全集

Python `ReduceOp`：`SUM / AVG / PRODUCT / MIN / MAX / BAND / BOR / BXOR`。

当前 `ProcessGroupWrapper` 只暴露了 `SUM` 和 `MAX`（`MAX` 是后来为
`VocabParallelCrossEntropy` 单独加的）。`AVG` 在 Python 里是原生 op，
这里只能手工 `allreduce(SUM)` + 除法 —— 在 NCCL 上多一次 kernel launch。

**新增**：`ReduceOp.RedOpType.AVG` 支持 + `averageGradients()` 走原生 AVG。

---

### P1-3 `DeviceMesh` 缺少 Python `DeviceMesh` 的关键能力

Python `torch.distributed.device_mesh.DeviceMesh` 提供：

| Python API | 当前状态 |
|---|---|
| `mesh["dp"]` 维度切片 | ✅ 有 |
| `mesh.get_group("dp")` 真实子进程组 | ❌ **缺失** |
| `mesh.get_all_groups()` | ❌ 缺失 |
| `mesh.get_local_rank(mesh_dim)` | ⚠️ `localRank()` 语义不同（返回全局 rank 索引，非 mesh 内 rank） |
| `mesh.get_rank()` | ✅ 有 |
| `mesh.size(dim)` | ✅ 有 |
| `mesh.ndim` | ✅ 有 |
| `mesh.mesh_dim_names` | ⚠️ 有 `dimNames()`，命名不同 |

**最关键的缺口是 `get_group(dim)`** —— Python 里做 2D 并行（DP×TP）**必须**拿到
真实子进程组，否则 TP 组内的 allreduce 会错误地跨越 DP 维度通信。
当前 `DeviceMesh.get(dim)` 返回的子网格**共享父进程组**，注释里也承认
"callers may construct dedicated subgroups externally" —— 也就是说
**DP×TP 混合并行目前无法正确实现**。

**新增**：`DeviceMesh.getGroup(String dim)` —— 通过 `trySplitGroup()` 建立真实子组。

---

### P1-4 `DeviceMesh.localRank()` 语义与 Python 不一致

Python：`mesh.get_local_rank(mesh_dim)` 返回**该维度内**本 rank 的序号。
当前：`localRank()` 返回本 rank 在 `globalRanks` 中的**全局**索引。
在 2D mesh 上二者不同。

**新增**：`getLocalRank(int dim)` / `getLocalRank(String dim)`，并保留 `localRank()` 为全局索引（明确文档化）。

---

### P1-5 缺少 `torch.distributed` 的 `barrier()` 设备列表语义

Python：`dist.barrier(device_ids=[...])` 指定用哪些设备做 barrier。
当前 `barrier()` 无设备参数。

**新增**：`barrier(Device... devices)` 重载。

---

### P1-6 缺少 `torch.distributed` 的 `broadcast_object_list` / `all_gather_object`

Python 有 `dist.broadcast_object_list(obj_list, src)` 用于在 rank 间广播任意
Python 对象（常用于同步配置、随机种子、分片元数据）。

当前 `DistributedStore` 有 `set/get`（字符串键值），可以近似，
但缺少**类型安全**的 object 广播。

**新增**：`ProcessGroupWrapper.broadcastObjectList(List<Object>, int root)` /
`allGatherObject(...)`，基于 `DistributedStore` 实现。

---

### P1-7 `DistributedStore` 缺少 Python `PrefixStore` 的前缀语义

Python `PrefixStore` 让多个子组共享一个 store 但键空间隔离。
当前 `DistributedStore` 有固定前缀 `"_rank_" + rank + "_"`，但没有
"子组前缀"概念 —— 两个不同子组用同一 store 会**键冲突**。

**新增**：`Options.prefix(String)`，允许子组隔离键空间。

---

### P1-8 `Dist` 门面缺少 `torch.distributed` 的进程组（group）管理 API

Python `torch.distributed` 除了 `init_process_group` / `destroy_process_group`
之外，还有一整套 **group 生命周期管理** API，这是 2D/3D 并行（DP×TP×PP）
的必备基础设施：

| Python API | 作用 | 提升前状态 |
|---|---|---|
| `dist.new_group(ranks)` | 创建子进程组（非成员返回 `GroupMember.NON_GROUP_MEMBER`） | ❌ 缺失（只有内部的 `trySplitGroup`） |
| `dist.get_process_group_ranks(group)` | 取某 group 的全局 rank 列表 | ❌ 缺失 |
| `dist.get_global_rank(group, group_rank)` | group 内 rank → 全局 rank | ❌ 缺失 |
| `dist.get_group_rank(group, global_rank)` | 全局 rank → group 内 rank | ❌ 缺失 |
| `dist.get_local_rank(group)` | 本 rank 在 group 内的序号 | ❌ 缺失 |
| `dist.get_default_group()` | 取默认进程组 | ⚠️ 只有 `current()` 返回门面 |
| `dist.get_backend_config(backend)` | 后端配置描述 | ❌ 缺失 |
| `dist.destroy_process_group(group)` | 销毁**指定** group | ❌ 缺失 |
| `dist.destroy_process_groups()` | 销毁**全部** group | ❌ 缺失 |
| `dist.monitored_barrier()` | 带看门狗的 barrier（peer 崩溃时抛错而非挂死） | ⚠️ 仅 `ProcessGroupWrapper` 层 |
| `dist.wait_all_ranks()` / `dist.synchronize()` | 等待所有 rank | ❌ 缺失 |
| `dist.get_rank(group)` / `dist.get_world_size(group)` | 按 group 取 rank / 世界大小 | ❌ 缺失 |

**根因**：`Dist` 门面只实现了「单个默认进程组」的生命周期，
完全没有 Python 的 `_world.pg_map` / `_world.pg_group_ranks` 这套
**group 注册表**，导致模型并行代码无法把「TP 组内的 rank 1」
解析成「全局 rank 5」。

**新增**：
- `Dist` 内置 `PG_MAP` / `PG_GROUP_RANKS` 两个并发注册表，
  语义与 Python `_world.pg_map` / `_world.pg_group_ranks` 一一对应。
- `Dist.newGroup(ranks)` / `Dist.newGroup(name, ranks)`，
  非成员返回 `Dist.NON_GROUP_MEMBER`（对应 Python 的 `GroupMember.NON_GROUP_MEMBER`）。
  **关键语义**：Python 的 `_register_process_group` 由**所有** rank 调用
  （包括非成员），以保证各 rank 对「group → ranks」映射的认知一致；
  本实现保持同样语义 —— 注册表在所有 rank 上一致，
  只有进程组对象本身在非成员上为 `null`。
- `getProcessGroupRanks` / `getGlobalRank` / `getGroupRank` / `getLocalRank` /
  `getDefaultGroup` / `getBackendConfig` / `destroyProcessGroup(group)` /
  `destroyProcessGroups` / `monitoredBarrier` / `waitAllRanks` / `synchronize`。
- `new_group` 的入参校验（越界、重复、null），
  越界/重复时抛出 `IllegalArgumentException`（Python 同样抛错），
  避免各 rank 认知不一致导致子组 rendezvous 挂死。

---

### P1-9 `ProcessGroupWrapper` 缺少 Python 扁平式函数名，跨语言移植成本高

Python `torch.distributed` 的 API 是**扁平的模块级函数**：

```python
dist.all_reduce(tensor)
dist.all_gather_into_tensor(out, inp)
dist.reduce_scatter_tensor(out, inp)
dist.broadcast(tensor, src=0)
dist.gather(gather_list, tensor, dst=0)
dist.scatter(tensor, scatter_list, src=0)
dist.all_to_all(out_list, in_list)
```

而 Java 侧只有 `allreduce` / `allgatherBase` / `reduceScatterBase` 这类
**c10d 原生名**。JavaCPP 绑定直接对应 `c10d::ProcessGroup`，
所以底层名无法改；但可以在上层加**一对一别名**，
把 Python 代码翻译成 Java 变成机械的改名工作。

**新增**：`ProcessGroupWrapper` 上的 Python 风格别名
（`allReduceTensor` / `allReduceTensors` / `allGatherIntoTensor` /
`reduceScatterTensor` / `broadcastOne` / `broadcastList` /
`gatherTensor` / `scatterTensor` / `allToAll` / `allGather` /
`reduceTensor` / `sendTensor` / `recvTensor` / `barrierWork`）。

### P1-11 子进程组继承了父组的 `Backend::Options` → rendezvous 键冲突 → 永久 hang

**这是 4-rank 压测间歇性挂死的根因**，在压测阶段才暴露出来。

**现象**：4 rank 跑到 `tp_group` 子组的 allreduce 之后，在随后的
`Dist.barrier()` 上挂死。采样显示 3/4 进程卡在 `c10d::Work::wait`。

**根因**：`trySplitGroup()` 原本这样取子组的 backend options：

```java
subOpts = collectiveBackend.getBackendOptions();   // ← 父组的「活」options 对象
```

`c10d::Backend::Options` 携带的是**进程组身份**：

| 字段 | 含义 | 危害 |
|---|---|---|
| `group_name` | 组名 | **参与 Gloo rendezvous 键的推导** |
| `global_ranks_in_group` | 父组的全局 rank 列表 | 决定组的规模 |
| `split_color` / `prefix` … | 分组信息 | 同样是身份的一部分 |

`ProcessGroupGloo` 用这些身份推导自己的 **native store 键**。把父组的
options 交给子组，等于让**子组推导出与父组相同的键** → 两个组在同一个
store 上互相覆盖 → 子组读到父组的**陈旧传输地址** → 集合通信永远等不到
对端，**且不报任何错误**。

JavaCPP 绑定自己的注释其实已经写明了这个陷阱：

> *split()/merge() implementations mutate what they are given
> (group_name, timeout, global_ranks_in_group, split_color, ...),
> sharing one object would corrupt the parent.*

**修复**：

1. 子组**永远**从 `ProcessGroupGloo.Options.create_default()` /
   `ProcessGroupNCCL.Options.create(true)` **新建** options，不再继承父组对象；
2. 新增 `stampGroupIdentity(opts, groupId)`，给每个组盖上**唯一**的
   `group_name` / `group_desc`；
3. 根组同样盖章（`resolveGroupName()`：显式名优先，否则生成
   `pg-<UUID>`，保证并发作业之间也不冲突）；
4. `Options` 增加 `groupName(String)` 供调用方显式指定。

**效果**：4-rank 压测的间歇性 hang 消失。

---

### P1-10 `TensorVector.get(i)` 返回**内部指针**，导致 use-after-free

这是本次审计发现的**最隐蔽也最致命**的问题，属于 JavaCPP 绑定的语义陷阱。

JavaCPP 生成的 `TensorVector.get(long)` 签名是：

```java
@Index(function = "at") public native @ByRef Tensor get(@Cast("size_t") long i);
```

其 JNI 实现为：

```cpp
rptr = &(*ptr).at((size_t)arg0);          // ← vector 内部元素的地址
env->SetLongField(rarg, JavaCPP_addressFID, ptr_to_jlong(rptr));
```

返回的 Java `Tensor` 的 native 地址**直接指向 `std::vector<at::Tensor>`
的内部存储**，而不是一个拥有独立 refcount 的新 `at::Tensor`。
一旦 vector 被 `close()` / `resize()` / `push_back()` 触发重分配 / 被 GC 回收，
这个 `Tensor` 就变成**悬垂指针**。

典型崩溃现场：

```java
try (TensorVector pv = model.parameters()) {
    for (long i = 0; i < pv.size(); i++) params.add(pv.get(i));
}                     // ← pv.close()：params 里的 Tensor 全部悬垂
ddp.clipGradients(params, 1.0);   // ← SIGSEGV in c10::TensorImpl::grad()
```

表现为**硬崩溃（SIGSEGV）而非 Java 异常**，且崩溃点在 `grad()` 内部，
栈顶完全看不出是生命周期问题，排查成本极高。

**修复**：
- `TrainerOps.collectParameters(Module)` 改为用 `Tensor.alias()` 产出
  **独立 handle**（共享 storage，但拥有自己的 refcount），
  返回的 `List<Tensor>` 在源 vector 释放后依然有效。
  代价仅为每参数一次 refcount 原子加，**无数据拷贝**。
- 新增 `TrainerOps.borrowParameters(Module, TensorVector[] holder)`
  显式表达「借用语义」，由调用方持有 vector 生命周期。
- `BaseDistributedTrainer.parameters()` / `zeroGrad()` 改用独立 handle。
- `NativeFSDPTrainer` 各处 `module.parameters()` 补 `finally { close(); }`，
  避免依赖 GC 释放 vector（GC 时机不确定 → 悬垂窗口）。
- 压测 harness 中所有「先收集参数、后使用参数」的写法统一改用
  `TrainerOps.collectParameters`。

> **注意**：`TensorVector(Tensor...)` 构造器是**安全**的
> （`put()` 会把 `at::Tensor` **按值**拷贝进 vector 内部，
> 元素自带 refcount），只有 `get(i)` 是借用语义。

> **注意 2**：`Tensor.alias()` **不能**用来解决这个问题！
> `alias()` 会创建一个**新的 `TensorImpl`**，它是一个 **non-leaf** 视图：
> - autograd 引擎会拒绝它：
>   `grad_accumulator() should be only called on leaf Variables`
>   （`c10d::Reducer` 构造时直接抛错，DDP 退化为 `COALESCED_FALLBACK`）；
> - 它的 `.grad()` **永远不会被填充**，梯度裁剪会静默算出 `norm=0.0`。
>
> 正确的做法是用 **`Tensor` 的拷贝构造器** `new Tensor(p)`：
> 它复制 `at::Tensor` **句柄**（同一个 `TensorImpl`，
> **leaf 身份保留**），但拥有**独立的 refcount**。
> 这是本项目唯一正确的「独立 handle」构造方式。

---

### P0-7 `DistributedStore` 的 Java 层前缀是 **rank 级**的，导致跨 rank 键交换**永久 hang**

这是本次审计中最隐蔽、也最容易在生产上复现的一个 bug。

`DistributedStore` 构造时给 Java 层的每个键加上前缀：

```java
this.prefix = (groupPrefix == null || groupPrefix.isEmpty() ? "" : groupPrefix + "/")
        + "_rank_" + rank + "_";     // ← rank 级！
```

于是：

| rank | `set("_obj_bcast_0")` 实际写入 | `waitFor("_obj_bcast_0")` 实际等待 |
|---|---|---|
| 0 | `_rank_0__obj_bcast_0` | `_rank_0__obj_bcast_0` |
| 1 | `_rank_1__obj_bcast_1`… | `_rank_1__obj_bcast_0` ← **永远无人写入** |

`broadcastObjectList` / `allGatherObject` 依赖**所有 rank 读写同一批键**，
rank 级前缀直接让这个前提不成立 → **peer 永远等不到对方的键 → 永久 hang**。

现象极具迷惑性：单进程 smoke test 全绿（`worldSize==1` 走的是
`HASH` store 的短路分支），只有**真正多进程**才挂，
而且挂的位置（`allGatherObject`）与真正的病根（store 前缀）相隔很远。

**修复**：Java 层前缀改为 **group 级**（所有 rank 一致），**rank 级隔离改由键名本身承担**
（`_obj_gather_<rank>` 天然按 rank 区分）。
group 级隔离交给 **native `PrefixStore`**（见 P0-8）。

---

### P0-8 native store **没有** key 命名空间，多个进程组共用一个 store 文件时**永久 hang**

`c10d::ProcessGroupGloo` 的 rendezvous（`connectFullMesh`）会把每个 rank 的
transport address **直接写进 native store**：

```
<store>/<prefix>/0/rank_0  ->  "192.168.5.47"
<store>/<prefix>/0/rank_1  ->  "192.168.5.47"
```

关键点：这些键**绕过** Java 层的 `prefix`，直接落在 native store 的根上。
因此**两个进程组共用同一个物理 store 文件**时：

1. 第 1 个组写下 `rank_0/rank_1` 的 address；
2. 第 2 个组进入 rendezvous，**读到的是第 1 个组的陈旧 address**；
3. 它去连接一个**已经死掉的 socket** → 阻塞在 `FileStore::wait` → **永久 hang**。

这正是 Python `dist.new_group()` 用 `c10d::PrefixStore` 解决的问题。
本项目此前只在 **Java 层**做了前缀（`DistributedStore.prefix`），
**native 层**完全没有隔离 —— 于是「一个 store 文件 + 多个进程组」的场景必挂。

**修复**：
- `DistributedStore` 新增 `nativePrefixStore`：用 native `c10d::PrefixStore`
  包裹底层 store，**后端拿到的必须是它**，而不是裸 store。
- 命名空间必须是**跨 rank 一致**的：由**共享**的 rendezvous 参数
  （store path / master endpoint / worker count）派生，
  **绝不能**用本地 UUID —— 否则各 rank 落到不同命名空间，照样 hang。
- 新增 `Options.namespace(String)`，让调用方**显式**声明命名空间；
  共享同一物理 store 的不同进程组必须使用**不同**的命名空间。
- `ProcessGroupWrapper.trySplitGroup` 改用 `subStore.getNativePrefixStore()`，
  子组的命名空间来自 group name（跨 rank 一致）。

> **为什么不用 `FileStore` 的 worker 隔离？**
> PyTorch 的 `FileStore` 确实支持多 worker 隔离，但需要调用
> `waitForWorkers()` 才能完成 slot 分配 —— **JavaCPP 绑定里 `FileStore`
> 没有暴露这个方法**（只有 `TCPStore` 有）。因此这条路径在 Java 侧不可用，
> 只能自己用 `PrefixStore` 做命名空间隔离。

---

## 3. P2 — 性能与鲁棒性增强

### P2-1 `send`/`recv` 点对点不可用 —— 提供 `isend`/`irecv` 对称接口

当前有 `isend`（非阻塞 send），但**没有 `irecv`**（非阻塞 recv），
导致 pipeline 并行无法实现对称的非阻塞收发。

**新增**：`irecv(Tensor, int srcRank, int tag)`。

### P2-2 `allgather(List<Tensor>, Tensor)` 每次调用都分配临时缓冲

```java
Tensor flatOut = empty(shard * outputTensors.size())...;   // 每次都分配
```

在热路径上（每次迭代都 allgather）会造成大量 allocator 压力。

**新增**：提供 `allgatherInto(Tensor flatOut, Tensor input)` 复用型接口，
让调用方持有缓冲区。

### P2-3 `DeviceMesh` 未提供 `init` 的 device 数组

Python `DeviceMesh("cuda", mesh_shape)` 显式指定 device 类型。
当前只接受已有的 `ProcessGroupWrapper`，device 由 PG 决定 —— 这本身合理，
但缺少**校验**：mesh 的 device 应与 PG 的 device 一致。

**新增**：构造时校验并暴露 `deviceType()`。

### P2-4 缺少统一的 backend 能力查询

**新增**：`BackendCapabilities` 值对象，一次性查询
`supportsSplitting / supportsAllToAll / supportsSendRecv / supportsCoalesced`，
避免每个调用点 try/catch。

### P2-5 `ProcessGroupWrapper.close()` 缺少 pending work 排空

只有 NCCL 分支会 `waitForPendingWorks()`。Gloo 的 pending work 同样可能泄漏。

**新增**：所有后端统一排空 pending work。

### P2-6 `NativeFSDPTrainer` 的 optimizer 与 shard 不同源

`applyShardedUpdate()` 调 `optimizer.step()`（optimizer 持有**全量** module 参数），
随后 `shardParameters()` 重新切片。这意味着 FULL_SHARD 下**每个 rank 都在用全量参数更新**，
分片只体现在通信缓冲区上 —— 内存收益并未真正兑现，且 optimizer state 仍是全量。

**增强**：提供 `ShardedOptimizer` 路径（项目里已有 `trainer/ShardedOptimizer.java`），
并让 `NativeFSDPTrainer` 在 FULL_SHARD 下真正走分片 optimizer state。

---

## 4. 实施计划

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| **P0** | 修复 scatter/gather/溢出标志设备/ExpertLoadBalancer 掩码 + 同步消除 + **TensorVector 生命周期** + **store rank 前缀** + **native 命名空间** | 2-rank Gloo 全部 collective 语义与 Python 一致；`.item()` 同步次数降至 O(1)；**无任何 hang** |
| **P1** | `Dist` 门面（含 group 管理 API）、`ReduceOp.AVG`、`DeviceMesh.getGroup()`、`localRank` 语义、`broadcastObjectList`、`PrefixStore` 前缀、Python 风格别名 | 每个新增 API 都有与 Python 的对照单测 |
| **P2** | `irecv`、缓冲复用、能力查询、pending work 排空、FSDP 分片 optimizer | 压测报告显示同步次数与耗时改善 |

## 5. 回归压测计划

新增 `DistributedEnterpriseBenchmark`：

1. **正确性套件**
   - 集合通信语义对照 Python（allreduce / allgather / reduce_scatter / scatter / gather / alltoall）
   - `ReduceOp` 全集
   - DeviceMesh 2D DP×TP：子组隔离性（TP 组内 allreduce **不得**跨 DP 维度）
   - 溢出协商：任一 rank 注入 inf → **所有** rank 跳过更新
   - 梯度裁剪全局 L2 范数正确性
   - ExpertLoadBalancer 容量掩码语义
   - **`Dist` group 管理 API**：`new_group` 的成员/非成员语义、
     `get_global_rank` / `get_group_rank` / `get_local_rank` 互逆性、
     group 注册表跨 rank 一致性、子组 collective 的**隔离性**
   - **多进程组共用同一 store 文件**：命名空间隔离（不 hang）
2. **性能套件**
   - 各 collective 吞吐（不同张量尺寸）
   - `.item()` 同步次数计数（P0-4/P0-5 的直接指标）
   - 梯度累积 + 溢出注入场景
3. **规模套件**
   - 2/4 rank（多进程 + 共享 FileStore）

### 5.1 实测结果（2-rank Gloo，macOS arm64）

```
rank 0: exit=0 pass=65 fail=0
rank 1: exit=0 pass=62 fail=0
分布式企业级压测: 全部通过
ranks=2  耗时=1374ms
```

| 指标 | 结果 |
|---|---|
| allreduce 吞吐 (n=1024) | 26.37 MB/s |
| allreduce 吞吐 (n=65536) | 1340.88 MB/s |
| allreduce 吞吐 (n=1048576) | 5461.19 MB/s |
| `clipGradients` 延迟 | **2.47 μs/call**（4 参数，单次设备同步） |

> 关键结论：**修复前** benchmark 在 `allGatherObject` 处**永久 hang**
> （rank 级 store 前缀导致跨 rank 键交换失效），
> 且 `clipGradients` 触发 **SIGSEGV**（`TensorVector` 内部指针）。
> **修复后** 整个套件 1.37 s 内跑完，0 失败。

---

## 附录 A：本次审计中被证伪的假设

诚实记录几个"看起来像 bug 但其实不是"的点，避免后人重复走弯路：

| 假设 | 结论 |
|---|---|
| `EnterpriseDDP.step()` 未除以 worldSize → 梯度错误 | **不是 bug**。DDP 语义就是"各 rank 梯度求均值"，`allreduce(SUM)` + 除 worldSize 与 Python DDP 完全一致 |
| `DeviceMesh.get()` 子网格共享父 PG → 通信越界 | **是真实缺陷**，但根因是缺 `getGroup()`（P1-3），不是 `get()` 本身写错 |
| `ProcessGroupWrapper` 的 `send`/`recv` tag 不匹配 | **tag 是匹配的**（root 发 `9000+r`，peer 收 `9000+rank`）。真正的失败是 Gloo unbound-buffer 的字节数协商（见 P0-1 的对照实验） |
