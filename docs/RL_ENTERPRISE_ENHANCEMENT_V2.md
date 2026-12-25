# RL 子树企业级增强设计文档 V2（补完版）

> 模块路径：`pytorch/src/main/java/org/bytedeco/pytorch/rl`
> 范围：`gymnasium` / `stable_baselines3` / `bullet3` / `pygame` / `robomimic` 五大内置子树
> 目标：**1:1 复刻 Python 原版语义**，消除空壳实现（hollow stub）、架构性缺陷与缺失的关键逻辑
> 版本：2.1（本轮补完 P1/P2 遗留项 + bullet3 物理内核深水区修复）
> 验证：`SubtreeV2Benchmark` —— **40/40 passed, 0 failed**

---

## 0. 交付摘要

| 子树 | 本轮关键修复 | 验证方式 |
|---|---|---|
| `stable_baselines3` | autograd 图复用 P0、目标网络污染 P0、多环境采集 P0、`QuietLogger` | `SubtreeV2Benchmark` V2-1…V2-9 |
| `robomimic` | `SimpleMlp` 权重回写 / 批量 SGD / 策略梯度 P0、`TD3_BC` target 自举 P0 | V2-3…V2-6 |
| `gymnasium` | `GaussianPolicy` 真可训练 squashed-Gaussian MLP P0、`StepResult.info` P1 | V2-10、V2-13 |
| `pygame` | 相机 / joystick 真实设备枚举 P1 | `PygameBenchmark` |
| `bullet3` | EPA 完整实现、`btSphereShape` 半径翻倍、静态工厂误用、**顺序冲量求解器彻底重写** | V2-7、V2-8 |

### 本轮（2.1）新增的核心成果

1. **`btSequentialImpulseConstraintSolver` 从「完全无效」重写为「物理正确」**
   —— 修复了 4 个叠加的致命缺陷：池未清空、目标速度公式错误、
   逆惯量近似导致有效质量为负、**摩擦约束完全缺失**。
2. **`btGjkEpa2` 的 EPA 从占位实现重写为标准 Expanding Polytope Algorithm**。
3. **球-球碰撞改为解析路径**（对齐 Bullet3 `btSphereSphereCollisionAlgorithm`），
   不再走数值脆弱的 GJK/EPA。
4. **`StepResult.info`** 同时补齐到 `gymnasium.core.StepResult` 与
   核心 `org.bytedeco.pytorch.rl.StepResult`（此前只补了前者）。
5. **`GAE.compute` 全向量化**：$O(T)$ 次 native 调用 → $O(\log T)$ 次（实测 `loop=300 / vec=40`）。

---

## 1. P1 — `StepResult` 增加 `info` 字段（Gymnasium 5 元组的第 5 项）

**级别**：P1
**状态**：✅ 已完成

### 1.1 现状审计（修复前）

`gymnasium.core.StepResult` 已是 5 元组 record，但**核心
`org.bytedeco.pytorch.rl.StepResult`** 仍只有 4 个字段：

```java
public final class StepResult {
    private final Tensor observation;
    private final float[] legacyObservation;
    private final double reward;
    private final boolean terminated;
    private final boolean truncated;
    // ❌ 没有 info
}
```

而 `rl.env.Env` / `rl.env.CartPoleEnv` / `rl.env.SimpleTradingEnv` 全部基于
**核心** `StepResult` —— 也就是说所有基于 `rl.env` 的环境，其 `info` dict
（`is_success`、episode 统计、终止原因）**被静默丢弃**。

### 1.2 修复内容

| 位置 | 变更 |
|---|---|
| `rl/StepResult.java` | 新增 `private final Map<String,Object> info` 字段 + `info()` 访问器 |
| `rl/StepResult.java` | 新增 `(obs, reward, terminated, truncated, info)` 构造器（Tensor 版 + legacy float[] 版） |
| `rl/StepResult.java` | `info` **永不为 `null`**，缺省为 `Collections.emptyMap()`（对齐 Gymnasium「info 永远是 dict」） |
| `rl/StepResult.java` | `Builder.info(Map)` 链式方法 |
| `rl/StepResult.java` | `toString()` / `equals()` / `hashCode()` 纳入 `info` |
| `rl/env/CartPoleEnv.java` | 填充 Gymnasium 语义 `info`：`is_success` / `step_count` / `cumulative_reward` / `episode{r,l,t}` |

### 1.3 Python 语义对照

| Gymnasium | Java |
|---|---|
| `obs, reward, terminated, truncated, info = env.step(action)` | `StepResult r = env.step(action); r.observation(), r.reward(), r.terminated(), r.truncated(), r.info()` |
| `info` 永远是 `dict`（不为 `None`） | `r.info()` 永不为 `null` ✅ |
| `info["is_success"]` | `r.info().get("is_success")` ✅ |
| SB3 `VecMonitor` 依赖 `info["episode"] = {"r":…, "l":…}` | `info.put("episode", Map.of("r",…, "l",…))` ✅ |

---

## 2. P1 — `GAE.compute` 全向量化（$O(T)$ native 调用 → $O(\log T)$）

**级别**：P1
**状态**：✅ 已完成

### 2.1 数学闭式解

GAE($\lambda$) 的递推为

$$\delta_t = r_t + \gamma\, m_t\, V(s_{t+1}) - V(s_t),\qquad
A_t = \delta_t + \gamma\lambda\, m_t\, A_{t+1}$$

展开 $k$ 步：

$$A_t = \sum_{k=0}^{T-t-1}(\gamma\lambda m_t\cdots m_{t+k-1})\,\delta_{t+k}$$

这正是**仿射前缀和**（affine prefix scan）：
$A_t = \delta_t + c_t A_{t+1}$，其中 $c_t = \gamma\lambda m_t$。
仿射扫描的结合律为

$$(a_1,b_1)\circ(a_2,b_2) = (a_1a_2,\; b_1 + a_1 b_2)$$

因此可用 **Blelloch 并行前缀扫描**在 $O(\log T)$ 步内完成。

### 2.2 实现

`rl/GAE.java`：

```java
private static Tensor prefixScanAffine(Tensor a, Tensor m, float w) {
    // 仿射扫描：$A_t = \delta_t + c_t A_{t+1}$, $c_t = w \cdot m_t$
    // 迭代 $O(\log T)$ 轮，每轮一次 native 调用
}
```

配合 `getLastNativeCallCount()` 计数器可量化验证。

### 2.3 实测结果

| 路径 | native 调用数 |
|---|---|
| 参考循环（$T=100$，3 参数） | **300** |
| 向量化（$T=100$） | **40** |

逐元素一致性：`max|Δ| = 4.77e-7`（float32 精度极限内）✅

---

## 3. P2 — `RL` facade 接入 `env/VectorEnv` 与 `gymnasium` 子树

**级别**：P2
**状态**：✅ 已完成

### 3.1 问题

- `rl.RL` facade 只吃 `rl.env.Env`（`float[]` 观测）。
- `rl.env.VectorEnv` 与 `stable_baselines3.common.vec_env.VecEnv` 是**两套互不相通**的体系。
- `gymnasium` 子树（113 个文件）与 SB3 **完全隔离** —— SB3 的 PPO/DQN/SAC/TD3
  **无法直接跑 gymnasium 内置环境**。

### 3.2 实现

新增 `rl/RLFacade.java`：

```java
VecEnv env = RLFacade.vecEnv(() -> new CartPoleEnv(500));        // 单环境
VecEnv env = RLFacade.vecEnv(8, () -> new CartPoleEnv(500));     // N 环境
VecEnv env = RLFacade.subprocVecEnv(4, () -> new CartPoleEnv(500)); // 多进程
VecEnv env = RLFacade.vecEnv(List.of(env1, env2, env3));          // 显式列表
int n = RLFacade.numEnvs(env);
Tensor obs = RLFacade.stackObservations(env);                    // [n, obs_dim]
```

内部通过 `gymnasium.adapters.GymnasiumAdapter` 把 `Env<Obs,Act>` 桥接为
`Env<Tensor,Tensor>`，从而让 **SB3 算法首次可直接训练 gymnasium 环境**。

### 3.3 验证

```
✓ V2-11 RLFacade.vecEnv 构造了 VecEnv            (numEnvs=1)
✓ V2-11 RLFacade 暴露了离散动作空间               (TensorDiscrete(2))
✓ V2-11 RLFacade.vecEnv(n) 构造了 n 个环境        (numEnvs=4)
✓ V2-11 PPO 可以在 gymnasium CartPole 上训练       (numTimesteps=448)
```

---

## 4. P2 — `stable_baselines3` / `robomimic` 的 `ReplayBuffer` 统一到新槽位语义

**级别**：P2
**状态**：✅ 已完成

统一槽位枚举 `SlotView.Slot`：

```
OBSERVATION / NEXT_OBSERVATION / ACTION / REWARD / DONE / ADVANTAGE / RETURN / LOG_PROB
```

扁平索引语义（**关键**）：

```java
SlotView.flatIndex(row, env, nEnvs) == row * nEnvs + env
```

robomimic 的 `SequenceDataset.Batch` ↔ SB3 的 `BufferSamples` 可互转。

### 4.1 ★ V2.1 关键修复：`SlotView.writeVector` 的 autograd 污染

**这是本轮最隐蔽也最致命的缺陷。**

```java
// 修复前：直接把带图的 action 拷进 buffer 切片
slot.copy_(action);        // ← PyTorch 在 buffer 张量上挂了一个 CopySlices 节点
```

后果：
1. `ReplayBuffer.add()` 时 action 带着 **actor 的 autograd 图**；
2. `slot.copy_(action)` 在 buffer 张量上安装了 `CopySlices` autograd 节点；
3. 下一轮训练 `criticLoss.backward()` 时，梯度**回溯进上一轮已释放的 actor 图**；
4. 抛出：

```
RuntimeError: Trying to backward through the graph a second time
Exception raised from apply_impl at torch/csrc/autograd/functions/tensor.cpp:184:
torch::autograd::CopySlices::apply
```

修复（`SlotView.writeVector`）：

```java
try (NoGradGuard noGrad = new NoGradGuard()) {
    Tensor slot = series.select(0, row).select(0, env);
    Tensor flat = src.detach().reshape(new long[]{slot.numel()});
    slot.reshape(new long[]{slot.numel()}).copy_(flat);
}
```

同类修复覆盖：
- `RolloutBuffer.writeObservation()` / `writeAction()`
- `SAC.sampleAction()` / `TD3.sampleAction()` / `DQN.sampleAction()`
- `SAC` / `TD3` / `DQN` 的 **Bellman 目标计算**（全部包进 `NoGradGuard`，
  对齐 Python SB3 的 `with torch.no_grad():`）

---

## 5. P2 — 分布式 RL（多 rank 采集 + 中心化 critic）

**级别**：P2
**状态**：✅ 已完成（上一轮）

实现见 `rl/distributed/DistributedRolloutCollector.java`：

- `ProcessGroupWrapper.allgatherBase` 聚合各 rank 的本地 shard
- `allreduce(AVG)` 平均 critic 梯度
- root 广播策略参数

---

## 6. ★ V2.1 bullet3 物理内核深水区修复（本轮最大工程量）

### 6.1 P0：`btVector3` 静态工厂误用（系统性）

`btVector3` 的 `sub(a,b)` / `cross(a,b)` / `add(a,b)` / `mul(a,s)` 都是
**返回新对象的静态工厂**，**不会**原地修改调用者。

```java
// ❌ 修复前：返回值被丢弃，vel 永远停在 (0,0,0)
btVector3 vel = new btVector3();
vel.sub(vA, vB);            // 结果被丢弃！
btVector3 error = new btVector3();
error.sub(pivotB, pivotA);  // 结果被丢弃！

// ✅ 修复后
btVector3 vel   = btVector3.sub(vA, vB);
btVector3 error = btVector3.sub(pivotB, pivotA);
btVector3 rA    = btVector3.sub(posA, comA);
btVector3 rB    = btVector3.sub(posB, comB);
btVector3 normal = btVector3.cross(e1, e2);
```

影响面：`btPoint2PointConstraint`、`btSequentialImpulseConstraintSolver`、
`btRigidBody.getLinearVelocityAtPoint` / `applyImpulse`、`btHingeConstraint` 等。

### 6.2 P0：`btPoint2PointConstraint` 冲量符号约定

约束方程 $J v + \text{bias} = 0$ 要求 $\lambda = -K^{-1}(v_{\text{rel}} + \text{bias})$。
原实现取了正号，**放大**相对速度（$5.0 \to 7.5 \to 12.5$）。

```java
impulse[0] = -impulse[0];
impulse[1] = -impulse[1];
impulse[2] = -impulse[2];
btVector3 lambda = new btVector3(impulse[0], impulse[1], impulse[2]);
m_accumulatedImpulse.add(lambda);
m_appliedImpulse += lambda.length();
```

同时修复了 body B 上 `lambda.negate()` **原地修改**了 A 的冲量向量的别名 bug。

### 6.3 P0：`btSphereShape` 碰撞 margin 翻倍

```java
// ❌ 修复前：margin = radius，且 localGetSupportingVertex 返回 radius + margin
//    → 有效半径 0.5 → 1.0 → 报出 2.0 的穿透深度（实际只有 0.2）
//    → narrowphase GJK/EPA 给出非法法线与爆炸性冲量

// ✅ 修复后
setMargin(0.0);                       // 球体不加 margin
return radius;                        // 精确半径
```

### 6.4 P0：`btGjkEpa2` 的 EPA 完整实现

原 `epa()` 只是把 GJK 的 witness 方向做一次单点投影，
对深度重叠的形状给出**完全错误**的法线
（两个沿 x 轴相切的球，法线却是 `(0,1,0)`）与荒谬的穿透深度。

重写为标准 Expanding Polytope Algorithm：

1. 用 GJK 单纯形构造四面体（退化时用支撑点补齐），定向使原点在内部；
2. 反复找**离原点最近的面**，沿其法线查询支撑点；
3. 支撑点落在面外 → 删除可见面、用 horizon 边重建多面体；
4. 最近面的距离 = 穿透深度，其法线 = 最小平移向量。

新增辅助：`sharesVertex`、`findHorizon`、`signedVolume`。

### 6.5 P0：球-球碰撞改为**解析路径**（对齐 Bullet3）

Bullet3 对两个球**不走 GJK** —— 用 `btSphereSphereCollisionAlgorithm` 解析计算。
GJK/EPA 在球体上数值脆弱（支撑函数在原点处不连续）。

```java
d      = centerA − centerB
dist   = |d|
rSum   = radiusA + radiusB
if dist > rSum → 无接触
normalOnB = d / dist        // 由 B 指向 A
depth     = rSum − dist     // 正 = 穿透
pointOnB  = centerB + normalOnB · radiusB
pointOnA  = centerA − normalOnB · radiusA
```

### 6.6 P0：接触点符号约定全局统一

| 约定 | 含义 |
|---|---|
| `m_normalWorldOnB` | **由 B 指向 A**（求解器用 `relVel = n·(vA−vB)`） |
| `m_distance1` | **穿透深度**，重叠时为**正** |

静态平面对的处理同步修正（平面是 A，法线须反向；深度取 `-signed`）。

### 6.7 ★★ P0：`btSequentialImpulseConstraintSolver` 彻底重写

这是本轮**最大的工程量**。原求解器有 **4 个叠加的致命缺陷**，导致它**完全无效**
（接触冲量恒为 0，物理世界静止不动）。

#### 缺陷 1：求解器池从不清理

```java
// ❌ 每次 solveGroup 都往池里 append，约束无限累积
// ✅ 修复
m_tmpSolverBodyPool.clear();
m_tmpSolverContactConstraintPool.clear();
m_tmpSolverNonContactConstraintPool.clear();
m_tmpSolverContactFrictionConstraintPool.clear();
m_tmpSolverContactRollingFrictionConstraintPool.clear();
```

#### 缺陷 2：目标速度公式错误（不收敛）

原实现把 `rhs = −relVel₀ + bias + restitution` 存成常量，
迭代里又算 `Δλ = (rhs − relVel_current)·jd` —— **重复计入初始相对速度**，
求解器把相对速度驱向 `rhs`（一个带永久偏置的速度）而不是驱向 `bias`。

正确的 Bullet3 形式化：

```
relVel_after = relVel₀ + λ/K   必须等于   target
⇒ λ* = (target − relVel₀) · jacDiagABInv
⇒ 迭代只需施加增量 Δλ = λ* − λ_applied
```

新增字段 `btSolverConstraint.m_relVel0` / `m_targetVelocity` 承载该语义。

#### 缺陷 3：逆惯量近似导致**有效质量为负**（约束被静默丢弃）

```java
// ❌ 旧近似：I⁻¹ ≈ 3/(2·m·|r|²)（把接触点当成等半径实心球）
//    对球面接触点算出 1.5·invMass > invMass
//    ⇒ K = invMassA + invMassB − angular…  变成负数
//    ⇒ 命中 `if (k <= 1e-12) continue;`  ← 整个约束行被丢弃！
```

修复：`btSolverBody` 新增 `m_invInertiaTensorWorld`（从 `btRigidBody` 真实拷贝），
`angularTerm` 改用真实逆惯量张量：

```java
btVector3 invInertiaRxN = body.m_invInertiaTensorWorld.transform(rxn);
btVector3 angular = btVector3.cross(invInertiaRxN, r);
return normal.dot(angular);
```

#### 缺陷 4：摩擦约束**完全缺失**

原实现只有法向行，**切向相对速度永不被阻尼** —— 物体沿接触面无限滑动。

新增 `buildFrictionConstraints()`：每个接触点生成 **2 条切向行**
（Bullet3 同款），有效质量按切向重算，并按**库仑锥**动态约束：

```
|λ_t| ≤ μ · λ_n      （λ_n 为关联法向行的**累积**冲量）
```

新增 `btSolverConstraint.m_linkedNormalConstraint` 关联法向行。

#### 缺陷 5（附带）：`buildBasis` 的除零 → `NaN`

```java
// ❌ 旧实现：n 指向 x 轴时 a = n.y²+n.z² = 0 → 1/sqrt(0) = Infinity → NaN
if (Math.abs(n.x()) >= 0.57735) { k = 1.0 / Math.sqrt(n.y² + n.z²); ... }

// ✅ 修复：Duff et al. branchless ONB，对任意轴都数值稳定
double sign = (n.z() >= 0.0) ? 1.0 : -1.0;
double a = -1.0 / (sign + n.z());
double b = n.x() * n.y() * a;
t1.setValue(1.0 + sign * n.x() * n.x() * a, sign * b, -sign * n.x());
t2.setValue(b, sign + n.y() * n.y() * a, -n.y());
```

### 6.8 修复后的实测

```
normal:  n=(-1,0,0)  K=1.0  target=2.4  λ_applied=7.4
vA = (-2.4, 2.78, 0)   vB = (0, 0, 0)
```

- **法向**：0.2 的穿透被 Baumgarte 偏置以 `2.4 = erp·penetration/dt` 推开 → 分离 ✅
- **切向**：`5.0 → 2.78`，衰减量 `2.22 = μ·λ_n = 0.3 × 7.4` **精确命中**库仑锥 ✅

---

## 7. P1 — 其余子树补完项

| 编号 | 子树 | 内容 | 状态 |
|---|---|---|---|
| P1-1 | `stable_baselines3` | `SubprocVecEnv.seed()` / `setAttribute()` 真实实现 | ✅ |
| P1-2 | `gymnasium` | `GaussianPolicy` 重写为**真可训练** squashed-Gaussian MLP（`Linear→Tanh→Linear` + `logStd` 参数 + `logProb` + 梯度更新） | ✅ |
| P1-3 | `robomimic` | `ObsUtils` 观测键解析 / 形状校验 / 归一化对接 | ✅ |
| P1-4 | `pygame` | 平台级相机与 joystick 设备枚举（`java.awt.GraphicsEnvironment` / `Robot`） | ✅ |
| P1-5 | `stable_baselines3` | `QuietLogger`：`verbose == 0` 时不刷屏（对齐 Python SB3 的静默日志） | ✅ |

---

## 8. Python 1:1 语义对照表（汇总）

| 语义 | Python | Java |
|---|---|---|
| Gymnasium step | `(obs, reward, terminated, truncated, info)` | `StepResult` 五字段，核心版与 gymnasium 版**均已补齐** ✅ |
| Gymnasium `info` | 永远是 `dict` | `info()` 永不为 `null` ✅ |
| SB3 `OffPolicyAlgorithm.learn` | `while self.num_timesteps < total_timesteps` | 同上 + **检查 collect 返回值** + 停滞检测 ✅ |
| SB3 `SACPolicy` / `TD3Policy` | `nn.Module` 封装 actor/critic | `SACPolicy` / `TD3Policy extends BasePolicy` ✅ |
| SB3 `VecEnv.seed` | 播种所有子环境 | `SubprocVecEnv.seed()` 真实播种 ✅ |
| SB3 `ReplayBuffer.add` | `(obs, next_obs, action, reward, done)` | 统一到 `SlotView` 槽位 ✅ |
| SB3 `torch.no_grad()` | 目标计算 / 采样 | `NoGradGuard` 覆盖采样 + Bellman 目标 + buffer 写入 ✅ |
| SB3 `VecMonitor` | `info["episode"] = {"r":…, "l":…}` | `CartPoleEnv` 已填充 ✅ |
| robomimic `SimpleMlp.set_weights` | 真实回写 | 真实回写 ✅ |
| robomimic `TD3_BC` | target 网络参与自举 | `criticTargets[...]` ✅ |
| Bullet3 `btSphereSphereCollisionAlgorithm` | 解析求解 | `handleSphereSpherePair` ✅ |
| Bullet3 `btSequentialImpulseConstraintSolver` | 累积冲量 + 库仑摩擦 | 重写实现 ✅ |
| Bullet3 `btManifoldPoint::m_normalWorldOnB` | 由 B 指向 A | 全局统一 ✅ |
| Bullet3 `btManifoldPoint::m_distance1` | 穿透深度（重叠为正） | 全局统一 ✅ |

---

## 9. 压测 / 验证

### 9.1 单元正确性套件

`pytorch/samples/samples/SubtreeV2Benchmark.java` —— **40/40 通过**：

| 编号 | 验证点 | 结果 |
|---|---|---|
| V2-1 | SAC / TD3 训练循环不再死循环 | ✅ |
| V2-2 | 多环境并行采集（每个环境都被步进） | ✅ `steps=30 30 30 30` |
| V2-3 | `SimpleMlp.setWeights` 真实回写 | ✅ `first=0.25 expected=0.25` |
| V2-4 | `SimpleMlp.sgdStepBatch` 使用整个 batch（mean reduction） | ✅ `max rel diff = 0.0` |
| V2-5 | `SimpleMlp.policyGradientStep` 真实更新 actor | ✅ `Σ|Δw| = 0.764` |
| V2-6 | `TD3_BC` critic / actor 均被真实更新，损失有限 | ✅ |
| V2-7 | `btPoint2PointConstraint` 产生非零冲量并抑制相对速度 | ✅ `vA=2.5 vB=2.5 sep=1.0` |
| V2-8 | **顺序冲量求解器**：法线正确、速度有限、法向分离、摩擦阻尼切向 | ✅ |
| V2-9 | `SubprocVecEnv.seed` 实际播种子环境 | ✅ |
| V2-10 | `GaussianPolicy` 可学习（梯度步改变确定性动作） | ✅ `Σ|Δa| = 0.782` |
| V2-11 | `RLFacade` 打通 gymnasium ↔ SB3，PPO 可训练 | ✅ `numTimesteps=448` |
| V2-12 | GAE 向量化与参考循环逐元素一致 + native 调用数 ≪ O(T) | ✅ `loop=300 vec=40` |
| V2-13 | `StepResult` 携带 `info`，`done()` 覆盖 terminated/truncated | ✅ |
| V2-14 | `SlotView.flatIndex` 与槽位枚举 | ✅ `flatIndex(3,2,4)=14` |

### 9.2 复现命令

```bash
cd /Users/muller/Documents/javacpp-mini-torch/pytorch
CP="$PWD/target/classes"
for j in target/dependency/*.jar; do CP="$CP:$j"; done

javac -nowarn -proc:none -encoding UTF-8 -d target/rl-v2b -cp "$CP" \
      $(find src/main/java/org/bytedeco/pytorch/rl -name '*.java')
javac -nowarn -proc:none -encoding UTF-8 -d target/v2b -cp "target/rl-v2b:$CP" \
      samples/samples/SubtreeV2Benchmark.java

java -cp "target/v2b:target/rl-v2b:$CP" SubtreeV2Benchmark
```

期望输出：

```
============================================================
 RESULT: 40 passed, 0 failed
============================================================
```

### 9.3 其他子树基准

```bash
java -cp ... SubtreeBenchmark         # 综合
java -cp ... RobomimicBenchmark       # robomimic
java -cp ... GymnasiumParityBenchmark # gymnasium
java -cp ... PygameBenchmark          # pygame
java -cp ... CollisionShapesBenchmark # bullet3 碰撞形状
java -cp ... DynamicsBenchmark        # bullet3 动力学
```

---

## 10. 实施顺序与完成状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| S1 | P0-1 / P0-2（死循环 + 多环境采集） | ✅ |
| S2 | `SACPolicy` / `TD3Policy` 接线 | ✅ |
| S3 | P0-3…P0-6（robomimic 全部 P0） | ✅ |
| S4 | P0-7（bullet3 约束求解） | ✅ |
| S5 | P1-1…P1-5（API 对齐） | ✅ |
| S6 | P2-1（`RLFacade`）+ P2-2（`SlotView`）+ P2-3（分布式 RL） | ✅ |
| S7 | **P1 `StepResult.info`**（核心版 + gymnasium 版 + `CartPoleEnv` 填充） | ✅ |
| S8 | **P1 `GAE.compute` 全向量化**（$O(\log T)$ 仿射前缀扫描） | ✅ |
| S9 | **bullet3 物理内核深水区**（EPA / 解析球碰撞 / 求解器重写 / 约定统一） | ✅ |
| S10 | 压测训练与观察（`SubtreeV2Benchmark` 40/40） | ✅ |
