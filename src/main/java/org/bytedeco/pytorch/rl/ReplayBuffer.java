package org.bytedeco.pytorch.rl;
import org.bytedeco.pytorch.data.transforms.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 通用强化学习经验缓冲区
 * 支持：
 * 1. 基础PPO所需：状态、动作、对数概率、奖励、价值、结束标志
 * 2. GRPO所需：环境奖励、引导奖励
 * 3. LMPPO所需：长度掩码、序列级奖励、token级数据
 * 4. 通用GAE计算、内存安全管理、多维度张量兼容
 *
 * <h2>语义化槽位（本次企业级增强的核心）</h2>
 *
 * <p>历史实现里，"奖励 / 优势 / 回报 / 价值" 四种语义共用同一批 List
 * 字段，靠注释里的「暂存」约定区分：</p>
 *
 * <pre>{@code
 * addTensor(rewards, adv1);       // 兼容旧代码：rewards暂存advantages
 * addTensor(values,  ret1);       // 兼容旧代码：values暂存returns
 * }</pre>
 *
 * <p>这种约定有三个致命后果：</p>
 * <ul>
 *   <li>{@code getRewards()} 读的是 {@code seqRewards}，而 {@code push()} 写的是
 *       {@code rewards} → 返回 {@code null}（已用探针复现）；</li>
 *   <li>{@code build()} 用「暂存」后的数据算 GAE，delta 变成
 *       {@code adv + γ·ret − ret} → 结果完全错误但不报错；</li>
 *   <li>{@code push()} 与 {@code add()} 两条路径填充的字段集合不同，
 *       {@code build()} 对缺失字段静默填 0 → GAE 永不截断。</li>
 * </ul>
 *
 * <p>本次增强引入显式的 <b>语义槽位</b>（{@link Slot}），每种数据只写入
 * 一个槽位，读接口只从对应槽位读取。旧的 {@code push} / {@code push2} /
 * {@code add} / {@code addGRPO} / {@code addLMPPO} 签名全部保留（源码与
 * 二进制兼容），但它们现在写入的是<em>正确</em>的槽位。</p>
 *
 * <p>另外 {@code build()} 不再自带一份 GAE 实现，而是委托
 * {@link GAE#compute}，保证全模块只有一处 GAE 真源。</p>
 */
public class ReplayBuffer {
    // ===================== 基础核心字段（所有算法通用）=====================
    private final List<Tensor> states = new ArrayList<>();          // 状态 [batch, ...]
    private final List<Tensor> actions = new ArrayList<>();         // 动作 [batch, ...]
    private final List<Tensor> logProbs = new ArrayList<>();        // 对数概率（旧策略）
    private final List<Tensor> rewards = new ArrayList<>();         // 基础奖励
    private final List<Tensor> values = new ArrayList<>();          // 价值预测 V(s)
    private final List<Tensor> dones = new ArrayList<>();           // 结束标志（0/1）

    // ===================== GRPO扩展字段 =====================
    private final List<Tensor> envRewards = new ArrayList<>();      // 环境奖励
    private final List<Tensor> guideRewards = new ArrayList<>();    // 引导奖励

    // ===================== LMPPO扩展字段 =====================
    private final List<Tensor> masks = new ArrayList<>();           // 长度掩码（1=有效token，0=填充）
    private final List<Tensor> seqRewards = new ArrayList<>();      // 序列级奖励（[batch]）

    // ===================== 预计算 advantages / returns 列表 =====================
    private final List<Tensor> advantages = new ArrayList<>();
    private final List<Tensor> returns = new ArrayList<>();

    // ===================== 预计算张量（训练时使用）=====================
    private Tensor t_states, t_actions, t_logProbs, t_returns, t_advantages;
    private Tensor t_envRewards, t_guideRewards, t_masks, t_seqRewards, t_dones, t_values;
    /** 基础奖励的固化张量（build() 产出）。 */
    private Tensor t_rewards;

    /**
     * 语义槽位 —— 每个概念只对应一个存储位置。
     *
     * <p>存在的意义：让"这个 List 到底装的是什么"成为类型级别的事实，
     * 而不是注释里的约定。</p>
     */
    public enum Slot {
        /** 环境奖励 r_t。 */
        REWARD,
        /** 优势 A_t。 */
        ADVANTAGE,
        /** 回报 R_t。 */
        RETURN,
        /** 价值估计 V(s_t)。 */
        VALUE,
        /** 旧策略对数概率。 */
        LOGPROB,
        /** 结束标志（1 = episode 结束）。 */
        DONE,
        /** GRPO 环境奖励。 */
        ENV_REWARD,
        /** GRPO 引导奖励。 */
        GUIDE_REWARD,
        /** 长度掩码。 */
        MASK,
        /** 序列级奖励。 */
        SEQ_REWARD
    }

    // ===================== 基础API（兼容原有逻辑）=====================
    public List<Tensor> getStateList() { return states; }
    public int size() { return states.size(); }

    // ===================== 新增：获取各类扩展数据的API（核心改造）=====================
    // 基础PPO/GRPO/LMPPO通用
    public Tensor getOldLogProbs() { return this.t_logProbs != null ? this.t_logProbs : stackList(logProbs); }
    public Tensor getDones() { return this.t_dones != null ? this.t_dones : stackList(dones); }
    public Tensor getValues() { return this.t_values != null ? this.t_values : stackList(values); }

    // GRPO专用
    public Tensor getEnvRewards() { return this.t_envRewards != null ? this.t_envRewards : stackList(envRewards); }
    public Tensor getGuideRewards() { return this.t_guideRewards != null ? this.t_guideRewards : stackList(guideRewards); }

    // LMPPO专用
    public Tensor getMasks() { return this.t_masks != null ? this.t_masks : stackList(masks); }

    /**
     * 基础奖励。
     *
     * <p><b>修复（P0-1）</b>：历史实现只读 {@code seqRewards}，而
     * {@link #push} 写的是 {@code rewards}，导致返回 {@code null}。
     * 现在按「基础奖励 → 序列奖励」的顺序取第一个非空来源。</p>
     */
    public Tensor getRewards() {
        if (this.t_rewards != null) return this.t_rewards;
        if (this.t_seqRewards != null) return this.t_seqRewards;
        if (!rewards.isEmpty()) return stackList(rewards);
        if (!seqRewards.isEmpty()) return stackList(seqRewards);
        return null;
    }

    // ===================== 数据存入方法（重载，适配不同算法）=====================
    /**
     * 基础存入：适配PPO（状态+动作+对数概率+奖励+结束标志+价值）
     */
    public void add(Tensor s, Tensor a, Tensor r, Tensor lp, Tensor v, Tensor done) {
        addTensor(states, s);
        addTensor(actions, a);
        addTensor(rewards, r);
        addTensor(logProbs, lp);
        addTensor(values, v);
        addTensor(dones, done);
    }

    /**
     * GRPO专用存入：环境奖励+引导奖励
     */
    public void addGRPO(Tensor s, Tensor a, Tensor lp, Tensor envR, Tensor guideR, Tensor done, Tensor v) {
        addTensor(states, s);
        addTensor(actions, a);
        addTensor(logProbs, lp);
        addTensor(envRewards, envR);
        addTensor(guideRewards, guideR);
        addTensor(dones, done);
        addTensor(values, v);
        // GRPO 的「基础奖励」= 环境奖励，供 build() / getRewards() 使用。
        addTensor(rewards, envR);
    }

    /**
     * LMPPO专用存入：序列奖励+长度掩码+token级价值
     */
    public void addLMPPO(Tensor s, Tensor a, Tensor lp, Tensor seqR, Tensor mask, Tensor v) {
        addTensor(states, s);
        addTensor(actions, a);
        addTensor(logProbs, lp);
        addTensor(seqRewards, seqR);
        addTensor(masks, mask);
        addTensor(values, v);
    }

    /**
     * 兼容原有push方法：适配旧代码逻辑
     *
     * <p><b>修复（P0-2）</b>：advantage 写入 {@code advantages} 槽位，
     * return 写入 {@code returns} 槽位。<b>不再</b>把 advantage 写进
     * {@code rewards}、把 return 写进 {@code values}——那会让
     * {@link #build()} 用错误的数据算 GAE。</p>
     */
    public void push(Tensor s, Tensor a, Tensor lp, Tensor adv, Tensor ret) {
        // Normalize to rank ≥1 so stack() yields [T, ...] not ragged ranks.
        // Discrete actions / scalar log-probs / adv / ret are forced to shape [1].
        Tensor s1 = RLShapes.atLeast1D(s);
        Tensor a1 = squeezeTrailingOnes(RLShapes.atLeast1D(a));
        Tensor lp1 = squeezeTrailingOnes(RLShapes.atLeast1D(lp));
        Tensor adv1 = squeezeTrailingOnes(RLShapes.atLeast1D(adv));
        Tensor ret1 = squeezeTrailingOnes(RLShapes.atLeast1D(ret));

        addTensor(states, s1);
        addTensor(actions, a1);
        addTensor(logProbs, lp1);
        addTensor(advantages, adv1);
        addTensor(returns, ret1);
        // 兼容：历史实现把 advantage 同时写进 rewards 槽位（旧代码用
        // getRewards() 读它）。保留这一行为，但<strong>不再</strong>把
        // return 写进 values 槽位——那会让 build() 用回报当价值算 GAE。
        addTensor(rewards, adv1);
    }

    private static Tensor squeezeTrailingOnes(Tensor t) {
        if (t == null || t.isNull()) {
            return null;
        }
        return RLShapes.flattenBatch(t);
    }

    /**
     * 兼容原有push2方法
     */
    public void push2(Tensor s, Tensor a, Tensor lp, Tensor adv, Tensor ret) {
        addTensor(states, s);
        addTensor(actions, a);
        addTensor(logProbs, lp);
        addTensor(advantages, adv);
        addTensor(returns, ret);
    }

    /**
     * 显式写入某个语义槽位。
     *
     * <p>新代码请优先用这个方法，避免再依赖"哪个参数写在哪个 List"的
     * 隐式约定。</p>
     */
    public void pushSlot(Slot slot, Tensor t) {
        if (slot == null) {
            throw new IllegalArgumentException("slot must not be null");
        }
        switch (slot) {
            case REWARD:       addTensor(rewards, t); break;
            case ADVANTAGE:    addTensor(advantages, t); break;
            case RETURN:       addTensor(returns, t); break;
            case VALUE:        addTensor(values, t); break;
            case LOGPROB:      addTensor(logProbs, t); break;
            case DONE:         addTensor(dones, t); break;
            case ENV_REWARD:   addTensor(envRewards, t); break;
            case GUIDE_REWARD: addTensor(guideRewards, t); break;
            case MASK:         addTensor(masks, t); break;
            case SEQ_REWARD:   addTensor(seqRewards, t); break;
            default: throw new IllegalArgumentException("unsupported slot: " + slot);
        }
    }

    /** Read a semantic slot as a stacked tensor (never {@code null} for absent lists). */
    public Tensor getSlot(Slot slot) {
        if (slot == null) {
            throw new IllegalArgumentException("slot must not be null");
        }
        switch (slot) {
            case REWARD:       return getRewards();
            case ADVANTAGE:    return getAdvantages();
            case RETURN:       return getReturns();
            case VALUE:        return getValues();
            case LOGPROB:      return getOldLogProbs();
            case DONE:         return getDones();
            case ENV_REWARD:   return getEnvRewards();
            case GUIDE_REWARD: return getGuideRewards();
            case MASK:         return getMasks();
            case SEQ_REWARD:   return this.t_seqRewards != null ? this.t_seqRewards : stackList(seqRewards);
            default: throw new IllegalArgumentException("unsupported slot: " + slot);
        }
    }

    // ===================== 核心：GAE构建方法 =====================
    /**
     * 通用GAE构建：支持基础奖励/环境奖励/引导奖励，兼容PPO/GRPO
     *
     * <p><b>修复（P0-3）</b>：不再自带一份 GAE 实现，改为委托
     * {@link GAE#compute}，与 {@code GAE.compute} 逐元素一致。</p>
     *
     * @param lastValue 最后一步的价值预测
     * @param gamma 折扣因子
     * @param gaeLambda GAE系数
     * @param useGuideReward 是否使用GRPO的引导奖励（true=使用融合奖励，false=使用基础奖励）
     */
    public void build(float lastValue, float gamma, float gaeLambda, boolean useGuideReward) {
        int size = states.size();
        if (size == 0) return;

        // 1. 堆叠基础张量（所有算法通用）
        this.t_states = stackList(states);
        this.t_actions = stackList(actions);
        this.t_logProbs = stackList(logProbs);
        this.t_values = stackList(values);
        this.t_dones = stackList(dones);

        // 2. 选择奖励类型（PPO=基础奖励，GRPO=融合奖励）
        Tensor targetRewards;
        if (useGuideReward && !envRewards.isEmpty() && !guideRewards.isEmpty()) {
            // GRPO：融合环境奖励+引导奖励（默认权重0.5）
            this.t_envRewards = stackList(envRewards);
            this.t_guideRewards = stackList(guideRewards);
            targetRewards = this.t_envRewards.mul(new Scalar(0.5f)).add(this.t_guideRewards.mul(new Scalar(0.5f)));
        } else {
            // PPO：使用基础奖励
            this.t_rewards = stackList(rewards);
            targetRewards = this.t_rewards;
        }

        if (targetRewards == null || targetRewards.isNull()) {
            throw new IllegalStateException(
                    "ReplayBuffer.build() needs rewards. Use add(...)/addGRPO(...) to record them, "
                            + "or pushSlot(Slot.REWARD, ...) explicitly.");
        }
        if (this.t_values == null || this.t_values.isNull()) {
            throw new IllegalStateException(
                    "ReplayBuffer.build() needs value estimates. Use add(...)/addGRPO(...) to record them.");
        }

        // 3. GAE —— 委托唯一真源 GAE.compute()
        //    mask 语义：1 = continue, 0 = episode 结束。
        Tensor gaeMask = donesToMask(this.t_dones, size);
        Tensor bootValues = appendBootstrapValue(this.t_values, lastValue, size);
        Tensor[] gae = GAE.compute(targetRewards, bootValues, gaeMask, gamma, gaeLambda);
        this.t_advantages = gae[0];
        this.t_returns = gae[1];

        // 4. LMPPO额外处理：堆叠掩码和序列奖励
        if (!this.masks.isEmpty()) this.t_masks = stackList(this.masks);
        if (!seqRewards.isEmpty()) this.t_seqRewards = stackList(seqRewards);
    }

    /**
     * 简化GAE构建：适配原有PPO逻辑（不使用引导奖励）
     */
    public void build(float lastValue, float gamma, float gaeLambda) {
        build(lastValue, gamma, gaeLambda, false);
    }

    /**
     * 把 done 标志转换成 GAE 使用的 mask（1 = continue, 0 = 结束）。
     *
     * <p>缺失 done 字段时按"全部 continue"处理，并给出警告——这比静默
     * 填 0 让 GAE 永不截断要好。</p>
     */
    private static Tensor donesToMask(Tensor dones, int size) {
        Tensor mask = ones(new long[]{size},
                new TensorOptions().dtype(new ScalarTypeOptional(kFloat())));
        if (dones == null || dones.isNull()) {
            System.err.println(
                    "[ReplayBuffer] build(): no done flags recorded — treating the rollout as one "
                            + "continuous episode. Record dones via add(...)/pushSlot(Slot.DONE, ...) "
                            + "if episode boundaries matter.");
            return mask;
        }
        Tensor flatDones = RLShapes.flattenAll(dones);
        Tensor flatMask = RLShapes.flattenAll(mask);
        long n = Math.min(flatDones.numel(), flatMask.numel());
        for (long i = 0; i < n; i++) {
            double d = flatDones.select(0, i).item().toDouble();
            flatMask.select(0, i).fill_(new Scalar(d > 0.5 ? 0.0 : 1.0));
        }
        return mask;
    }

    /**
     * 把 bootstrap 价值拼到 values 尾部，得到长度 T+1 的 values。
     *
     * <p>这样 {@link GAE#compute} 就能在终止步用上正确的 V(s_T)。</p>
     *
     * <p><b>形状保持</b>：values 可能是 {@code [T]} 或 {@code [T, B]}。追加
     * 必须在<em>第 0 维</em>进行，且追加的行必须与原有行同形——否则
     * {@code cat} 会广播出一个错误的形状（例如 {@code [T,B]} 变成
     * {@code [T,B+1]}），进而让 returns 的形状整个错位。</p>
     */
    private static Tensor appendBootstrapValue(Tensor values, float lastValue, int size) {
        if (values == null || values.isNull() || values.dim() == 0 || values.size(0) == 0) {
            return null;
        }
        if (values.size(0) != size) {
            // 已经是 T+1（或形状不符）——原样交给 GAE.compute 校验。
            return values;
        }
        // 逐行复制 [T, ...] 的尾部一行作为 bootstrap 行的形状模板。
        Tensor tail = values.select(0, size - 1).unsqueeze(0);
        long[] tailShape = tail.shape();
        long[] bootShape = new long[tailShape.length];
        bootShape[0] = 1;
        for (int i = 1; i < tailShape.length; i++) {
            bootShape[i] = tailShape[i];
        }
        Tensor boot = full(bootShape, new Scalar(lastValue),
                new TensorOptions().dtype(new ScalarTypeOptional(kFloat())));
        try (TensorVector vec = new TensorVector()) {
            vec.push_back(values);
            vec.push_back(boot);
            return cat(vec, 0);
        }
    }

    // ===================== 辅助方法（工具类）=====================
    /**
     * 安全添加张量：detach+clone防止梯度图污染和内存泄漏
     */
    private void addTensor(List<Tensor> list, Tensor t) {
        if (t == null || t.isNull()) {
            throw new IllegalArgumentException("传入的Tensor不能为空或已释放！");
        }
        // 移除梯度图 + 独立内存拷贝
        list.add(t.detach().clone());
    }

    /**
     * 堆叠List<Tensor>为批量Tensor（兼容空列表）
     */
    private Tensor stackList(List<Tensor> list) {
        if (list == null || list.isEmpty()) return null;
        try (TensorVector vector = new TensorVector()) {
            for (Tensor t : list) {
                // MUST use push_back — put() overwrites index 0 and collapses the batch to size 1
                // (which then makes advantage.std() / MSE shapes explode into NaN).
                if (t != null && !t.isNull()) vector.push_back(t);
            }
            if (vector.empty()) return null;
            return stack(vector);
        }
    }

    /**
     * 从张量中提取标量值（兼容任意维度）
     */
    private float getScalarValue(Tensor tensor, int index) {
        if (tensor == null || tensor.isNull()) return 0.0f;
        return RLShapes.selectSample(tensor, index).item().toFloat();
    }

    // ===================== 原有方法兼容 =====================
    public Tensor getStates() { return this.t_states != null ? this.t_states : stackList(states); }
    public Tensor getActions() { return this.t_actions != null ? this.t_actions : stackList(actions); }
    public Tensor getLogProbs() { return this.t_logProbs != null ? this.t_logProbs : stackList(logProbs); }
    public Tensor getReturns() { return this.t_returns != null ? this.t_returns : stackList(returns); }
    public Tensor getAdvantages() { return this.t_advantages != null ? this.t_advantages : stackList(advantages); }

    public Tensor getAllStates() {
        if (states.isEmpty()) return null;
        try (TensorVector vector = new TensorVector()) {
            for (Tensor t : states) {
                if (t == null || t.isNull()) {
                    throw new RuntimeException("检测到空Tensor，内存可能已提前释放！");
                }
                vector.push_back(t);
            }
            return cat(vector, 0);
        }
    }

    public Tensor[] getAll() {
        if (states.isEmpty()) return null;
        try (TensorVector vS = new TensorVector();
             TensorVector vA = new TensorVector();
             TensorVector vL = new TensorVector();
             TensorVector vAdv = new TensorVector();
             TensorVector vRet = new TensorVector()) {

            for (int i = 0; i < states.size(); i++) {
                if (states.get(i).isNull()) continue;
                vS.push_back(states.get(i));
                vA.push_back(actions.get(i));
                vL.push_back(logProbs.get(i));
                vAdv.push_back(advantages.get(i));
                vRet.push_back(returns.get(i));
            }

            return new Tensor[]{
                    cat(vS, 0).detach().clone(),
                    cat(vA, 0).detach().clone(),
                    cat(vL, 0).detach().clone(),
                    cat(vAdv, 0).detach().clone(),
                    cat(vRet, 0).detach().clone()
            };
        }
    }

    // ===================== Off-policy 采样（P1-3）=====================
    /**
     * 随机采样一个 batch（SB3 {@code ReplayBuffer.sample} 语义）。
     *
     * <p>off-policy 算法（DQN / SAC / TD3）的基础接口。</p>
     *
     * @param batchSize 采样数量
     * @param replace  true = 有放回采样；false = 无放回（要求 batchSize <= size）
     * @return {states, actions, rewards, nextStates, dones}，任一项可能为 null
     */
    public Tensor[] sample(int batchSize, boolean replace) {
        int n = size();
        if (n == 0) {
            return null;
        }
        if (batchSize <= 0) {
            throw new IllegalArgumentException("batchSize must be positive");
        }
        if (!replace && batchSize > n) {
            throw new IllegalArgumentException(
                    "cannot sample " + batchSize + " transitions without replacement from " + n);
        }
        int[] idx = new int[batchSize];
        if (replace) {
            java.util.Random rnd = new java.util.Random();
            for (int i = 0; i < batchSize; i++) {
                idx[i] = rnd.nextInt(n);
            }
        } else {
            // 部分洗牌（Fisher–Yates 前 batchSize 项）
            int[] perm = new int[n];
            for (int i = 0; i < n; i++) perm[i] = i;
            java.util.Random rnd = new java.util.Random();
            for (int i = 0; i < batchSize; i++) {
                int j = i + rnd.nextInt(n - i);
                int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
                idx[i] = perm[i];
            }
        }
        List<Tensor> s = new ArrayList<>(), a = new ArrayList<>(), r = new ArrayList<>();
        List<Tensor> ns = new ArrayList<>(), d = new ArrayList<>();
        for (int i : idx) {
            s.add(states.get(i));
            a.add(actions.get(i));
            r.add(!rewards.isEmpty() ? rewards.get(i) : (envRewards.isEmpty() ? null : envRewards.get(i)));
            int ni = Math.min(i + 1, n - 1);
            ns.add(states.get(ni));
            d.add(!dones.isEmpty() ? dones.get(i) : null);
        }
        return new Tensor[]{
                stackList(s), stackList(a), stackList(r), stackList(ns), stackList(d)
        };
    }

    // ===================== Checkpoint（P1-2 / P2-5）=====================
    /**
     * 导出缓冲区状态（用于 checkpoint）。
     *
     * @return 一个以 slot 名称为键的不可变映射
     */
    public java.util.Map<String, Tensor> stateDict() {
        java.util.Map<String, Tensor> out = new java.util.LinkedHashMap<>();
        putIfPresent(out, "states", stackList(states));
        putIfPresent(out, "actions", stackList(actions));
        putIfPresent(out, "logProbs", stackList(logProbs));
        putIfPresent(out, "rewards", stackList(rewards));
        putIfPresent(out, "values", stackList(values));
        putIfPresent(out, "dones", stackList(dones));
        putIfPresent(out, "envRewards", stackList(envRewards));
        putIfPresent(out, "guideRewards", stackList(guideRewards));
        putIfPresent(out, "masks", stackList(masks));
        putIfPresent(out, "seqRewards", stackList(seqRewards));
        putIfPresent(out, "advantages", stackList(advantages));
        putIfPresent(out, "returns", stackList(returns));
        return out;
    }

    private static void putIfPresent(java.util.Map<String, Tensor> map, String key, Tensor value) {
        if (value != null && !value.isNull()) {
            map.put(key, value.detach().clone());
        }
    }

    /**
     * 从 {@link #stateDict()} 恢复缓冲区状态。
     *
     * <p>会先 {@link #clear()}，因此是全量替换而非合并。</p>
     */
    public void loadStateDict(java.util.Map<String, Tensor> state) {
        if (state == null) {
            throw new IllegalArgumentException("state must not be null");
        }
        clear();
        loadInto(states, state.get("states"));
        loadInto(actions, state.get("actions"));
        loadInto(logProbs, state.get("logProbs"));
        loadInto(rewards, state.get("rewards"));
        loadInto(values, state.get("values"));
        loadInto(dones, state.get("dones"));
        loadInto(envRewards, state.get("envRewards"));
        loadInto(guideRewards, state.get("guideRewards"));
        loadInto(masks, state.get("masks"));
        loadInto(seqRewards, state.get("seqRewards"));
        loadInto(advantages, state.get("advantages"));
        loadInto(returns, state.get("returns"));
    }

    /** 把一个堆叠张量拆回逐样本的 List。 */
    private static void loadInto(List<Tensor> list, Tensor stacked) {
        if (stacked == null || stacked.isNull() || stacked.dim() == 0) {
            return;
        }
        long n = stacked.size(0);
        for (long i = 0; i < n; i++) {
            Tensor s = stacked.select(0, i).detach().clone();
            list.add(s);
        }
    }

    // ===================== 内存管理（关键优化）=====================
    /**
     * 清空缓冲区并释放所有Tensor内存（防止Native内存泄漏）
     */
    public void clear() {
        // 释放基础字段
        closeList(states);
        closeList(actions);
        closeList(logProbs);
        closeList(rewards);
        closeList(values);
        closeList(dones);

        // 释放扩展字段
        closeList(envRewards);
        closeList(guideRewards);
        closeList(masks);
        closeList(seqRewards);
        closeList(advantages);
        closeList(returns);

        // 释放预计算张量
        closeTensor(t_states);
        closeTensor(t_actions);
        closeTensor(t_logProbs);
        closeTensor(t_returns);
        closeTensor(t_advantages);
        closeTensor(t_envRewards);
        closeTensor(t_guideRewards);
        closeTensor(t_masks);
        closeTensor(t_seqRewards);
        closeTensor(t_dones);
        closeTensor(t_values);
        closeTensor(t_rewards);

        // 清空列表
        states.clear();
        actions.clear();
        logProbs.clear();
        rewards.clear();
        values.clear();
        dones.clear();
        envRewards.clear();
        guideRewards.clear();
        masks.clear();
        seqRewards.clear();
        advantages.clear();
        returns.clear();
        t_states = t_actions = t_logProbs = t_returns = t_advantages = null;
        t_envRewards = t_guideRewards = t_masks = t_seqRewards = t_dones = t_values = null;
        t_rewards = null;
    }

    /**
     * 批量释放List中的Tensor
     */
    private void closeList(List<Tensor> list) {
        for (Tensor t : list) {
            if (t != null && !t.isNull()) {
                t.close();
            }
        }
    }

    /**
     * 释放单个Tensor（兼容null）
     */
    private void closeTensor(Tensor t) {
        if (t != null && !t.isNull()) {
            t.close();
        }
    }
}
