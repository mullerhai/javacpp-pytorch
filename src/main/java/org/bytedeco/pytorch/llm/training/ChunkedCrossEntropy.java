package org.bytedeco.pytorch.llm.training;

import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.AutoGradMode;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.TensorOptional;

/**
 * <b>分块交叉熵</b> —— 在大词表上省显存的关键。
 *
 * <p><b>为什么需要</b></p>
 *
 * <p>大模型的词表可能是 <b>200058</b>。一次前向的 logits 是 {@code [B, S, 200058]}：</p>
 * <pre>
 *   B=1, S=128, V=200058, fp32  =&gt;  128 × 200058 × 4 B ≈ 102 MB
 * </pre>
 *
 * <p>而 {@code cross_entropy} 会<b>再</b>造一个 {@code [N, V]} 的 fp32 副本（做 softmax）
 * —— 又是 102MB。反向传播时这些中间结果<b>全部保留</b>（要算梯度）。
 * 在 8GB 显存的笔记本 GPU 上，这一项就足以 OOM。</p>
 *
 * <p><b>怎么省</b></p>
 *
 * <p><b>逐块计算 loss，块内的 logits 用完就扔</b>：</p>
 * <pre>
 *   for chunk in chunks(logits):
 *     loss += cross_entropy(chunk)   // 块内 fp32 副本立刻释放
 * </pre>
 *
 * <p><b>但有一个坑</b>：PyTorch 的自动微分<b>不会</b>释放中间张量 ——
 * 图里会一直保留，所以「用完就扔」在<b>前向</b>成立，<b>反向</b>依然会 OOM。</p>
 *
 * <p><b>所以本实现分两段</b>：</p>
 * <ul>
 *   <li><b>训练</b>（需要梯度）：{@link #forwardWithGrad} —— 分块前向 + 逐块 {@code backward}，
 *       反向时 PyTorch <b>立刻释放</b>这块的中间激活。
 *       峰值显存 = <b>一块</b>的 fp32 logits，而不是全部。</li>
 *   <li><b>推理 / 评估</b>（不需要梯度）：{@link #eval} —— 不建图，前向阶段只保留一块。</li>
 * </ul>
 */
public final class ChunkedCrossEntropy {

    private ChunkedCrossEntropy() { }

    /** 默认块大小（行数）。 */
    public static final int DEFAULT_CHUNK_SIZE = 4096;

    /** 忽略的标签值。 */
    public static final long IGNORE_INDEX = -100L;

    /**
     * {@code at::Reduction::Sum} 的整数值（{@code None=0, Mean=1, Sum=2}）。
     *
     * <p>libtorch 的 {@code cross_entropy_loss} 的 {@code reduction} 参数是
     * {@code int64_t}，不是枚举对象。</p>
     */
    public static final long REDUCTION_SUM = 2L;

    /**
     * <b>无梯度的分块交叉熵</b>（推理 / 评估用）。
     *
     * <p>不建图，前向阶段只保留一块的 fp32 副本。</p>
     *
     * @param logits    {@code [N, V]}（任意 dtype）。
     * @param targets   {@code [N]}（int64）。
     * @param chunkSize 每块的行数。
     * @return 平均 loss（对所有非 {@code -100} 的位置求平均），形状 {@code [1]}。
     */
    public static Tensor eval(Tensor logits, Tensor targets, int chunkSize) {
        long n = logits.size(0);
        long v = logits.size(1);
        double totalLoss = 0.0;
        long totalCount = 0L;

        Tensor logitFlat = logits.reshape(n, v);
        Tensor targetFlat = targets.reshape(-1);

        long start = 0L;
        while (start < n) {
            long end = Math.min(start + chunkSize, n);
            long rows = end - start;
            Tensor lg = logitFlat.narrow(0, start, rows);
            Tensor tg = targetFlat.narrow(0, start, rows);

            // no_grad —— 不建图，前向零额外显存
            Tensor ce;
            try (AutoGradMode gradMode = new AutoGradMode(false)) {
                ce = torch.cross_entropy_loss(lg.to(ScalarType.Float), tg,
                        new TensorOptional(),
                        REDUCTION_SUM,
                        IGNORE_INDEX,
                        0.0);
            }
            totalLoss += ce.item_double();
            long valid = countValid(tg);
            totalCount += valid;

            ce.close();
            lg.close();
            tg.close();

            start = end;
        }
        logitFlat.close();
        targetFlat.close();

        if (totalCount == 0L) {
            return torch.zeros(new long[]{1L});
        }
        return torch.tensor(new double[]{totalLoss / totalCount});
    }

    /** 无梯度的分块交叉熵（默认块大小）。 */
    public static Tensor eval(Tensor logits, Tensor targets) {
        return eval(logits, targets, DEFAULT_CHUNK_SIZE);
    }

    /**
     * <b>带梯度的分块交叉熵</b>（训练用）。
     *
     * <p><b>关键技巧：不需要 {@code torch.utils.checkpoint}</b></p>
     *
     * <p>PyTorch 的 autograd 在<b>前向时</b>就把中间激活存进图里。
     * 但我们不需要保留下来的大块 —— 只需要<b>每块的 loss 标量</b>。</p>
     *
     * <p>所以做法是：<b>分块前向 + 逐块 backward</b>：</p>
     * <ol>
     *   <li>前向时逐块算 loss；</li>
     *   <li>反向时对每块的 loss 调 {@code backward}，
     *       PyTorch 会<b>立刻释放</b>这块的中间激活。</li>
     * </ol>
     *
     * <p>峰值显存 = <b>一块</b>的 fp32 logits，而不是全部。</p>
     *
     * <p><b>注意</b>：这个方法<b>必须</b>在 {@code loss.backward()} 之前调用，
     * 而且它<b>自己</b>完成反向 —— 所以外层不能再对返回值调 {@code backward}。</p>
     *
     * @param logits    {@code [N, V]}（带图）。
     * @param targets   {@code [N]}（int64）。
     * @param chunkSize 每块的行数。
     * @return 标量 loss（<b>已 detach</b>，仅用于日志）。
     */
    public static Tensor forwardWithGrad(Tensor logits, Tensor targets, int chunkSize) {
        long n = logits.size(0);
        long v = logits.size(1);
        Tensor logitFlat = logits.reshape(n, v);
        Tensor targetFlat = targets.reshape(-1);

        long totalValid = countValid(targetFlat);
        long start = 0L;
        double lossAccum = 0.0;

        while (start < n) {
            long end = Math.min(start + chunkSize, n);
            long rows = end - start;
            Tensor lg = logitFlat.narrow(0, start, rows);
            Tensor tg = targetFlat.narrow(0, start, rows);

            Tensor blockLoss = torch.cross_entropy_loss(lg.to(ScalarType.Float), tg,
                    new TensorOptional(),
                    REDUCTION_SUM,
                    IGNORE_INDEX,
                    0.0);

            // 反向这块：图里保留中间激活，但立刻被释放
            blockLoss.backward();
            lossAccum += blockLoss.item_double();

            blockLoss.close();
            lg.close();
            tg.close();
            start = end;
        }
        logitFlat.close();
        targetFlat.close();

        double avg = (totalValid == 0L) ? 0.0 : lossAccum / totalValid;
        return torch.tensor(new double[]{avg});
    }

    /** 带梯度的分块交叉熵（默认块大小）。 */
    public static Tensor forwardWithGrad(Tensor logits, Tensor targets) {
        return forwardWithGrad(logits, targets, DEFAULT_CHUNK_SIZE);
    }

    /**
     * 统计 {@code [N]} 里<b>有效</b>（非 {@code -100}）的标签个数。
     *
     * @param targets {@code [N]} 的 int64 标签。
     * @return 有效标签数。
     */
    public static long countValid(Tensor targets) {
        Tensor ne = targets.ne(new Scalar((double) IGNORE_INDEX));
        Tensor asLong = ne.to(ScalarType.Long);
        Tensor sum = torch.sum(asLong);
        long v = sum.item_long();
        sum.close();
        asLong.close();
        ne.close();
        return v;
    }

    /**
     * 估算分块交叉熵的<b>峰值显存</b>（字节）。
     *
     * <p>用于训练前预检 —— 判断 batch size × 词表 是否会 OOM。</p>
     *
     * @param n         行数（batch × seq）。
     * @param v         词表大小。
     * @param chunkSize 每块的行数。
     * @return 峰值显存字节数（fp32 logits + softmax 副本）。
     */
    public static long estimatePeakBytes(long n, long v, int chunkSize) {
        long rows = Math.min(n, chunkSize);
        // fp32 logits + fp32 softmax 副本
        return rows * v * 4L * 2L;
    }
}
