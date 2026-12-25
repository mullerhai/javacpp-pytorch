package org.bytedeco.pytorch.llm.serving;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

import java.util.Map;

/**
 * 推理前的模型「止血」工具。
 *
 * <p><b>为什么必须把 requires_grad 关掉（8GB 卡爆显存的关键之一）</b></p>
 *
 * <p><b>实测数据</b></p>
 * <pre>
 *   MiniMind2 只有 117MB 权重（hidden=768, 16 层），
 *   但压测时显存从 554MB 一路涨到 7622MB（8GB 卡满），
 *   每次 prefill 前向固定涨 32MB。
 * </pre>
 *
 * <p><b>原因</b></p>
 *
 * <p>checkpoint 里的权重加载后 {@code requires_grad=True}。
 * 只要<b>任何一个</b>输入/参数 {@code requires_grad=True}，autograd 就<b>建图</b> ——
 * 图里会持有每一层的<b>激活值</b>（MLP 中间态 {@code [1, S, 2048]}、注意力权重等）。</p>
 *
 * <p>16 层 × 每层约 2MB = <b>32MB/次前向</b>，与实测完全吻合。
 * 图一直不释放（图挂在 {@code out} 上），于是显存<b>只增不减</b>。</p>
 *
 * <p><b>解法</b></p>
 *
 * <p>推理本来就<b>不需要梯度</b> —— 把所有参数的 {@code requires_grad} 设成 {@code false}，
 * autograd 就<b>不建图</b>，激活值用完就释放。顺带还<b>省时间</b>：不用建图、反向节点。</p>
 */
public final class InferencePrep {

    private InferencePrep() { }

    /**
     * <b>推理前把所有参数的 {@code requires_grad} 关掉</b>。
     *
     * @param model 模型。
     */
    public static void freezeForInference(Module model) {
        if (model == null || model.isNull()) return;
        try {
            for (Tensor p : collectParameters(model)) {
                setRequiresGrad(p, false);
            }
        } catch (Throwable ignored) {
            // 拿不到参数就跳过 —— 推理仍能跑，只是显存回收慢一些
        }
    }

    /**
     * 递归收集模型的所有参数。
     *
     * <p>用 {@code Module.parameters(recurse=true)} —— 它返回所有子模块的参数，
     * 正是推理期要冻结的那批。</p>
     *
     * @param module 模型。
     * @return 参数张量列表。
     */
    public static java.util.List<Tensor> collectParameters(Module module) {
        java.util.List<Tensor> out = new java.util.ArrayList<>();
        if (module == null || module.isNull()) return out;
        try {
            org.bytedeco.pytorch.TensorVector params = module.parameters(true);
            if (params != null) {
                for (int i = 0; i < params.size(); i++) {
                    Tensor t = params.get(i);
                    if (t != null && !t.isNull()) out.add(t);
                }
            }
        } catch (Throwable ignored) { }
        return out;
    }

    /**
     * 设置张量的 {@code requires_grad}。
     *
     * <p>libtorch 的 {@code Tensor.requires_grad_(bool)} 在 JavaCPP 里的绑定是
     * {@code requires_grad_()}，这里包一层异常保护。</p>
     */
    public static void setRequiresGrad(Tensor t, boolean requiresGrad) {
        if (t == null || t.isNull()) return;
        try {
            t.requires_grad_(requiresGrad);
        } catch (Throwable ignored) { }
    }

    /**
     * 统计模型里 {@code requires_grad=True} 的参数个数。
     *
     * <p>用于验证 {@link #freezeForInference} 是否生效。</p>
     */
    public static int countTrainable(Module model) {
        int n = 0;
        try {
            for (Tensor p : collectParameters(model)) {
                if (p != null && !p.isNull() && p.requires_grad()) n++;
            }
        } catch (Throwable ignored) { }
        return n;
    }
}
