package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.jit.*;

import java.util.List;

/**
 * AOTI 原生算子的 <b>重载选择</b>。
 *
 * <p>问题：ATen 里 {@code aten::mul} 有两个重载：
 * <pre>
 *   aten::mul(Tensor self, Tensor other) -&gt; Tensor
 *   aten::mul(Tensor self, Scalar other) -&gt; Tensor
 * </pre>
 * 而 AOTI 的 C ABI 把它们拆成两个不同名字的函数：
 * <pre>
 *   aoti_torch_mps_mul_Tensor(AtenTensorHandle self, AtenTensorHandle other, AtenTensorHandle* ret0)
 *   aoti_torch_mps_mul_Scalar (AtenTensorHandle self, double other,             AtenTensorHandle* ret0)
 * </pre>
 *
 * <p>如果照着 {@code aten::mul} 硬编码成 {@code mul_Tensor}，遇到「张量乘标量」
 * 的节点就会生成参数个数不对的 C++，clang 报
 * {@code no matching function for call to 'aoti_torch_mps_mul_Tensor'}。
 *
 * <p>本类根据 IR 里实际的操作数类型，挑选正确的 AOTI 后缀。
 */
final class AotiOverload {

    private AotiOverload() { }

    /**
     * 为一个 aten 节点挑选合适的 AOTI 后缀。
     *
     * @param kind      归一化后的 aten kind，例如 {@code aten::mul}
     * @param template_ 原始模板（可能为 null）
     * @param inputs    节点的实际输入
     * @return 选中的后缀；无法确定时返回 null（调用方走 dispatcher 兜底）
     */
    static String resolve(String kind, InductorOpTable.Template template_,
                          List<InductorIr.Value> inputs) {
        if (template_ == null || template_.aotiSuffix == null) {
            return null;
        }
        String suffix = template_.aotiSuffix;

        // 只有「二元算子」才需要看操作数类型。
        switch (kind) {
            case "aten::add":
            case "aten::sub":
            case "aten::mul":
            case "aten::div":
            case "aten::add_":
            case "aten::sub_":
            case "aten::mul_":
            case "aten::div_":
                break;
            default:
                return suffix;
        }

        // Tensor ∘ Tensor 还是 Tensor ∘ Scalar？
        // 第 2 个操作数是标量 -> 用 Scalar 变体。
        if (inputs.size() >= 2 && !inputs.get(1).isTensor()) {
            String scalarSuffix = suffix.replace("_Tensor", "_Scalar");
            if (!scalarSuffix.equals(suffix)) {
                return scalarSuffix;
            }
        }
        return suffix;
    }
}
