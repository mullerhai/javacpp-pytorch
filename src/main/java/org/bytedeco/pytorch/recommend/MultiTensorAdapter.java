package org.bytedeco.pytorch.recommend;

import org.bytedeco.pytorch.export.ConstructorArgs;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;

/**
 * 把「多个张量参数」的 forward 包装成「单张量输入」的模型。
 *
 * <h2>为什么需要它</h2>
 *
 * <p>有些推荐模型的知识追踪（DKT / AKT / SAKT）、新闻推荐（NRMS）等，
 * forward 签名是 {@code forward(Tensor a, Tensor b)} 这种多张量形式。
 * 而 ONNX 导出 / TorchScript trace 的 {@link ModuleForwardBridge} 回调
 * 只能带<b>一个</b>张量（底层回调类型是
 * {@code std::function<at::Tensor(Module&, Tensor&>)}），
 * 所以直接 trace 这些模型会抛
 * {@code "Module::forward_tensor(input) is not implemented for XXX"}。</p>
 *
 * <p>本适配器把所有输入张量沿「第 0 维以外的所有维」展平后拼接成一个
 * 二维张量 {@code [batch, totalWidth]}，forward 时再按同样的布局切回去，
 * 调用被包装模型原本的多参数 forward：</p>
 *
 * <pre>
 *   输入： input  形状 [batch, total]
 *   内部：  切分 → 每个输入还原成原始形状
 *          → 调用被包装模型的 forward(a, b, ...)
 * </pre>
 *
 * <p>被包装的模型会被注册成子模块（名字 {@code inner}），
 * 因此它的参数会随导出一起保存。</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class MultiTensorAdapter extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final Module inner;
    /** 每个输入张量的原始形状（不含 batch 维）。 */
    private final List<long[]> shapes = new ArrayList<>();
    /** 每个输入张量展平后的宽度。 */
    private final List<Integer> widths = new ArrayList<>();
    /**
     * 每个输入张量<b>原始</b>的 dtype。
     *
     * <p>{@link #flatten} 会把所有输入统一转成 float32（因为 {@code torch.cat}
     * 会做类型提升），回读时必须按这里的记录还原回去 ——
     * 整型索引（词表 id / 动作 id）必须是 Long，
     * 否则 {@code nn.Embedding} 会拒绝 float 输入。</p>
     */
    private final List<ScalarType> dtypes = new ArrayList<>();
    private int totalWidth;

    /**
     * 自定义的「多参数调用器」。
     *
     * <p>默认（{@code null}）走反射：按参数个数匹配被包装模型的
     * {@code forward(Tensor...)}。但有些模型的前向<b>不是</b>
     * {@code forward(Tensor...)} 形态，无法靠反射匹配：</p>
     * <ul>
     *   <li>{@code forwardPair(x, y)} / {@code run(history, target, mask)}：
     *       方法名不是 forward，且返回 tuple / 数组；</li>
     *   <li>{@code forward(hidden, input, float time)}：混入标量参数；</li>
     *   <li>{@code forward(long seqLen)}：参数是 int 而非张量；</li>
     *   <li>{@code forward(x, int mask)}：同时存在 1 参与 2 参重载，
     *       反射按个数匹配会挑错。</li>
     * </ul>
     * 这类模型由用例显式提供 {@link PartInvoker}，把切分好的张量
     * 按模型自己的语义喂进去。</p>
     */
    private final PartInvoker invoker;

    /**
     * 多参数调用器：把切分好的输入张量喂给被包装模型并返回输出。
     */
    public interface PartInvoker {
        /**
         * @param inner 被包装的模型
         * @param parts 按绑定顺序切分好的输入张量
         * @return 输出张量
         */
        Tensor apply(Module inner, Tensor[] parts);
    }

    /**
     * 构造适配器（走反射调用被包装模型的 forward）。
     *
     * @param inner 被包装的模型（forward 有多个张量参数）
     * @param inputs 示例输入，用于确定每个输入的形状
     */
    public MultiTensorAdapter(Module inner, Tensor... inputs) {
        this(inner, null, inputs);
    }

    /**
     * 构造适配器（用自定义调用器调用被包装模型）。
     *
     * @param inner   被包装的模型
     * @param invoker 自定义调用器；{@code null} 表示走反射
     * @param inputs  示例输入，用于确定每个输入的形状
     */
    public MultiTensorAdapter(Module inner, PartInvoker invoker, Tensor... inputs) {
        super("MultiTensorAdapter");
        this.inner = inner;
        this.invoker = invoker;
        register_module("inner", inner);
        bindInputs(inputs);
    
        ConstructorArgs.record(this, "inner", inner, "invoker", invoker, "inputs", inputs);
}

    /**
     * 绑定输入，确定各输入的形状与展平宽度。
     *
     * @param inputs 示例输入
     */
    public void bindInputs(Tensor... inputs) {
        shapes.clear();
        widths.clear();
        dtypes.clear();
        totalWidth = 0;
        for (Tensor t : inputs) {
            if (t == null || t.isNull()) continue;
            int nd = (int) t.dim();
            long[] shape = new long[nd];
            for (int i = 0; i < nd; i++) {
                shape[i] = t.size(i);
            }
            shapes.add(shape);
            dtypes.add(t.scalar_type());
            // 第 0 维是 batch，其余维乘起来就是这个输入的宽度。
            long w = 1L;
            for (int i = 1; i < shape.length; i++) w *= shape[i];
            widths.add((int) w);
            totalWidth += (int) w;
        }
    }

    /** 展平后的总宽度。 */
    public int totalWidth() { return totalWidth; }

    /**
     * 把多个输入张量拼接成一个 {@code [batch, totalWidth]} 张量。
     *
     * @param inputs 输入张量
     * @return 拼接后的张量
     */
    public Tensor flatten(Tensor... inputs) {
        List<Tensor> cols = new ArrayList<>();
        int k = 0;
        for (Tensor t : inputs) {
            if (t == null || t.isNull()) continue;
            long[] shape = shapes.get(k);
            long batch = t.size(0);
            long rest = 1L;
            for (int i = 1; i < shape.length; i++) rest *= shape[i];
            // **所有输入统一转成 float32**。
            //
            // 原因：多个输入会被 `torch.cat` 拼成一个张量，而 cat 会做
            // **类型提升**（int64 + float32 -> float32）。如果保留 int64，
            // 拼出来的张量里整数索引就变成了浮点数，回读时喂给
            // `nn.Embedding` 会报
            //   "Expected tensor for argument #1 'indices' to have one of the
            //    following scalar types: Long, Int; but got CPUFloatType"
            //
            // 索引值都是小整数（词表 id / 动作 id），float32 能精确表示
            // 小于 2^24 的整数，因此转成 float 不会丢精度；
            // 回读时（unflatten）再转回 Long 即可。
            cols.add(t.reshape(new long[]{batch, rest}).contiguous()
                    .toType(org.bytedeco.pytorch.global.torch.ScalarType.Float));
            k++;
        }
        if (cols.isEmpty()) {
            throw new IllegalArgumentException("MultiTensorAdapter: 没有可用的输入张量");
        }
        TensorVector vec = new TensorVector();
        for (Tensor c : cols) vec.push_back(c);
        return torch.cat(vec, 1L);
    }

    /**
     * 把展平张量切回各个输入。
     *
     * @param flat 形状 [batch, totalWidth] 的张量
     * @return 各输入张量（形状与绑定时一致，dtype 也与绑定时一致）
     */
    public Tensor[] unflatten(Tensor flat) {
        Tensor[] out = new Tensor[shapes.size()];
        int offset = 0;
        for (int i = 0; i < shapes.size(); i++) {
            long[] shape = shapes.get(i);
            int width = widths.get(i);
            Tensor slice = flat.narrow(1L, offset, width).contiguous();
            long[] full = new long[shape.length];
            System.arraycopy(shape, 0, full, 0, shape.length);
            // 还原成绑定时的 dtype（flatten 时统一成了 float32）。
            // 整型输入（词表 id / 动作 id）必须还原成 Long，
            // 否则喂给 nn.Embedding 会报 "expected ... Long, Int;
            // but got CPUFloatType"。
            Tensor piece = slice.reshape(full);
            ScalarType dt = dtypes.get(i);
            if (dt != null && !piece.dtype().equals(dt)) {
                piece = piece.toType(dt);
            }
            out[i] = piece;
            offset += width;
        }
        return out;
    }

    /**
     * 单张量前向：切片 → 还原各个输入 → 调用被包装模型的多参数 forward。
     *
     * @param input 形状 [batch, totalWidth]
     * @return 被包装模型的输出
     */
    @Override
    public Tensor forward(Tensor input) {
        Tensor[] parts = unflatten(input);
        return callInner(parts);
    }

    /**
     * 调用被包装模型的多参数 forward。
     *
     * <p>优先用反射直接调 Java 子类的 {@code forward(Tensor...)}；
     * 找不到就退回 {@link ModuleAsHelper} 之外的分发方式。</p>
     */
    private Tensor callInner(Tensor[] parts) {
        // 自定义调用器优先：处理 forwardPair / run / 含标量参数等
        // 无法用「参数个数匹配 forward」覆盖的形态。
        if (invoker != null) {
            return invoker.apply(inner, parts);
        }
        Method best = null;
        for (Method m : inner.getClass().getMethods()) {
            if (!m.getName().equals("forward")) continue;
            if (m.getDeclaringClass() == Module.class) continue;
            if (m.getParameterCount() != parts.length) continue;
            boolean allTensor = true;
            for (Class<?> p : m.getParameterTypes()) {
                if (!Tensor.class.isAssignableFrom(p)) { allTensor = false; break; }
            }
            if (allTensor) { best = m; break; }
        }
        if (best == null) {
            throw new IllegalStateException(
                    "MultiTensorAdapter: 无法找到 " + inner.getClass().getSimpleName()
                    + " 的 " + parts.length + " 参数 forward");
        }
        try {
            best.setAccessible(true);
            Object r = best.invoke(inner, (Object[]) parts);
            return (Tensor) r;
        } catch (java.lang.reflect.InvocationTargetException e) {
            Throwable cause = e.getCause();
            if (cause instanceof RuntimeException) throw (RuntimeException) cause;
            if (cause instanceof Error) throw (Error) cause;
            throw new IllegalStateException("MultiTensorAdapter: forward 调用失败", cause);
        } catch (IllegalAccessException e) {
            throw new IllegalStateException("MultiTensorAdapter: forward 不可访问", e);
        }
    }
}
