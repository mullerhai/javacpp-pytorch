/*
 * Ported from torch-rechub-scala: torchrec/models/knowledge_tracing/layers/Memory.scala
 *
 * Key-Value Memory for DKVMN and DeepIRT.
 */
package org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.DeviceSupport;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class KeyValueMemory extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int numSlots;
    private final int keyDim;
    private final int valueDim;
    /** Key memory (numSlots, keyDim) — learnable slot prototypes. */
    private final Tensor keyMemory;
    /**
     * Initial value memory (numSlots, valueDim).
     *
     * <p><b>为什么改成 buffer 而不是 parameter</b>（修复说明）：
     * 早期版本用 {@code register_parameter("value_memory_init", ...)} 注册。
     * 但 value memory 的<b>初值</b>只是序列开始时的初始状态，
     * 真正的 value memory 是随交互逐步写出的<b>动态状态</b>
     * （每步由 erase-and-add gate 更新），它<b>不是</b>一个可学习的全局参数。
     * 注册成 parameter 会有两个副作用：</p>
     * <ol>
     *   <li>优化器会把它加进 weight decay / momentum 状态，占用无意义的显存与状态；</li>
     *   <li>更重要的是<b>语义错误</b>——它让"初值"看起来像一个随梯度更新的原型，
     *       而实际上 DKVMN 的 value memory 初值固定为零（学生初始什么都不会），
     *       真正可学习的是 {@code keyMemory} 与各 gate 的线性层。</li>
     * </ol>
     * <p>改为 {@code register_buffer} 后，它仍然会随 {@code .to(device)} 迁移、
     * 会被 {@code state_dict()} 存取，但不参与梯度更新——这才是正确语义。</p>
     */
    private final Tensor valueMemoryInit;

    public KeyValueMemory(int numSlots, int keyDim, int valueDim) {
        this(numSlots, keyDim, valueDim, DeviceSupport.backend());
    }

    public KeyValueMemory(int numSlots, int keyDim, int valueDim, String device) {
        super("KeyValueMemory");
        this.numSlots = numSlots;
        this.keyDim = keyDim;
        this.valueDim = valueDim;

        // Key memory matrix: (numSlots, keyDim)
        Tensor km = torch.randn(
                new long[]{numSlots, keyDim},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)))
                .mul(new Scalar((float) Math.sqrt(1.0 / keyDim)));
        this.keyMemory = km;
        register_parameter("key_memory", keyMemory);

        // Value memory init: (numSlots, valueDim) — buffer, not parameter (see field doc).
        Tensor vm = torch.zeros(
                new long[]{numSlots, valueDim},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        this.valueMemoryInit = vm;
        register_buffer("value_memory_init", valueMemoryInit);

        if (!"cpu".equals(device)) {
            Device dev = new Device(device);
            this.to(dev, false);
        }
    
        ConstructorArgs.record(this, "numSlots", numSlots, "keyDim", keyDim, "valueDim", valueDim, "device", device);
    }

    /**
     * Compute attention weights over memory slots.
     *
     * @param key (batch, seq, keyDim)
     * @return Attention weights (batch, seq, numSlots)
     */
    public Tensor computeAttention(Tensor key) {
        Tensor kmT = keyMemory.view(1L, 1L, (long) numSlots, (long) keyDim);
        Tensor key4d = key.unsqueeze(2); // (batch, seq, 1, keyDim)
        // (batch, seq, numSlots)
        Tensor scores = torch.matmul(key4d, kmT.transpose(2, 3)).squeeze(3);
        return scores.softmax(2);
    }

    /**
     * Read from memory using attention weights.
     *
     * @param contentKey content key (batch, seq, keyDim) — unused in formula, kept for API parity
     * @param attn       (batch, seq, numSlots)
     * @param valueMem   (batch, numSlots, valueDim)
     * @return (batch, seq, valueDim)
     */
    public Tensor read(Tensor contentKey, Tensor attn, Tensor valueMem) {
        // (batch, seq, numSlots) -> (batch, seq, numSlots, 1)
        Tensor attnEx = attn.unsqueeze(3);
        // (batch, 1, numSlots, valueDim) * (batch, seq, numSlots, 1) -> (batch, seq, numSlots, valueDim)
        Tensor memEx = valueMem.unsqueeze(1);
        return memEx.mul(attnEx).sum(2); // (batch, seq, valueDim)
    }

    /**
     * Write to memory using attention weights.
     *
     * <p><b>修复说明（关键）</b>：早期版本写成</p>
     * <pre>
     *   Tensor attnMean = attn.mean(1)...            // 把整个时间维平均掉
     *   Tensor erased  = currentMem.mul(...)         // 只算了一个"整段序列的平均写入"
     *   return erased.add(addValue);
     * </pre>
     * 这有两个致命问题：</p>
     * <ol>
     *   <li><b>丢失时间维</b>：{@code attn.mean(1)} 把 (batch, seq, numSlots)
     *       在时间维上压成了 (batch, numSlots)，于是"每个时刻的写入"被压成
     *       "整段序列的平均写入"。DKVMN 的价值恰恰在于<b>逐步</b>更新学生状态：
     *       记忆是随交互序列<b>逐步遗忘 + 逐步写入</b>的。
     *       平均之后，模型退化成"整段序列一次性写入"，完全失去了时序性。</li>
     *   <li><b>形状不匹配</b>：{@code currentMem} 是 (batch, numSlots, valueDim)，
     *       而正确的时间步写法需要 (batch, seq, numSlots, valueDim)。</li>
     * </ol>
     *
     * <p><b>正确语义（DKVMN 论文的 erase-and-add 公式）</b>：对时间步 t，</p>
     * <pre>
     *   e_t      = sigmoid(W_e · k_t)                    ∈ R^{numSlots}
     *   a_t      = tanh(W_a · k_t)                       ∈ R^{numSlots}
     *   M_t      = M_{t-1} ⊙ (1 - e_t ⊙ α_t) + a_t ⊙ v_t
     * </pre>
     * 其中 α_t 是注意力权重（batch, numSlots），v_t 是本步写入的内容。
     * 逐时间步更新时，<b>每个时刻用自己的 α_t、e_t、v_t</b>，
     * 不对时间维做平均。
     *
     * @param contentValue (batch, seq, valueDim) 本步写入的内容
     * @param attn         (batch, seq, numSlots) 每个时刻的注意力权重
     * @param currentMem   (batch, numSlots, valueDim) 上一时刻的记忆
     * @param eraseVector  (batch, seq, valueDim) 擦除向量
     * @return updated value memory (batch, numSlots, valueDim)
     */
    public Tensor write(Tensor contentValue, Tensor attn, Tensor currentMem, Tensor eraseVector) {
        // 逐时间步处理：把 seq 维搬到前面，用 Python 侧循环做逐步更新，
        // 保证每一步用自己的 attn / erase / content（不丢时间维）。
        int batchSize = (int) attn.size(0);
        int seqLen = (int) attn.size(1);

        Tensor mem = currentMem; // (batch, numSlots, valueDim)
        for (int t = 0; t < seqLen; t++) {
            // 本步的注意力权重 (batch, numSlots)
            Tensor attnT = attn.select(1, t);
            // 本步的写入内容 (batch, valueDim)
            Tensor valueT = contentValue.select(1, t);
            // 本步的擦除向量 (batch, valueDim) -> 压缩为 (batch, 1, valueDim)
            Tensor eraseT = eraseVector.select(1, t).unsqueeze(1);

            // erase gate: (batch, numSlots, 1)
            Tensor eraseGate = torch.sigmoid(eraseT).mul(attnT.unsqueeze(2));
            // 擦除：M ← M ⊙ (1 - e_t ⊙ α_t)
            Tensor erased = mem.mul(eraseGate.neg().add(new Scalar(1.0)));

            // add gate / content: (batch, numSlots, valueDim)
            Tensor addTerm = attnT.unsqueeze(2).mul(valueT.unsqueeze(1));

            mem = erased.add(addTerm);
        }
        return mem;
    }

    public Tensor getInitialMemory() {
        return valueMemoryInit;
    }

    public Tensor getKeyMemory() {
        return keyMemory;
    }
}
