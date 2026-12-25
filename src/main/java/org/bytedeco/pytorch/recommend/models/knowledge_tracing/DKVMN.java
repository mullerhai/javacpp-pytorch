/*
 * Ported from torch-rechub-scala: torchrec/models/knowledge_tracing/DKVMN.scala
 *
 * DKVMN: Dynamic Key-Value Memory Networks (Zhang et al., 2017).
 * Key memory (static concepts) + value memory (dynamic student state) with erase-and-add write.
 */
package org.bytedeco.pytorch.recommend.models.knowledge_tracing;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.DropoutImpl;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.EmbeddingOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;

import java.util.ArrayList;
import java.util.List;
import org.bytedeco.pytorch.recommend.TorchOps;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class DKVMN extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final long numConcepts;
    private final int memDim;
    private final int memSize;
    private final EmbeddingImpl kEmb;
    private final EmbeddingImpl vEmb;
    private final Tensor mkInit;
    private final Tensor mvInit;
    private final LinearImpl eLayer;
    private final LinearImpl aLayer;
    private final LinearImpl fLayer;
    private final LinearImpl pLayer;
    private final DropoutImpl dropoutLayer;

    public DKVMN(long numConcepts, long numQuestions) {
        this(numConcepts, numQuestions, 64, 20, 0.2f, DeviceSupport.backend());
    }

    public DKVMN(
            long numConcepts,
            long numQuestions,
            int memDim,
            int memSize,
            float dropout,
            String device) {
        super("DKVMN");
        this.numConcepts = numConcepts;
        this.memDim = memDim;
        this.memSize = memSize;

        this.kEmb = new EmbeddingImpl(new EmbeddingOptions(numConcepts + 1, memDim));
        register_module("k_emb", kEmb);

        this.vEmb = new EmbeddingImpl(new EmbeddingOptions(numConcepts * 2 + 1, memDim));
        register_module("v_emb", vEmb);

        Tensor mk = torch.randn(
                new long[]{memSize, memDim},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)))
                .mul(new Scalar((float) Math.sqrt(1.0 / memDim)));
        this.mkInit = mk;
        register_parameter("mk", mkInit);

        Tensor mv = torch.zeros(
                new long[]{memSize, memDim},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        this.mvInit = mv;
        register_parameter("mv", mvInit);

        this.eLayer = new LinearImpl(memDim, 1);
        register_module("e_layer", eLayer);
        this.aLayer = new LinearImpl(memDim, 1);
        register_module("a_layer", aLayer);
        this.fLayer = new LinearImpl(memDim * 2L, memDim);
        register_module("f_layer", fLayer);
        this.pLayer = new LinearImpl(memDim, 1);
        register_module("p_layer", pLayer);
        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        if (!"cpu".equals(device)) {
            Device dev = new Device(device);
            this.to(dev, false);
        }
    
        ConstructorArgs.record(this, "numConcepts", numConcepts, "numQuestions", numQuestions, "memDim", memDim, "memSize", memSize, "dropout", dropout, "device", device);
}

    /**
     * @param conceptIds (batch, seqLen)
     * @param responses  (batch, seqLen) 0/1
     * @return predictions (batch, seqLen)
     */
    public Tensor forward(Tensor conceptIds, Tensor responses) {
        int batchSize = (int) conceptIds.size(0);
        int seqLen = (int) conceptIds.size(1);

        Tensor conceptIdsLong = conceptIds.toType(ScalarType.Long);
        Tensor responsesLong = responses.toType(ScalarType.Long);

        Tensor kIdsClamped = conceptIdsLong.clamp(
                new ScalarOptional(new Scalar(0L)),
                new ScalarOptional(new Scalar((long) numConcepts)))
                .toType(ScalarType.Long);
        Tensor k = kEmb.forward(kIdsClamped);

        Tensor interactionIdsRaw = conceptIdsLong.add(TorchOps.mulInt(responsesLong, numConcepts));
        Tensor interactionIds = interactionIdsRaw.clamp(
                new ScalarOptional(new Scalar(0L)),
                new ScalarOptional(new Scalar((long) (numConcepts * 2))))
                .toType(ScalarType.Long);
        Tensor v = vEmb.forward(interactionIds);

        Tensor prevMv = mvInit.clone()
                .view(1L, (long) memSize, (long) memDim)
                .expand(batchSize, -1L, -1L)
                .clone();

        List<Tensor> preds = new ArrayList<>();
        for (int t = 0; t < seqLen; t++) {
            Tensor kt = k.select(1, t);
            Tensor vt = v.select(1, t);

            // ★ 修复：Key Memory 梯度断裂 ★
            // 早期版本在展开 mkInit 后调用了 .detach()，这会把计算图从
            // "slot 原型 mk" 上彻底切断 —— mk 虽然用 register_parameter 注册
            // （出现在 named_parameters / state_dict / 优化器参数组里），
            // 但它的 .grad 永远是 null，**永远学不到任何东西**。
            //
            // DKVMN 的核心机制就是"用 query 与一组可学习的 slot 原型做匹配"，
            // slot 原型学不到，整个匹配就没有可优化的语义空间。
            //
            // 正确做法：expand 本身只是视图（不复制内存），
            // 不需要 detach，也**不需要** clone —— clone 会额外复制一份内存，
            // 在 batch 较大时白白吃显存。梯度会自然回传到 mkInit。
            Tensor mkT = mkInit
                    .view(1L, (long) memSize, (long) memDim)
                    .expand(batchSize, -1L, -1L);
            Tensor scores = torch.bmm(kt.unsqueeze(1), mkT.transpose(1, 2)).squeeze(1);
            Tensor attn = scores.softmax(1);

            Tensor eraseGate = torch.sigmoid(eLayer.forward(kt)).squeeze(1);
            // (batch, numSlots)
            Tensor eraseGateEx = eraseGate.unsqueeze(1).unsqueeze(2);   // (batch, 1, 1)
            Tensor attnEx = attn.unsqueeze(2);                          // (batch, numSlots, 1)
            // 擦除：M ← M ⊙ (1 - α_t ⊙ e_t)
            //   α_t (batch, numSlots, 1) * e_t (batch, 1, 1) -> (batch, numSlots, 1)
            Tensor eraseFactor = attnEx.mul(eraseGateEx).neg().add(new Scalar(1.0));
            Tensor newMv = prevMv.mul(eraseFactor);

            // ★ 修复：写入内容必须包含 v_t（交互内容）★
            // 早期版本写的是 attnEx.mul(addGateEx)，
            // 也就是只按 gate 的强度把 slot 往 0 附近拉，
            // **完全丢掉了 v_t（概念+作答的交互 embedding）的内容信息**。
            // 这样 value memory 退化成"每个 slot 的遗忘程度"，
            // 无法承载"学生掌握了什么"的信息，DKVMN 的表达力大打折扣
            // （ vt 变量甚至被算出来却从未使用）。
            //
            // DKVMN 论文的写入公式（erase-and-add）：
            //   M_t = M_{t-1} ⊙ (1 - e_t ⊙ α_t) + a_t ⊙ α_t ⊙ v_t
            // 其中 a_t = tanh(W_a^T k_t) 是 add gate，v_t 是本步的交互表示。
            // 【维度修正】add gate 是**每个时间步一个标量**，不是每个 slot 一个！
            //
            // aLayer 是 Linear(memDim, 1)，所以 aLayer.forward(kt) -> (batch, 1)，
            // .squeeze(1) 之后是 (batch,) —— 沿 batch 维每个样本一个数。
            //
            // DKVMN 论文的写入公式（α_t 是 slot 级注意力，a_t 是步级标量）：
            //   M_t = M_{t-1} ⊙ (1 - α_t ⊙ e_t) + α_t ⊙ a_t ⊙ v_t
            //
            // 关键在于 α_t 与 a_t 的**广播语义不同**：
            //   α_t : (batch, numSlots)  —— 每个 slot 各一份注意力权重
            //   a_t : (batch,)          —— 整个时间步共享一个写入强度
            //
            // 所以正确写法是先把 a_t 广播成 (batch, 1) 再与 α_t 相乘，
            // 得到 (batch, numSlots)；若直接 attn.mul(addGate)，
            // PyTorch 会把 (batch, numSlots) 与 (batch,) 对齐到
            // 维度 1，触发
            //   "The size of tensor a (numSlots) must match
            //    the size of tensor b (batch) at non-singleton dimension 1"
            Tensor addGate = torch.tanh(aLayer.forward(kt)).squeeze(1);  // (batch,)
            // α_t ⊙ a_t -> (batch, numSlots)，再与 v_t 做外积
            //   (batch, numSlots, 1) * (batch, 1, valueDim) -> (batch, numSlots, valueDim)
            Tensor writeStrength = attn.mul(addGate.unsqueeze(1)).unsqueeze(2); // (batch, numSlots, 1)
            Tensor contentTerm = writeStrength.mul(vt.unsqueeze(1));     // (batch, numSlots, valueDim)
            Tensor addedMv = newMv.add(contentTerm);
            prevMv = addedMv;

            Tensor readMem = attn.unsqueeze(2).mul(addedMv).sum(1);
            Tensor combined = torch.cat(new TensorVector(readMem, kt), 1);
            Tensor fused = torch.tanh(fLayer.forward(combined));

            Tensor pred = pLayer.forward(dropoutLayer.forward(fused));
            preds.add(pred.sigmoid().squeeze(1));
        }

        if (preds.isEmpty()) {
            return torch.zeros(batchSize, seqLen);
        }
        return torch.stack(new TensorVector(preds.toArray(new Tensor[0])), 1);
    }

    public Tensor predict(Tensor conceptIds, Tensor responses) {
        return forward(conceptIds, responses);
    }
}
