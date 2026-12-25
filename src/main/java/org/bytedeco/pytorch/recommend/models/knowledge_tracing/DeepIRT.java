/*
 * Ported from torch-rechub-scala: torchrec/models/knowledge_tracing/DKVMN.scala (DeepIRT)
 *
 * DeepIRT: Deep Item Response Theory — DKVMN memory + IRT prediction.
 * P(correct) = sigmoid(3 * ability - difficulty)
 * Reference: "Deep-IRT: Making Deep Knowledge Tracing Explainable"
 */
package org.bytedeco.pytorch.recommend.models.knowledge_tracing;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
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
public class DeepIRT extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int memDim;
    private final int memSize;
    private final EmbeddingImpl kEmb;
    private final EmbeddingImpl vEmb;
    private final Tensor mkInit;
    private final Tensor mvInit;
    private final LinearImpl eLayer;
    private final LinearImpl aLayer;
    private final LinearImpl fLayer;
    private final LinearImpl diffLayer;
    private final LinearImpl abilityLayer;
    private final DropoutImpl dropoutLayer;

    public DeepIRT(long numConcepts, long numQuestions) {
        this(numConcepts, numQuestions, 64, 20, 0.2f, DeviceSupport.backend());
    }

    public DeepIRT(
            long numConcepts,
            long numQuestions,
            int memDim,
            int memSize,
            float dropout,
            String device) {
        super("DeepIRT");
        this.memDim = memDim;
        this.memSize = memSize;

        this.kEmb = new EmbeddingImpl(new EmbeddingOptions(numConcepts + 1, memDim));
        this.vEmb = new EmbeddingImpl(new EmbeddingOptions(numConcepts * 2 + 2, memDim));
        register_module("k_emb", kEmb);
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
        this.aLayer = new LinearImpl(memDim, 1);
        this.fLayer = new LinearImpl(memDim * 2L, memDim);
        register_module("e_layer", eLayer);
        register_module("a_layer", aLayer);
        register_module("f_layer", fLayer);

        this.diffLayer = new LinearImpl(memDim, 1);
        this.abilityLayer = new LinearImpl(memDim, 1);
        register_module("diff_layer", diffLayer);
        register_module("ability_layer", abilityLayer);

        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        if (!"cpu".equals(device)) {
            Device dev = new Device(device);
            this.to(dev, false);
        }
    
        ConstructorArgs.record(this, "numConcepts", numConcepts, "numQuestions", numQuestions, "memDim", memDim, "memSize", memSize, "dropout", dropout, "device", device);
}

    public Tensor forward(Tensor conceptIds, Tensor responses) {
        int batchSize = (int) conceptIds.size(0);
        int seqLen = (int) conceptIds.size(1);

        Tensor k = kEmb.forward(conceptIds);
        Tensor interactionIds = TorchOps.mulInt(conceptIds, 2L).add(responses).toType(ScalarType.Long);
        Tensor v = vEmb.forward(interactionIds);

        // ★ 修复：Key Memory 梯度断裂 ★
        // 早期版本在 expand 后调用了 .detach()，切断了到 mkInit 的计算图。
        // mk 虽然被 register_parameter 注册（会出现在 state_dict 与优化器参数组里），
        // 但 .grad 永远为 null，**slot 原型永远学不到任何东西**。
        // expand 只是视图、不复制内存，无需 detach 也无需 clone。
        Tensor mkBatch = mkInit
                .view(1L, (long) memSize, (long) memDim)
                .expand(batchSize, -1L, -1L);
        Tensor mv = mvInit.clone()
                .view(1L, (long) memSize, (long) memDim)
                .expand(batchSize, -1L, -1L)
                .clone();

        List<Tensor> preds = new ArrayList<>();
        for (int t = 0; t < seqLen; t++) {
            Tensor kt = k.select(1, t);
            Tensor vt = v.select(1, t);

            // ★ 修复：跨时间步的梯度断裂 ★
            // 早期版本 `Tensor mvCurrent = t == 0 ? mv : mv.detach();`
            // 在 t>0 时把记忆与前一步断开，梯度无法回传到 t=0，
            // 于是"第 1 步写入的记忆"完全学不到 —— 而这恰恰是
            // 长期记忆的锚点。DKVMN/DeepIRT 的记忆是**贯穿整条序列的**，
            // 梯度必须能流过所有时间步。
            //
            // 正确做法：直接用 mv（PyTorch 的自动微分会自然地
            // 沿时间步回传，形成 BPTT）。
            Tensor mvCurrent = mv;

            Tensor scores = torch.bmm(kt.unsqueeze(1), mkBatch.transpose(1, 2)).squeeze(1);
            Tensor attn = scores.softmax(1);

            Tensor eraseGate = torch.sigmoid(eLayer.forward(kt)).squeeze(1);
            Tensor attnEx = attn.unsqueeze(2);                          // (batch, numSlots, 1)
            Tensor eraseGateEx = eraseGate.unsqueeze(1).unsqueeze(2);    // (batch, 1, 1)
            Tensor attnScaled = attnEx.mul(eraseGateEx);
            Tensor eraseFactor = attnScaled.neg().add(new Scalar(1.0)).contiguous();
            Tensor newMv = mvCurrent.mul(eraseFactor);

            // ★ 修复：写入内容必须包含 v_t ★
            // 早期版本 `addScaled = attnEx.mul(addGateEx)` 只写 gate 强度，
            // **丢掉了 v_t（概念+作答的交互 embedding）的内容**，
            // memory 因此只能表达"遗忘强度"，无法表达"学生掌握了什么"。
            // 同时 vt 变量被算出来却从未使用，是明显的实现遗漏。
            //
            // 正确公式（erase-and-add）：
            //   M_t = M_{t-1} ⊙ (1 - e_t ⊙ α_t) + a_t ⊙ α_t ⊙ v_t
            // 【维度修正】add gate 是**每个时间步一个标量**，不是每个 slot 一个！
            //
            // aLayer 是 Linear(memDim, 1)，所以 aLayer.forward(kt) -> (batch, 1)，
            // .squeeze(1) 之后是 (batch,) —— 沿 batch 维每个样本一个数。
            //
            // DeepIRT 论文的写入公式（α_t 是 slot 级注意力，a_t 是步级标量）：
            //   M_t = M_{t-1} ⊙ (1 - α_t ⊙ e_t) + α_t ⊙ a_t ⊙ v_t
            //
            // α_t 与 a_t 的**广播语义不同**：
            //   α_t : (batch, numSlots)  —— 每个 slot 各一份注意力权重
            //   a_t : (batch,)          —— 整个时间步共享一个写入强度
            //
            // 所以必须先把 a_t 广播成 (batch, 1) 再与 α_t 相乘得到 (batch, numSlots)，
            // 否则 PyTorch 会把 (batch, numSlots) 与 (batch,) 对齐到维度 1，
            // 触发 "The size of tensor a (numSlots) must match
            //        the size of tensor b (batch) at non-singleton dimension 1"。
            Tensor addGate = torch.tanh(aLayer.forward(kt)).squeeze(1);  // (batch,)
            // α_t ⊙ a_t -> (batch, numSlots, 1)
            Tensor writeStrength = attn.mul(addGate.unsqueeze(1)).unsqueeze(2);
            // (batch, numSlots, 1) * (batch, 1, valueDim) -> (batch, numSlots, valueDim)
            Tensor contentTerm = writeStrength.mul(vt.unsqueeze(1));
            mv = newMv.add(contentTerm);

            Tensor readMem = attn.unsqueeze(2).mul(mv).sum(1);
            Tensor combined = torch.cat(new TensorVector(readMem, kt), 1);
            Tensor fused = torch.tanh(fLayer.forward(combined));

            // IRT: P(correct) = sigmoid(3 * ability - difficulty)
            Tensor ability = torch.tanh(abilityLayer.forward(dropoutLayer.forward(fused)));
            Tensor difficulty = torch.tanh(diffLayer.forward(dropoutLayer.forward(kt)));
            Tensor pred = torch.sigmoid(ability.mul(new Scalar(3.0)).sub(difficulty));
            preds.add(pred.squeeze(1));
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
