/*
 * Ported from torch-rechub-scala: torchrec/models/knowledge_tracing/SAINTPlusPlus.scala
 *
 * SAINT++: Enhanced SAINT with deeper encoder/decoder and question embedding.
 * Also includes SAINTEncoderBlockPlus, SAINTDecoderBlockPlus, MultiHeadAttentionPlus.
 */
package org.bytedeco.pytorch.recommend.models.knowledge_tracing;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.LongVector;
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
import org.bytedeco.pytorch.nn.modules.LayerNormImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.EmbeddingOptions;
import org.bytedeco.pytorch.nn.options.LayerNormOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.models.knowledge_tracing.layers.LearnablePositionalEmbedding;

import java.util.ArrayList;
import java.util.List;
import org.bytedeco.pytorch.recommend.TorchOps;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class SAINTPlusPlus extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final long numExercises;
    private final long numCategories;
    private final int embedDim;
    private final int startTokenId;
    private final String device;
    private final EmbeddingImpl exEmb;
    private final EmbeddingImpl catEmb;
    private final EmbeddingImpl resEmb;
    private final EmbeddingImpl questionEmb;
    private final LearnablePositionalEmbedding posEmb;
    private final List<SAINTEncoderBlockPlus> encoderBlocks = new ArrayList<>();
    private final List<SAINTDecoderBlockPlus> decoderBlocks = new ArrayList<>();
    private final LinearImpl outLayer;

    public SAINTPlusPlus(long numExercises, long numCategories) {
        this(numExercises, numCategories, 2, 64, 8, 3, 3, 256, 0.2f, DeviceSupport.backend());
    }

    public SAINTPlusPlus(
            long numExercises,
            long numCategories,
            int numResponses,
            int embedDim,
            int numHeads,
            int numEncoderBlocks,
            int numDecoderBlocks,
            int ffnDim,
            float dropout,
            String device) {
        super("SAINTPlusPlus");
        if (embedDim % numHeads != 0) {
            throw new IllegalArgumentException("embedDim must be divisible by numHeads");
        }
        this.numExercises = numExercises;
        this.numCategories = numCategories;
        this.embedDim = embedDim;
        this.device = device;
        this.startTokenId = numResponses + 1;

        this.exEmb = new EmbeddingImpl(new EmbeddingOptions(numExercises + 1, embedDim));
        register_module("ex_emb", exEmb);

        this.catEmb = new EmbeddingImpl(new EmbeddingOptions(numCategories + 1, embedDim));
        register_module("cat_emb", catEmb);

        this.resEmb = new EmbeddingImpl(new EmbeddingOptions(numResponses + 2L, embedDim));
        register_module("res_emb", resEmb);

        this.questionEmb = new EmbeddingImpl(new EmbeddingOptions(numExercises * 2 + 1, embedDim));
        register_module("question_emb", questionEmb);

        this.posEmb = new LearnablePositionalEmbedding(512, embedDim, dropout, device);
        register_module("pos_emb", posEmb);

        for (int i = 0; i < numEncoderBlocks; i++) {
            SAINTEncoderBlockPlus block = new SAINTEncoderBlockPlus(embedDim, numHeads, ffnDim, dropout, device);
            register_module("encoder_" + i, block);
            encoderBlocks.add(block);
        }

        for (int i = 0; i < numDecoderBlocks; i++) {
            SAINTDecoderBlockPlus block = new SAINTDecoderBlockPlus(embedDim, numHeads, ffnDim, dropout, device);
            register_module("decoder_" + i, block);
            decoderBlocks.add(block);
        }

        this.outLayer = new LinearImpl(embedDim, 1);
        register_module("out", outLayer);

        if (!"cpu".equals(device)) {
            Device dev = new Device(device);
            exEmb.to(dev, false);
            catEmb.to(dev, false);
            resEmb.to(dev, false);
            questionEmb.to(dev, false);
            outLayer.to(dev, false);
        }
    
        ConstructorArgs.record(this, "numExercises", numExercises, "numCategories", numCategories, "numResponses", numResponses, "embedDim", embedDim, "numHeads", numHeads, "numEncoderBlocks", numEncoderBlocks, "numDecoderBlocks", numDecoderBlocks, "ffnDim", ffnDim, "dropout", dropout, "device", device);
}

    public Tensor forward(Tensor exerciseIds, Tensor categoryIds, Tensor responseIds) {
        int batchSize = (int) exerciseIds.size(0);
        int seqLen = (int) exerciseIds.size(1);
        Device devObj = new Device(device);

        Tensor exIds = exerciseIds.toType(ScalarType.Long).clamp(
                new ScalarOptional(new Scalar(0L)),
                new ScalarOptional(new Scalar((long) numExercises)));
        Tensor catIds = categoryIds.toType(ScalarType.Long).clamp(
                new ScalarOptional(new Scalar(0L)),
                new ScalarOptional(new Scalar((long) numCategories)));
        Tensor resIds = responseIds.toType(ScalarType.Long).clamp(
                new ScalarOptional(new Scalar(0L)),
                new ScalarOptional(new Scalar(1L)));

        Tensor exIdsDev = exIds.to(devObj, ScalarType.Long);
        Tensor catIdsDev = catIds.to(devObj, ScalarType.Long);
        Tensor exIdsForEmb = exIdsDev.toType(ScalarType.Long).contiguous();
        Tensor catIdsForEmb = catIdsDev.toType(ScalarType.Long).contiguous();
        Tensor exEmbOut = exEmb.forward(exIdsForEmb);
        Tensor catEmbOut = catEmb.forward(catIdsForEmb);
        Tensor posEnc = posEmb.forward(seqLen);
        Tensor posEx = posEnc.expand(batchSize, seqLen, embedDim);

        Tensor enOut = exEmbOut.add(catEmbOut).add(posEx);
        for (SAINTEncoderBlockPlus block : encoderBlocks) {
            enOut = block.forward(enOut, catEmbOut, posEx);
        }

        Tensor startTokens = torch.full(
                new long[]{batchSize, 1L},
                new Scalar((double) startTokenId),
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long)));
        Tensor startTokensDev = !"cpu".equals(device) ? startTokens.to(devObj, ScalarType.Long) : startTokens;
        Tensor resIdsDev = resIds.to(devObj, ScalarType.Long);
        try {
            long resNum = resEmb.weight().size(0);
            resIdsDev = resIdsDev.clamp(
                    new ScalarOptional(new Scalar(0L)),
                    new ScalarOptional(new Scalar((long) (resNum - 1))));
        } catch (Throwable ignored) {
        }
        Tensor paddedResponses = torch.cat(new TensorVector(startTokensDev, resIdsDev), 1);
        Tensor paddedResponsesLong = paddedResponses.toType(ScalarType.Long)
                .to(devObj, ScalarType.Long).contiguous();

        Tensor resEmbOut = resEmb.forward(paddedResponsesLong);
        Tensor posDec = posEmb.forward(seqLen + 1L);
        Tensor posDecEx = posDec.expand(batchSize, seqLen + 1L, embedDim);

        // Question embedding for decoder
        Tensor exIdsLongForQuestion = exIds.toType(ScalarType.Long);
        Tensor resIdsLongForQuestion = resIds.toType(ScalarType.Long);
        Tensor exIdsClampedForQuestion;
        try {
            exIdsClampedForQuestion = exIdsLongForQuestion.clamp(
                    new ScalarOptional(new Scalar(0L)),
                    new ScalarOptional(new Scalar((long) (numExercises - 1))));
        } catch (Throwable t) {
            exIdsClampedForQuestion = exIdsLongForQuestion;
        }

        Tensor questionRawForReal = TorchOps.mulInt(exIdsClampedForQuestion, 2L).add(resIdsLongForQuestion);
        long padIndexForQuestion = 2 * numExercises;
        Tensor isPad = exIdsLongForQuestion.eq(new Scalar((double) numExercises));
        Tensor padIndexTensor = torch.full(
                questionRawForReal.shape(),
                new Scalar((double) padIndexForQuestion),
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long)))
                .to(isPad.device(), ScalarType.Long);
        Tensor questionIdsLongUnclamped = torch.where(isPad, padIndexTensor, questionRawForReal);

        Tensor questionIdsLong;
        try {
            long qNum = questionEmb.weight().size(0);
            questionIdsLong = questionIdsLongUnclamped.clamp(
                    new ScalarOptional(new Scalar(0L)),
                    new ScalarOptional(new Scalar((long) (qNum - 1))))
                    .toType(ScalarType.Long);
        } catch (Throwable t) {
            questionIdsLong = questionIdsLongUnclamped.toType(ScalarType.Long);
        }
        Tensor questionEmbOut = questionEmb.forward(questionIdsLong.contiguous());
        // ★ 修复：position 只加一次 ★
        // decoder 侧已经在 resEmbOut 上加了 posDecEx（response 的位置编码），
        // 若这里再给 question 加一份 posQ，同一时刻的位置信息会被引入两次
        // （res 一次 + question 一次），与 SAINT 原论文 "位置信息加一次" 的
        // 语义不符。这里让 question 只带语义 embedding，位置由 response 侧承担。
        Tensor questionEnc = questionEmbOut;

        Tensor zerosPad = torch.zeros(
                new long[]{batchSize, 1L, embedDim},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        if (!"cpu".equals(device)) {
            zerosPad = zerosPad.to(devObj, ScalarType.Float);
        }
        Tensor paddedQuestions = torch.cat(new TensorVector(zerosPad, questionEnc), 1);

        // decoder 输入 = response embedding + 位置编码；question 通过 block 内部接入
        Tensor decOut = resEmbOut.add(posDecEx);
        for (SAINTDecoderBlockPlus block : decoderBlocks) {
            decOut = block.forward(decOut, paddedQuestions, enOut);
        }

        Tensor decOutShifted = decOut.narrow(1, 1, seqLen);
        Tensor logits = outLayer.forward(decOutShifted);
        return logits.sigmoid().squeeze(2);
    }

    public Tensor predict(Tensor exerciseIds, Tensor categoryIds, Tensor responseIds) {
        return forward(exerciseIds, categoryIds, responseIds);
    }
}

/** Enhanced SAINT Encoder Block. */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
class SAINTEncoderBlockPlus extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final MultiHeadAttentionPlus multiEn;
    private final LinearImpl ffnEn1;
    private final LinearImpl ffnEn2;
    private final LayerNormImpl ln1;
    private final LayerNormImpl ln2;
    private final DropoutImpl dropoutLayer;

    public SAINTEncoderBlockPlus(int embedDim, int numHeads, int ffnDim, float dropout, String device) {
        super("SAINTEncoderBlockPlus");
        this.multiEn = new MultiHeadAttentionPlus(embedDim, numHeads, dropout, device);
        this.ffnEn1 = new LinearImpl(embedDim, ffnDim);
        this.ffnEn2 = new LinearImpl(ffnDim, embedDim);
        LongVector shape = new LongVector(1);
        shape.put(0, embedDim);
        this.ln1 = new LayerNormImpl(new LayerNormOptions(shape));
        this.ln2 = new LayerNormImpl(new LayerNormOptions(shape));
        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        register_module("multi_en", multiEn);
        register_module("ffn_en1", ffnEn1);
        register_module("ffn_en2", ffnEn2);
        register_module("ln1", ln1);
        register_module("ln2", ln2);
    }

    /**
     * Encoder block 输入组装。
     *
     * <p><b>注意（修复说明）</b>：调用方 {@link SAINTPlusPlus#forward} 传入的
     * {@code inEx} 已经包含 {@code exEmb + catEmb + posEmb}，
     * 而 {@code inCat} / {@code inPos} 分别是 cat 与 pos 的<b>原始</b> embedding。
     * 早期版本在此处又做了一次 {@code inEx.add(inCat).add(inPos)}，
     * 导致 category 与 position 被<b>重复相加两次</b>
     * （cat 权重 2×，pos 权重 2×），与 SAINT 原论文的
     * {@code [q + c + p]} 单次相加语义不一致。</p>
     *
     * <p>现在这里只做残差连接，不再重复叠加 cat/pos。</p>
     */
    public Tensor forward(Tensor inEx, Tensor inCat, Tensor inPos) {
        Tensor combined = inEx;
        Tensor attended = multiEn.forward(combined, combined, combined);
        Tensor withResidual1 = combined.add(dropoutLayer.forward(attended));
        Tensor normed1 = ln1.forward(withResidual1);

        Tensor ffnOut = dropoutLayer.forward(ffnEn2.forward(torch.relu(ffnEn1.forward(normed1))));
        return ln2.forward(normed1.add(ffnOut));
    }
}

/** Enhanced SAINT Decoder Block. */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
class SAINTDecoderBlockPlus extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final MultiHeadAttentionPlus multiDe1;
    private final MultiHeadAttentionPlus multiDe2;
    private final LinearImpl ffnDe1;
    private final LinearImpl ffnDe2;
    private final LayerNormImpl ln1;
    private final LayerNormImpl ln2;
    private final LayerNormImpl ln3;
    private final DropoutImpl dropoutLayer;

    public SAINTDecoderBlockPlus(int embedDim, int numHeads, int ffnDim, float dropout, String device) {
        super("SAINTDecoderBlockPlus");
        this.multiDe1 = new MultiHeadAttentionPlus(embedDim, numHeads, dropout, device);
        this.multiDe2 = new MultiHeadAttentionPlus(embedDim, numHeads, dropout, device);
        this.ffnDe1 = new LinearImpl(embedDim, ffnDim);
        this.ffnDe2 = new LinearImpl(ffnDim, embedDim);
        LongVector shape = new LongVector(1);
        shape.put(0, embedDim);
        this.ln1 = new LayerNormImpl(new LayerNormOptions(shape));
        this.ln2 = new LayerNormImpl(new LayerNormOptions(shape));
        this.ln3 = new LayerNormImpl(new LayerNormOptions(shape));
        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        register_module("multi_de1", multiDe1);
        register_module("multi_de2", multiDe2);
        register_module("ffn_de1", ffnDe1);
        register_module("ffn_de2", ffnDe2);
        register_module("ln1", ln1);
        register_module("ln2", ln2);
        register_module("ln3", ln3);
    }

    /**
     * Decoder block 输入组装。
     *
     * <p><b>注意（修复说明）</b>：早期版本 {@code forward(inRes, inQuestion, enOut)}
     * 形参里有 {@code inQuestion}（题目 embedding），但函数体<b>完全没有使用它</b>——
     * 只用了 {@code inRes} 与 {@code enOut}（cross attention）。
     * 这意味着 SAINT++ 相对 SAINT 的核心卖点「显式引入 question 表示」被丢弃，
     * 模型退化成了 SAINT 的加强版。</p>
     *
     * <p>现在把 question 表示真正接入：</p>
     * <ol>
     *   <li><b>cross attention</b>：query 来自 {@code inRes + inQuestion}，
     *       key/value 来自 encoder 输出 {@code enOut}。
     *       这样"当前位置的作答"在查询 encoder 里的题目信息时，
     *       携带了当前题目这一显式条件。</li>
     *   <li><b>self attention</b>：query/key/value 全部来自
     *       {@code inRes + inQuestion}，并施加<b>因果掩码</b>
     *       （位置 t 只能看到 [0..t]，否则会读到未来答案 token）。</li>
     * </ol>
     *
     * @param inRes     response embedding (B, L, D)，已含 position
     * @param inQuestion question embedding (B, L, D)，可含 position
     * @param enOut     encoder 输出 (B, L, D)，作为 cross attention 的 K/V
     */
    public Tensor forward(Tensor inRes, Tensor inQuestion, Tensor enOut) {
        // 把 question 表示真正接入（修复：此前 inQuestion 被完全忽略）
        Tensor combined = inRes.add(inQuestion);

        // Cross attention on encoder output
        Tensor crossAttn = multiDe1.forward(combined, enOut, enOut);
        Tensor withResidual1 = combined.add(dropoutLayer.forward(crossAttn));
        Tensor normed1 = ln1.forward(withResidual1);

        // Self attention — MUST be causal to avoid reading future answer tokens.
        Tensor selfAttn = multiDe2.forwardCausal(normed1, normed1);
        Tensor withResidual2 = normed1.add(dropoutLayer.forward(selfAttn));
        Tensor normed2 = ln2.forward(withResidual2);

        Tensor ffnOut = dropoutLayer.forward(ffnDe2.forward(torch.relu(ffnDe1.forward(normed2))));
        return ln3.forward(normed2.add(ffnOut));
    }
}

/** Enhanced Multi-head attention. */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
class MultiHeadAttentionPlus extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int embedDim;
    private final int numHeads;
    private final int headDim;
    private final LinearImpl qLinear;
    private final LinearImpl kLinear;
    private final LinearImpl vLinear;
    private final LinearImpl outLinear;
    private final DropoutImpl dropoutLayer;
    private final String device;

    public MultiHeadAttentionPlus(int embedDim, int numHeads, float dropout, String device) {
        super("MultiHeadAttentionPlus");
        if (embedDim % numHeads != 0) {
            throw new IllegalArgumentException("embedDim must be divisible by numHeads");
        }
        this.embedDim = embedDim;
        this.numHeads = numHeads;
        this.headDim = embedDim / numHeads;
        this.device = device;

        this.qLinear = new LinearImpl(embedDim, embedDim);
        this.kLinear = new LinearImpl(embedDim, embedDim);
        this.vLinear = new LinearImpl(embedDim, embedDim);
        this.outLinear = new LinearImpl(embedDim, embedDim);
        this.dropoutLayer = new DropoutImpl(dropout);
        register_module("dropout", dropoutLayer);

        register_module("q_linear", qLinear);
        register_module("k_linear", kLinear);
        register_module("v_linear", vLinear);
        register_module("out_linear", outLinear);

        if (!"cpu".equals(device)) {
            Device dev = new Device(device);
            qLinear.to(dev, false);
            kLinear.to(dev, false);
            vLinear.to(dev, false);
            outLinear.to(dev, false);
        }
    }

    public Tensor forward(Tensor q, Tensor k, Tensor v, Tensor mask) {
        int batchSize = (int) q.size(0);
        int seqLen = (int) q.size(1);
        int keySeqLen = (int) k.size(1);

        Tensor qProj = qLinear.forward(q).view(batchSize, seqLen, numHeads, headDim).transpose(1, 2);
        Tensor kProj = kLinear.forward(k).view(batchSize, keySeqLen, numHeads, headDim).transpose(1, 2);
        Tensor vProj = vLinear.forward(v).view(batchSize, keySeqLen, numHeads, headDim).transpose(1, 2);

        Scalar scale = new Scalar((float) Math.sqrt(headDim));
        Tensor scores = torch.matmul(qProj, kProj.transpose(2, 3)).div(scale);

        if (mask != null && !mask.isNull() && mask.numel() > 0) {
            scores = scores.add(mask);
        }

        Tensor attnWeights = scores.softmax(-1);
        Tensor attended = torch.matmul(dropoutLayer.forward(attnWeights), vProj);
        Tensor reshaped = attended.transpose(1, 2).contiguous().view(batchSize, seqLen, embedDim);
        return outLinear.forward(reshaped);
    }

    public Tensor forward(Tensor q, Tensor k, Tensor v) {
        return forward(q, k, v, null);
    }

    /**
     * 自注意力 + 因果掩码（causal mask）。
     *
     * <p>与 {@link MultiHeadAttention#forwardCausal} 同理：decoder 位置 t
     * 只能看到 [0..t]，否则会读到未来答案 token 造成标签泄漏。
     * 掩码必须是 <b>-1e9</b>（负值）——加 +1e9 会让未来位置拿到最大权重，
     * 与因果掩码意图完全相反。</p>
     */
    public Tensor forwardCausal(Tensor q, Tensor kv) {
        int seqLen = (int) q.size(1);
        return forward(q, kv, kv, buildCausalMask(seqLen, q));
    }

    /** 构造 (1,1,L,L) 的因果掩码，严格未来位置为 -1e9。 */
    public Tensor buildCausalMask(int seqLen, Tensor ref) {
        if (seqLen <= 1) return null;
        Tensor ones = torch.ones(new long[]{seqLen, seqLen},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        if (ref != null && !ref.isNull()) {
            try {
                org.bytedeco.pytorch.Device dev = ref.device();
                if (dev != null && !dev.is_cpu()) {
                    ones = ones.to(dev, ScalarType.Float);
                }
            } catch (Throwable ignored) {
            }
        } else if (!"cpu".equals(device)) {
            ones = ones.to(new Device(device), ScalarType.Float);
        }
        Tensor futureMask = torch.triu(ones, 1).unsqueeze(0).unsqueeze(0);
        return futureMask.mul(new Scalar(-1e9));
    }
}
