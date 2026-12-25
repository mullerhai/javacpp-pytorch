package org.bytedeco.pytorch.llm.peft;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.nn.Module;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * Real trainable virtual-token parameters for {@link PromptTuningConfig} and
 * {@link PrefixTuningConfig}, registered on the parent {@link Module} so that
 * {@code parameters()}, {@code state_dict()} and the optimizer see them.
 */
public final class PeftPromptTuning {
    private PeftPromptTuning() {}

    private static TensorOptions fp32On(Device device) {
        return new TensorOptions()
                .dtype(new ScalarTypeOptional(org.bytedeco.pytorch.global.torch.ScalarType.Float))
                .device(new DeviceOptional(device));
    }

    /**
     * HF creates nn.Embedding/nn.Linear on CPU (CPU RNG stream) and only then
     * moves the module to the model device. CUDA randn() at the same seed
     * yields an unrelated stream, so prompt/prefix init must be drawn on CPU
     * and copied over to match Python 1:1.
     */
    private static Tensor randnCpuTo(long[] shape, Device dev) {
        Tensor cpu = randn(shape, fp32On(new Device(org.bytedeco.pytorch.global.torch.DeviceType.CPU)));
        return cpu.to(dev, org.bytedeco.pytorch.global.torch.ScalarType.Float);
    }

    private static Tensor zerosTo(long[] shape, Device dev) {
        return zeros(shape, fp32On(dev));
    }

    /** Register trainable prompt embeddings [numVirtualTokens, hiddenSize]. */
    public static Tensor attachPrompt(Qwen3ForCausalLM model, Module owner, PromptTuningConfig cfg) {
        Device dev = model.model().embed_tokens.weight().device();
        long dim = model.config().hiddenSize();
        Tensor emb = randnCpuTo(new long[]{cfg.numVirtualTokens(), dim}, dev);
        emb.requires_grad_(true);
        owner.register_parameter("prompt_embeddings", emb, true);
        model.setPromptEmbedding(emb);
        return emb;
    }

    /**
     * Register trainable prefix parameters and build per-layer K/V prefix tensors.
     *
     * <p>Matches HF {@code PrefixEncoder} + {@code PeftModelForCausalLM.get_prompt}:
     * with {@code prefix_projection=false}, the only trainable tensor is
     * {@code [numVirtualTokens, 2 * nLayers * numKeyValueHeads * headDim]};
     * with projection, an embedding of shape {@code [numVirtualTokens, hiddenSize]}
     * feeds a two-layer MLP {@code hiddenSize -> encoderHiddenSize -> 2 * nLayers * hiddenSize}.
     * The resulting K/V tensors are expanded from GQA KV heads to all attention heads
     * and shaped {@code [1, numAttentionHeads, numVirtualTokens, headDim]} per layer,
     * matching HF {@code DynamicCache.from_legacy_cache} + Qwen3 attention.
     */
    public static Tensor attachPrefix(Qwen3ForCausalLM model, Module owner, PrefixTuningConfig cfg) {
        Device dev = model.model().embed_tokens.weight().device();
        int len = cfg.numVirtualTokens();
        int nLayers = model.config().numHiddenLayers();
        // HF PrefixTuningConfig(num_attention_heads=16, token_dim=1024) produces
        // [B, len, 28*2, 8, 128] -> DynamicCache K/V of shape [B, 8, len, 128]
        // (nKvHeads x headDim), which Qwen3Attention concatenates BEFORE repeat_kv.
        long nKv = model.config().numKeyValueHeads();
        long hd = model.config().headDim();
        long hiddenSize = nKv * hd;
        long perLayer = 2L * hiddenSize;
        int outDim = nLayers * (int) perLayer;
        Tensor projected;

        if (cfg.prefixProjection()) {
            int hidden = cfg.encoderHiddenSize() > 0 ? cfg.encoderHiddenSize() : 256;
            Tensor src = randnCpuTo(new long[]{len, hiddenSize}, dev);
            src.requires_grad_(true);
            owner.register_parameter("prefix_embedding", src, true);
            Tensor w1 = randnCpuTo(new long[]{hidden, hiddenSize}, dev)
                    .mul(new Scalar(1.0 / Math.sqrt((double) hiddenSize))); // nn.Linear uniform +-1/sqrt(in)
            Tensor b1 = zerosTo(new long[]{hidden}, dev);
            Tensor w2 = randnCpuTo(new long[]{outDim, hidden}, dev)
                    .mul(new Scalar(1.0 / Math.sqrt((double) hidden))); // nn.Linear uniform +-1/sqrt(in)
            Tensor b2 = zerosTo(new long[]{outDim}, dev);
            w1.requires_grad_(true); b1.requires_grad_(true);
            w2.requires_grad_(true); b2.requires_grad_(true);
            owner.register_parameter("prefix_proj_w1", w1, true);
            owner.register_parameter("prefix_proj_b1", b1, true);
            owner.register_parameter("prefix_proj_w2", w2, true);
            owner.register_parameter("prefix_proj_b2", b2, true);
            projected = addmm(b2, tanh(addmm(b1, src, w1.t())), w2.t());
        } else {
            projected = randnCpuTo(new long[]{len, outDim}, dev);
            projected.requires_grad_(true);
            owner.register_parameter("prefix_embeddings", projected, true);
        }

        // HF PeftModelForCausalLM.get_prompt (peft >= 0.15):
        //   past = emb.view(B, len, 2*nLayers, 16, 64).permute([2,0,3,1,4]).split(2*nLayers)
        //   -> DynamicCache pairs consecutive blocks: (b0,b1)=L0(K,V), (b2,b3)=L1(K,V)...
        // i.e. per virtual token: [L0K 1024, L0V 1024, L1K 1024, L1V 1024, ...]
        // (K/V interleaved per layer). Verified vs HF DynamicCache @seed42:
        // L0K[0,0,0,:3]=emb[0,:3], L0V=emb[0,1024:1027], L1K=emb[0,2048:2051] (bf16).
        // The 16 heads x 64 provisioned layout flattens to Qwen3's 8 kv-heads x 128.
        Tensor view = projected.view(len, nLayers, 2L, nKv, hd);
        Tensor[] keys = new Tensor[nLayers];
        Tensor[] values = new Tensor[nLayers];
        for (int i = 0; i < nLayers; i++) {
            Tensor layer = view.select(1, i); // [len, 2, nKv, hd]
            keys[i] = layer.select(1, 0).permute(new long[]{1, 0, 2}).unsqueeze(0).contiguous();
            values[i] = layer.select(1, 1).permute(new long[]{1, 0, 2}).unsqueeze(0).contiguous();
        }
        model.setPrefixTuning(keys, values);
        return projected;
    }
}
