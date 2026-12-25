/*
 * 校验：GGUF 里某个张量的数值 vs safetensors 里的同名张量。
 *
 * 目的：确认 GGUF 导出时权重有没有被转置 / 排布错位。
 *       （GGUF 的 ne = [in, out] 约定与 HF 的 [out, in] 相反，
 *         弄错就会让 matvec 读到交错的权重。）
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;

import java.io.File;
import java.util.Arrays;

public final class GgufLayoutCheck {

    public static void main(String[] args) throws Exception {
        File gguf = new File(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/gengguf/Qwen__Qwen3-0.6B/model.gguf");
        LlamaModel lm = GgufModelLoader.load(gguf, true);

        System.out.println("=== hparams ===");
        var hp = lm.hparams();
        System.out.println("  nEmbd=" + hp.nEmbd() + " nHead=" + hp.nHead()
                + " nHeadKv=" + hp.nHeadKv() + " headDim=" + hp.headDim()
                + " nRot=" + hp.nRot() + " nVocab=" + hp.nVocab());

        System.out.println("=== GGUF 张量列表（前 12）===");
        int i = 0;
        for (var e : lm.tensors().entrySet()) {
            if (i++ >= 12) break;
            var ti = e.getValue();
            System.out.println("  " + e.getKey() + "  shape=" + Arrays.toString(ti.shape));
        }

        System.out.println("=== 与 safetensors 对比 model.embed_tokens.weight ===");
        // safetensors: [151936, 1024]  (vocab, dim)
        // gguf:        ne=[1024, 151936] (dim, vocab)
        float[] g = lm.floats("model.embed_tokens.weight");
        System.out.println("  gguf 长度 = " + g.length + " (期望 151936*1024 = " + (151936L * 1024L) + ")");

        // safetensors 前 8 个 float（token 0 的前 8 维）
        Tensor st = loadSafe("/Volumes/helen/tools/models/Qwen__Qwen3-0.6B/model.safetensors",
                "model.embed_tokens.weight");
        float[] s = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(
                st.to(org.bytedeco.pytorch.global.torch.ScalarType.Float).contiguous());
        System.out.println("  safetensors 长度 = " + s.length);
        System.out.println("  safetensors[0..7]  = " + Arrays.toString(Arrays.copyOfRange(s, 0, 8)));
        System.out.println("  gguf[0..7]         = " + Arrays.toString(Arrays.copyOfRange(g, 0, 8)));
        // 若 gguf 是「转置后按 dim-major 存」，token0 的前 8 维应该在
        // gguf 的 [0*1024 .. 7*1024] 区间（即步长 1024）
        float[] ggufTransposed = new float[8];
        for (int d = 0; d < 8; d++) ggufTransposed[d] = g[d * 1024];
        System.out.println("  gguf[0,1024,..7168] = " + Arrays.toString(ggufTransposed));

        double sameHead = 0, sameTrans = 0;
        for (int d = 0; d < 8; d++) {
            if (Math.abs(g[d] - s[d]) < 1e-6) sameHead++;
            if (Math.abs(g[d * 1024] - s[d]) < 1e-6) sameTrans++;
        }
        System.out.println("  与 safetensors[0..7] 一致：顺序相同=" + (int) sameHead
                + "/8, 转置相同=" + (int) sameTrans + "/8");
    }

    static Tensor loadSafe(String file, String name) throws Exception {
        var map = org.bytedeco.pytorch.data.safetensors.SafeTensors.loadAsTensors(
                new File(file), true);
        Tensor t = map.get(name);
        if (t == null) throw new Exception("no tensor " + name);
        return t;
    }
}
