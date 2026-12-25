/*
 * GGUF llamacpp 数值对比：同一 prompt 下，GGUF 路径 vs eager CPU 路径。
 *
 * 目的：定位 GGUF 推理还差在哪一层（embedding / attention / lm_head）。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.llamacpp.LlamaKvCache;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;
import org.bytedeco.pytorch.llm.llamacpp.model.LlamaTransformer;

import java.util.Arrays;

public final class GgufNumericCompare {

    public static void main(String[] args) throws Exception {
        java.nio.file.Path gguf = java.nio.file.Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/gengguf/Qwen__Qwen3-0.6B/model.gguf");
        java.nio.file.Path modelDir = java.nio.file.Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");

        // 固定 prompt：<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n
        int[] ids = {151644, 872, 198, 11093, 151645, 198, 151644, 77091, 198};

        // ---------- GGUF 路径 ----------
        System.out.println("=== GGUF (项目自研 llamacpp) ===");
        LlamaModel lm = org.bytedeco.pytorch.llm.llamacpp.GgufModelLoader
                .load(gguf.toFile(), true).floatCacheBudget(32L * 1024 * 1024);
        System.out.println("  hparams: nEmbd=" + lm.hparams().nEmbd()
                + " nHead=" + lm.hparams().nHead()
                + " nHeadKv=" + lm.hparams().nHeadKv()
                + " headDim=" + lm.hparams().headDim()
                + " nRot=" + lm.hparams().nRot()
                + " nFF=" + lm.hparams().nFF()
                + " nLayer=" + lm.hparams().nLayer()
                + " eps=" + lm.hparams().rmsNormEps());

        LlamaTransformer tr = new LlamaTransformer(lm, 512).cacheBudget(32L * 1024 * 1024);
        LlamaKvCache kv = new LlamaKvCache(lm.hparams(), 512);
        float[] gLogits = null;
        for (int i = 0; i < ids.length; i++) {
            gLogits = tr.logits(ids[i], i, kv);
        }
        int[] gTop = top5(gLogits);
        System.out.println("  gguf top5 id=" + Arrays.toString(gTop));

        // ---------- eager CPU 路径 ----------
        System.out.println("=== eager CPU ===");
        var lopt = new org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.LoadOptions();
        lopt.device = "cpu";
        var bundle = org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM
                .fromDirectory(modelDir, lopt);
        var model = bundle.model();
        model.eval();
        Tensor t = org.bytedeco.pytorch.global.torch.tensor(ids)
                .reshape(new long[]{1, ids.length})
                .to(new org.bytedeco.pytorch.Device(
                        org.bytedeco.pytorch.global.torch.DeviceType.CPU),
                        org.bytedeco.pytorch.global.torch.ScalarType.Long);
        Tensor eLogits = model.forward(t);
        Tensor row = eLogits.select(1, ids.length - 1).select(0, 0)
                .to(org.bytedeco.pytorch.global.torch.ScalarType.Float).contiguous();
        float[] e = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(row);
        int[] eTop = top5(e);
        System.out.println("  eager top5 id=" + Arrays.toString(eTop));

        System.out.println("=== 对比 ===");
        System.out.println("  gguf max=" + max(gLogits) + " min=" + min(gLogits));
        System.out.println("  eager max=" + max(e) + " min=" + min(e));

        // 逐元素相关
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < e.length; i++) {
            dot += (double) gLogits[i] * e[i];
            na += (double) gLogits[i] * gLogits[i];
            nb += (double) e[i] * e[i];
        }
        System.out.printf("  cosine=%.6f%n", dot / (Math.sqrt(na) * Math.sqrt(nb)));
    }

    static int[] top5(float[] v) {
        Integer[] idx = new Integer[v.length];
        for (int i = 0; i < v.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Float.compare(v[b], v[a]));
        int[] out = new int[5];
        for (int i = 0; i < 5; i++) out[i] = idx[i];
        return out;
    }

    static float max(float[] v) {
        float m = -Float.MAX_VALUE;
        for (float x : v) if (x > m) m = x;
        return m;
    }

    static float min(float[] v) {
        float m = Float.MAX_VALUE;
        for (float x : v) if (x < m) m = x;
        return m;
    }
}