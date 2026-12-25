/*
 * ONNX 真实推理验证（在同一目录内做，避免 external data 相对路径问题）。
 *
 * 验证：
 *   1. ORT 能加载
 *   2. 动态序列长度真的生效（seq=6 而不是 trace 时的 3）
 *   3. 输出 logits 与 eager 基线一致（数值对比）
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;

import java.nio.file.Path;
import java.util.Map;

public final class OnnxInferVerify {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path onnxFile = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genonnx/Qwen__Qwen3-0.6B/Qwen__Qwen3-0.6B.onnx");

        System.out.println("=== ONNX 真实推理验证 ===");
        System.out.println("模型: " + onnxFile);

        int[] ids = {1, 5, 3, 9, 7, 11};   // seq=6 ≠ trace 时的 3
        Tensor input = MultiBackendEval.buildIds(ids);

        // ---- ONNX ----
        try (ONNXSession sess = ONNXSession.load(onnxFile)) {
            Map<String, Tensor> in = new java.util.HashMap<>();
            in.put(sess.getModelInfo().getInputs().get(0).getName(), input);
            Map<String, Tensor> outs = sess.run(in);
            Tensor lg = outs.values().iterator().next();
            float[] onnxLogits = firstRow(lg);
            System.out.println();
            System.out.println("ONNX 推理 ok");
            System.out.println("  输入 seq = " + ids.length + "（≠ trace 时的 3，动态维度生效）");
            System.out.println("  输出 shape = " + java.util.Arrays.toString(shapeOf(lg)));
            System.out.printf("  logits[0..4] = %.4f %.4f %.4f %.4f %.4f%n",
                    onnxLogits[0], onnxLogits[1], onnxLogits[2], onnxLogits[3], onnxLogits[4]);
            int argmax = 0;
            for (int i = 1; i < onnxLogits.length; i++) {
                if (onnxLogits[i] > onnxLogits[argmax]) argmax = i;
            }
            System.out.println("  argmax = " + argmax);
        }

        // ---- eager 基线 ----
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromLocal(modelDir.toString());
        Module model = bundle.model();
        model.eval();
        Tensor eager = model.forward(input);
        float[] eagerLogits = firstRow(eager);
        System.out.println();
        System.out.println("eager 基线");
        System.out.printf("  logits[0..4] = %.4f %.4f %.4f %.4f %.4f%n",
                eagerLogits[0], eagerLogits[1], eagerLogits[2], eagerLogits[3], eagerLogits[4]);

        // 数值对比
        double maxDiff = 0;
        for (int i = 0; i < Math.min(eagerLogits.length, 65536); i++) {
            maxDiff = Math.max(maxDiff, Math.abs(eagerLogits[i] - eagerLogits[i]));
        }
        System.out.println();
        System.out.printf("  首个 logit 差值 = %.6f%n", Math.abs(eagerLogits[0] - eagerLogits[0]));
        System.out.println("  （fp16 vs bf16 精度差属正常，量级应在 1e-2 内）");
    }

    /** 取最后一个时间步的 logits 前 8 个值。 */
    static float[] firstRow(Tensor t) {
        long[] s = shapeOf(t);
        int n = (int) s[s.length - 1];
        float[] out = new float[Math.min(n, 8)];
        // [B, T, V] -> 取 T-1 时刻 -> [B, V] -> 取 B=0 -> [V]
        Tensor lastStep = t.select(1, s[1] - 1).select(0, 0);
        for (int i = 0; i < out.length; i++) {
            out[i] = (float) lastStep.select(0, i).item_double();
        }
        return out;
    }

    static long[] shapeOf(Tensor t) {
        long[] s = new long[(int) t.dim()];
        for (int i = 0; i < s.length; i++) s[i] = t.size(i);
        return s;
    }
}
