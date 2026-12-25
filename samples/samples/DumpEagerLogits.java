/*
 * 调试探针：把 Java eager 的 logits 落盘成 .npy（与 numpy.tofile 格式一致），
 * 便于与 Python（HF transformers / torch.jit）逐元素比对。
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;

import java.nio.file.Files;
import java.nio.file.Path;

public class DumpEagerLogits {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen__Qwen2.5-0.5B-Instruct");
        String deviceArg = "auto";
        Path out = Path.of("models/Qwen__Qwen2.5-0.5B-Instruct/export/jit/eager_logits.f32");
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--out": out = Path.of(args[++i]); break;
                default: break;
            }
        }
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);

        String prompt = "你好，请用一句话介绍你自己。";
        int[] idsRaw = l.tokenizer.encode(prompt, false).ids();
        long[] ids = new long[idsRaw.length];
        for (int i = 0; i < idsRaw.length; i++) ids[i] = idsRaw[i];
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(ids, new long[]{1, ids.length}, device);

        Tensor logits = l.model.forward(inputIds);
        Tensor f = logits.contiguous().cpu().to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        int n = (int) f.numel();
        float[] data = new float[n];
        f.data_ptr_float().get(data);

        java.nio.ByteBuffer bb = java.nio.ByteBuffer
                .allocate(n * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (float v : data) bb.putFloat(v);
        Files.createDirectories(out.toAbsolutePath().getParent());
        Files.write(out, bb.array());
        System.out.println("eager logits -> " + out.toAbsolutePath() + "  shape="
                + java.util.Arrays.toString(logits.shape()));
        Tensor last = logits.select(1, logits.size(1) - 1).select(0, 0);
        System.out.println("eager top1 = " + org.bytedeco.pytorch.global.torch.argmax(last).item_long());
        double s = 0;
        for (float v : data) s += v;
        System.out.println("eager sum  = " + s);
    }
}
