/*
 * AOTI 真实对话推理验证：
 *   1) 试着喂不同长度的 token 序列 —— 确认图是否 shape 特化；
 *   2) 若能跑，做一次贪心多步生成（逐 token 前向 + argmax）；
 *   3) 用 FastTokenizer 解码出真实文本，验证是不是「人话」而不是乱码。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;

import java.nio.file.Path;

public final class AotiDialogueVerify {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/genaoti/Qwen__Qwen3-0.6B/Qwen__Qwen3_0_6B.pt2");
        Path modelDir = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");

        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        AOTIModelPackageLoader loader =
                new AOTIModelPackageLoader(pt2.toAbsolutePath().toString(), modelName,
                        false, 1L, (byte) -1, false);

        // ---------- 1) shape 特化探测 ----------
        System.out.println("=== 形状兼容性探测 ===");
        for (int len : new int[]{1, 2, 3, 4, 8}) {
            long t0 = System.currentTimeMillis();
            try {
                TensorVector in = new TensorVector();
                in.push_back(buildIds(new int[0], len));
                TensorVector out = loader.run(in);
                System.out.println("  len=" + len + "  ✓ 输出 shape="
                        + java.util.Arrays.toString(out.get(0).sizes().vec().get())
                        + "  (" + (System.currentTimeMillis() - t0) + " ms)");
            } catch (Throwable t) {
                System.out.println("  len=" + len + "  ✗ " + shortErr(t));
            }
        }

        // ---------- 2) 真实生成 ----------
        FastTokenizer tok = FastTokenizer.fromDirectory(modelDir);
        String prompt = "什么是通货膨胀？";
        int[] ids = tok.encode(prompt, false).ids();
        System.out.println();
        System.out.println("=== 真实对话推理 ===");
        System.out.println("  prompt = " + prompt);
        System.out.println("  token 数 = " + ids.length
                + "  ids = " + java.util.Arrays.toString(ids));

        int T = ids.length;
        // ★ 只有当图接受 len == ids.length 时才能整段前向 ★
        try {
            TensorVector in = new TensorVector();
            in.push_back(buildIds(ids));
            TensorVector out = loader.run(in);
            Tensor logits = out.get(0);
            System.out.println("  整段前向 ✓ shape = "
                    + java.util.Arrays.toString(logits.sizes().vec().get()));

            // 逐位置 argmax（不能增量解码，只能看每个位置的 top-1）
            int[] gen = new int[8];
            long[] dims = logits.sizes().vec().get();
            long V = dims[2];
            for (int i = 0; i < gen.length; i++) {
                long pos = Math.min(i, dims[1] - 1);
                Tensor row = logits.select(1, pos).select(0, 0); // [V]
                float[] rowData = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(row);
                int best = 0;
                for (int v = 1; v < rowData.length; v++) {
                    if (rowData[v] > rowData[best]) best = v;
                }
                gen[i] = best;
            }
            System.out.println("  各位置 top-1 token = " + java.util.Arrays.toString(gen));
            System.out.println("  解码 = " + tok.decode(gen, false));
        } catch (Throwable t) {
            System.out.println("  ✗ 整段前向失败: " + shortErr(t));
        }
    }

    private static Tensor buildIds(int[] ids) {
        return buildIds(ids, ids.length);
    }

    /** 造一个 [1, len] 的 int64 token 张量。 */
    private static Tensor buildIds(int[] ids, int len) {
        long[] data = new long[len];
        for (int i = 0; i < len && i < ids.length; i++) data[i] = ids[i];
        return org.bytedeco.pytorch.global.torch.tensor(data).reshape(new long[]{1, len});
    }

    private static String shortErr(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null) c = c.getCause();
        String m = c.getMessage();
        if (m == null) m = c.getClass().getName();
        m = m.replace("\n", " | ");
        return m.length() > 220 ? m.substring(0, 220) + "..." : m;
    }
}
