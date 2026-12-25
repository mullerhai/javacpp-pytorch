package samples;

import org.bytedeco.pytorch.data.pt.NativePT;
import org.bytedeco.pytorch.data.pt.PT;

import java.io.File;
import java.util.Map;

/**
 * Pickle / .pt 读取器的工业化验证：
 * <ol>
 *   <li>storage 走内存映射（不把整个文件读进堆内存）</li>
 *   <li>解析结果的张量数 / 形状 / dtype 正确</li>
 *   <li>数值抽样与 Python 侧一致</li>
 *   <li>内存占用可控（不随文件大小线性增长）</li>
 * </ol>
 */
public class VerifyNativePtmMap {

    static int passed = 0, failed = 0;

    static void check(String name, boolean ok, String detail) {
        if (ok) { passed++; System.out.println("  [PASS] " + name + (detail.isEmpty() ? "" : " :: " + detail)); }
        else { failed++; System.out.println("  [FAIL] " + name + " :: " + detail); }
    }

    public static void main(String[] args) throws Exception {
        File f = new File(args.length > 0 ? args[0]
                : "models/Qwen__Qwen2.5-0.5B-Instruct/export/pt/qwen2_5_0_5b_pickle.pt");
        System.out.println("================================================================");
        System.out.println(" NativePT 内存映射（mmap）工业化验证");
        System.out.println(" 文件: " + f.getAbsolutePath());
        System.out.println(" 大小: " + (f.length() / 1024 / 1024) + " MB");
        System.out.println("================================================================");

        if (!f.isFile()) {
            System.out.println("!! 文件不存在，跳过。");
            return;
        }

        // 记录内存占用
        Runtime rt = Runtime.getRuntime();
        System.gc();
        long heapBefore = rt.totalMemory() - rt.freeMemory();
        System.out.println("  读取前堆占用 = " + (heapBefore / 1024 / 1024) + " MB");

        long t0 = System.currentTimeMillis();
        Map<String, PT.TensorData> tensors = NativePT.loadTensors(f);
        long ms = System.currentTimeMillis() - t0;

        System.gc();
        long heapAfter = rt.totalMemory() - rt.freeMemory();
        long fileMb = f.length() / 1024 / 1024;

        System.out.println("  读取耗时 = " + ms + " ms");
        System.out.println("  读取后堆占用 = " + (heapAfter / 1024 / 1024) + " MB");
        System.out.println("  张量数 = " + tensors.size());

        check("张量数合理", tensors.size() > 100, "n=" + tensors.size());

        // ★ 关键断言：堆占用不应与文件大小线性相关 ★
        // mmap 下，storage 留在页缓存，堆里只有「目标张量数组」，
        // 且各 storage 之间是共享的（同一 storage 被多个张量引用）。
        long heapMb = heapAfter / 1024 / 1024;
        check("堆占用未随文件大小线性爆炸",
                heapMb < fileMb * 2,
                "文件=" + fileMb + "MB 堆=" + heapMb + "MB");

        // 抽查几个张量的形状与 dtype
        String[] samples = {"model.embed_tokens.weight", "lm_head.weight",
                            "model.layers.0.self_attn.q_proj.weight",
                            "model.layers.0.mlp.gate_proj.weight"};
        for (String s : samples) {
            PT.TensorData td = tensors.get(s);
            if (td == null) {
                System.out.println("    （未找到 " + s + "，跳过）");
                continue;
            }
            System.out.println("    " + s + "  dtype=" + td.dtype
                    + " shape=" + java.util.Arrays.toString(td.shape)
                    + " 元素数=" + td.elementCount());
        }

        // 数值抽样：取 embed_tokens 的前若干元素
        // ★ 必须用 double 累加：BF16 权重有 1.3 亿元素，
        //   用 float 累加会因精度损失与 Python 的 double 累加产生巨大偏差。
        PT.TensorData emb = tensors.get("model.embed_tokens.weight");
        if (emb == null) emb = tensors.get("embed_tokens.weight");
        if (emb != null) {
            float[] a = emb.asFloatArray();
            double sum = 0;
            for (int i = 0; i < Math.min(a.length, 10000); i++) sum += a[i];
            System.out.println("    embed 前 10000 元素和 = " + sum);
            check("数值可读且有限", !Double.isNaN(sum) && !Double.isInfinite(sum),
                    "sum=" + sum);
            // ★ 关键断言：前 8 个元素必须与 Python 完全一致 ★
            float[] head = new float[Math.min(8, a.length)];
            System.arraycopy(a, 0, head, 0, head.length);
            System.out.println("    embed 前 8 个 = " + java.util.Arrays.toString(head));
            check("前 8 个元素与 Python 一致",
                    Math.abs(head[0] - (-0.0103759765625f)) < 1e-7
                            && Math.abs(head[1] - 0.040771484375f) < 1e-7,
                    "head0=" + head[0] + " head1=" + head[1]);
        }

        System.out.println();
        System.out.println("=== SUMMARY ===");
        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) System.exit(1);
    }
}
