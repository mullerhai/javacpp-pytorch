/*
 * AOTI · MPS 加速导出 + 100 题真实对话推理评测。
 *
 * 背景（用户诉求）：
 *   1. AOTI 导出必须支持 CUDA / MPS，不能只有 CPU；
 *   2. 导出 MPS 版本的 .pt2，加载后用 tokenizer 做真实对话推理，
 *      看命中率。
 *
 * 关键工程点：
 *   * 现有 .pt2 是「shape 特化」的 —— trace 时序列长度被烘焙成常量 3，
 *     换任何别的长度都报 "shape '[1, 3, 16, 128]' is invalid"。
 *     所以这里走 make_jit_module_from_nn_module_dyn(seq_dim=1)，
 *     把序列长度改写成运行期表达式 aten::size(input, 1)。
 *   * MPS 导出需要：
 *       - 图常量搬到 MPS（图里的 prim::Constant）；
 *       - 编译 .so 时加 -DUSE_MPS；
 *       - shim 头用 mps.h（aoti_torch_mps_* 符号在 libtorch_cpu 里）；
 *       - metadata 的 AOTI_DEVICE_KEY = "mps"。
 *   * 运行期有两种加载方式：
 *       a) AOTIModelPackageLoader（走 .pt2 包，按 metadata 选 runner）；
 *       b) AOTIModelContainerRunnerMps（直接吃解压出来的 .so）。
 *     两者都试，谁通用谁。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelContainerRunnerMps;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleForwardBridge;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

public final class AotiMpsExportAndEval {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path outDir = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genaoti_mps/Qwen__Qwen3-0.6B");
        int qaLimit = args.length > 2 ? Integer.parseInt(args[2]) : 100;
        int maxNew = args.length > 3 ? Integer.parseInt(args[3]) : 48;

        Files.createDirectories(outDir);

        // ==================================================================
        // 1) 加载 eager 模型 + 分词器 + chat template
        // ==================================================================
        System.out.println("=== 1) 加载模型 / 分词器 / chat template ===");
        // ★ 直接在 MPS 上建模块 + 绑定权重 ★
        //   避免「CPU 建 fp32/bf16 占位 → 再 to(MPS)」造成 2× 权重峰值
        //   （16GB 机器上这一步就是 OOM 死因）。
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        FastTokenizer tok = bundle.tokenizer();
        model.eval();
        ChatTemplate ct = bundle.chatTemplate();
        if (ct == null) {
            ct = ChatTemplate.detect(modelDir, bundle.config());
        }
        if (ct != null) {
            // ★ 关闭思考模式：否则 48 个 token 全被 <think> 吃掉 ★
            ct.disableThinking(true);
        }
        System.out.println("  ✓ 模型加载完成(device=mps), tokVocab=" + tok.vocabSize()
                + ", chatTemplate=" + (ct != null ? "present(thinking off)" : "无"));

        // ==================================================================
        // 2) MPS 可用性自检
        // ==================================================================
        System.out.println("=== 2) MPS 可用性自检 ===");
        boolean mpsAvail = org.bytedeco.pytorch.global.torch.is_available();
        System.out.println("  torch::mps::is_available() = " + mpsAvail);
        if (!mpsAvail) {
            System.out.println("  ✗ 本机 libtorch 无 MPS 支持，无法继续");
            return;
        }
        Device mpsDevice = new Device(
                org.bytedeco.pytorch.global.torch.DeviceType.MPS);
        System.out.println("  Device = " + mpsDevice.str().getString());

        // ==================================================================
        // 3) 动态形状 JitModule（消除 T=3 特化）
        // ==================================================================
        System.out.println("=== 3) 动态形状 JitModule (seq_dim=1) ===");
        // trace 长度取 3 —— 与现有 .pt2 一致，方便对比。
        // ★ 示例张量必须在 MPS 上：模型权重已在 MPS，
        //   若 trace 输入留在 CPU，第一个 op（embedding 的 index_select）
        //   就会报 "Passed CPU tensor to MPS op"。
        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(new long[]{1, 2, 3})
                .reshape(new long[]{1, 3})
                .to(mpsDevice, org.bytedeco.pytorch.global.torch.kLong());
        TensorVector traceInputs = new TensorVector();
        traceInputs.push_back(ids);

        JitModule dyn = org.bytedeco.pytorch.global.torch.make_jit_module_from_nn_module_dyn(
                model, traceInputs, "Qwen3MpsDyn",
                ModuleForwardBridge.create(model), 1L);
        System.out.println("  ✓ 动态 JitModule 构造完成");

        // ==================================================================
        // 4) 导出 MPS 版 AOTI
        // ==================================================================
        System.out.println("=== 4) 导出 MPS 版 AOTI ===");
        AOTIExporter.Options opt = new AOTIExporter.Options();
        opt.outputDir = outDir.toString();
        opt.modelName = "Qwen__Qwen3_0_6B_mps";
        opt.device = AOTIExporter.Device.MPS;   // ★ 关键：目标设备 = mps
        opt.verbose = true;
        String torchHome = System.getenv("TORCH_HOME");
        if (torchHome == null || torchHome.isEmpty()) {
            torchHome = "/Users/muller/miniconda3/lib/python3.13/site-packages/torch";
        }
        opt.torchIncludeDir = torchHome + "/include";
        opt.torchLibDir = torchHome + "/lib";
        System.out.println("  device      = " + opt.device
                + "  (AOTI_DEVICE_KEY=" + opt.device.aotiDeviceKey() + ")");
        System.out.println("  torchInclude = " + opt.torchIncludeDir);
        System.out.println("  torchLib    = " + opt.torchLibDir);

        long t0 = System.currentTimeMillis();
        AOTIExporter.Result res = AOTIExporter.export(dyn, new Tensor[]{ids}, opt);
        System.out.println("  导出耗时 " + (System.currentTimeMillis() - t0) + " ms");
        if (res == null || res.pt2Path == null) {
            System.out.println("  ✗ 导出失败");
            return;
        }
        System.out.println("  ✓ so  = " + res.soPath);
        System.out.println("  ✓ pt2 = " + res.pt2Path);

        Path pt2 = Path.of(res.pt2Path);
        String modelName = pt2.getFileName().toString().replace(".pt2", "");

        // ==================================================================
        // 5) 加载 MPS 包并做形状兼容性探测
        // ==================================================================
        //
        // 两条加载路径，都试：
        //   a) AOTIModelPackageLoader —— 走 .pt2 包，按 metadata 里的
        //      AOTI_DEVICE_KEY 选 runner（"mps" -> AOTIModelContainerRunnerMps）；
        //   b) AOTIModelContainerRunnerMps —— 直接吃解压出来的 .so，
        //      绕开包加载器的设备分派（用户明确要求走这条路）。
        //
        // (b) 需要把 .pt2 解压到磁盘：.so 与 .ts_model.bin 必须同目录
        //     （wrapper.cpp 运行期按「.so 同目录」找 TorchScript 归档）。
        System.out.println("=== 5) 加载 MPS 包 + 形状兼容性探测 ===");

        AotiRunner runner = null;

        // ---- 路径 a：AOTIModelPackageLoader ----
        try {
            final AOTIModelPackageLoader pkgLoader =
                    new AOTIModelPackageLoader(pt2.toAbsolutePath().toString(), modelName,
                            false, 1L, (byte) -1, false);
            System.out.println("  [a] AOTIModelPackageLoader 加载成功");
            AotiRunner r = new AotiRunner() {
                @Override public TensorVector run(TensorVector in) { return pkgLoader.run(in); }
            };
            if (probeShapes(r)) { runner = r; }
        } catch (Throwable t) {
            System.out.println("  [a] AOTIModelPackageLoader 失败: " + shortErr(t));
        }

        // ---- 路径 b：AOTIModelContainerRunnerMps（直接吃 .so）----
        if (runner == null) {
            try {
                Path soDir = extractPt2(pt2, outDir.resolve("unpacked"));
                Path so = findSo(soDir);
                System.out.println("  [b] 解压得到 .so: " + so);
                final AOTIModelContainerRunnerMps mpsRunner =
                        new AOTIModelContainerRunnerMps(so.toAbsolutePath().toString(),
                                1L, false);
                System.out.println("  [b] AOTIModelContainerRunnerMps 加载成功");
                AotiRunner r = new AotiRunner() {
                    @Override public TensorVector run(TensorVector in) { return mpsRunner.run(in); }
                };
                if (probeShapes(r)) { runner = r; }
            } catch (Throwable t) {
                System.out.println("  [b] AOTIModelContainerRunnerMps 失败: " + shortErr(t));
            }
        }

        if (runner == null) {
            System.out.println("  ✗ 两条加载路径都失败，终止");
            return;
        }
        final AotiRunner aoti = runner;

        // ==================================================================
        // 6) 100 题真实对话推理（贪心逐 token）
        // ==================================================================
        System.out.println("=== 6) " + qaLimit + " 题真实对话推理（tokenizer + chat template）===");
        int limit = Math.min(qaLimit, MultiBackendEval.QA.length);
        double recallSum = 0, ndcgSum = 0, mrrSum = 0;
        int hit = 0, n = 0;
        long evalStart = System.currentTimeMillis();
        for (int i = 0; i < limit; i++) {
            String[] row = MultiBackendEval.QA[i];
            String question = row[1];
            String[] gold = row[2].split(",");
            try {
                String prompt = ct != null
                        ? ct.applyPrompt(List.of(Map.of("role", "user", "content", question)), true)
                        : question;
                int[] promptIds = tok.encode(prompt, false).ids();

                int[] gen = generateAoti(aoti, promptIds, maxNew);
                String text = MultiBackendEval.stripThink(tok.decode(gen, true));
                double[] m = MultiBackendEval.rankMetrics(text, gold);
                recallSum += m[0];
                ndcgSum += m[1];
                mrrSum += m[2];
                if (m[3] > 0) hit++;
                n++;
                String snippet = text.replace("\n", " ").trim();
                if (snippet.length() > 60) snippet = snippet.substring(0, 60) + "…";
                System.out.printf("  [aoti-mps] %d/%d %s %s | %s%n",
                        n, limit, row[0], m[3] > 0 ? "✓命中" : "✗未中", snippet);
                System.out.flush();
            } catch (Throwable t) {
                n++;
                System.out.printf("  [aoti-mps] %d/%d %s ✗未中 | <失败: %s>%n",
                        n, limit, row[0], shortErr(t));
                System.out.flush();
            }
        }
        long evalMs = System.currentTimeMillis() - evalStart;

        // ==================================================================
        // 7) 指标汇总
        // ==================================================================
        double recall = n == 0 ? 0 : recallSum / n;
        double ndcg = n == 0 ? 0 : ndcgSum / n;
        double mrr = n == 0 ? 0 : mrrSum / n;
        double hitRate = n == 0 ? 0 : (double) hit / n;
        System.out.println();
        System.out.println("=== 7) AOTI·MPS 评测汇总 ===");
        System.out.printf("  题数        = %d%n", n);
        System.out.printf("  Recall@4    = %.4f%n", recall);
        System.out.printf("  NDCG@4      = %.4f%n", ndcg);
        System.out.printf("  MRR         = %.4f%n", mrr);
        System.out.printf("  Hit Rate    = %.4f  (%d/%d)%n", hitRate, hit, n);
        System.out.printf("  推理总耗时  = %d ms%n", evalMs);
        System.out.printf("RESULT {\"format\":\"aoti_mps\",\"n\":%d,\"recall\":%s,"
                        + "\"ndcg\":%s,\"mrr\":%s,\"hitRate\":%s,\"ms\":%d}%n",
                n, fmt(recall), fmt(ndcg), fmt(mrr), fmt(hitRate), evalMs);
    }

    // ==================================================================
    // AOTI 贪心生成
    // ==================================================================
    //
    // AOTI 图没有 KV cache（单输入 [B,T] -> logits），所以每步都要重跑
    // 整个前缀。这是 O(n^2)，但对 0.6B + 48 token 仍然可行。
    //
    // 关键：必须用「动态形状」的图，否则长度一变就崩。
    private static int[] generateAoti(AotiRunner loader,
                                      int[] promptIds, int maxNew) {
        List<Integer> cur = new ArrayList<>();
        for (int id : promptIds) cur.add(id);

        TensorVector in = new TensorVector();
        in.push_back(buildIds(toArray(cur)));
        TensorVector out = loader.run(in);
        Tensor logits = out.get(0);

        List<Integer> gen = new ArrayList<>();
        for (int step = 0; step < maxNew; step++) {
            int next = argmaxLast(logits);
            gen.add(next);
            if (next == 151645 || next == 151643) break;   // eos / pad
            cur.add(next);
            if (step == maxNew - 1) break;
            // 重新前向（整段）
            TensorVector in2 = new TensorVector();
            in2.push_back(buildIds(toArray(cur)));
            logits = loader.run(in2).get(0);
        }
        int[] r = new int[gen.size()];
        for (int i = 0; i < r.length; i++) r[i] = gen.get(i);
        return r;
    }

    /** 取最后一个位置的 argmax。 */
    private static int argmaxLast(Tensor logits) {
        long T = logits.size(1);
        Tensor row = logits.select(1, T - 1).select(0, 0);   // [V]
        float[] data = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(row);
        int best = 0;
        for (int v = 1; v < data.length; v++) {
            if (data[v] > data[best]) best = v;
        }
        return best;
    }

    // ==================================================================
    // 统一的 AOTI 运行入口（屏蔽两种 loader 的差异）
    // ==================================================================
    interface AotiRunner {
        TensorVector run(TensorVector inputs);
    }

    /**
     * 形状兼容性探测：各种长度的输入都要能跑通。
     *
     * @return true 表示至少 32 token 的输入也跑通了（动态形状生效）
     */
    private static boolean probeShapes(AotiRunner runner) {
        boolean dynOk = false;
        for (int len : new int[]{1, 2, 3, 4, 8, 16, 32}) {
            try {
                TensorVector in = new TensorVector();
                in.push_back(buildIds(new int[0], len));
                long t1 = System.currentTimeMillis();
                TensorVector out = runner.run(in);
                long[] sz = out.get(0).sizes().vec().get();
                System.out.println("    len=" + len + "  ✓ shape="
                        + Arrays.toString(sz)
                        + "  (" + (System.currentTimeMillis() - t1) + " ms)");
                if (len == 32) dynOk = true;
            } catch (Throwable t) {
                System.out.println("    len=" + len + "  ✗ " + shortErr(t));
            }
        }
        if (!dynOk) {
            System.out.println("    ! 动态形状未完全生效");
        }
        return dynOk;
    }

    /**
     * 把 .pt2（ZIP）解压到磁盘。
     *
     * <p>AOTIModelContainerRunnerMps 需要一个真实的 {@code .so} 路径，而
     * {@code .so} 与 {@code .ts_model.bin} 必须在同一目录（wrapper.cpp 运行期
     * 按「.so 同目录」找 TorchScript 归档）。</p>
     */
    private static Path extractPt2(Path pt2, Path dest) throws Exception {
        if (Files.isDirectory(dest)) {
            deleteRec(dest);
        }
        Files.createDirectories(dest);
        try (java.util.zip.ZipFile zf =
                     new java.util.zip.ZipFile(pt2.toFile())) {
            var entries = zf.entries();
            while (entries.hasMoreElements()) {
                var e = entries.nextElement();
                Path target = dest.resolve(e.getName()).normalize();
                if (!target.startsWith(dest)) {
                    throw new IOException("非法条目路径: " + e.getName());
                }
                if (e.isDirectory()) {
                    Files.createDirectories(target);
                    continue;
                }
                Files.createDirectories(target.getParent());
                // 流式拷贝 —— ts_model.bin 有 1.5GB，不能读进内存。
                try (var in = zf.getInputStream(e);
                     var out = Files.newOutputStream(target)) {
                    in.transferTo(out);
                }
            }
        }
        return dest;
    }

    /** 在解压目录里找到 wrapper .so。 */
    private static Path findSo(Path dir) throws IOException {
        try (var s = Files.walk(dir)) {
            return s.filter(p -> p.getFileName().toString().endsWith(".wrapper.so"))
                    .findFirst()
                    .orElseThrow(() -> new IOException("解压目录里没有 .wrapper.so: " + dir));
        }
    }

    private static void deleteRec(Path p) throws IOException {
        if (!Files.exists(p)) return;
        try (var s = Files.walk(p)) {
            s.sorted(java.util.Comparator.reverseOrder()).forEach(x -> {
                try {
                    Files.deleteIfExists(x);
                } catch (IOException ignored) {
                }
            });
        }
    }

    // ==================================================================
    private static int[] toArray(List<Integer> list) {
        int[] r = new int[list.size()];
        for (int i = 0; i < r.length; i++) r[i] = list.get(i);
        return r;
    }

    private static Tensor buildIds(int[] ids) {
        long[] data = new long[ids.length];
        for (int i = 0; i < ids.length; i++) data[i] = ids[i];
        return org.bytedeco.pytorch.global.torch.tensor(data)
                .reshape(new long[]{1, ids.length});
    }

    private static Tensor buildIds(int[] ids, int len) {
        long[] data = new long[len];
        for (int i = 0; i < len && i < ids.length; i++) data[i] = ids[i];
        return org.bytedeco.pytorch.global.torch.tensor(data)
                .reshape(new long[]{1, len})
                // ★ 必须放到 MPS ★
                // 图常量（embedding 权重等）都在 MPS 上，若输入留在 CPU，
                // 第一个 op（torch.embedding -> index_select）就会报
                // "Passed CPU tensor to MPS op"。
                .to(new org.bytedeco.pytorch.Device(
                                org.bytedeco.pytorch.global.torch.DeviceType.MPS),
                        org.bytedeco.pytorch.global.torch.kLong());
    }

    private static String fmt(double d) {
        return String.format("%.6f", d);
    }

    private static String shortErr(Throwable t) {
        Throwable c = t;
        while (c.getCause() != null) c = c.getCause();
        String m = c.getMessage();
        if (m == null) m = c.getClass().getName();
        m = m.replace("\n", " | ");
        return m.length() > 240 ? m.substring(0, 240) + "..." : m;
    }
}
