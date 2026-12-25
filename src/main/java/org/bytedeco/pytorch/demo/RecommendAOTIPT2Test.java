/*
 * AOTI .pt2 导出 / 加载推理 —— 用 recommend 包下 10 个现成模型做全链路验证。
 *
 * 每个模型都做 4 件事：
 *   1. eager 前向，得到参考输出；
 *   2. 用 Java 端 AOTIExporter 导出成 .pt2 包；
 *   3. 校验包结构完整性（archive_format / archive_version / .data/version /
 *      byteorder / .data/serialization_id / .wrapper.so / .wrapper.cpp /
 *      .wrapper_metadata.json）；
 *   4. 用 Java 端 AOTIModelPackageLoader 加载 .pt2 并推理，比对数值。
 *
 * 覆盖的 10 个模型（recommend.models 下现成的）：
 *   排序    ranking/DeepFM、ranking/DCN、ranking/AutoInt、ranking/AFM
 *   多任务  multi_task/SharedBottom、multi_task/MMOE、multi_task/ESMM
 *   匹配    matching/DSSM、matching/NCF、matching/GRU4Rec
 *
 * 这些模型的 forward 大多接受 Map<String, Tensor>（结构化输入），
 * 单张量回调表达不了，所以走 AOTIExporter.exportMulti（多输入路径）。
 *
 * 用法: java -cp <classpath> org.bytedeco.pytorch.demo.RecommendAOTIPT2Test [输出目录]
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.inductor.*;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.Features;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.recommend.models.matching.DSSM;
import org.bytedeco.pytorch.recommend.models.matching.GRU4Rec;
import org.bytedeco.pytorch.recommend.models.matching.NCF;
import org.bytedeco.pytorch.recommend.models.multi_task.ESMM;
import org.bytedeco.pytorch.recommend.models.multi_task.MMOE;
import org.bytedeco.pytorch.recommend.models.multi_task.SharedBottom;
import org.bytedeco.pytorch.recommend.models.ranking.AFM;
import org.bytedeco.pytorch.recommend.models.ranking.AutoInt;
import org.bytedeco.pytorch.recommend.models.ranking.DCN;
import org.bytedeco.pytorch.recommend.models.ranking.DeepFM;

import static org.bytedeco.pytorch.global.torch.*;
import static org.bytedeco.pytorch.global.torch.ArtifactKind;

public class RecommendAOTIPT2Test {

    private static int failures = 0;
    private static int checks = 0;
    private static int modelsOk = 0;
    private static int modelsTotal = 0;

    // ------------------------------------------------------------------
    // 小工具
    // ------------------------------------------------------------------

    private static void check(boolean ok, String what) {
        checks++;
        System.out.println((ok ? "  OK   " : "  FAIL ") + what);
        if (!ok) failures++;
    }

    private static String trim(String s) {
        return s == null ? "" : s.trim();
    }

    /** 造一个 [B] 的 int64 稀疏特征（embedding 的索引）。 */
    private static Tensor sparseIdx(int batch, long vocab) {
        return torch.randint(0L, vocab, new long[]{batch});
    }

    /** 造一个 [B, D] 的 float 稠密特征。 */
    private static Tensor denseVal(int batch, int dim) {
        return torch.randn(new long[]{batch, dim});
    }

    /** 造一个 [B, L] 的 int64 序列特征（历史行为序列的 token 索引）。 */
    private static Tensor seqIdx(int batch, long vocab, int len) {
        return torch.randint(0L, vocab, new long[]{batch, len});
    }

    /** 求两个张量的最大逐元素偏差（float）。 */
    private static float maxDiff(Tensor a, Tensor b) {
        try {
            // eager 与 AOTI 的输出可能不在同一个设备上（多设备对比时），
            // 先统一搬到 CPU 再算差值。
            Tensor ac = a.contiguous().cpu();
            Tensor bc = b.contiguous().cpu();
            Tensor d = torch.sub(ac, bc);
            Tensor m = torch.abs(d).max();
            return (float) m.item().toDouble();
        } catch (Throwable t) {
            return Float.MAX_VALUE;
        }
    }

    // ------------------------------------------------------------------
    // 一个被测模型：eager 模块 + 摊平的示例输入 + 输入名字 + forward 逻辑
    // ------------------------------------------------------------------

    /**
     * 被测模型的描述。
     *
     * <p>{@code inputNames[i]} 对应 {@code flatInputs[i]}；forward 回调按这个
     * 顺序把它们还原成 Map 交给模型。
     */
    private static final class Case {
        final String name;
        final Module model;
        final List<String> inputNames;
        final Tensor[] flatInputs;
        /** forward 的实现：拿到还原好的 Map 后调用模型。 */
        final MapForward forward;

        interface MapForward {
            Tensor call(Module m, Map<String, Tensor> batch);
        }

        Case(String name, Module model, List<String> inputNames, Tensor[] flatInputs,
             MapForward forward) {
            this.name = name;
            this.model = model;
            this.inputNames = inputNames;
            this.flatInputs = flatInputs;
            this.forward = forward;
        }
    }

    /** 把摊平的输入还原成 Map。 */
    private static Map<String, Tensor> unflatten(Case c, TensorVector ins) {
        Map<String, Tensor> batch = new LinkedHashMap<String, Tensor>();
        for (int i = 0; i < c.inputNames.size() && i < ins.size(); i++) {
            batch.put(c.inputNames.get(i), ins.get(i));
        }
        return batch;
    }

    /**
     * 定位 libtorch 的 include / lib 目录。
     *
     * <p>优先用环境变量 TORCH_INCLUDE_DIR / TORCH_LIB_DIR；否则按本仓库的
     * 构建布局（{@code <repo>/pytorch/cppbuild/<platform>/pytorch/torch/...}）
     * 推断。
     */
    private static String torchIncludeDir() {
        String s = System.getenv("TORCH_INCLUDE_DIR");
        if (s != null && !s.isEmpty()) return s;
        return repoPath("cppbuild/" + platform() + "/pytorch/torch/include");
    }

    private static String torchLibDir() {
        String s = System.getenv("TORCH_LIB_DIR");
        if (s != null && !s.isEmpty()) return s;
        return repoPath("cppbuild/" + platform() + "/pytorch/torch/lib");
    }

    /** 从当前工作目录向上找 pytorch 模块目录。 */
    private static String repoPath(String rel) {
        File d = new File(".").getAbsoluteFile();
        for (int i = 0; i < 6 && d != null; i++) {
            File cand = new File(new File(d, "pytorch"), rel);
            if (cand.exists()) return cand.getAbsolutePath();
            d = d.getParentFile();
        }
        return rel;
    }

    private static String platform() {
        String os = System.getProperty("os.name").toLowerCase();
        String arch = System.getProperty("os.arch").toLowerCase();
        String p = os.contains("mac") ? "macosx" : (os.contains("linux") ? "linux" : os);
        if (arch.contains("aarch64") || arch.contains("arm64")) p += "-arm64";
        else if (arch.contains("x86_64") || arch.contains("amd64")) p += "-x86_64";
        return p;
    }

    // ------------------------------------------------------------------
    // 单个模型的完整验证
    // ------------------------------------------------------------------

    private static void runCase(Case c, String outDir, AOTIExporter.Device dev) {
        modelsTotal++;
        System.out.println("\n=== 模型: " + c.name + " ===");
        try {
            // ---- 1. eager 参考输出 ----
            Map<String, Tensor> batch = new LinkedHashMap<String, Tensor>();
            for (int i = 0; i < c.inputNames.size(); i++) {
                batch.put(c.inputNames.get(i), c.flatInputs[i]);
            }
            Tensor eagerOut = c.forward.call(c.model, batch);
            System.out.println("  eager 输出形状: " + Arrays.toString(eagerOut.sizes().vec().get()));

            // ---- 2. 导出 .pt2 ----
            String modelName = c.name.replace('-', '_').replace('.', '_');
            AOTIExporter.Options opt = new AOTIExporter.Options()
                    .outputDir(outDir)
                    .modelName(modelName)
                    .device(dev)
                    .torchIncludeDir(torchIncludeDir())
                    .torchLibDir(torchLibDir())
                    .verbose(Boolean.getBoolean("aoti.verbose"));

            final Case cc = c;
            ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
                @Override
                public Tensor call(Module m, TensorVector ins) {
                    return cc.forward.call(cc.model, unflatten(cc, ins));
                }
            };

            AOTIExporter.Result res = AOTIExporter.exportMulti(
                    c.model, c.flatInputs, fn, opt);
            File pt2File = new File(res.pt2Path);
            check(pt2File.exists() && pt2File.length() > 0,
                    ".pt2 已生成 (" + pt2File.length() + " 字节)");
            System.out.println("  so   = " + res.soPath);
            System.out.println("  pt2  = " + res.pt2Path);
            System.out.println("  cpp  = " + res.wrapperCppPath);
            System.out.println("  numInputs=" + res.numInputs + " numOutputs=" + res.numOutputs);
            check(res.numInputs == c.flatInputs.length,
                    "numInputs == " + c.flatInputs.length + " (实际 " + res.numInputs + ")");

            // ---- 3. 校验包结构完整性 ----
            List<String> entries = AOTIExporter.listEntries(pt2File);
            String modelDir = "data/aotinductor/" + modelName + "/";
            boolean structureOk = true;
            structureOk &= entries.contains("archive_format");
            structureOk &= entries.contains("archive_version");
            structureOk &= entries.contains(".data/version");
            structureOk &= entries.contains("byteorder");
            structureOk &= entries.contains(".data/serialization_id");
            structureOk &= entries.contains(modelDir + modelName + ".wrapper.so");
            structureOk &= entries.contains(modelDir + modelName + ".wrapper.cpp");
            structureOk &= entries.contains(modelDir + modelName + ".wrapper_metadata.json");
            check(structureOk, "包结构完整（8 项必需条目齐全）");
            if (!structureOk) {
                System.out.println("  条目: " + entries);
            }

            check("pt2".equals(trim(AOTIExporter.readTextEntry(pt2File, "archive_format"))),
                    "archive_format == pt2");
            check("0".equals(trim(AOTIExporter.readTextEntry(pt2File, "archive_version"))),
                    "archive_version == 0");
            check("6".equals(trim(AOTIExporter.readTextEntry(pt2File, ".data/version"))),
                    ".data/version == 6");
            check("little".equals(trim(AOTIExporter.readTextEntry(pt2File, "byteorder"))),
                    "byteorder == little");
            String sid = trim(AOTIExporter.readTextEntry(pt2File, ".data/serialization_id"));
            check(sid.length() == 40, ".data/serialization_id 是 40 位 (实际 " + sid.length() + ")");
            String meta = AOTIExporter.readTextEntry(pt2File,
                    modelDir + modelName + ".wrapper_metadata.json");
            check(meta != null && meta.contains("AOTI_DEVICE_KEY"),
                    "wrapper_metadata 含 AOTI_DEVICE_KEY");
            check(meta != null && meta.contains("AOTI_CPU_ISA"),
                    "wrapper_metadata 含 AOTI_CPU_ISA");
            // AOTI_DEVICE_KEY 必须与导出设备一致（分布式后端映射到硬件设备）。
            String expectKey = dev.aotiDeviceKey();
            check(meta != null && meta.contains("\"AOTI_DEVICE_KEY\": \"" + expectKey + "\""),
                    "AOTI_DEVICE_KEY == " + expectKey);
            check(AOTIExporter.detectKind(pt2File) == ArtifactKind.AOTI_PT2,
                    "detectKind == AOTI_PT2");

            // ---- 4. 加载推理 + 数值比对 ----
            AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                    pt2File.getAbsolutePath(), modelName,
                    /*run_single_threaded=*/false, /*num_runners=*/1L,
                    /*device_index=*/(byte) -1, /*use_stream_affinity=*/false);
            TensorVector inputs = new TensorVector();
            for (Tensor t : c.flatInputs) inputs.push_back(t);
            TensorVector outputs = loader.run(inputs);
            check(outputs.size() == 1, "输出个数 == 1 (实际 " + outputs.size() + ")");

            Tensor got = outputs.get(0);
            System.out.println("  AOTI 输出形状: " + Arrays.toString(got.sizes().vec().get()));
            check(Arrays.equals(eagerOut.sizes().vec().get(), got.sizes().vec().get()),
                    "输出形状与 eager 一致");

            float diff = maxDiff(eagerOut, got);
            System.out.println("  与 eager 最大偏差: " + diff);
            check(diff < 1e-4f, "推理数值与 eager 一致 (maxdiff=" + diff + ")");

            modelsOk++;
        } catch (Throwable t) {
            System.out.println("  FAIL 模型 " + c.name + " 异常: " + t);
            t.printStackTrace();
            failures++;
        }
    }

    // ------------------------------------------------------------------
    // 10 个模型
    // ------------------------------------------------------------------

    private static List<Case> buildCases() {
        List<Case> cases = new ArrayList<Case>();
        final String device = DeviceSupport.backend();
        final int B = 8;

        // ---- 1. DeepFM（排序，Map 单输入）----
        {
            List<SparseFeature> feats = Arrays.asList(
                    Features.sparse("user_id", 1000, 8),
                    Features.sparse("item_id", 1000, 8),
                    Features.sparse("cate_id", 100, 8));
            DeepFM m = new DeepFM(feats, feats, 8, new long[]{16L, 8L}, 0.0f, device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 1000), sparseIdx(B, 1000), sparseIdx(B, 100) };
            cases.add(new Case("DeepFM", m,
                    Arrays.asList("user_id", "item_id", "cate_id"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            return ((DeepFM) mod).forward(b);
                        }
                    }));
        }

        // ---- 2. DCN（排序，Map 单输入）----
        {
            List<SparseFeature> feats = Arrays.asList(
                    Features.sparse("user_id", 1000, 8),
                    Features.sparse("item_id", 1000, 8),
                    Features.sparse("cate_id", 100, 8));
            DCN m = new DCN(feats, 8, 2, new long[]{16L, 8L}, 0.0f, device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 1000), sparseIdx(B, 1000), sparseIdx(B, 100) };
            cases.add(new Case("DCN", m,
                    Arrays.asList("user_id", "item_id", "cate_id"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            return ((DCN) mod).forward(b);
                        }
                    }));
        }

        // ---- 3. AutoInt（排序，稀疏 + 稠密两路输入）----
        {
            List<Feature> sparse = Arrays.asList(
                    (Feature) Features.sparse("user_id", 1000, 8),
                    (Feature) Features.sparse("item_id", 1000, 8));
            List<Feature> dense = Arrays.asList(
                    (Feature) Features.dense("price"),
                    (Feature) Features.dense("ctr"));
            AutoInt m = new AutoInt(sparse, dense, 2, 1, new long[]{16L, 8L}, 0.0f, true, device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 1000), sparseIdx(B, 1000),
                            denseVal(B, 1), denseVal(B, 1) };
            cases.add(new Case("AutoInt", m,
                    Arrays.asList("user_id", "item_id", "price", "ctr"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            Map<String, Tensor> sp = new LinkedHashMap<String, Tensor>();
                            Map<String, Tensor> dn = new LinkedHashMap<String, Tensor>();
                            sp.put("user_id", b.get("user_id"));
                            sp.put("item_id", b.get("item_id"));
                            dn.put("price", b.get("price"));
                            dn.put("ctr", b.get("ctr"));
                            return ((AutoInt) mod).forward(sp, dn);
                        }
                    }));
        }

        // ---- 4. AFM（排序，注意力因子化机）----
        {
            List<SparseFeature> feats = Arrays.asList(
                    Features.sparse("f1", 100, 8),
                    Features.sparse("f2", 100, 8),
                    Features.sparse("f3", 100, 8));
            AFM m = new AFM(feats, 8, 16, 0.0f, device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 100), sparseIdx(B, 100), sparseIdx(B, 100) };
            cases.add(new Case("AFM", m, Arrays.asList("f1", "f2", "f3"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            return ((AFM) mod).forward(b);
                        }
                    }));
        }

        // ---- 5. SharedBottom（多任务）----
        {
            List<Feature> feats = Arrays.asList(
                    (Feature) Features.sparse("user_id", 1000, 8),
                    (Feature) Features.sparse("item_id", 1000, 8));
            SharedBottom m = new SharedBottom(feats,
                    Arrays.asList("classification", "regression"),
                    Collections.singletonMap("dims", Arrays.asList(16L, 8L)),
                    Arrays.asList(Collections.<String, Object>emptyMap(),
                            Collections.<String, Object>emptyMap()),
                    device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 1000), sparseIdx(B, 1000) };
            cases.add(new Case("SharedBottom", m, Arrays.asList("user_id", "item_id"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            return ((SharedBottom) mod).forward(b);
                        }
                    }));
        }

        // ---- 6. MMOE（多任务混合专家）----
        {
            List<Feature> feats = Arrays.asList(
                    (Feature) Features.sparse("user_id", 1000, 8),
                    (Feature) Features.sparse("item_id", 1000, 8));
            MMOE m = new MMOE(feats,
                    Arrays.asList("classification", "regression"),
                    2, Collections.<String, Object>emptyMap(),
                    Arrays.asList(Collections.<String, Object>emptyMap(),
                            Collections.<String, Object>emptyMap()),
                    device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 1000), sparseIdx(B, 1000) };
            cases.add(new Case("MMOE", m, Arrays.asList("user_id", "item_id"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            return ((MMOE) mod).forward(b);
                        }
                    }));
        }

        // ---- 7. ESMM（多任务：全空间多任务模型）----
        {
            List<Feature> user = Arrays.asList((Feature) Features.sparse("user_id", 1000, 8));
            List<Feature> item = Arrays.asList((Feature) Features.sparse("item_id", 1000, 8));
            ESMM m = new ESMM(user, item,
                    Collections.<String, Object>emptyMap(),
                    Collections.<String, Object>emptyMap(),
                    device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 1000), sparseIdx(B, 1000) };
            cases.add(new Case("ESMM", m, Arrays.asList("user_id", "item_id"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            return ((ESMM) mod).forward(b);
                        }
                    }));
        }

        // ---- 8. DSSM（匹配，双塔）----
        {
            List<Feature> user = Arrays.asList((Feature) Features.sparse("u_id", 1000, 8));
            List<Feature> item = Arrays.asList((Feature) Features.sparse("i_id", 1000, 8));
            DSSM m = new DSSM(user, item, 8, new long[]{16L, 8L}, 0.0f, device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 1000), sparseIdx(B, 1000) };
            cases.add(new Case("DSSM", m, Arrays.asList("u_id", "i_id"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            Map<String, Tensor> uf = new LinkedHashMap<String, Tensor>();
                            Map<String, Tensor> itf = new LinkedHashMap<String, Tensor>();
                            uf.put("u_id", b.get("u_id"));
                            itf.put("i_id", b.get("i_id"));
                            return ((DSSM) mod).forward(uf, itf);
                        }
                    }));
        }

        // ---- 9. NCF（匹配，神经协同过滤）----
        {
            List<SparseFeature> feats = Arrays.asList(
                    Features.sparse("user_id", 1000, 8),
                    Features.sparse("item_id", 1000, 8),
                    Features.sparse("cate_id", 100, 8));
            NCF m = new NCF(feats, 0, 1, 8, new long[]{16L, 8L}, 0.0f, device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 1000), sparseIdx(B, 1000), sparseIdx(B, 100) };
            cases.add(new Case("NCF", m, Arrays.asList("user_id", "item_id", "cate_id"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            return ((NCF) mod).forward(b);
                        }
                    }));
        }

        // ---- 10. GRU4Rec（匹配，序列）----
        {
            List<Feature> user = Arrays.asList((Feature) Features.sparse("user_id", 1000, 8));
            List<Feature> hist = Arrays.asList((Feature) Features.sequence("hist_id", 1000, 8, "mean"));
            List<Feature> item = Arrays.asList((Feature) Features.sparse("item_id", 1000, 8));
            GRU4Rec m = new GRU4Rec(user, hist, item, null,
                    Collections.<String, Object>emptyMap(), 1.0f, device);
            m.eval();
            Tensor[] in = { sparseIdx(B, 1000), seqIdx(B, 1000, 5), sparseIdx(B, 1000) };
            cases.add(new Case("GRU4Rec", m,
                    Arrays.asList("user_id", "hist_id", "item_id"), in,
                    new Case.MapForward() {
                        @Override public Tensor call(Module mod, Map<String, Tensor> b) {
                            return ((GRU4Rec) mod).forward(b);
                        }
                    }));
        }

        return cases;
    }

    // ------------------------------------------------------------------
    // main
    // ------------------------------------------------------------------

    public static void main(String[] args) throws Exception {
        String outDir = args.length > 0 ? args[0] : "/tmp/aoti_recommend_pt2";
        // 第二个参数是导出设备：cpu / mps / cuda / xpu（默认 cpu）。
        String devName = args.length > 1 ? args[1] : "cpu";
        new File(outDir).mkdirs();

        AOTIExporter.Device dev = AOTIExporter.Device.parse(devName);
        System.out.println("导出设备 = " + dev
                + " (AOTI_DEVICE_KEY = " + dev.aotiDeviceKey() + ")");
        if (!AOTIExporter.isDeviceAvailable(dev)) {
            System.out.println("设备 " + dev + " 在当前进程不可用，跳过。");
            System.exit(0);
        }

        // eager 模型也建在同一个设备上，这样 eager 与 AOTI 的对比才有意义。
        DeviceSupport.setDevice(devName);
        System.out.println("backend = " + DeviceSupport.backend());

        List<Case> cases = buildCases();
        System.out.println("共 " + cases.size() + " 个模型待验证");

        for (Case c : cases) {
            runCase(c, outDir, dev);
        }

        System.out.println("\n==========================================");
        System.out.println("模型通过: " + modelsOk + "/" + modelsTotal);
        System.out.println("检查项: " + checks + "，失败: " + failures);
        System.out.println(failures == 0 ? "PASS 全部通过" : "FAIL " + failures + " 项失败");
        System.out.println("==========================================");
        System.exit(failures == 0 ? 0 : 1);
    }
}
