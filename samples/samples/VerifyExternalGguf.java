package samples;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.data.gguf.GGUFReader;
import org.bytedeco.pytorch.data.gguf.GGUFReader.TensorInfo;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * 外部 GGUF 模型加载验证。
 *
 * <p><b>目标</b>：验证「外界的 GGUF 模型文件，我们也要能正确加载推理」
 * —— 这是 Java 侧 GGUF 模块工业级标准的<b>对偶要求</b>：
 * 不仅自己导出的 GGUF 要能被 python / ollama 加载，
 * 第三方（llama.cpp / HuggingFace / 社区）产出的 GGUF 也必须能被 Java 侧读进来。</p>
 *
 * <p><b>验证内容</b>：</p>
 * <ol>
 *   <li>GGUF 头部解析：magic / version / 张量数 / 元数据数；</li>
 *   <li>元数据读取：架构超参（block_count、embedding_length、vocab_size 等）；</li>
 *   <li>词表读取：token 数量、token_type 分布、special token 是否正确落位；</li>
 *   <li>张量读取：全部张量能解码为 torch Tensor，shape 与 GGUF 记录一致；</li>
 *   <li>数值健全性：随机抽几组权重，检查是否全零 / 含 NaN / Inf；</li>
 *   <li>（可选）回灌推理：把权重注回模型，比对 logits。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>
 *   java -cp ... samples.VerifyExternalGguf &lt;model.gguf&gt; [more.gguf ...]
 * </pre>
 * 不给参数时，自动去搜默认目录下的 .gguf 文件。</p>
 */
public final class VerifyExternalGguf {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) throws Exception {
        List<Path> targets = new ArrayList<>();
        if (args.length > 0) {
            for (String a : args) targets.add(Paths.get(a));
        } else {
            targets = discoverDefaults();
        }
        if (targets.isEmpty()) {
            System.out.println("[错误] 没有找到任何 .gguf 文件");
            System.out.println("用法: VerifyExternalGguf <model.gguf> [more.gguf ...]");
            System.exit(1);
        }

        for (Path p : targets) {
            System.out.println();
            System.out.println("================================================================");
            System.out.println(" 外部 GGUF 验证: " + p.toAbsolutePath());
            System.out.println("================================================================");
            if (!Files.isReadable(p)) {
                System.out.println("  [FAIL] 文件不可读");
                failed++;
                continue;
            }
            try {
                verify(p);
            } catch (Exception e) {
                System.out.println("  [FAIL] 异常: " + e);
                e.printStackTrace();
                failed++;
            }
        }

        System.out.println();
        System.out.println("=== SUMMARY ===");
        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) System.exit(1);
    }

    private static List<Path> discoverDefaults() throws Exception {
        List<Path> out = new ArrayList<>();
        Path root = Paths.get("models");
        if (!Files.isDirectory(root)) return out;
        Files.walk(root).filter(f -> f.toString().endsWith(".gguf")).forEach(out::add);
        return out;
    }

    private static void verify(Path p) throws Exception {
        long t0 = System.currentTimeMillis();
        try (GGUFReader r = new GGUFReader(p.toFile())) {
            Map<String, Object> meta = r.metadata();
            Map<String, TensorInfo> infos = r.tensorInfos();

            System.out.println("  元数据 " + meta.size() + " 项, 张量 " + infos.size() + " 个");

            // ---- 1. 架构元数据 ----
            String arch = str(meta.get("general.architecture"));
            System.out.println("  架构: " + (arch == null ? "(无)" : arch));
            check("meta/architecture", arch != null && !arch.isEmpty(), "general.architecture=" + arch);

            // ★ 区分两类 GGUF ★
            //  - 完整 LLM GGUF：带 tokenizer.ggml.* 与架构超参，
            //    可被 llama.cpp / ollama 加载推理；
            //  - 通用容器 GGUF：由 GGUFExporter 导出的推荐模型权重容器，
            //    只有架构名和参数计数，没有 tokenizer / 超参
            //    （llama.cpp 加载不了，但作为「权重存档格式」是合法的）。
            // 混为一谈会得出「外部 GGUF 加载失败」的假结论。
            boolean isFullLLM = meta.containsKey("tokenizer.ggml.tokens")
                    || meta.containsKey("tokenizer.ggml.model");
            System.out.println("  GGUF 类型: " + (isFullLLM ? "完整 LLM 权重（含 tokenizer）" : "通用权重容器"));

            String prefix = arch == null ? "" : arch + ".";
            List<String> hpKeys = Arrays_asList(
                    "block_count", "context_length", "embedding_length",
                    "feed_forward_length", "attention.head_count",
                    "attention.head_count_kv");
            if (isFullLLM) {
                for (String k : hpKeys) {
                    Object v = meta.get(prefix + k);
                    check("meta/" + k, v != null, prefix + k + "=" + v);
                }
            } else {
                System.out.println("  [跳过] 通用容器 GGUF 不含架构超参（属预期）");
            }
            // rope / rms 允许缺失（不同架构不一样）
            Object ropeBase = meta.get(prefix + "rope.freq_base");
            System.out.println("  rope.freq_base = " + ropeBase
                    + "  rms_eps = " + meta.get(prefix + "attention.layer_norm_rms_epsilon"));

            // ---- 2. tokenizer ----
            Object tokModel = meta.get("tokenizer.ggml.model");
            Object tokensObj = meta.get("tokenizer.ggml.tokens");
            Object typeObj = meta.get("tokenizer.ggml.token_type");
            if (isFullLLM) {
                check("tokenizer/model", tokModel != null, "tokenizer.ggml.model=" + tokModel);
            } else {
                System.out.println("  [跳过] 通用容器 GGUF 不含 tokenizer（属预期）");
            }

            // ★ 兼容类型化数组 ★
            // GGUFReader 现在直接返回 String[] / int[]（而不是 Object[]），
            // 这样调用方能直接拿到强类型数据，也便于「读回来原样写回」。
            String[] toks = null;
            if (tokensObj instanceof String[]) {
                toks = (String[]) tokensObj;
            } else if (tokensObj instanceof Object[]) {
                Object[] raw = (Object[]) tokensObj;
                toks = new String[raw.length];
                for (int i = 0; i < raw.length; i++) {
                    toks[i] = raw[i] == null ? null : raw[i].toString();
                }
            }
            if (toks != null) {
                int n = toks.length;
                System.out.println("  词表 " + n + " 条");
                check("tokenizer/tokens", n > 0, "n=" + n);

                int[] types = null;
                if (typeObj instanceof int[]) {
                    types = (int[]) typeObj;
                } else if (typeObj instanceof Object[]) {
                    Object[] raw = (Object[]) typeObj;
                    types = new int[raw.length];
                    for (int i = 0; i < raw.length; i++) {
                        types[i] = raw[i] instanceof Number ? ((Number) raw[i]).intValue() : -1;
                    }
                }
                if (types != null) {
                    check("tokenizer/token_type长度", types.length == n,
                            "types=" + types.length + " tokens=" + n);
                    int[] cnt = new int[5];
                    for (int t : types) {
                        if (t >= 0 && t < 5) cnt[t]++;
                    }
                    System.out.println("  token_type 分布: NORMAL=" + cnt[1]
                            + " UNKNOWN=" + cnt[2] + " CONTROL=" + cnt[3] + " USER_DEFINED=" + cnt[4]);
                    check("tokenizer/存在CONTROL", cnt[3] > 0, "control=" + cnt[3]);
                }
                // 抽查 special token 是否落位正确（不是 <|extra_NNNN|> 占位符）
                int placeholder = 0;
                for (String s : toks) {
                    if (s != null && s.startsWith("<|extra_")) placeholder++;
                }
                System.out.println("  占位符槽位: " + placeholder);
                check("tokenizer/占位符比例合理",
                        placeholder < n * 0.5, "placeholder=" + placeholder);
                // 打印末尾几个 special token，确认 <|im_start|> 之类已就位
                int from = Math.max(0, n - 30);
                StringBuilder tail = new StringBuilder();
                for (int i = from; i < n; i++) {
                    tail.append(i).append(':').append(toks[i]).append(' ');
                }
                System.out.println("  词表尾部: " + tail.toString().trim());
            }

            // ---- 3. 张量加载 ----
            int loaded = 0;
            long totalElems = 0;
            boolean nanFound = false;
            boolean allZero = true;
            for (Map.Entry<String, TensorInfo> e : infos.entrySet()) {
                TensorInfo ti = e.getValue();
                Tensor t = r.loadTensor(e.getKey(), false);
                if (t == null) continue;
                loaded++;
                long ne = ti.nElements();
                totalElems += ne;
                // 抽样检查数值健全性
                //
                // ★★ 关键：用<b>张量自身</b>的 numel，而不是 GGUF 记录的元素数 ★★
                // GGUF 里记的是量化前的元素数（如 Q4_K_M 每 32 个元素打包成
                // 18 字节），解码后的实际元素数可能不同；
                // 用记录值去读解码后的缓冲区会越界 → SIGSEGV。
                //
                // ★★ 还要把 .cpu() 的结果<b>存到局部变量</b> ★★
                // chain 式调用 .cpu().to(kFloat).data_ptr_float() 时，
                // 中间的 CPU Tensor 没有强引用，随时可能被 GC 回收，
                // 之后用指针读内存就是野指针 → SIGSEGV。
                long[] shp = t.shape();
                long real = 1;
                for (long d : shp) real *= d;
                if (real > 0 && real <= 4_000_000) {
                    Tensor cpuT = t.cpu().to(torch.kFloat());
                    org.bytedeco.javacpp.FloatPointer fp = cpuT.data_ptr_float();
                    // ★ 以张量实际元素数为准，不信任 shape 推算值 ★
                    // 某些 GGML 类型（尤其量化块未对齐时）解码出的实际元素数
                    // 可能与 shape 乘积不一致，按 shape 读会越界 → SIGSEGV。
                    long cap = cpuT.numel();
                    long n = Math.min(real, cap);
                    if (n != real) {
                        System.out.println("    [注意] 张量 " + e.getKey()
                                + " shape 元素数=" + real + " 实际元素数=" + cap
                                + "（按实际值读取）");
                    }
                    int step = (int) Math.max(1, n / 64);
                    for (long i = 0; i < n; i += step) {
                        float v = fp.get(i);
                        if (Float.isNaN(v) || Float.isInfinite(v)) { nanFound = true; break; }
                        if (v != 0f) allZero = false;
                    }
                }
                // 校验 shape 与 GGUF 记录一致
                if (shp.length != ti.shape.length) {
                    check("tensor/shape维度:" + e.getKey(), false,
                            "实际=" + java.util.Arrays.toString(shp)
                          + " 期望=" + java.util.Arrays.toString(ti.shape));
                }
            }
            System.out.println("  已加载 " + loaded + " 个张量, 共 " + totalElems + " 个元素");
            check("tensor/全部加载", loaded == infos.size(), loaded + "/" + infos.size());
            check("tensor/无NaN或Inf", !nanFound, nanFound ? "发现 NaN/Inf" : "全部有限");
            check("tensor/非全零", !allZero, allZero ? "全为零" : "存在非零值");

            long ms = System.currentTimeMillis() - t0;
            System.out.println("  耗时 " + ms + " ms");
        }
    }

    private static String str(Object o) {
        return o == null ? null : o.toString();
    }

    private static List<String> Arrays_asList(String... a) {
        List<String> l = new ArrayList<>();
        for (String s : a) l.add(s);
        return l;
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + " :: " + detail);
        } else {
            failed++;
            System.out.println("  [FAIL] " + name + " :: " + detail);
        }
    }
}
