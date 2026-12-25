/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamafactory.extras.tools;

import org.bytedeco.pytorch.llm.llamafactory.data.DatasetInfoRegistry;
import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * The {@code check_env.py} counterpart: the pre-flight health check.
 *
 * <h2>Why this matters more in Java than in Python</h2>
 * <p>The Python version checks the Python packages. This port checks the
 * <b>Java</b> side of the same pipeline: the native torch library, the
 * accelerator, the checkpoint's completeness, the dataset manifest and
 * — most importantly — the consistency between the {@code <image>} tag
 * count and the number of images in every sample.</p>
 *
 * <h2>★ The tag/image consistency check</h2>
 * <p>A sample whose {@code <image>} tag count differs from its image count
 * is a <b>guaranteed</b> training failure: the encoder cannot expand the
 * placeholders, so it either throws at encode time or — worse — the visual
 * features land on the wrong tokens. Upstream detects this in
 * {@code check_env.py}; without it the error surfaces minutes later, inside
 * the trainer, as an unrelated-looking shape mismatch.</p>
 *
 * <p>Exit code 1 means at least one FAIL must be fixed first.</p>
 */
public final class EnvChecker {

    /** The severity of a finding. */
    public enum Level { OK, WARN, FAIL }

    /** One finding. */
    public static final class Finding {
        public final Level level;
        public final String message;

        Finding(Level level, String message) {
            this.level = level;
            this.message = message;
        }
    }

    /** The report. */
    public static final class Report {
        /** The findings, grouped by section. */
        public final Map<String, List<Finding>> sections = new LinkedHashMap<>();
        /** The number of FAIL findings. */
        public int fails;
        /** The number of WARN findings. */
        public int warns;

        void add(String section, Level level, String message) {
            sections.computeIfAbsent(section, k -> new ArrayList<>())
                    .add(new Finding(level, message));
            if (level == Level.FAIL) fails++;
            else if (level == Level.WARN) warns++;
        }

        void ok(String section, String message) { add(section, Level.OK, message); }
        void warn(String section, String message) { add(section, Level.WARN, message); }
        void fail(String section, String message) { add(section, Level.FAIL, message); }

        /** Whether the check passed (no FAIL). */
        public boolean passed() { return fails == 0; }
    }

    private EnvChecker() {}

    /**
     * Runs the check.
     *
     * @param modelPath the checkpoint directory
     * @param dataDir   the dataset directory ({@code dataset_info.json})
     */
    public static Report check(Path modelPath, Path dataDir) {
        Report r = new Report();

        // ---- 1. the native runtime ------------------------------------
        String section = "1. 运行环境";
        try {
            Class.forName("org.bytedeco.pytorch.global.torch");
            r.ok(section, "JavaCPP torch 绑定已加载");
        } catch (Throwable t) {
            r.fail(section, "torch 原生库不可用: " + t.getMessage());
        }
        try {
            org.bytedeco.pytorch.Device dev =
                    org.bytedeco.pytorch.llm.transformers.modeling.Qwen2_5_VLForConditionalGeneration.bestDevice();
            r.ok(section, "加速器: " + (dev == null ? "cpu" : dev.toString()));
        } catch (Throwable t) {
            r.warn(section, "无法探测加速器: " + t.getMessage());
        }
        r.ok(section, "Java 版本: " + System.getProperty("java.version")
                + " · OS: " + System.getProperty("os.name"));

        // ---- 2. the checkpoint ------------------------------------------
        section = "2. 模型权重";
        if (modelPath == null || !Files.isDirectory(modelPath)) {
            r.fail(section, "模型路径不存在: "
                    + (modelPath == null ? "<null>" : modelPath.toAbsolutePath()));
        } else {
            r.ok(section, "路径: " + modelPath.toAbsolutePath());
            Path cfg = modelPath.resolve("config.json");
            if (!Files.isRegularFile(cfg)) {
                r.fail(section, "缺少 config.json，权重可能没下载完整");
            } else {
                try {
                    Object decoded = Json.decode(Files.readString(cfg, StandardCharsets.UTF_8));
                    if (decoded instanceof Map<?, ?> m) {
                        Object arch = m.get("architectures");
                        List<String> archs = new ArrayList<>();
                        if (arch instanceof List<?> l) {
                            for (Object o : l) archs.add(String.valueOf(o));
                        } else if (arch != null) {
                            archs.add(String.valueOf(arch));
                        }
                        boolean vl = false;
                        for (String a : archs) {
                            if (a.contains("Qwen2_5_VL")) vl = true;
                        }
                        if (vl) {
                            r.ok(section, "结构匹配: " + archs);
                        } else {
                            r.fail(section, "config.json 的 architectures 是 " + archs
                                    + "，不是 Qwen2.5-VL");
                        }
                        Object mt = m.get("model_type");
                        if ("qwen2_5_vl".equals(String.valueOf(mt))) {
                            r.ok(section, "model_type = qwen2_5_vl（模板路由到 qwen2_vl）");
                        } else {
                            r.warn(section, "model_type = " + mt
                                    + "，请确认不是 Qwen2-VL 旧版权重");
                        }
                    }
                } catch (Exception e) {
                    r.fail(section, "config.json 解析失败: " + e.getMessage());
                }
            }
            boolean hasTokenizer = false;
            for (String f : new String[]{"tokenizer.json", "tokenizer_config.json",
                    "preprocessor_config.json", "chat_template.json"}) {
                if (Files.isRegularFile(modelPath.resolve(f))) {
                    hasTokenizer = true;
                    break;
                }
            }
            if (!hasTokenizer) {
                r.fail(section, "缺少 tokenizer / preprocessor 配置文件");
            } else {
                r.ok(section, "tokenizer 与 preprocessor 配置齐全");
            }

            long shards = 0;
            double gb = 0;
            try (java.util.stream.Stream<Path> s = Files.list(modelPath)) {
                for (Path p : s.toList()) {
                    String n = p.getFileName().toString();
                    if (n.endsWith(".safetensors") || n.startsWith("pytorch_model")
                            && n.endsWith(".bin")) {
                        shards++;
                        gb += Files.size(p) / (1024.0 * 1024.0 * 1024.0);
                    }
                }
            } catch (IOException ignored) {
                // The listing is best-effort.
            }
            if (shards == 0) {
                r.fail(section, "找不到 safetensors / bin 权重分片");
            } else {
                r.ok(section, String.format(java.util.Locale.ROOT,
                        "权重分片 %d 个，共 %.1f GB", shards, gb));
            }
        }

        // ---- 3. the dataset ---------------------------------------------
        section = "3. 数据集";
        Path manifest = dataDir == null ? null : dataDir.resolve("dataset_info.json");
        if (manifest == null || !Files.isRegularFile(manifest)) {
            r.fail(section, "dataset_info.json 不存在: "
                    + (manifest == null ? "<null>" : manifest.toAbsolutePath()));
        } else {
            try {
                DatasetInfoRegistry.Registry registry = DatasetInfoRegistry.load(dataDir);
                r.ok(section, "注册的数据集: " + registry.names());
                for (DatasetInfoRegistry.Entry e : registry.entries().values()) {
                    List<Map<String, Object>> rows =
                            DatasetInfoRegistry.readRows(registry, e);
                    int images = 0;
                    int mismatches = 0;
                    int missing = 0;
                    String convCol = e.conversationColumn();
                    String imgCol = e.imageColumn();
                    for (Map<String, Object> row : rows) {
                        Object conv = row.get(convCol);
                        int tags = DatasetInfoRegistry.countImageTags(
                                conv instanceof List<?> l ? messages(l) : null);
                        Object imgs = row.get(imgCol);
                        int n = imgs instanceof List<?> l ? l.size() : (imgs == null ? 0 : 1);
                        if (tags != n) mismatches++;
                        images += n;
                        if (imgs instanceof List<?> l) {
                            for (Object item : l) {
                                if (item != null && !Files.exists(Path.of(String.valueOf(item)))) {
                                    missing++;
                                }
                            }
                        }
                    }
                    r.ok(section, e.name() + ": " + rows.size() + " 条样本，图片 "
                            + images + " 张");
                    if (mismatches > 0) {
                        r.fail(section, e.name() + ": " + mismatches
                                + " 条样本的 <image> 标签数与 images 数不一致（训练必报错）");
                    }
                    if (missing > 0) {
                        r.fail(section, e.name() + ": " + missing + " 张图片路径失效");
                    }
                }
            } catch (IOException e) {
                r.fail(section, "数据集读取失败: " + e.getMessage());
            }
        }

        // ---- 4. the Java side of LLaMA-Factory --------------------------
        section = "4. LLaMA-Factory (Java)";
        boolean haveTemplate = false;
        try {
            Class.forName("org.bytedeco.pytorch.llm.llamafactory.data.template.TemplateRegistry");
            haveTemplate = true;
        } catch (Throwable ignored) {
            // Reported below.
        }
        if (haveTemplate) {
            r.ok(section, "模板注册表可用");
            Set<String> templates = new LinkedHashSet<>();
            try {
                org.bytedeco.pytorch.llm.llamafactory.data.template.TemplateRegistry
                        .getOrDefault("qwen2_vl");
                templates.add("qwen2_vl");
            } catch (Throwable t) {
                r.fail(section, "缺少 qwen2_vl 模板: " + t.getMessage());
            }
            if (!templates.isEmpty()) {
                r.ok(section, "存在 qwen2_vl 模板");
            }
        } else {
            r.fail(section, "TemplateRegistry 不可用，模板渲染会失败");
        }
        long free = freeSpace();
        if (free >= 0) {
            if (free > 30) {
                r.ok(section, String.format(java.util.Locale.ROOT,
                        "可用磁盘 %.0f GB", free));
            } else {
                r.warn(section, String.format(java.util.Locale.ROOT,
                        "可用磁盘 %.0f GB（3B 训练 + 权重分片建议留 30GB 以上）", free));
            }
        }
        return r;
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> messages(List<?> raw) {
        List<Map<String, Object>> out = new ArrayList<>();
        for (Object o : raw) {
            if (o instanceof Map<?, ?> m) {
                out.add((Map<String, Object>) m);
            }
        }
        return out;
    }

    /** The free disk space in GB, or {@code -1} when unknown. */
    private static long freeSpace() {
        try {
            Path root = Path.of(System.getProperty("user.dir"));
            java.nio.file.FileStore fs = java.nio.file.Files.getFileStore(root);
            return fs.getUsableSpace() / (1024L * 1024L * 1024L);
        } catch (Exception e) {
            return -1;
        }
    }

    /**
     * The command-line entry point.
     *
     * <pre>
     * java ... EnvChecker [--model &lt;dir&gt;] [--data-dir &lt;dir&gt;]
     * </pre>
     */
    public static void main(String[] args) {
        Path modelPath = Path.of(System.getenv().getOrDefault("MODEL_PATH",
                "/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct"));
        Path dataDir = Path.of(System.getenv().getOrDefault("DATA_DIR", "data/finetune"));
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model" -> modelPath = Path.of(args[++i]);
                case "--data-dir" -> dataDir = Path.of(args[++i]);
                default -> { /* ignore */ }
            }
        }
        Report r = check(modelPath, dataDir);
        for (Map.Entry<String, List<Finding>> e : r.sections.entrySet()) {
            System.out.println("\n=== " + e.getKey() + " ===");
            for (Finding f : e.getValue()) {
                System.out.println("  " + switch (f.level) {
                    case OK -> "[ OK  ]";
                    case WARN -> "[WARN ]";
                    case FAIL -> "[FAIL ]";
                } + " " + f.message);
            }
        }
        System.out.println();
        if (!r.passed()) {
            System.out.println("体检未通过：" + r.fails + " 个 FAIL 项需要先修复");
            System.exit(1);
        }
        System.out.println("体检通过（WARN 项按需处理）");
    }
}
