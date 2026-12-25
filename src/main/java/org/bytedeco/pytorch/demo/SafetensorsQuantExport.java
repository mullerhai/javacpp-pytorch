/*
 * safetensors 模型 int4 / int8 量化导出器。
 *
 * <p><b>用法</b>：</p>
 * <pre>
 *   SafetensorsQuantExport &lt;模型目录&gt; &lt;输出目录&gt; &lt;int8|int4&gt; [groupSize]
 * </pre>
 *
 * <p><b>产出</b>：</p>
 * <pre>
 *   输出目录/
 *     ├─ model.safetensors        （量化权重 + scale）
 *     ├─ config.json              （从原目录拷贝）
 *     ├─ tokenizer.json / ...     （从原目录拷贝）
 *     └─ quantization.json        （方案 / group / 原始形状）
 * </pre>
 *
 * <p><b>关键点</b>：只有<b>2D 权重</b>（所有 Linear 层的 weight）参与量化；
 * embedding、norm、bias 这些小张量保持原样 bf16 —— 否则收益会被
 * 小张量的固定开销吃掉，而且量化误差会伤到 embedding。</p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.safetensors.LoadOptions;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.llm.quantization.GroupQuantizer;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.Map;

public final class SafetensorsQuantExport {

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.out.println("用法: SafetensorsQuantExport <模型目录> <输出目录> <int8|int4> [groupSize]");
            System.exit(1);
        }
        String modelDir = args[0];
        String outDir = args[1];
        GroupQuantizer.Scheme scheme =
                args[2].equalsIgnoreCase("int4")
                        ? GroupQuantizer.Scheme.INT4 : GroupQuantizer.Scheme.INT8;
        int group = args.length > 3 ? Integer.parseInt(args[3]) : GroupQuantizer.DEFAULT_GROUP;

        System.out.println("=== safetensors 量化导出 ===");
        System.out.println("  源模型: " + modelDir);
        System.out.println("  输出  : " + outDir);
        System.out.println("  方案  : " + scheme + "  group=" + group);

        Path src = Path.of(modelDir);
        Path dst = Path.of(outDir);
        Files.createDirectories(dst);

        // ---- 找出权重文件 ----
        java.util.List<Path> wFiles = new java.util.ArrayList<>();
        try (var st = Files.list(src)) {
            st.filter(p -> p.getFileName().toString().endsWith(".safetensors"))
              .sorted()
              .forEach(wFiles::add);
        }
        if (wFiles.isEmpty()) {
            throw new IOException("在 " + modelDir + " 找不到 .safetensors 文件");
        }

        // ---- 加载全部权重到 CPU ----
        Map<String, Tensor> all = new LinkedHashMap<>();
        for (Path f : wFiles) {
            System.out.println("  读取 " + f.getFileName());
            Map<String, Tensor> part = SafeTensors.loadFile(f, LoadOptions.weightsOnlyLoad());
            all.putAll(part);
        }
        System.out.println("  共 " + all.size() + " 个张量");

        // ---- 逐个量化 2D 权重 ----
        Device cpu = new Device(org.bytedeco.pytorch.global.torch.kCPU());
        Map<String, GroupQuantizer.Quantized> quantized = new LinkedHashMap<>();
        Map<String, long[]> origShapes = new LinkedHashMap<>();
        Map<String, Tensor> passthrough = new LinkedHashMap<>();

        long origBytes = 0, newBytes = 0;
        int nQuant = 0, nSkip = 0;

        for (Map.Entry<String, Tensor> e : all.entrySet()) {
            String name = e.getKey();
            Tensor t = e.getValue();
            if (t == null || !t.defined()) continue;

            long[] shape = t.shape();
            long numel = t.numel();
            origBytes += numel * 2;   // bf16

            boolean is2D = shape.length == 2;
            // 只量化足够大的 2D 权重（>= 4096 元素），小矩阵量化收益不抵误差
            if (is2D && numel >= 4096) {
                GroupQuantizer.Quantized q =
                        GroupQuantizer.quantize(t, scheme, group, cpu);
                quantized.put(name, q);
                origShapes.put(name, shape);
                newBytes += (long) (numel * q.bytesPerElement());
                nQuant++;
            } else {
                passthrough.put(name, t);
                newBytes += numel * 2;
                nSkip++;
            }
        }

        System.out.printf("  量化 %d 个 2D 权重，跳过 %d 个小张量%n", nQuant, nSkip);
        System.out.printf("  权重体积: %.2f GB → %.2f GB (%.2fx)%n",
                origBytes / 1e9, newBytes / 1e9, origBytes / (double) newBytes);

        // ---- 写 safetensors ----
        Map<String, Tensor> outTensors = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : passthrough.entrySet()) {
            outTensors.put(e.getKey(), e.getValue());
        }
        for (Map.Entry<String, GroupQuantizer.Quantized> e : quantized.entrySet()) {
            outTensors.put(e.getKey() + ".qweight", e.getValue().qweight);
            outTensors.put(e.getKey() + ".scales", e.getValue().scales);
        }

        Map<String, String> meta = new LinkedHashMap<>();
        meta.put("quantization_scheme", scheme.name().toLowerCase());
        meta.put("group_size", Integer.toString(group));
        meta.put("quantized_tensors", Integer.toString(nQuant));
        for (Map.Entry<String, long[]> e : origShapes.entrySet()) {
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < e.getValue().length; i++) {
                if (i > 0) sb.append(',');
                sb.append(e.getValue()[i]);
            }
            meta.put(e.getKey() + ".orig_shape", sb.append(']').toString());
        }

        File outFile = dst.resolve("model.safetensors").toFile();
        System.out.println("  写入 " + outFile + " ...");
        SafeTensors.save(outTensors, outFile, meta);
        System.out.printf("  完成: %.2f GB%n", outFile.length() / 1e9);

        // ---- 拷贝配置与分词器 ----
        try (var st = Files.list(src)) {
            st.filter(p -> {
                String n = p.getFileName().toString();
                return !n.endsWith(".safetensors") && !n.endsWith(".pth")
                        && !n.endsWith(".bin") && !n.endsWith(".pt");
            }).forEach(p -> {
                try {
                    Files.copy(p, dst.resolve(p.getFileName().toString()),
                            StandardCopyOption.REPLACE_EXISTING);
                } catch (IOException ignored) {
                }
            });
        }
        System.out.println("  已拷贝配置与分词器文件");

        // ---- 写 quantization.json（加载端的分流依据）----
        //
        // AutoModelForCausalLM 看到这个文件就走「反量化 → 绑定」专用路径，
        // 而不是常规的 safetensors 匹配（后者会因为 .qweight 形状不同而失败）。
        StringBuilder qj = new StringBuilder();
        qj.append("{\n");
        qj.append("  \"scheme\": \"").append(scheme.name().toLowerCase()).append("\",\n");
        qj.append("  \"group_size\": ").append(group).append(",\n");
        qj.append("  \"quantized_tensors\": ").append(nQuant).append(",\n");
        qj.append("  \"original_bytes\": ").append(origBytes).append(",\n");
        qj.append("  \"quantized_bytes\": ").append(newBytes).append("\n");
        qj.append("}\n");
        Files.writeString(dst.resolve("quantization.json"), qj.toString());
        System.out.println("  已写 quantization.json");
    }
}
