/*
 * 探针：检查量化 safetensors 里 .scales / .qweight 的真实 dtype 与数值。
 *
 * <p>用于定位「反量化出 -Infinity」的根因。</p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.safetensors.LoadOptions;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

public final class QuantProbe {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/gensafetensors_q8/Qwen__Qwen3-0.6B";
        Map<String, Tensor> raw = new LinkedHashMap<>();
        try (var st = java.nio.file.Files.list(Path.of(dir))) {
            java.util.List<Path> fl = st.filter(p -> p.toString().endsWith(".safetensors"))
                    .sorted().collect(java.util.stream.Collectors.toList());
            for (Path p : fl) {
                raw.putAll(SafeTensors.loadFile(p.toFile(), LoadOptions.weightsOnlyLoad()));
            }
        }
        System.out.println("张量数: " + raw.size());

        String base = "lm_head.weight";
        for (String k : new String[]{base + ".qweight", base + ".scales"}) {
            Tensor t = raw.get(k);
            if (t == null) { System.out.println("  缺失: " + k); continue; }
            System.out.println();
            System.out.println("  " + k);
            System.out.println("    dtype  = " + t.scalar_type().intern());
            System.out.println("    shape  = " + java.util.Arrays.toString(t.shape()));
            System.out.println("    numel  = " + t.numel());

            Tensor f = t.to(org.bytedeco.pytorch.global.torch.kFloat()).cpu().contiguous();
            int n = (int) Math.min(f.numel(), 8);
            try (org.bytedeco.javacpp.FloatPointer fp = f.data_ptr_float()) {
                System.out.print("    前 " + n + " 个值: ");
                for (int i = 0; i < n; i++) System.out.printf("%12.6f ", fp.get(i));
                System.out.println();
            }
        }

        // 也看一个 embedding（未被量化的张量）
        for (Map.Entry<String, Tensor> e : raw.entrySet()) {
            if (e.getKey().contains("embed_tokens") && !e.getKey().contains("qweight")) {
                Tensor t = e.getValue();
                System.out.println();
                System.out.println("  " + e.getKey() + " (未量化)");
                System.out.println("    dtype = " + t.scalar_type().intern());
                System.out.println("    shape = " + java.util.Arrays.toString(t.shape()));
                break;
            }
        }
    }
}
