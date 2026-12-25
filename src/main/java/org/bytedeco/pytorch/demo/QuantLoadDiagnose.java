/*
 * 量化模型加载后的<b>数值正确性</b>诊断。
 *
 * <p>现象：bf16 命中 4/4，int8 命中 0/4 —— 量化后输出是乱的。</p>
 *
 * <p>要定位的问题：</p>
 * <ol>
 *   <li>反量化出来的权重是否正确？（对比原始 bf16 权重）</li>
 *   <li>绑定是否正确？（键名映射 / tied embedding）</li>
 *   <li>是不是 tied embedding（lm_head ← embed_tokens）在量化时被破坏了？</li>
 * </ol>
 *
 * <p>用法：<code>QuantLoadDiagnose [bf16Dir] [quantDir]</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.quantization.GroupQuantizer;
import org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader;

import java.io.File;
import java.util.LinkedHashMap;
import java.util.Map;

public final class QuantLoadDiagnose {

    public static void main(String[] args) throws Exception {
        String bf16Dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        String quantDir = args.length > 1 ? args[1]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";

        Device dev = new Device(torch.kMPS());

        System.out.println("=== 量化加载诊断 ===");
        System.out.println("  bf16 : " + bf16Dir);
        System.out.println("  quant: " + quantDir);
        System.out.println();

        // ---- 1) 量化文件里有哪些键 ----
        File qf = new File(quantDir, "model.safetensors");
        Map<String, String> header =
                org.bytedeco.pytorch.data.safetensors.SafeTensors.readMetadata(qf);
        System.out.println("[1] 量化文件 metadata: " + header);
        System.out.println();

        Map<String, Tensor> raw =
                org.bytedeco.pytorch.data.safetensors.SafeTensors.loadFile(qf,
                        org.bytedeco.pytorch.data.safetensors.LoadOptions.weightsOnlyLoad());
        System.out.println("[2] 量化文件的键（前 12 个 + 统计）");
        int nQ = 0, nS = 0, nPlain = 0;
        for (String k : raw.keySet()) {
            if (k.endsWith(".qweight")) nQ++;
            else if (k.endsWith(".scales")) nS++;
            else nPlain++;
        }
        System.out.printf("    qweight=%d  scales=%d  原样=%d  合计=%d%n",
                nQ, nS, nPlain, raw.size());
        int shown = 0;
        for (String k : raw.keySet()) {
            if (shown++ >= 12) break;
            System.out.printf("    %-60s %s%n", k, java.util.Arrays.toString(raw.get(k).shape()));
        }
        System.out.println();

        // ---- 3) 原始模型里的同名键 ----
        File bf = new File(bf16Dir, "model.safetensors");
        Map<String, Tensor> orig =
                org.bytedeco.pytorch.data.safetensors.SafeTensors.loadFile(bf,
                        org.bytedeco.pytorch.data.safetensors.LoadOptions.weightsOnlyLoad());
        System.out.println("[3] 原始模型的键数: " + orig.size());
        // 找出 embed_tokens / lm_head
        for (String k : orig.keySet()) {
            if (k.contains("embed_tokens") || k.contains("lm_head")) {
                System.out.printf("    原始: %-50s %s%n", k,
                        java.util.Arrays.toString(orig.get(k).shape()));
            }
        }
        for (String k : raw.keySet()) {
            if (k.contains("embed_tokens") || k.contains("lm_head")) {
                System.out.printf("    量化: %-50s %s%n", k,
                        java.util.Arrays.toString(raw.get(k).shape()));
            }
        }
        System.out.println();

        // ---- 4) 反量化精度对比 ----
        System.out.println("[4] 反量化精度（抽样 5 个权重）");
        QuantizedWeightLoader.Result qr =
                QuantizedWeightLoader.load(qf, dev, torch.kBFloat16());
        System.out.printf("    方案=%s group=%d 反量化张量=%d%n",
                qr.scheme, qr.groupSize, qr.numQuantized);

        int checked = 0;
        double sumRel = 0;
        for (Map.Entry<String, Tensor> e : qr.dequantized.entrySet()) {
            String name = e.getKey();
            if (checked >= 5) break;
            if (!name.contains("weight")) continue;
            Tensor o = orig.get(name);
            if (o == null || !o.defined()) {
                System.out.printf("    %-46s ⚠ 原始模型里没有同名张量！%n", name);
                continue;
            }
            long[] os = o.shape();
            long[] qs = e.getValue().shape();
            if (os.length != qs.length || os[0] != qs[0] || os[1] != qs[1]) {
                System.out.printf("    %-46s ⚠ 形状不匹配 原始=%s 反量化=%s%n",
                        name, java.util.Arrays.toString(os), java.util.Arrays.toString(qs));
                continue;
            }
            double rel = relRms(o.to(torch.kFloat()).cpu(), e.getValue().to(torch.kFloat()).cpu());
            sumRel += rel;
            System.out.printf("    %-46s 相对RMS=%.5f%n", name, rel);
            checked++;
        }
        if (checked > 0) {
            System.out.printf("    平均相对 RMS = %.5f%n", sumRel / checked);
        }
        System.out.println();

        // ---- 5) 绑定的键名是否匹配模块参数 ----
        System.out.println("[5] 键名 → 模块参数名 的映射检查");
        org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.LoadOptions lopt =
                new org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.LoadOptions();
        lopt.loadWeights(false);
        lopt.device("mps");
        org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.Bundle b =
                org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM
                        .fromLocal(bf16Dir, lopt);
        Map<String, Tensor> params =
                org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                        .collectNamedParameters(b.model());
        Map<String, Tensor> remapped =
                org.bytedeco.pytorch.llm.transformers.mapping.WeightMap.identity()
                        .apply(qr.dequantized);
        int hit = 0, miss = 0;
        StringBuilder missNames = new StringBuilder();
        for (String k : remapped.keySet()) {
            if (params.containsKey(k)) hit++;
            else {
                miss++;
                if (missNames.length() < 400) missNames.append(k).append("  ");
            }
        }
        System.out.printf("    模块参数 %d 个，重映射后命中 %d，未命中 %d%n",
                params.size(), hit, miss);
        if (miss > 0) {
            System.out.println("    未命中示例: " + missNames);
        }
        System.out.println();

        // ---- 6) 检查 tied embedding ----
        System.out.println("[6] tied embedding 检查");
        try {
            org.bytedeco.pytorch.TensorVector ps = b.model().parameters();
            for (int i = 0; i < Math.min(3, ps.size()); i++) {
                System.out.printf("    param[%d] shape=%s%n", i,
                        java.util.Arrays.toString(ps.get(i).shape()));
            }
            // lm_head 和 embed_tokens 的值是否相同
            Map<String, Tensor> pr =
                    org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                            .collectNamedParameters(b.model());
            Tensor emb = pr.get("model.embed_tokens.weight");
            Tensor head = pr.get("lm_head.weight");
            System.out.println("    embed_tokens 存在: " + (emb != null)
                    + "   lm_head 存在: " + (head != null));
            if (emb != null && head != null) {
                System.out.printf("    embed shape=%s  head shape=%s  同一存储: %s%n",
                        java.util.Arrays.toString(emb.shape()),
                        java.util.Arrays.toString(head.shape()),
                        emb.data_ptr() == head.data_ptr());
            }
        } catch (Throwable t) {
            System.out.println("    " + t);
        }
    }

    /** 相对 RMS 误差。 */
    private static double relRms(Tensor a, Tensor b) {
        int n = (int) Math.min(a.numel(), b.numel());
        if (n == 0) return 0;
        org.bytedeco.javacpp.FloatPointer pa = a.data_ptr_float();
        org.bytedeco.javacpp.FloatPointer pb = b.data_ptr_float();
        double sum = 0, sumRef = 0;
        for (int i = 0; i < n; i++) {
            float x = pa.get(i), y = pb.get(i);
            double d = x - y;
            sum += d * d;
            sumRef += (double) x * x;
        }
        return sumRef > 0 ? Math.sqrt(sum / sumRef) : 0;
    }
}
