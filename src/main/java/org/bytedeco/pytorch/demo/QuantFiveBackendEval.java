/*
 * 量化 safetensors 模型的五后端真实对话推理评测。
 *
 * <p><b>用途</b>：验证 int4 / int8 量化后的 safetensors 模型能被
 * native / vllm / sglang / strata / tensorfold 五个后端正确加载，
 * 并真实生成对话，测量：</p>
 * <ul>
 *   <li><b>命中率</b>（hit rate）—— 量化精度有没有伤到模型能力；</li>
 *   <li><b>生成速率</b>（tok/s）—— 量化对吞吐的真实影响。</li>
 * </ul>
 *
 * <p><b>与 {@code SixBackendRealGen} 的区别</b>：本类走
 * {@link org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader}
 * 加载量化权重（反量化后绑到模块参数），而不是直接读原始 safetensors。</p>
 *
 * <p><b>用法</b>：</p>
 * <pre>
 *   QuantFiveBackendEval --model &lt;量化模型目录&gt; --qa 110 --max-new 64 \
 *                        --device mps [--only native,vllm,...] [--label int8]
 * </pre>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader;
import org.bytedeco.pytorch.nn.Module;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public final class QuantFiveBackendEval {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of("/Volumes/helen/tools/qmodels/Qwen__Qwen3-0.6B-int8");
        int qaLimit = 110;
        int maxNew = 64;
        String device = "mps";
        String label = "quant";
        List<String> only = new ArrayList<>();

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model": modelDir = Path.of(args[++i]); break;
                case "--qa": qaLimit = Integer.parseInt(args[++i]); break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--device": device = args[++i]; break;
                case "--label": label = args[++i]; break;
                case "--only": only = List.of(args[++i].split(",")); break;
                default: break;
            }
        }

        System.out.println("==========================================================");
        System.out.println(" 量化模型五后端 · 真实对话推理评测 [" + label + "]");
        System.out.println(" 模型    : " + modelDir);
        System.out.println(" 题数    : " + qaLimit + "   每题生成上限: " + maxNew);
        System.out.println(" 设备    : " + device);
        System.out.println(" 后端    : " + (only.isEmpty() ? "全部 5 个" : only));
        System.out.println("==========================================================\n");

        // ---- 1. 加载配置 / 分词器（不加载权重）----
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.loadWeights(false);          // ★ 权重稍后由量化加载器提供 ★
        if ("mps".equals(device)) lopt.device("mps");
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromLocal(modelDir.toString(), lopt);
        Module model = bundle.model();
        model.eval();
        FastTokenizer tok = bundle.tokenizer();
        ChatTemplate ct = bundle.chatTemplate();
        if (ct == null) ct = ChatTemplate.detect(modelDir, bundle.config());
        if (ct != null) ct.disableThinking(true);

        // ---- 2. 反量化并绑定 ----
        Device dev = "mps".equals(device)
                ? new Device(torch.kMPS()) : new Device(torch.kCPU());
        // ★ dtype 必须跟模型一致（bf16）★
        //   用 float32 会让 MPS 上占 2 倍内存 → 16GB Mac 被 OOM killer 杀
        //   （实测跑到第 2 题就死，exit 137，无 hs_err 日志）。
        org.bytedeco.pytorch.global.torch.ScalarType wantDtype = torch.kBFloat16();
        try {
            org.bytedeco.pytorch.llm.transformers.PretrainedConfig c = bundle.config();
            String dt = c.torchDtype();
            // ★ 注意顺序 ★
            //   "bfloat16" 里**包含** "float16" 子串！先判 float16 会把
            //   bf16 模型错判成 fp16 → matmul dtype 不匹配
            //   （实测报错 expected mat1 and mat2 to have the same dtype,
            //    but got: float != c10::Half）。
            if (dt != null) {
                String d = dt.toLowerCase(java.util.Locale.ROOT);
                if (d.contains("bfloat16") || d.contains("bf16")) {
                    wantDtype = torch.kBFloat16();
                } else if (d.contains("float16") || d.contains("fp16") || d.contains("half")) {
                    wantDtype = torch.kHalf();
                } else if (d.contains("float32") || d.contains("fp32")) {
                    wantDtype = torch.kFloat();
                }
            }
        } catch (Throwable ignored) {
        }
        System.out.println("[Quant] 反量化并绑定到 " + device + "  dtype=" + wantDtype + " ...");
        long tq0 = System.nanoTime();
        File qFile = modelDir.resolve("model.safetensors").toFile();
        QuantizedWeightLoader.Result qr = QuantizedWeightLoader.load(
                qFile, dev, wantDtype);
        System.out.printf("[Quant] 反量化耗时 %.1f s%n", (System.nanoTime() - tq0) / 1e9);

        // 绑定到模块参数
        int bound = bindWeights(model, qr.dequantized);
        System.out.println("[Quant] 已绑定 " + bound + " 个参数");
        try {
            org.bytedeco.pytorch.TensorVector ps = model.parameters();
            if (ps != null && !ps.isNull() && ps.size() > 0) {
                System.out.println("  ✓ 权重设备 = " + ps.get(0).device()
                        + "  dtype=" + ps.get(0).scalar_type());
            }
        } catch (Throwable ignored) {
        }

        // ---- 3. 读模型结构 ----
        try {
            org.bytedeco.pytorch.llm.transformers.PretrainedConfig c = bundle.config();
            SixBackendRealGen.CFG.nLayer = c.numHiddenLayers();
            SixBackendRealGen.CFG.nHeadKv = c.numKeyValueHeads();
            SixBackendRealGen.CFG.headDim = c.headDim() > 0
                    ? c.headDim() : c.hiddenSize() / Math.max(1, c.numAttentionHeads());
            SixBackendRealGen.CFG.nCacheHeads = c.numAttentionHeads();
        } catch (Throwable ignored) {
        }

        // ---- 4. 逐后端评测 ----
        SixBackendRealGen.DEV = device;
        SixBackendRealGen.Path_holder h = new SixBackendRealGen.Path_holder(
                new String[]{"--model", modelDir.toString(),
                        "--qa", Integer.toString(qaLimit),
                        "--max-new", Integer.toString(maxNew),
                        "--device", device});

        String[] backends = {"native", "vllm", "sglang", "strata", "tensorfold"};
        for (String b : backends) {
            if (!only.isEmpty() && !only.contains(b)) continue;
            System.out.println("\n────────── 后端: " + b + " ──────────");
            SixBackendRealGen.R r = SixBackendRealGen.runBackend(b, model, tok, ct, h);
            System.out.println("RESULT " + SixBackendRealGen.rJson(r));
        }
    }

    /**
     * 把反量化后的权重绑到模块参数上。
     *
     * <p>★ 关键点 ★</p>
     * <ol>
     *   <li><b>名字转换</b>：safetensors 里是 {@code model.layers.0.self_attn.q_proj.weight}
     *       （点号），模块参数是 {@code model.layers/0.self_attn.q_proj.weight}（斜杠）。
     *       必须走 {@link org.bytedeco.pytorch.llm.transformers.mapping.WeightMap}
     *       的 {@code apply} 转换，否则一个都绑不上（实测「已绑定 0 个参数」）。</li>
     *   <li><b>用 set_data 而不是 set_</b>：{@code set_} 要求源和目标是同一个设备，
     *       否则抛 autograd 异常；{@code set_data} 允许换设备。</li>
     * </ol>
     */
    private static int bindWeights(Module model, java.util.Map<String, Tensor> weights) {
        // ---- 名字转换：safetensors 点号 → 模块斜杠 ----
        org.bytedeco.pytorch.llm.transformers.mapping.WeightMap wmap =
                org.bytedeco.pytorch.llm.transformers.mapping.WeightMap.identity();
        java.util.Map<String, Tensor> mapped = wmap.apply(weights);

        java.util.Map<String, Tensor> params =
                org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                        .collectNamedParameters(model);
        int n = 0;
        int shapeSkip = 0;
        for (java.util.Map.Entry<String, Tensor> e : mapped.entrySet()) {
            Tensor dst = params.get(e.getKey());
            if (dst == null || !dst.defined()) continue;
            Tensor src = e.getValue();
            if (src == null || !src.defined()) continue;
            if (dst.numel() != src.numel()) { shapeSkip++; continue; }
            try {
                // set_data 允许换设备（权重本来就是 MPS 的）
                dst.set_data(src);
                n++;
            } catch (Throwable t) {
                try {
                    dst.copy_(src);
                    n++;
                } catch (Throwable t2) {
                    System.err.println("[Quant] 绑定失败 " + e.getKey() + ": " + t2);
                }
            }
        }
        if (shapeSkip > 0) {
            System.out.println("[Quant] " + shapeSkip + " 个张量形状不匹配已跳过");
        }
        return n;
    }
}
