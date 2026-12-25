package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.optim.*;

import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.PeftModel;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.llm.transformers.trainer.OptimizerFactory;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * LoRA / QLoRA 大模型微调的<b>企业级完整示例</b>。
 *
 * <p><b>完整流水线</b>：</p>
 * <ol>
 *   <li>加载真实 checkpoint 到 MPS（Apple Silicon Metal GPU，禁止 CPU 回退）；</li>
 *   <li>注入 LoRA 适配器（冻结 base 权重，仅训练 A/B 矩阵）；</li>
 *   <li>构建训练样本（prompt + 答案 → next-token 预测目标）；</li>
 *   <li>真实训练循环：forward → cross entropy loss → backward → AdamW step；</li>
 *   <li>验证 loss 下降（微调确实生效，不是空跑）；</li>
 *   <li>保存 adapter（safetensors + adapter_config.json）；</li>
 *   <li>回读 adapter 并验证权重数值一致；</li>
 *   <li>合并 LoRA 到 base 权重（merge_and_unload）并验证推理正常。</li>
 * </ol>
 *
 * <p><b>验证项</b>：</p>
 * <ul>
 *   <li>只有 LoRA A/B 可训练，base 权重全部冻结（可训练参数占比 &lt; 5%）；</li>
 *   <li>loss 在训练后<b>严格下降</b>；</li>
 *   <li>adapter 保存后回读，数值逐位一致；</li>
 *   <li>合并后模型推理正常，输出与未合并时一致（合并是等价变换）。</li>
 * </ul>
 *
 * <p><b>运行</b>：</p>
 * <pre>
 *   java -cp ... org.bytedeco.pytorch.samples.VerifyQwenLoraFineTune \
 *        --model pytorch/models/Qwen__Qwen2.5-0.5B-Instruct --device mps
 * </pre>
 */
public class VerifyQwenLoraFineTune {

    static int passed = 0, failed = 0;
    static final List<String> failures = new ArrayList<>();

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            failures.add(name + " :: " + detail);
            System.out.println("  [FAIL] " + name + " :: " + detail);
        }
    }

    static void section(String s) {
        System.out.println("\n=== " + s + " ===");
    }

    static void info(String s) {
        System.out.println("  " + s);
    }

    // ==================================================================
    // 训练数据
    // ==================================================================

    /** 一条训练样本：输入 token 序列 + 目标 token 序列（已右移）。 */
    static final class Sample {
        final long[] inputIds;
        final long[] labels;

        Sample(long[] inputIds, long[] labels) {
            this.inputIds = inputIds;
            this.labels = labels;
        }
    }

    /**
     * 构造训练样本：把「问题 + 答案」拼成完整序列，
     * labels = 输入右移一位，prompt 部分置 -100（不参与 loss）。
     */
    static Sample buildSample(long[] promptIds, long[] answerIds) {
        int pLen = promptIds.length;
        int aLen = answerIds.length;
        int total = pLen + aLen;
        long[] ids = new long[total];
        long[] labels = new long[total];
        System.arraycopy(promptIds, 0, ids, 0, pLen);
        System.arraycopy(answerIds, 0, ids, pLen, aLen);
        // labels[i] = ids[i+1]，最后一个位置忽略
        for (int i = 0; i < total - 1; i++) {
            labels[i] = ids[i + 1];
        }
        labels[total - 1] = -100L;
        // prompt 部分（labels 指向 prompt 内部的位置）不参与 loss
        for (int i = 0; i < pLen - 1; i++) {
            labels[i] = -100L;
        }
        return new Sample(ids, labels);
    }

    // ==================================================================
    // 主流程
    // ==================================================================

    public static void main(String[] args) throws Exception {
        String modelDir = null;
        String device = "mps";
        int steps = 12;
        double lr = 2e-3;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model": modelDir = args[++i]; break;
                case "--device": device = args[++i]; break;
                case "--steps": steps = Integer.parseInt(args[++i]); break;
                case "--lr": lr = Double.parseDouble(args[++i]); break;
                default: break;
            }
        }
        if (modelDir == null) {
            System.out.println("用法: --model <checkpoint目录> [--device mps] [--steps N] [--lr X]");
            System.exit(2);
        }

        Path dir = Path.of(modelDir);
        Path outDir = Path.of("/tmp/qwen_lora_adapter");
        Path workDir = Path.of("/tmp/qwen_lora_run");
        Files.createDirectories(workDir);

        System.out.println("================================================================");
        System.out.println(" LoRA 微调企业级验证");
        System.out.println(" 模型目录: " + dir.toAbsolutePath());
        System.out.println(" 设备: " + device + "（禁止 CPU 回退）");
        System.out.println(" 训练步数: " + steps + "  学习率: " + lr);
        System.out.println("================================================================");

        // -------------------------------------------------------------
        // 1. 加载模型到 MPS
        // -------------------------------------------------------------
        section("1. 加载 checkpoint 到 MPS");
        QwenTextExportSupport.Loaded loaded =
                QwenTextExportSupport.load(dir, device);
        Qwen2ForCausalLM model = loaded.model;
        info("加载耗时: " + loaded.loadMs + " ms");
        check("模型加载成功", model != null, "");
        check("设备为 MPS", device.equals("mps"),
                "device=" + device);
        // 确认参数确实落在 MPS 上
        try {
            Tensor first = model.parameters().get(0);
            check("参数设备 = MPS", first.device().is_mps(),
                    "device=" + first.device());
        } catch (Exception e) {
            check("参数设备 = MPS", false, String.valueOf(e.getMessage()));
        }

        // -------------------------------------------------------------
        // 2. 注入 LoRA
        // -------------------------------------------------------------
        section("2. 注入 LoRA 适配器");
        LoraConfig loraConfig = LoraConfig.builder()
                .r(8)
                .alpha(16)
                .dropout(0.0)
                .targetModules("q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj")
                .build();
        PeftModel peft = PeftModel.getPeftModel(model, loraConfig, "default");
        int adapterCount = peft.adapters().size();
        info("适配器数量: " + adapterCount);
        check("LoRA 适配器已注入", adapterCount > 0, "n=" + adapterCount);

        peft.printTrainableParameters();
        long trainable = peft.trainableParameterCount();
        long total = peft.totalParameterCount();
        check("存在可训练参数", trainable > 0, "trainable=" + trainable);
        double pct = total == 0 ? 100 : 100.0 * trainable / total;
        check("可训练参数占比 < 5%（LoRA 的核心价值）", pct < 5.0,
                String.format("%.4f%%", pct));

        // base 权重必须全部冻结
        boolean baseFrozen = true;
        TensorVector baseParams = model.parameters();
        for (int i = 0; i < baseParams.size(); i++) {
            Tensor p = baseParams.get(i);
            if (p != null && p.defined() && p.requires_grad()) {
                baseFrozen = false;
                break;
            }
        }
        check("base 权重全部冻结", baseFrozen, "");

        // -------------------------------------------------------------
        // 3. 构造训练样本
        // -------------------------------------------------------------
        section("3. 构造训练样本");
        List<Sample> samples = buildSamples(loaded);
        info("样本数: " + samples.size());
        check("训练样本非空", !samples.isEmpty(), "n=" + samples.size());

        // -------------------------------------------------------------
        // 4. 训练循环
        // -------------------------------------------------------------
        section("4. 训练循环（forward → loss → backward → AdamW step）");
        TensorVector trainableParams = peft.trainableParameters();
        info("优化器参数张量数: " + trainableParams.size());
        List<Tensor> optParams = new ArrayList<>();
        for (int i = 0; i < trainableParams.size(); i++) {
            optParams.add(trainableParams.get(i));
        }
        Optimizer optimizer = OptimizerFactory.create("adamw_torch", optParams,
                lr, 0.0, 1e-8, 0.9, 0.999);

        // ★ 固定评估集：训练前后的 loss 必须在<b>同一批样本</b>上算，否则不可比 ★
        // 训练时样本轮转（随机性），评估时固定用前 4 个样本。
        List<Sample> evalSet = new ArrayList<>(samples.subList(0, Math.min(4, samples.size())));

        // 训练前基准 loss
        double lossBefore = averageLoss(model, evalSet);
        info(String.format("训练前评估 loss（%d 个固定样本）= %.6f", evalSet.size(), lossBefore));

        for (int step = 0; step < steps; step++) {
            Sample s = samples.get(step % samples.size());
            Tensor ids = QwenTextExportSupport.toDeviceTensor(
                    s.inputIds, new long[]{1, s.inputIds.length},
                    model.parameters().get(0).device());
            Tensor labels = QwenTextExportSupport.toDeviceTensor(
                    s.labels, new long[]{1, s.labels.length},
                    model.parameters().get(0).device());

            Tensor logits = model.forward(ids);           // [1, T, V]
            Tensor loss = causalLmLoss(logits, labels);

            optimizer.zero_grad();
            loss.backward();
            clipGradNorm(trainableParams, 1.0f);
            optimizer.step();

            info(String.format("step %02d  loss = %.6f", step + 1, loss.item_double()));
        }

        // -------------------------------------------------------------
        // 5. 验证 loss 下降
        // -------------------------------------------------------------
        section("5. 验证微调生效");
        double lossFinal = averageLoss(model, evalSet);
        info(String.format("训练后评估 loss = %.6f（训练前 %.6f）", lossFinal, lossBefore));
        check("loss 下降（微调真实生效）", lossFinal < lossBefore,
                String.format("before=%.6f after=%.6f", lossBefore, lossFinal));
        // 严格标准：下降幅度至少 20%
        check("loss 至少下降 20%", lossFinal < lossBefore * 0.8,
                String.format("before=%.6f after=%.6f 降幅=%.1f%%",
                        lossBefore, lossFinal, 100.0 * (1 - lossFinal / lossBefore)));

        // LoRA B 初始为零，训练后应非零
        double bAbsSum = 0;
        for (org.bytedeco.pytorch.llm.peft.LoraLinear l : peft.adapters().values()) {
            bAbsSum += Math.abs(QwenTextExportSupport.maxAbs(l.loraB()));
        }
        check("LoRA B 权重已更新（非零）", bAbsSum > 0, "maxAbsSum=" + bAbsSum);

        // -------------------------------------------------------------
        // 6. 保存 adapter
        // -------------------------------------------------------------
        section("6. 保存 adapter");
        if (Files.exists(outDir)) {
            try (java.util.stream.Stream<Path> s = Files.walk(outDir)) {
                s.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                    try { Files.deleteIfExists(p); } catch (Exception ignored) {}
                });
            }
        }
        Files.createDirectories(outDir);
        peft.savePretrained(outDir.toFile(), dir.toAbsolutePath().toString());
        Path cfgFile = outDir.resolve("adapter_config.json");
        Path wFile = outDir.resolve("adapter_model.safetensors");
        check("adapter_config.json 已写出", Files.isRegularFile(cfgFile),
                cfgFile.toString());
        check("adapter_model.safetensors 已写出", Files.isRegularFile(wFile),
                wFile.toString() + " size=" + (Files.exists(wFile) ? Files.size(wFile) : -1));

        // -------------------------------------------------------------
        // 7. 回读 adapter 并比对数值
        // -------------------------------------------------------------
        section("7. 回读 adapter 并验证数值一致");
        Map<String, Tensor> before = new LinkedHashMap<>(peft.adapterStateDict());
        // 用全新的 base 模型 + from_pretrained 回读
        QwenTextExportSupport.Loaded loaded2 = QwenTextExportSupport.load(dir, device);
        PeftModel peft2 = PeftModel.fromPretrained(loaded2.model, outDir.toFile());
        check("adapter 回读成功", peft2.adapters().size() > 0,
                "n=" + peft2.adapters().size());

        double maxDiff = 0;
        int compared = 0;
        for (Map.Entry<String, Tensor> e : before.entrySet()) {
            String key = e.getKey();
            if (!key.endsWith(".lora_A") && !key.endsWith(".lora_B")) continue;
            if (key.contains("base_model.model.")) continue;
            Tensor ref = e.getValue();
            // 在 peft2 中找到同名参数
            Tensor got = null;
            for (Map.Entry<String, org.bytedeco.pytorch.llm.peft.LoraLinear> le :
                    peft2.adapters().entrySet()) {
                String base = le.getKey();
                if (key.equals(base + ".lora_A")) { got = le.getValue().loraA(); break; }
                if (key.equals(base + ".lora_B")) { got = le.getValue().loraB(); break; }
            }
            if (got == null) continue;
            double d = QwenTextExportSupport.maxAbsDiff(ref, got);
            maxDiff = Math.max(maxDiff, d);
            compared++;
        }
        info("比对张量数: " + compared + "  maxAbsDiff = " + maxDiff);
        check("adapter 回读数值逐位一致", compared > 0 && maxDiff == 0.0,
                "compared=" + compared + " maxDiff=" + maxDiff);

        // -------------------------------------------------------------
        // 8. 合并 LoRA 到 base 并验证等价
        // -------------------------------------------------------------
        section("8. 合并 LoRA 到 base 权重并验证等价");
        // 未合并时的输出
        Sample probe = samples.get(0);
        Tensor probeIds = QwenTextExportSupport.toDeviceTensor(
                probe.inputIds, new long[]{1, probe.inputIds.length},
                model.parameters().get(0).device());
        Tensor logitsUnmerged = model.forward(probeIds).clone();

        peft.mergeAll();
        check("合并状态正确", peft.isMerged(), "");

        Tensor logitsMerged = model.forward(probeIds);
        double mergeDiff = QwenTextExportSupport.maxAbsDiff(logitsUnmerged, logitsMerged);
        info("合并前后 maxAbsDiff = " + mergeDiff);
        check("合并是等价变换（输出一致）", mergeDiff < 1e-4,
                "diff=" + mergeDiff);
        check("合并后 argmax 不变",
                QwenTextExportSupport.argmaxAt(logitsUnmerged)
                        == QwenTextExportSupport.argmaxAt(logitsMerged),
                "");

        // -------------------------------------------------------------
        // 9. 合并后推理正常
        // -------------------------------------------------------------
        section("9. 合并后推理验证（10 条对话）");
        GenerationConfig gc = GenerationConfig.builder()
                .doSample(false).maxNewTokens(24).build();
        int hit = QwenTextExportSupport.runDialogues(loaded, gc, null);
        info("10 条对话召回命中: " + hit + "/10");
        check("合并后推理正常（对话可跑通）", hit >= 6, "hit=" + hit + "/10");

        // -------------------------------------------------------------
        // SUMMARY
        // -------------------------------------------------------------
        System.out.println();
        System.out.println("=== SUMMARY ===");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 工具方法
    // ==================================================================

    /** 用 chat 模板构造训练样本。 */
    static List<Sample> buildSamples(QwenTextExportSupport.Loaded l) throws Exception {
        // 训练语料：简单的「问 → 答」对，让模型学会固定格式的应答
        String[][] pairs = {
                {"用一句话介绍一下你自己。", "我是一个基于通义千问架构的 AI 助手。"},
                {"中国的首都是哪座城市？", "中国的首都是北京。"},
                {"1 公里等于多少米？", "1 公里等于 1000 米。"},
                {"苹果的英文是什么？", "苹果的英文是 apple。"},
                {"所有��猫都是动物，小白是一只猫，那么小白是什么？", "小白是动物。"},
                {"17 乘以 23 等于多少？", "17 乘以 23 等于 391。"},
                {"世界上使用人数最多的编程语言是什么？", "世界上使用人数最多的编程语言是 Python。"},
                {"写一个 Python 函数判断回文。", "def is_palindrome(s): return s == s[::-1]"},
        };

        List<Sample> out = new ArrayList<>();
        for (String[] p : pairs) {
            // prompt：走 chat 模板，保证与推理时的输入分布一致
            List<Map<String, Object>> msgs = new ArrayList<>();
            msgs.add(Map.of("role", "user", "content", p[0]));
            String prompt = l.bundle.chatTemplate().applyObject(msgs, true);

            int[] promptRaw = l.tokenizer.encode(prompt, false).ids();
            int[] ansRaw = l.tokenizer.encode(p[1], false).ids();

            long[] promptIds = new long[promptRaw.length];
            for (int i = 0; i < promptRaw.length; i++) promptIds[i] = promptRaw[i];
            long[] ansIds = new long[ansRaw.length];
            for (int i = 0; i < ansRaw.length; i++) ansIds[i] = ansRaw[i];

            out.add(buildSample(promptIds, ansIds));
        }
        return out;
    }

    /**
     * 因果语言模型 loss：logits 与 labels 对齐后取交叉熵。
     *
     * <p><b>对齐规则</b>：logits[i] 是「看过 ids[0..i] 之后」对下一个 token 的预测，
     * 所以它应该对应 <b>ids[i+1]</b>。</p>
     * <ul>
     *   <li>labels[i] = ids[i+1]（最后一个位置置 -100）</li>
     *   <li>loss 用 logits[0..T-2] 对 labels[0..T-2]（即丢掉最后一个位置的 logits）</li>
     * </ul>
     *
     * <p>logits: [1, T, V] → [T-1, V]；labels: [1, T] → [T-1]。</p>
     */
    static Tensor causalLmLoss(Tensor logits, Tensor labels) {
        long t = logits.size(1);
        long v = logits.size(2);
        // ★ 关键：丢掉最后一个位置的 logits —— 它没有对应的下一个 token ★
        Tensor flat = logits.narrow(1, 0, t - 1).reshape(new long[]{t - 1, v});
        // ★ 上转到 fp32 再算 CE ★
        // bf16 只有 8 位尾数，logits 直接在 bf16 上做 log-softmax 会丢精度，
        // loss 值会呈现明显的量化台阶（实测出现 2.25 / 6.41 这种跳变）。
        if (flat.scalar_type().intern() != org.bytedeco.pytorch.global.torch.ScalarType.Float.intern()) {
            flat = flat.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        }
        Tensor tgt = labels.narrow(1, 0, t - 1).reshape(new long[]{t - 1});
        // ignore_index = -100（HF 默认），prompt 部分不参与 loss
        return new org.bytedeco.pytorch.llm.transformers.loss.CrossEntropyLoss(0.0, -100L)
                .compute(flat, tgt, null);
    }

    /** 计算一组样本的平均 loss。 */
    static double averageLoss(Qwen2ForCausalLM model, List<Sample> samples) {
        double sum = 0;
        int n = 0;
        for (Sample s : samples) {
            try {
                Tensor ids = QwenTextExportSupport.toDeviceTensor(
                        s.inputIds, new long[]{1, s.inputIds.length},
                        model.parameters().get(0).device());
                Tensor labels = QwenTextExportSupport.toDeviceTensor(
                        s.labels, new long[]{1, s.labels.length},
                        model.parameters().get(0).device());
                Tensor logits = model.forward(ids);
                Tensor loss = causalLmLoss(logits, labels);
                sum += loss.item_double();
                n++;
            } catch (Exception e) {
                // 某些样本可能超出 max_position_embeddings，跳过
            }
        }
        return n == 0 ? Double.NaN : sum / n;
    }

    /** 梯度裁剪（对齐 HF 的 max_grad_norm）。 */
    static void clipGradNorm(TensorVector params, float maxNorm) {
        if (params == null || params.size() == 0) return;
        try {
            double total = 0;
            for (int i = 0; i < params.size(); i++) {
                Tensor p = params.get(i);
                if (p == null || !p.defined()) continue;
                Tensor g = p.grad();
                if (g == null || !g.defined()) continue;
                double s = 0;
                int n = (int) g.numel();
                float[] vals = new float[n];
                g.cpu().contiguous().data_ptr_float().get(vals);
                for (float v : vals) s += (double) v * v;
                total += s;
            }
            double norm = Math.sqrt(total);
            if (norm > maxNorm && norm > 0) {
                double scale = maxNorm / norm;
                for (int i = 0; i < params.size(); i++) {
                    Tensor p = params.get(i);
                    if (p == null || !p.defined()) continue;
                    Tensor g = p.grad();
                    if (g == null || !g.defined()) continue;
                    g.mul_(new org.bytedeco.pytorch.Scalar(scale));
                }
            }
        } catch (Exception ignored) {}
    }
}
