/*
 * ONNX KV cache 导出的端到端验证：
 *
 *   1. 用原生多输入 trace 导出带 KV cache 的 ONNX 图
 *      （输入 = input_ids + 每层 past K/V；输出 = logits + 每层 present K/V）
 *   2. 校验图结构：输入 / 输出个数、名字、shape
 *   3. 用 ONNX Runtime 真实加载 + 增量解码推理
 *      —— 每一step 只喂 1 个 token，把上一步的 present 接到下一步的 past
 *   4. 对比「eager 模型的增量解码」与「ONNX 的增量解码」的 token 是否一致
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXKvCacheExporter;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

public final class OnnxKvCacheVerify {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path outDir = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genonnx_kv/Qwen__Qwen3-0.6B");
        int maxNew = args.length > 2 ? Integer.parseInt(args[2]) : 12;
        Files.createDirectories(outDir);

        System.out.println("==========================================================");
        System.out.println(" ONNX KV cache 导出 + 增量解码验证");
        System.out.println(" 模型: " + modelDir);
        System.out.println("==========================================================\n");

        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromLocal(modelDir.toString());
        PretrainedConfig cfg = bundle.config();
        bundle.model().eval();

        int nLayer = cfg.numHiddenLayers();
        // ★ cache 里存的是 GQA repeat 之后的 K/V（nHeads 份）★
        int nCacheHeads = cfg.numAttentionHeads();
        int nKvHeads = cfg.numKeyValueHeads();
        int headDim = cfg.headDim() > 0 ? cfg.headDim()
                : cfg.hiddenSize() / Math.max(1, cfg.numAttentionHeads());
        System.out.println("  结构: layers=" + nLayer + " nHeads=" + nCacheHeads
                + " nKvHeads=" + nKvHeads + " headDim=" + headDim);

        // ---- 导出 ----
        ExportOptions opt = new ExportOptions()
                .opsetVersion(17)
                .externalDataFile("kv_weights.data")
                .externalDataThreshold(1024L * 1024L)
                .artifactsDir(outDir.toString())
                .verbose(false);

        ONNXKvCacheExporter.Exporter ex = new ONNXKvCacheExporter.Exporter(
                bundle.model(), nLayer, nCacheHeads, headDim)
                .traceSeqLen(1)
                .tracePastLen(1)
                .options(opt);

        long t0 = System.currentTimeMillis();
        ONNXKvCacheExporter.Result res = ex.export();
        System.out.println("  导出耗时 " + (System.currentTimeMillis() - t0) / 1000 + "s");
        System.out.println("  " + res);
        for (String n : res.notes) System.out.println("    · " + n);

        Path onnxFile = outDir.resolve(modelDir.getFileName() + "_kv.onnx");
        Files.write(onnxFile, res.bytes);
        System.out.println("  写入 " + onnxFile + " (" + Files.size(onnxFile) + " 字节)");

        if (!res.hasKvCache) {
            System.out.println("✗ 没有导出 KV cache（inputs=" + res.inputNames.size()
                    + ", outputs=" + res.outputNames.size() + "）");
            return;
        }

        // ---- ONNX Runtime 加载 ----
        t0 = System.currentTimeMillis();
        ONNXSession sess = ONNXSession.load(onnxFile);
        System.out.println("  ORT 加载耗时 " + (System.currentTimeMillis() - t0) / 1000 + "s");
        System.out.println("  ORT 输入: " + sess.getInputNames());
        System.out.println("  ORT 输出: " + sess.getOutputNames());

        // ---- 真实增量解码 ----
        FastTokenizer tok = bundle.tokenizer();
        ChatTemplate ct = bundle.chatTemplate();
        if (ct == null) ct = ChatTemplate.detect(modelDir, cfg);
        if (ct != null) ct.disableThinking(true);

        String question = "中国的义务教育包括哪些阶段？请简要说明。";
        String prompt = ct != null
                ? ct.applyPrompt(List.of(Map.of("role", "user", "content", question)), true)
                : question;
        int[] ids = tok.encode(prompt, false).ids();
        System.out.println("  prompt " + ids.length + " tokens");

        int[] onnxTokens = onnxDecode(sess, ids, maxNew, nLayer, nCacheHeads, headDim);
        System.out.println("  ONNX 增量解码: " + tok.decode(onnxTokens, true));

        int[] eagerTokens = eagerDecode(bundle.model(), ids, maxNew, nLayer,
                nCacheHeads, headDim);
        System.out.println("  eager 增量解码: " + tok.decode(eagerTokens, true));

        boolean same = Arrays.equals(onnxTokens, eagerTokens);
        System.out.println();
        System.out.println(same
                ? "✓ ONNX 与 eager 的增量解码 token 完全一致"
                : "✗ token 不一致：ONNX=" + Arrays.toString(onnxTokens)
                  + " eager=" + Arrays.toString(eagerTokens));
    }

    // ==================================================================
    // ONNX 增量解码
    // ==================================================================
    private static int[] onnxDecode(ONNXSession sess, int[] promptIds, int maxNew,
                                    int nLayer, int nCacheHeads, int headDim) {
        int[] out = new int[maxNew];
        int n = 0;
        int B = 1;
        // past K/V（初始为空）
        Tensor[] pastKs = new Tensor[nLayer];
        Tensor[] pastVs = new Tensor[nLayer];
        long[] kvShape = new long[]{B, nCacheHeads, 0, headDim};
        for (int i = 0; i < nLayer; i++) {
            pastKs[i] = org.bytedeco.pytorch.global.torch.zeros(kvShape);
            pastVs[i] = org.bytedeco.pytorch.global.torch.zeros(kvShape);
        }

        for (int step = 0; step < maxNew; step++) {
            // 本步喂入的 token：第一步喂整个 prompt，之后每步喂 1 个
            int[] feed = (step == 0) ? promptIds : new int[]{out[n - 1]};
            Tensor ids = org.bytedeco.pytorch.global.torch.tensor(toLong(feed))
                    .reshape(new long[]{B, feed.length});

            java.util.Map<String, Tensor> in = new java.util.LinkedHashMap<>();
            in.put("input_ids", ids);
            for (int i = 0; i < nLayer; i++) {
                in.put("past_key_" + i, pastKs[i]);
                in.put("past_value_" + i, pastVs[i]);
            }
            java.util.Map<String, Tensor> res = sess.run(in);
            if (res == null || res.isEmpty()) break;

            Tensor logits = res.get("logits");   // [B, T, V]
            if (logits == null) {
                System.out.println("  ✗ 输出里没有 logits，实际输出: " + res.keySet());
                break;
            }
            int next = argmaxLast(logits, feed.length);
            out[n++] = next;

            // present -> 下一步的 past
            for (int i = 0; i < nLayer; i++) {
                Tensor pk = res.get("present_key_" + i);
                Tensor pv = res.get("present_value_" + i);
                if (pk == null || pv == null) {
                    System.out.println("  ✗ 缺少 present K/V，第 " + i + " 层，输出: " + res.keySet());
                    return Arrays.copyOf(out, n);
                }
                pastKs[i] = pk;
                pastVs[i] = pv;
            }
            if (next == 151643 || next == 151645) break;
        }
        return Arrays.copyOf(out, n);
    }

    // ==================================================================
    // eager 增量解码（对照）
    // ==================================================================
    private static int[] eagerDecode(org.bytedeco.pytorch.nn.Module model,
                                     int[] promptIds, int maxNew,
                                     int nLayer, int nCacheHeads, int headDim) {
        org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM q =
                (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) model;
        Tensor[] pastKs = new Tensor[nLayer];
        Tensor[] pastVs = new Tensor[nLayer];
        long[] kvShape = new long[]{1, nCacheHeads, 0, headDim};
        for (int i = 0; i < nLayer; i++) {
            pastKs[i] = org.bytedeco.pytorch.global.torch.zeros(kvShape);
            pastVs[i] = org.bytedeco.pytorch.global.torch.zeros(kvShape);
        }
        int[] out = new int[maxNew];
        int n = 0;
        long pos = 0;
        for (int step = 0; step < maxNew; step++) {
            int[] feed = (step == 0) ? promptIds : new int[]{out[n - 1]};
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    q.forwardCached(org.bytedeco.pytorch.global.torch.tensor(toLong(feed))
                                    .reshape(new long[]{1, feed.length}),
                            pos, pastKs, pastVs);
            for (int i = 0; i < nLayer; i++) {
                pastKs[i] = catDim2(pastKs[i], r.newKs[i]);
                pastVs[i] = catDim2(pastVs[i], r.newVs[i]);
            }
            pos += feed.length;
            int next = argmaxLast(r.hidden(), feed.length);
            out[n++] = next;
            if (next == 151643 || next == 151645) break;
        }
        return Arrays.copyOf(out, n);
    }

    private static Tensor catDim2(Tensor a, Tensor b) {
        if (a == null || !a.defined() || a.size(2) == 0) return b;
        if (b == null || !b.defined() || b.size(2) == 0) return a;
        return org.bytedeco.pytorch.global.torch.cat(new TensorVector(a, b), 2);
    }

    private static int argmaxLast(Tensor t, int T) {
        Tensor row = t.select(1, T - 1).select(0, 0);
        float[] data = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(row);
        int best = 0;
        float bv = data[0];
        for (int i = 1; i < data.length; i++) {
            if (data[i] > bv) { bv = data[i]; best = i; }
        }
        return best;
    }

    private static long[] toLong(int[] a) {
        long[] r = new long[a.length];
        for (int i = 0; i < a.length; i++) r[i] = a[i];
        return r;
    }

    private static int[] toArr(List<Integer> l) {
        int[] r = new int[l.size()];
        for (int i = 0; i < l.size(); i++) r[i] = l.get(i);
        return r;
    }
}
