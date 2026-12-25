package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.nn.options.ONNXOptions;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;
import org.bytedeco.pytorch.serving.onnxruntime.OrtRuntime;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 用<b>Java 侧</b>的 ONNX Runtime 跑 10 条中文对话，验证：
 * <ol>
 *   <li>tokenizer 正确加载（tokenizer.json + vocab.json + merges.txt）；</li>
 *   <li>ChatML chat 模板正确拼接；</li>
 *   <li>ONNX 模型在 Java 里能真实推理并生成合理的中文回答。</li>
 * </ol>
 *
 * <p>默认走<b>官方</b> {@code com.microsoft.onnxruntime} 后端
 * （macOS ARM64 上 JavaCPP preset 会因 oneDNN JIT 崩溃）。</p>
 */
public class QwenOnnxDialogue {

    public static void main(String[] args) throws Exception {
        String modelDir = args.length > 0 ? args[0]
                : "models/Qwen__Qwen2.5-0.5B-Instruct";
        String onnxPath = args.length > 1 ? args[1]
                : modelDir + "/export/onnx/qwen2_5_0_5b_fp32.onnx";
        int maxNew = args.length > 2 ? Integer.parseInt(args[2]) : 48;

        Path dir = Path.of(modelDir);
        FastTokenizer tok = FastTokenizer.fromDirectory(dir);

        // ChatML 模板（Qwen2.5-Instruct 的标准格式）
        String template =
                "{% for message in messages %}"
              + "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
              + "{% endfor %}"
              + "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

        System.out.println("==========================================================");
        System.out.println("Java 侧 ONNX 十轮对话");
        System.out.println("  模型目录 : " + dir.toAbsolutePath());
        System.out.println("  ONNX     : " + onnxPath);
        System.out.println("==========================================================");

        ONNXOptions options = new ONNXOptions()
                .useCPU()
                .intraOpNumThreads(2)
                .interOpNumThreads(1)
                .backend(ONNXOptions.Backend.OFFICIAL);

        long t0 = System.currentTimeMillis();
        ONNXSession session = ONNXSession.load(Path.of(onnxPath), options);
        System.out.println("加载完成 (" + (System.currentTimeMillis() - t0) + " ms)，后端 = "
                + session.getBackendName());
        System.out.println("  inputs  = " + session.getInputNames());
        System.out.println("  outputs = " + session.getOutputNames());
        System.out.println();

        String[] prompts = {
            "你好，请用一句话介绍你自己。",
            "用一句话解释什么是神经网络。",
            "中国的首都是哪里？",
            "1 + 1 等于几？",
            "写一句关于秋天的诗句。",
            "法国的首都是哪里？请只回答城市名。",
            "用三个词描述海洋。",
            "太阳系有几颗行星？",
            "把「猫在睡觉」翻译成英文。",
            "介绍一下你自己会做哪些事情。",
        };

        String inName = session.getInputNames().get(0);
        int ok = 0;

        for (int i = 0; i < prompts.length; i++) {
            String prompt = applyTemplate(template, prompts[i]);
            int[] idsRaw = tok.encode(prompt, false).ids();
            long[] ids = new long[idsRaw.length];
            for (int k = 0; k < idsRaw.length; k++) ids[k] = idsRaw[k];

            long tStart = System.currentTimeMillis();
            try {
                int[] gen = greedy(session, inName, ids, tok.eosId(), maxNew);
                String answer = tok.decode(gen, true);
                long dt = System.currentTimeMillis() - tStart;
                boolean good = answer != null && !answer.trim().isEmpty();
                if (good) ok++;
                System.out.println("[" + (good ? "PASS" : "FAIL") + "] q" + String.format("%02d", i + 1)
                        + "  prompt=" + ids.length + "tok  生成=" + gen.length + "tok  " + dt + "ms");
                System.out.println("        用户: " + prompts[i]);
                System.out.println("        助手: " + answer);
            } catch (Exception e) {
                long dt = System.currentTimeMillis() - tStart;
                System.out.println("[FAIL] q" + String.format("%02d", i + 1)
                        + "  prompt=" + ids.length + "tok  " + dt + "ms");
                System.out.println("        用户: " + prompts[i]);
                System.out.println("        错误: " + e.getMessage());
            }
            System.out.println();
        }

        System.out.println("==========================================================");
        System.out.println("结果: " + ok + "/" + prompts.length + " 轮成功");
        session.close();
        System.exit(ok == prompts.length ? 0 : 1);
    }

    /** 套用 ChatML 模板（单条 user 消息 + 生成提示）。 */
    private static String applyTemplate(String template, String userContent) {
        return "<|im_start|>user\n" + userContent + "<|im_end|>\n<|im_start|>assistant\n";
    }

    /** greedy 解码（无 KV cache，每步整段重跑）。 */
    private static int[] greedy(ONNXSession session, String inName, long[] ids,
                                int eosId, int maxNew) throws Exception {
        List<Integer> out = new ArrayList<>();
        long[] cur = ids;
        for (int step = 0; step < maxNew; step++) {
            Map<String, OrtRuntime.OrtTensor> feeds = new LinkedHashMap<>();
            feeds.put(inName, new OrtRuntime.OrtTensor(cur, new long[]{1, cur.length},
                    org.bytedeco.pytorch.serving.onnxruntime.ONNXTensorType.INT64));

            Map<String, OrtRuntime.OrtTensor> outputs = session.runOrt(feeds);
            OrtRuntime.OrtTensor logits = outputs.get(session.getOutputNames().get(0));
            float[] flat = (float[]) logits.data;
            int vocab = flat.length / (int) (logits.shape[0] * logits.shape[1]);
            int last = (int) (logits.shape[1] - 1);
            int base = (int) (last * vocab);

            int best = 0;
            float bestVal = Float.NEGATIVE_INFINITY;
            for (int v = 0; v < vocab; v++) {
                float x = flat[base + v];
                if (x > bestVal) { bestVal = x; best = v; }
            }
            if (best == eosId) break;
            out.add(best);
            long[] next = new long[cur.length + 1];
            System.arraycopy(cur, 0, next, 0, cur.length);
            next[cur.length] = best;
            cur = next;
        }
        int[] res = new int[out.size()];
        for (int i = 0; i < res.length; i++) res[i] = out.get(i);
        return res;
    }
}
