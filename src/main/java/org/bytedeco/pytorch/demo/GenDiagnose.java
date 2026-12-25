/*
 * 诊断：真实生成到底发生了什么。
 *
 * 检查点：
 *   1. tokenizer 编码是否正确（中文 → 合理 token）
 *   2. eager 前向的 argmax 是否合理
 *   3. 逐 token 生成是否能产出可读文本
 *   4. chat template 是否可用
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public final class GenDiagnose {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        AutoModelForCausalLM.Bundle b = AutoModelForCausalLM.fromLocal(dir.toString());
        Module model = b.model();
        FastTokenizer tok = b.tokenizer();
        model.eval();

        System.out.println("=== tokenizer ===");
        System.out.println("vocabSize=" + tok.vocabSize() + " backend=" + tok.backend());
        String q = "什么是通货膨胀？";
        int[] ids = tok.encode(q, true).ids();
        System.out.println("q=" + q);
        System.out.println("ids=" + Arrays.toString(ids));
        System.out.println("tokens=" + tok.convertIdsToTokens(ids));
        System.out.println("decode(ids)=" + tok.decode(ids));

        System.out.println();
        System.out.println("=== 前向 ===");
        Tensor input = torch.tensor(toLong(ids))
                .to(torch.ScalarType.Long).reshape(new long[]{1, ids.length});
        Tensor logits = model.forward(input);
        System.out.println("logits shape=" + Arrays.toString(logits.sizes().vec().get()));
        Tensor last = logits.select(1, ids.length - 1).squeeze(0).to(torch.ScalarType.Float);
        org.bytedeco.pytorch.T_TensorTensor_T top = last.topk(5);
        float[] topVals = toFloats(top.get0());
        long[] topIds = toLongs(top.get1());
        System.out.println("  top5 values=" + Arrays.toString(topVals));
        System.out.println("  top5 ids  =" + Arrays.toString(topIds));
        for (long id : topIds) {
            System.out.println("    " + id + " -> " + tok.convertIdsToTokens(new int[]{(int) id}).get(0));
        }

        System.out.println();
        System.out.println("=== 逐 token 贪心生成 ===");
        List<Integer> cur = new ArrayList<>();
        for (int id : ids) cur.add(id);
        Tensor lg = logits;
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 20; i++) {
            Tensor step = lg.select(1, lg.size(1) - 1).squeeze(0);
            int next = (int) step.argmax().item().toLong();
            cur.add(next);
            String token = tok.convertIdsToTokens(new int[]{next}).get(0);
            sb.append(token);
            System.out.println("  step " + i + " -> id=" + next + " token=" + token
                    + " maxlogit=" + step.to(torch.ScalarType.Float).max().item_double());
            lg = model.forward(torch.tensor(toLong(cur.stream().mapToInt(Integer::intValue).toArray()))
                    .to(torch.ScalarType.Long).reshape(new long[]{1, cur.size()}));
        }
        System.out.println("generated tokens: " + sb);
        int[] gen = cur.stream().skip(ids.length).mapToInt(Integer::intValue).toArray();
        System.out.println("decode(gen)=" + tok.decode(gen));

        System.out.println();
        System.out.println("=== chat template ===");
        try {
            org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate ct = b.chatTemplate();
            System.out.println("template=" + (ct == null ? "null" : "present"));
            if (ct != null) {
                String rendered = ct.apply(List.of(
                        java.util.Map.of("role", "user", "content", q)));
                System.out.println("rendered=" + rendered);
                int[] cids = tok.encode(rendered, false).ids();
                System.out.println("chat ids=" + Arrays.toString(cids));
            }
        } catch (Throwable t) {
            System.out.println("chat template 失败: " + t);
        }
    }

    static float[] toFloats(Tensor t) {
        try (FloatPointer p = t.contiguous().data_ptr_float()) {
            float[] r = new float[(int) t.numel()];
            p.get(r);
            return r;
        }
    }

    static long[] toLongs(Tensor t) {
        try (LongPointer p = t.contiguous().data_ptr_long()) {
            long[] r = new long[(int) t.numel()];
            p.get(r);
            return r;
        }
    }

    static long[] toLong(int[] v) {
        long[] r = new long[v.length];
        for (int i = 0; i < v.length; i++) r[i] = v[i];
        return r;
    }
}
