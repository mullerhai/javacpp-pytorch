/*
 * 诊断：chat template + 分词器 到底喂了什么给模型。
 *
 * 现象：native 评测里模型输出是
 *   "system You are a helpful assistant. user 中国的义务教育包括哪些阶段？…"
 * —— 这是**在复述 prompt**，不是在回答。
 *
 * 排查点：
 *   1. ChatTemplate.apply() 产出的字符串长什么样？
 *   2. FastTokenizer.encode() 能不能把 <|im_start|> / <|im_end|>
 *      编码成**单个**特殊 token id（而不是拆成普通字符）？
 *   3. 首 token 的 argmax 是不是一个合理的后续 token？
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

public final class GenDiagnose2 {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromLocal(modelDir.toString());
        Module model = bundle.model();
        FastTokenizer tok = bundle.tokenizer();
        model.eval();

        ChatTemplate ct = bundle.chatTemplate();
        System.out.println("chat template = " + (ct == null ? "无" : "present"));

        String question = "中国的义务教育包括哪些阶段？请简要说明。";
        String prompt = ct != null
                ? ct.apply(List.of(Map.of("role", "user", "content", question)), true)
                : question;

        System.out.println();
        System.out.println("=== prompt 原文 ===");
        System.out.println(prompt);
        System.out.println("=== prompt 长度 = " + prompt.length() + " 字符 ===");

        int[] ids = tok.encode(prompt, false).ids();
        System.out.println();
        System.out.println("=== 编码结果 = " + ids.length + " 个 token ===");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < ids.length; i++) {
            sb.append(ids[i]).append(" ");
        }
        System.out.println(sb);

        // 特殊 token 检查
        System.out.println();
        System.out.println("=== 关键 id 检查 ===");
        // Qwen3: <|im_start|>=151644, <|im_end|>=151645
        check(tok, ids, 151644, "<|im_start|>");
        check(tok, ids, 151645, "<|im_end|>");
        check(tok, ids, 151643, "<|endoftext|>");

        // 单独编码特殊标记，看是不是被拆开
        System.out.println();
        System.out.println("=== 特殊标记单独编码 ===");
        for (String s : new String[]{"<|im_start|>", "<|im_end|>", "<|endoftext|>"}) {
            int[] one = tok.encode(s, false).ids();
            System.out.println("  " + s + " → " + one.length + " 个 id: " + java.util.Arrays.toString(one));
        }

        // 首 token 预测
        System.out.println();
        System.out.println("=== 首 token 预测 ===");
        Tensor logits = model.forward(MultiBackendEval.buildIds(ids));
        Tensor last = logits.select(1, logits.size(1) - 1);
        Tensor top = last.argmax();
        System.out.println("  下一个 token id = " + top.item_long());
        System.out.println("  解码 = \"" + tok.decode(new int[]{(int) top.item_long()}, true) + "\"");

        // top-5：用一个 0/1 mask 屏蔽已选位置
        int vsize = (int) last.size(0);
        float[] mask = new float[vsize];
        java.util.Arrays.fill(mask, 1f);
        for (int k = 0; k < 5; k++) {
            int id = (int) last.argmax().item_long();
            System.out.printf("    #%d id=%d → \"%s\"%n",
                    k, id, tok.decode(new int[]{id}, true));
            mask[id] = 0f;
            last = last.mul(org.bytedeco.pytorch.global.torch.tensor(mask));
        }

        // 用 tokenizer.decode 看看整句解码成什么
        System.out.println();
        System.out.println("=== 整句 decode（不 skip special）===");
        System.out.println(tok.decode(ids, false));
    }

    static void check(FastTokenizer tok, int[] ids, int want, String name) {
        int cnt = 0;
        for (int id : ids) if (id == want) cnt++;
        System.out.println("  " + name + " (id=" + want + ") 出现 " + cnt + " 次"
                + (cnt == 0 ? "   ← ★ 没被识别成特殊 token ★" : ""));
    }
}
