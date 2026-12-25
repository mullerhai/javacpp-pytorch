import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplateRegistry;

import java.util.List;
import java.util.Map;

/** 验证内置 chat template 库：家族识别 + 渲染结果。 */
public final class ChatTemplateVerify {
    public static void main(String[] args) {
        System.out.println("=== 内置 chat template 库 ===");
        System.out.println("模板数: " + ChatTemplateRegistry.names().size());
        System.out.println();

        String[] models = {
                "Qwen3-0.6B", "Qwen__Qwen2.5-0.5B-Instruct", "Qwen2.5-VL-3B-Instruct",
                "DeepSeek-R1-Distill-Qwen-1.5B", "deepseek-ai/DeepSeek-V3",
                "meta-llama/Llama-3.2-3B", "meta-llama/Llama-2-7b-hf",
                "mistralai/Mistral-7B-v0.3", "mistralai/Mixtral-8x7B",
                "google/gemma-2-2b", "google/gemma-3-4b",
                "microsoft/Phi-3-mini-4k-instruct", "THUDM/glm-4-9b-chat",
                "01-ai/Yi-1.5-6B-Chat", "internlm/internlm2_5-7b-chat",
                "baichuan-inc/Baichuan2-13B-Chat", "TinyLlama/TinyLlama-1.1B-Chat",
                "allenai/OLMo-2-1124-7B", "CohereForAI/aya-23-8b",
                "stabilityai/starcoder2-7b", "microsoft/orion-14b",
                "upstage/SOLAR-10.7B-Instruct-v1.0", "tiiuae/falcon-7b",
                "openai/gpt-oss-20b"
        };

        List<Map<String, String>> msgs = List.of(
                Map.of("role", "system", "content", "你是助手"),
                Map.of("role", "user", "content", "你好"));

        System.out.printf("%-36s %-10s %s%n", "模型名", "命中模板", "渲染片段");
        System.out.println("-".repeat(100));
        for (String m : models) {
            String name = ChatTemplateRegistry.detectName(m);
            ChatTemplate t = ChatTemplate.byName(name);
            String rendered = t.apply(msgs, true).replace("\n", "\\n");
            if (rendered.length() > 42) rendered = rendered.substring(0, 42) + "…";
            System.out.printf("%-36s %-10s %s%n", m, name, rendered);
        }

        System.out.println();
        System.out.println("=== 特殊 token 字典表抽查 ===");
        for (String n : List.of("qwen3", "deepseek_r1", "llama3", "glm", "gemma", "phi3")) {
            ChatTemplateRegistry.Spec s = ChatTemplateRegistry.specFor(n);
            System.out.printf("%-14s %-22s token数=%d  think家族=%s%n",
                    n, s.displayName(), s.specialTokens().size(),
                    ChatTemplateRegistry.isThinkingFamily(n));
        }
    }
}
