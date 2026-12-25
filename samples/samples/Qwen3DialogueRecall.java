import org.bytedeco.pytorch.llm.enterprise.*;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;

import java.nio.file.*;
import java.util.*;

/**
 * 10 轮中文对话召回测试（Qwen3-0.6B，MPS）。
 *
 * <p>要求：</p>
 * <ul>
 *   <li>完整 tokenizer 配件（tokenizer.json / vocab.json / merges.txt）全部加载</li>
 *   <li>ChatML chat template（{@code <|im_start|>role\n…<|im_end|>}）</li>
 *   <li>多轮上下文累积（每轮把历史 assistant 回复也带上）</li>
 *   <li>KV cache 增量解码</li>
 * </ul>
 */
public class Qwen3DialogueRecall {

    /** 一轮对话。 */
    static final class Turn {
        final String role;
        final String content;
        Turn(String role, String content) { this.role = role; this.content = content; }
    }

    static Turn user(String s) { return new Turn("user", s); }
    static Turn assistant(String s) { return new Turn("assistant", s); }
    static Turn system(String s) { return new Turn("system", s); }

    public static void main(String[] args) throws Exception {
        Path modelPath = Paths.get(args.length > 0 ? args[0] : "models/Qwen__Qwen3-0.6B");
        String device = args.length > 1 ? args[1] : "mps";

        // ---------- 加载 ----------
        EnterprisePipeline.Options o = new EnterprisePipeline.Options();
        o.device = device;
        o.loadTokenizer = true;          // 必须加载完整 tokenizer 配件
        o.strict = false;
        o.logger = System.out::println;

        long t0 = System.nanoTime();
        EnterpriseModel model = EnterprisePipeline.create(o).load(modelPath);
        double loadMs = (System.nanoTime() - t0) / 1e6;

        System.out.println("=========================================================");
        System.out.println("  设备      : " + model.deviceName());
        System.out.println("  格式      : " + model.format());
        System.out.println("  加载耗时  : " + String.format("%.0f ms", loadMs));
        System.out.println("  tokenizer : " + (model.tokenizer() != null ? "已加载" : "缺失!"));
        System.out.println("=========================================================");

        // ---------- 生成配置（贴近 Qwen3 推荐设置） ----------
        // maxNewTokens 必须给「思考模式」留够预算：Qwen3 的 <think> 本身就要
        // 200+ token，预算太小会把回复截断在半截思维链里，
        // 既影响单轮质量，也会污染下一轮的历史上下文。
        int maxNew = args.length > 2 ? Integer.parseInt(args[2]) : 512;
        GenerationConfig gen = GenerationConfig.builder()
                .doSample(true)
                .temperature(0.6)
                .topK(20)
                .topP(0.95)
                .maxNewTokens(maxNew)
                .useCache(true)
                .build();

        // ---------- 10 轮对话脚本 ----------
        List<Turn> script = new ArrayList<>();
        script.add(system("你是一个乐于助人的中文 AI 助手，回答要准确、简洁、有条理。"));
        script.add(user("你好，请用一句话介绍一下你自己。"));
        script.add(user("用中文解释一下什么是「矩阵乘法」，并给一个 2x2 的例子。"));
        script.add(user("我刚才说的矩阵乘法，你还记得核心要点吗？请复述一遍。"));
        script.add(user("把上面那个 2x2 矩阵乘法的例子再写一遍具体数字。"));
        script.add(user("中国的首都是哪里？它的、人口大概是多少？请说明数据来源。"));
        script.add(user("刚才提到的首都是什么？再说一次。"));
        script.add(user("请用中文写一段 50 字左右的春天景色描写。"));
        script.add(user("上面那段春天描写的主题词是什么？"));
        script.add(user("最后，请用一句话总结我们这次对话讨论过的三个主要话题。"));

        // ---------- 跑 ----------
        List<Map<String, String>> history = new ArrayList<>();
        int turn = 0;
        long totalGenMs = 0;
        int totalGenTokens = 0;

        for (Turn t : script) {
            if (t.role.equals("system")) {
                history.add(Map.of("role", "system", "content", t.content));
                continue;
            }
            if (t.role.equals("user")) {
                history.add(Map.of("role", "user", "content", t.content));
                turn++;
                System.out.println("\n─────────────────────────────────────────────────────────");
                System.out.printf("【第 %d 轮 · 用户】%s%n", turn, t.content);
                System.out.println("─────────────────────────────────────────────────────────");

                long g0 = System.nanoTime();
                String reply = model.chat(history, gen);
                long g1 = System.nanoTime();
                double ms = (g1 - g0) / 1e6;

                // 统计生成 token 数（用 tokenizer 反查）
                int nTok = countGeneratedTokens(model, reply);
                totalGenMs += ms;
                totalGenTokens += nTok;

                System.out.println("【模型回复】");
                System.out.println(reply);
                System.out.printf("%n   ⏱ %.0f ms | 🕮 %d tokens | %.2f tok/s%n",
                        ms, nTok, nTok / (ms / 1000.0));

                history.add(Map.of("role", "assistant", "content", reply));
            }
        }

        // ---------- 汇总 ----------
        System.out.println("\n=========================================================");
        System.out.printf("  总计 10 轮 | 生成 %d tokens | 累计 %.1f s | 平均 %.2f tok/s%n",
                totalGenTokens, totalGenMs / 1000.0, totalGenTokens / (totalGenMs / 1000.0));
        System.out.println("=========================================================");

        model.close();
    }

    /** 统计 assistant 回复的 token 数（用完整 tokenizer 编码）。 */
    static int countGeneratedTokens(EnterpriseModel model, String text) {
        try {
            return model.tokenizer().encode(text, false).ids().length;
        } catch (Throwable t) {
            return 0;
        }
    }
}
