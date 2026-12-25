import org.bytedeco.onnx.OpSchema;
import org.bytedeco.onnx.OpSchemaRegistry;
import org.bytedeco.onnx.OpSchemaVector;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.TreeMap;

/**
 * 探针：枚举 javacpp onnx preset 里的全量算子 schema。
 *
 * <p>用来核实「700 多个 ops」的真实构成：
 * 胶水类 667 个 = 221 个不同算子 x 各自的多个 opset 版本；
 * 运行时 {@code OpSchemaRegistry} 里则是「算子 x 版本形态」的全量形态。</p>
 */
public class OnnxSchemaEnumerateProbe {

    public static void main(String[] args) throws Exception {
        // 触发各 opset 的静态注册（与 ONNXSchemaRegistry.loadNativeSchemas 一致）
        for (int v = 1; v <= 27; v++) {
            try { Class.forName("org.bytedeco.onnx.OpSet_Onnx_ver" + v); } catch (Throwable t) { }
        }
        for (int v = 1; v <= 5; v++) {
            try { Class.forName("org.bytedeco.onnx.OpSet_OnnxML_ver" + v); } catch (Throwable t) { }
        }
        try { Class.forName("org.bytedeco.onnx.OpSet_OnnxTraining_ver1"); } catch (Throwable t) { }

        OpSchemaVector latest = OpSchemaRegistry.get_all_schemas();
        OpSchemaVector hist = OpSchemaRegistry.get_all_schemas_with_history();

        System.out.println("[枚举] 最新形态算子数 = " + latest.size());
        System.out.println("[枚举] 含历史形态算子数 = " + hist.size());

        // 按域统计
        Map<String, Integer> byDomain = new TreeMap<>();
        Map<String, Integer> versionsPerOp = new TreeMap<>();
        for (long i = 0; i < hist.size(); i++) {
            OpSchema s = hist.get(i);
            if (s == null || s.isNull()) continue;
            String dom = s.domain() == null || s.domain().isNull()
                    ? "" : s.domain().getString();
            if (dom.isEmpty()) dom = "ai.onnx";
            byDomain.merge(dom, 1, Integer::sum);
            String key = dom + "::" + s.Name().getString();
            versionsPerOp.merge(key, 1, Integer::sum);
        }
        System.out.println("[枚举] 按域分布（历史形态口径）:");
        byDomain.forEach((k, v) -> System.out.println("   " + k + " : " + v + " 个形态"));

        // 列出算子名 -> 版本数
        System.out.println("[枚举] 不同算子数(历史口径) = " + versionsPerOp.size());

        // 抽样打印一个算子的全部版本
        for (Map.Entry<String, Integer> e : versionsPerOp.entrySet()) {
            if (e.getKey().endsWith("::GRU") || e.getKey().endsWith("::Attention")
                    || e.getKey().endsWith("::RotaryEmbedding")) {
                System.out.println("[枚举] " + e.getKey() + " 有 " + e.getValue() + " 个版本形态");
            }
        }
    }
}
