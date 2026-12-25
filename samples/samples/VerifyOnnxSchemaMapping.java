import java.io.File;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.onnx.schema.ONNXAtenOpMap;
import org.bytedeco.pytorch.onnx.schema.ONNXOpSchema;
import org.bytedeco.pytorch.onnx.schema.ONNXOperatorRegistry;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaMapper;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaRegistry;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaValidator;

/**
 * 验证 Java 侧 ONNX schema 映射层。
 *
 * <p>检查项：
 * <ol>
 *   <li>官方 schema 注册表能加载（javacpp {@code org.bytedeco:onnx}）；</li>
 *   <li>Java 的 ONNX→ATen 映射表与 C++ 的 {@code onnx_op_map.h} 一致；</li>
 *   <li>能按域 / 算子 / opset 查到 schema；</li>
 *   <li>能校验一个真实的 ONNX 模型。</li>
 * </ol>
 */
public class VerifyOnnxSchemaMapping {

    private static int failures = 0;

    public static void main(String[] args) throws Exception {
        // ---- 1. 注册表加载 ----
        ONNXSchemaRegistry reg = ONNXSchemaRegistry.getInstance();
        System.out.print(reg.summary());
        // 注意：不能用 getLoadedSchemaVersion() > 0 判断「加载成功」——
        // ONNX 把各 opset 的算子 schema 编译进库，没有独立的 schema 文件，
        // GetLoadedSchemaVersion() 对内置 schema 恒为 0，与加载成功与否无关。
        // 正确的判断依据是「加载到的算子数」。
        check("官方 schema 已加载（算子数 > 200）", reg.getOperatorCount() > 200);
        check("官方 schema 含历史形态（条目数 > 500）",
                reg.getLoadedSchemaEntryCount() > 500);
        check("ai.onnx 域算子数 > 150", reg.listOperators("ai.onnx").size() > 150);
        check("ai.onnx.ml 域算子数 > 10",
                reg.listOperators("ai.onnx.ml").size() > 10);

        // ---- 2. 逐算子查询 ----
        ONNXOpSchema gru = reg.lookup("GRU", 17, "ai.onnx");
        check("查到 GRU schema", gru != null);
        if (gru != null) {
            System.out.println("  GRU: " + gru);
            check("GRU 有 sequence_lens 输入",
                    gru.getInputs().contains("sequence_lens")
                    || gru.getInputs().contains("sequence_lens"));
            check("GRU 有 hidden_size 属性", gru.hasAttribute("hidden_size"));
            check("GRU 有 linear_before_reset 属性",
                    gru.hasAttribute("linear_before_reset"));
        }
        ONNXOpSchema matmul = reg.lookup("MatMul", 17, "ai.onnx");
        check("查到 MatMul schema", matmul != null);
        ONNXOpSchema unknown = reg.lookup("ThisOpDoesNotExist", 17, "ai.onnx");
        check("不存在的算子返回 null", unknown == null);

        // ---- 3. Java 表 vs C++ 表 ----
        String cppPath = "src/main/resources/org/bytedeco/pytorch/include/onnx_op_map.h";
        String report = ONNXAtenOpMap.verifyAgainstCppTable(cppPath);
        System.out.print(report);
        check("Java 映射表与 C++ onnx_op_map.h 一致",
                report.contains("结论：Java 表与 C++ 表一致"));

        // ---- 4. 交叉校验 ----
        System.out.print(ONNXSchemaValidator.crossCheck("."));
        check("Java 映射表条目数 > 150", ONNXAtenOpMap.size() > 150);

        // ---- 5. 反射式算子注册表 ----
        ONNXOperatorRegistry opReg = ONNXOperatorRegistry.getInstance();
        check("算子注册表可用", opReg != null);

        // ---- 6. 模型校验 ----
        ONNXSchemaMapper mapper = ONNXSchemaMapper.getInstance();
        List<String> models = new ArrayList<>();
        if (args != null) {
            for (String a : args) {
                models.add(a);
            }
        }
        if (models.isEmpty()) {
            // 找一批默认模型
            collectModels(new File("models"), models);
            collectModels(new File("/tmp/mf_crash"), models);
            collectModels(new File("/tmp/mf_all"), models);
        }
        System.out.println("[验证] 待校验模型数: " + models.size());
        int ok = 0, bad = 0;
        for (String m : models) {
            ONNXSchemaValidator.Result r = mapper.validate(m);
            if (r.isValid()) {
                ok++;
            } else {
                bad++;
                System.out.println("[验证] " + m + " 校验失败:");
                System.out.println(r.getReport());
            }
        }
        System.out.println("[验证] 模型校验: 通过 " + ok + " / 失败 " + bad);
        if (models.isEmpty()) {
            System.out.println("[验证] （没有可用模型，跳过模型校验）");
        } else {
            check("所有模型通过官方 schema 校验", bad == 0);
        }

        System.out.println();
        System.out.println(failures == 0
                ? "===== 全部通过 ====="
                : "===== 有 " + failures + " 项失败 =====");
        if (failures > 0) {
            System.exit(1);
        }
    }

    private static void collectModels(File dir, List<String> out) {
        if (dir == null || !dir.isDirectory()) {
            return;
        }
        File[] fs = dir.listFiles();
        if (fs == null) {
            return;
        }
        for (File f : fs) {
            if (f.isDirectory()) {
                collectModels(f, out);
            } else if (f.getName().endsWith(".onnx")) {
                out.add(f.getAbsolutePath());
            }
        }
    }

    private static void check(String name, boolean ok) {
        System.out.println((ok ? "[通过] " : "[失败] ") + name);
        if (!ok) {
            failures++;
        }
    }
}
