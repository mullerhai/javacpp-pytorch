import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.ClassType;
import org.bytedeco.pytorch.Type;
import org.bytedeco.pytorch.QualifiedNameOptional;
import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.c10.QualifiedName;
import org.bytedeco.pytorch.c10.Symbol;
import org.bytedeco.pytorch.jit.CompilationUnit;
import org.bytedeco.pytorch.jit.Function;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueVector;

import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 探针：验证 Java 侧能不能直接构造 TorchScript 图并执行。
 *
 * <p>这是「纯 Java 版 ONNX 导入」可行性的关键：如果 Java 能建图 + 跑图，
 * 那么 ONNX → ATen 的翻译就可以完全放在 Java 侧做，
 * 不必依赖 C++ 的 onnx_import_impl.h。</p>
 */
public class JavaJitGraphProbe {

    public static void main(String[] args) {
        try {
            // ---- 路径 A：Graph.insert(schema 驱动) ----
            // 构造 NamedValue 数组需要 std::vector<NamedValue>，JavaCPP 没生成
            // 该 vector 类（只有 ArrayRef），所以 insert 路径在纯 Java 侧
            // 只能退化成「自己构造 vector」。
            System.out.println("[探针] ---- 路径 A: Graph.insert ----");
            try {
                Graph g0 = new Graph();
                Value in0 = g0.insertInput(0, "x");
                org.bytedeco.pytorch.jit.NamedValue nv =
                        new org.bytedeco.pytorch.jit.NamedValue(in0);
                org.bytedeco.pytorch.jit.NamedValueArrayRef a =
                        new org.bytedeco.pytorch.jit.NamedValueArrayRef(nv, 1);
                System.out.println("[探针] ArrayRef size = " + a.size());
                Value v = g0.insert(Symbol.aten("add"), a);
                System.out.println("[探针] insert 成功: " + (v != null));
            } catch (Throwable t) {
                String m = t.getMessage();
                System.out.println("[探针] insert 路径不可用: "
                        + (m == null ? t.toString() : m.split("\n")[0]));
            }

            // ---- 路径 B：Graph.create + insertNode（确定性）----
            System.out.println("[探针] ---- 路径 B: Graph.create ----");
            CompilationUnit cu = new CompilationUnit();
            ClassType type = ClassType.create(
                    new QualifiedNameOptional(new QualifiedName("__torch__.JavaProbe")),
                    cu, true, "", new StringVector());

            Graph g = new Graph();
            // self 必须是图的第一个输入，类型是 ClassType 本身。
            Value self = g.insertInput(0, "self");
            self.setType(new Type.TypePtr(type));
            Value x = g.insertInput(1, "x");

            Value c = g.insertConstant(new IValue(2.0));
            System.out.println("[探针] insertConstant 成功");

            ValueVector vs = new ValueVector();
            vs.push_back(x);
            vs.push_back(c);
            JitNode n = g.create(Symbol.aten("add"), vs);
            System.out.println("[探针] create 成功: " + (n != null));
            g.insertNode(n);
            System.out.println("[探针] insertNode 成功");
            g.registerOutput(n.output(0));

            System.out.println("[探针] 图内容:\n" + g.toString());

            Function fn = cu.create_function(
                    new QualifiedName("forward"), g, false);
            System.out.println("[探针] create_function 成功: " + (fn != null));

            type.addMethod(fn);
            System.out.println("[探针] addMethod 成功");

            JitModule mod = new JitModule(cu, type);
            System.out.println("[探针] JitModule 构造成功: " + (mod != null));

            // ---- 执行 ----
            Tensor t = randn(new long[]{2, 3});
            IValueVector stack = new IValueVector();
            stack.push_back(new IValue(t));
            IValue res = mod.forward(stack);
            System.out.println("[探针] mod.forward 结果: " + res);

            if (res.isTensor()) {
                Tensor rt = res.toTensor();
                System.out.println("[探针] 结果维度: " + rt.dim());
                System.out.println("[探针] 结果值[0][0]: " + rt.item_double());
            }
            System.out.println("[探针] ===== 全部通过 =====");
        } catch (Throwable t) {
            System.out.println("[探针] ===== 失败 =====");
            t.printStackTrace();
        }
    }
}
