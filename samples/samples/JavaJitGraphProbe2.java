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
 * 探针 2：验证用「带 overload 名的完整 symbol」建图能否绕过 alias analysis 断言。
 *
 * <p>背景：C++ 的 aten_builder.h 明确指出，裸 {@code Symbol::aten("add")} 建节点
 * 会在 libtorch 的 alias analysis 阶段炸掉：
 * <pre>INTERNAL ASSERT FAILED ... We don't have an op for aten::add but it isn't a special case.</pre>
 * 原因是 add 有 16 个 overload，裸名字无法唯一确定 overload。
 *
 * <p>本探针测试三种可能的绕过方式：
 * <ol>
 *   <li>{@code Symbol.fromQualString("aten::add.Tensor")} —— 完整 overload 名</li>
 *   <li>用 ATen 的注册表（{@code getAllOperatorsFor}）查出真实 overload</li>
 * </ol>
 */
public class JavaJitGraphProbe2 {

    public static void main(String[] args) {
        // ---- 先查 ATen 注册表，看 add 有哪些 overload ----
        try {
            Symbol addSym = Symbol.aten("add");
            org.bytedeco.pytorch.jit.OperatorVector ops =
                    getAllOperatorsFor(addSym);
            System.out.println("[探针2] aten::add 的 overload 数 = " + ops.size());
            for (int i = 0; i < Math.min(ops.size(), 6); i++) {
                org.bytedeco.pytorch.jit.Operator op = ops.get(i);
                System.out.println("[探针2]   overload: "
                        + op.schema().name().getString()
                        + " | overload_name="
                        + op.schema().overload_name().getString());
            }
        } catch (Throwable t) {
            System.out.println("[探针2] 查注册表失败: " + t);
        }

        // ---- 方式 1：完整 overload 名 ----
        System.out.println("[探针2] ---- 方式 1: Symbol.fromQualString ----");
        tryRun("aten::add.Tensor");
        // ---- 方式 2：aten::add.Scalar ----
        tryRun("aten::add.Scalar");
    }

    static void tryRun(String qualName) {
        try {
            CompilationUnit cu = new CompilationUnit();
            ClassType type = ClassType.create(
                    new QualifiedNameOptional(
                            new QualifiedName("__torch__.JavaProbe2")),
                    cu, true, "", new StringVector());

            Graph g = new Graph();
            Value self = g.insertInput(0, "self");
            self.setType(new Type.TypePtr(type));
            Value x = g.insertInput(1, "x");

            Value c = g.insertConstant(new IValue(2.0));

            ValueVector vs = new ValueVector();
            vs.push_back(x);
            vs.push_back(c);
            JitNode n = g.create(Symbol.fromQualString(qualName), vs);
            g.insertNode(n);
            g.registerOutput(n.output(0));

            Function fn = cu.create_function(
                    new QualifiedName("forward"), g, false);
            type.addMethod(fn);

            JitModule mod = new JitModule(cu, type);
            Tensor t = randn(new long[]{2, 3});
            IValueVector stack = new IValueVector();
            stack.push_back(new IValue(t));
            IValue res = mod.forward(stack);
            System.out.println("[探针2] " + qualName + " 成功: " + res);
            if (res.isTensor()) {
                System.out.println("[探针2]   结果维度: "
                        + res.toTensor().dim());
            }
        } catch (Throwable t) {
            String m = t.getMessage();
            System.out.println("[探针2] " + qualName + " 失败: "
                    + (m == null ? t.toString() : m.split("\n")[0]));
        }
    }
}
