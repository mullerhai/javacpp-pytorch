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
import org.bytedeco.pytorch.jit.NamedValue;
import org.bytedeco.pytorch.jit.NamedValueArrayRef;
import org.bytedeco.pytorch.jit.Value;

import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 探针 3：验证 Java 侧的 schema 驱动建图路径。
 *
 * <p>C++ 侧 {@code aten_builder.h} 明确指出：裸 {@code Symbol::aten("add")} 建节点
 * 会在 libtorch 的 alias analysis 阶段炸掉（overload 歧义），
 * 必须用 {@code Graph::insert(Symbol, args, kwargs)} 这个 schema 驱动接口。</p>
 *
 * <p>本探针验证：从 Java 能不能构造出 {@code NamedValueArrayRef}
 * 并喂给 {@code Graph.insert}。</p>
 */
public class JavaJitGraphProbe3 {

    public static void main(String[] args) {
        try {
            CompilationUnit cu = new CompilationUnit();
            ClassType type = ClassType.create(
                    new QualifiedNameOptional(
                            new QualifiedName("__torch__.JavaProbe3")),
                    cu, true, "", new StringVector());

            Graph g = new Graph();
            Value self = g.insertInput(0, "self");
            self.setType(new Type.TypePtr(type));
            Value x = g.insertInput(1, "x");

            Value c = g.insertConstant(new IValue(2.0));

            // ★ 关键：NamedValue 必须一直存活（ArrayRef 只持指针）。
            NamedValue nv0 = new NamedValue(x);
            NamedValue nv1 = new NamedValue(c);
            NamedValue[] arr = { nv0, nv1 };
            NamedValueArrayRef aref = new NamedValueArrayRef(arr[0], arr.length);

            System.out.println("[探针3] ArrayRef size = " + aref.size());
            Value out = g.insert(Symbol.aten("add"), aref);
            System.out.println("[探针3] Graph.insert(aten::add) 成功: " + (out != null));

            g.registerOutput(out);
            System.out.println("[探针3] 图内容:\n" + g.toString());

            Function fn = cu.create_function(
                    new QualifiedName("forward"), g, false);
            type.addMethod(fn);
            JitModule mod = new JitModule(cu, type);

            Tensor t = randn(new long[]{2, 3});
            IValueVector stack = new IValueVector();
            stack.push_back(new IValue(t));
            IValue res = mod.forward(stack);
            System.out.println("[探针3] mod.forward 结果: " + res);
            if (res.isTensor()) {
                System.out.println("[探针3] 结果维度: " + res.toTensor().dim());
                System.out.println("[探针3] 结果值[0][0]: " + res.toTensor().item_double());
            }
            System.out.println("[探针3] ===== 全部通过 =====");
        } catch (Throwable t) {
            System.out.println("[探针3] ===== 失败 =====");
            t.printStackTrace();
        }
    }
}
