package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.c10.Symbol;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;

/**
 * 探针：arange 的 device 参数在图里到底是怎么表示的。
 *
 * aten::arange(Scalar, Scalar, Scalar, int?, int?, Device?, bool?)
 * 里的 device 是**图输入值**（不是属性），
 * 所以要顺着 producer 找它的来源。
 */
public final class ArangeDeviceProbe {

    public static void main(String[] args) throws Exception {
        // 复用 SchemaProbe2 的 trace 逻辑太重，这里改成静态方法由调用方传入
        System.out.println("use SchemaProbe2 to trace; this probe is a helper");
    }

    static void dump(JitNode arange) {
        ValueArrayRef ins = arange.inputs();
        System.out.println("arange inputs = " + ins.size());
        for (int i = 0; i < ins.size(); i++) {
            Value v = ins.get(i);
            System.out.printf("  in[%d] type=%s%n", i, typeOf(v));
            JitNode prod = v.node();
            if (prod == null || prod.isNull()) {
                System.out.println("      no producer");
                continue;
            }
            String pk = JavaGraphWalker.kindOf(prod);
            System.out.println("      prod kind=" + pk);
            System.out.println("      prod scope=" + scope(prod));
            if ("prim::Constant".equals(pk)) {
                // 有些 prim::Constant **没有** value 属性（比如 None）。
                // kindOfS 在属性不存在时会抛异常，必须先判 hasAttributeS。
                boolean hasValue = false;
                try {
                    hasValue = prod.hasAttributeS("value");
                } catch (Throwable ignore) {
                    hasValue = false;
                }
                if (!hasValue) {
                    System.out.println("      (constant without 'value' attribute "
                            + "→ None)");
                    continue;
                }
                org.bytedeco.pytorch.global.torch.JitAttributeKind k =
                        prod.kindOfS("value");
                System.out.println("      attr kind=" + (k == null ? "null" : k.toString()));
                if ("s".equals(String.valueOf(k))) {
                    // Device 常量在 TorchScript 里存成**字符串**（如 "mps"、"cpu"）。
                    org.bytedeco.pytorch.c10.Symbol sym =
                            org.bytedeco.pytorch.c10.Symbol.attr("value");
                    org.bytedeco.javacpp.BytePointer bp = prod.s(sym);
                    System.out.println("      device string = '" + bp.getString() + "'");
                    continue;
                }
                try {
                    IValue iv = prod.ival(Symbol.attr("value"));
                    if (iv != null && !iv.isNull()) {
                        System.out.println("      ival isDevice=" + iv.isDevice());
                        System.out.println("      ival isBool=" + iv.isBool());
                        System.out.println("      ival isInt=" + iv.isInt());
                        System.out.println("      ival isDouble=" + iv.isDouble());
                        System.out.println("      ival isNone=" + iv.isNone());
                        if (iv.isDevice()) {
                            org.bytedeco.pytorch.Device d = iv.toDevice();
                            System.out.println("      device type=" + d.type()
                                    + " ordinal=" + d.type().ordinal()
                                    + " index=" + d.index());
                        }
                    } else {
                        System.out.println("      ival null");
                    }
                } catch (Throwable t) {
                    System.out.println("      ival EX " + t);
                }
            }
        }
    }

    static String scope(JitNode n) {
        try {
            return String.valueOf(n.scopeName());
        } catch (Throwable t) {
            return "<err>";
        }
    }

    static String typeOf(Value v) {
        try {
            return v.type().get().str().getString();
        } catch (Throwable t) {
            return "?";
        }
    }
}
