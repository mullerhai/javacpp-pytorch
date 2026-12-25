package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.nn.modules.container.SharedModuleVector;

/** 诊断：Sequential.children() 拿到的裸 Module 与原始 typed peer 的地址/分派。 */
public class ModuleDispatchProbe {
    static void dump(String tag, Module m) {
        if (m == null) { System.out.println(tag + " = null"); return; }
        System.out.println(tag
                + " class=" + m.getClass().getSimpleName()
                + " address=" + m.address()
                + " objId=" + m.moduleObjectId()
                + " isNull=" + m.isNull());
    }

    public static void main(String[] args) {
        Tensor x = org.bytedeco.pytorch.global.torch.ones(new long[]{2, 3});

        // ---------- 路径 1：Sequential.children() ----------
        SequentialImpl seq = new SequentialImpl();
        ReLUImpl relu = new ReLUImpl();
        LinearImpl lin = new LinearImpl(3, 2);
        seq.push_back("relu", relu);
        seq.push_back("lin", lin);

        dump("原始 relu      ", relu);
        dump("原始 lin       ", lin);

        SharedModuleVector ch = seq.children();
        System.out.println("children.size  = " + ch.size());
        for (long i = 0; i < ch.size(); i++) {
            Module c = ch.get(i);
            dump("child[" + i + "]      ", c);
            Module typed = ModuleAsHelper.recoverTyped(c);
            dump("  recoverTyped ", typed);
            try {
                Object r = c.getClass().getMethod("asReLU").invoke(c);
                System.out.println("  asReLU()     = " + r);
            } catch (Throwable e) {
                System.out.println("  asReLU()     EX " + e);
            }
            try {
                Tensor o = c.forward(x);
                System.out.println("  child.forward OK numel=" + o.numel());
            } catch (Throwable e) {
                String m = e.getMessage();
                System.out.println("  child.forward FAIL " +
                    (m == null ? e : m.substring(0, Math.min(140, m.length()))));
            }
        }

        System.out.println("--- findUnderlyingType(child0) ---");
        Object[] r = ModuleAsHelper.findUnderlyingType(ch.get(0));
        System.out.println("  = " + (r == null ? "null"
                : r[0].getClass().getSimpleName() + " isNull=" + ((Module) r[0]).isNull()
                  + " addr=" + ((Module) r[0]).address()));
        System.out.println("--- findUnderlyingType(child1) ---");
        Object[] r2 = ModuleAsHelper.findUnderlyingType(ch.get(1));
        System.out.println("  = " + (r2 == null ? "null"
                : r2[0].getClass().getSimpleName() + " isNull=" + ((Module) r2[0]).isNull()
                  + " addr=" + ((Module) r2[0]).address()));
    }
}
