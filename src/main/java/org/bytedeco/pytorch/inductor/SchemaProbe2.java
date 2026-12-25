/*
 * 精确 schema 探针（干净输出）。
 *
 * 打印每个目标 aten 算子的：
 *   - schema 参数名 + 参数类型（c10::Argument 的 type().str()）
 *   - 每个输入 value 的实际类型 + 它是不是常量
 *   - 常量值（int / float / bool / 列表元素）
 *
 * 这是 codegen「按 schema 填参」的唯一依据。
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.c10.Symbol;
import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

public final class SchemaProbe2 {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        final int L0 = 28, NH0 = 16, HD0 = 128, pastLen = 8;

        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        final int L = bundle.config().numHiddenLayers();
        final int NH = bundle.config().numAttentionHeads();
        final int HD = bundle.config().headDim() > 0 ? bundle.config().headDim() : 128;
        ModuleAsHelper.remember(model);
        final Module target = ModuleAsHelper.recoverTyped(model);

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        Tensor[] ex = new Tensor[1 + 2 * L];
        ex[0] = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());
        for (int i = 0; i < L; i++) {
            ex[1 + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
            ex[1 + L + i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
        }
        TensorVector tv = new TensorVector();
        for (Tensor t : ex) tv.push_back(t);

        List<String> argNames = new ArrayList<>();
        argNames.add("input_ids");
        for (int i = 0; i < L; i++) argNames.add("past_key_" + i);
        for (int i = 0; i < L; i++) argNames.add("past_value_" + i);
        StringVector names = new StringVector();
        for (String s : argNames) names.push_back(s);

        ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                Tensor ids = ins.get(0);
                Tensor[] pk = new Tensor[L];
                Tensor[] pv = new Tensor[L];
                for (int i = 0; i < L; i++) {
                    pk[i] = ins.get(1 + i);
                    pv[i] = ins.get(1 + L + i);
                }
                org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                        ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                                .forwardCached(ids, pastLen, pk, pv);
                return r.logits();
            }
        };

        System.out.println("trace…");
        System.out.flush();
        Graph g = torch.trace_nn_module_multi_for_java(model, tv, fn, names);
        System.out.println("✓ trace");

        Set<String> watch = new LinkedHashSet<>(Arrays.asList(
                "aten::view", "aten::reshape", "aten::expand", "aten::rms_norm",
                "aten::cat", "aten::scaled_dot_product_attention",
                "aten::arange", "aten::to", "aten::embedding", "aten::transpose",
                "aten::slice", "aten::t", "aten::unsqueeze", "aten::narrow",
                "aten::contiguous", "aten::div", "aten::mul", "aten::add",
                "aten::sub", "aten::matmul", "aten::neg", "aten::exp",
                "aten::sin", "aten::cos", "aten::silu"));

        Set<String> printed = new LinkedHashSet<>();
        for (JitNode n : JavaGraphWalker.collectReachable(g)) {
            if (n == null || n.isNull()) continue;
            String kind = JavaGraphWalker.kindOf(n);
            if (!watch.contains(kind)) continue;
            if (!printed.add(kind)) continue;

            System.out.println();
            System.out.println("=== " + kind);
            if ("aten::arange".equals(kind)) {
                ArangeDeviceProbe.dump(n);
            }
            // ---- schema ----
            try {
                org.bytedeco.pytorch.c10.FunctionSchema fs = n.schema();
                if (fs != null && !fs.isNull()) {
                    org.bytedeco.pytorch.ArgumentVector av = fs.arguments();
                    StringBuilder sb = new StringBuilder("schema: ");
                    for (int i = 0; i < av.size(); i++) {
                        org.bytedeco.pytorch.c10.Argument a = av.get(i);
                        if (i > 0) sb.append(", ");
                        sb.append(a.name().getString()).append(":")
                          .append(a.type().get().str().getString());
                    }
                    sb.append("  ->");
                    org.bytedeco.pytorch.ArgumentVector rv = fs.returns();
                    for (int i = 0; i < rv.size(); i++) {
                        sb.append(" ").append(rv.get(i).type().get().str().getString());
                    }
                    System.out.println(sb);
                } else {
                    System.out.println("schema: <none>");
                }
            } catch (Throwable t) {
                System.out.println("schema: <err " + t + ">");
            }

            // ---- 输入 ----
            ValueArrayRef ins = n.inputs();
            for (int i = 0; i < ins.size(); i++) {
                Value v = ins.get(i);
                String tn = typeOf(v);
                String extra = describe(v);
                System.out.printf("  in[%d] %-10s %s%n", i, tn, extra);
                // 列表：逐元素打印
                JitNode prod = v.node();
                if (prod != null && !prod.isNull()
                        && JavaGraphWalker.kindOf(prod).contains("ListConstruct")) {
                    ValueArrayRef el = prod.inputs();
                    for (int k = 0; k < el.size(); k++) {
                        Value e = el.get(k);
                        System.out.printf("        elem[%d] type=%s val=%s%n",
                                k, typeOf(e), constVal(e));
                    }
                }
            }
        }
    }

    static String typeOf(Value v) {
        try {
            return v.type().get().str().getString();
        } catch (Throwable t) {
            return "?";
        }
    }

    /** 描述一个 value：常量？列表？值是多少？ */
    static String describe(Value v) {
        try {
            JitNode prod = v.node();
            if (prod == null || prod.isNull()) return "[graph input]";
            String pk = JavaGraphWalker.kindOf(prod);
            if (pk.contains("ListConstruct")) {
                ValueArrayRef e = prod.inputs();
                StringBuilder sb = new StringBuilder("[list: ");
                for (int i = 0; i < e.size(); i++) {
                    if (i > 0) sb.append(", ");
                    sb.append(constVal(e.get(i)));
                }
                return sb.append("]").toString();
            }
            if (pk.startsWith("prim::Constant")) {
                try {
                    IValue iv = prod.ival(Symbol.attr("value"));
                    if (iv == null || iv.isNull()) return "[const: ival null]";
                    if (iv.isInt()) return "[const int " + iv.toInt() + "]";
                    if (iv.isDouble()) return "[const double " + iv.toDouble() + "]";
                    if (iv.isBool()) return "[const bool " + iv.toBool() + "]";
                    if (iv.isTensor()) return "[const TENSOR]";
                    return "[const other]";
                } catch (Throwable t) {
                    return "[const EX " + t.getClass().getSimpleName()
                            + ": " + t.getMessage() + "]";
                }
            }
            return "[prod=" + pk + "]";
        } catch (Throwable t) {
            return "[EX " + t + "]";
        }
    }

    static String constVal(Value v) {
        try {
            JitNode prod = v.node();
            if (prod == null || prod.isNull()) return "?";
            if (!JavaGraphWalker.kindOf(prod).startsWith("prim::Constant")) {
                return typeOf(v);
            }
            IValue iv = prod.ival(Symbol.attr("value"));
            if (iv == null || iv.isNull()) return "?";
            if (iv.isInt()) return String.valueOf(iv.toInt());
            if (iv.isDouble()) return String.valueOf(iv.toDouble());
            if (iv.isBool()) return String.valueOf(iv.toBool());
            return typeOf(v);
        } catch (Throwable t) {
            return "EX(" + t.getClass().getSimpleName() + ")";
        }
    }
}
