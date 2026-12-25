/*
 * 打印图里所有「Device 类型」常量节点的**全部属性**。
 *
 * 已知：node.s("value") 返回空串（raw bytes 全 0），
 * 说明这个属性虽然 kindOfS == "s"，但值不是我们要的字符串。
 * 需要看全部属性名 + kind，才能定位真正的存储形式。
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.c10.Symbol;
import org.bytedeco.pytorch.SymbolVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitNode;
import org.bytedeco.pytorch.jit.Value;
import org.bytedeco.pytorch.jit.ValueArrayRef;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public final class DeviceConstDump2 {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        PretrainedConfig cfg = bundle.config();
        final int L = cfg.numHiddenLayers();
        final int NH = cfg.numAttentionHeads();
        final int HD = cfg.headDim() > 0 ? cfg.headDim() : 128;
        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        final Module target = typed;

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        final int pastLen = 8;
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
        org.bytedeco.pytorch.StringVector names = new org.bytedeco.pytorch.StringVector();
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

        Graph g = torch.trace_nn_module_multi_for_java(model, tv, fn, names);
        List<JitNode> nodes = JavaGraphWalker.collectReachable(g);

        int shown = 0;
        for (JitNode n : nodes) {
            if (n == null || n.isNull()) continue;
            ValueArrayRef outs = n.outputs();
            boolean isDevice = false;
            for (int i = 0; i < outs.size(); i++) {
                String tn = InductorGraphCapture.typeName(outs.get(i));
                if ("Device".equals(tn) || "DeviceType".equals(tn)) {
                    isDevice = true;
                }
            }
            if (!isDevice) continue;
            if (shown++ > 1) break;

            System.out.println("=== 节点 kind = "
                    + JavaGraphWalker.kindOf(n) + " ===");
            try {
                System.out.println("  node.toString() = " + n.toString());
            } catch (Throwable t) {
                System.out.println("  toString() 抛异常: " + t);
            }
            System.out.println("  输出类型:");
            for (int i = 0; i < outs.size(); i++) {
                System.out.println("    out[" + i + "] type = "
                        + InductorGraphCapture.typeName(outs.get(i)));
            }
            SymbolVector an = n.attributeNames();
            System.out.println("  属性个数 = " + an.size());
            for (int i = 0; i < an.size(); i++) {
                Symbol s = an.get(i);
                String name = s.toString();
                System.out.println("  attr[" + i + "] name='" + name
                        + "' kindOf=" + n.kindOf(s));
                switch (n.kindOf(s)) {
                    case s: {
                        BytePointer bp = n.s(s);
                        StringBuilder sb = new StringBuilder();
                        if (bp != null) {
                            for (int k = 0; k < bp.capacity() && k < 24; k++) {
                                sb.append(String.format("%02x ", (int) bp.get(k) & 0xff));
                            }
                            System.out.println("      s()='" + bp.getString()
                                    + "' bytes=" + sb);
                        } else {
                            System.out.println("      s()=<null>");
                        }
                        break;
                    }
                    case ival: {
                        try {
                            IValue v = n.ival(s);
                            System.out.println("      ival() isDevice="
                                    + v.isDevice());
                            if (v.isDevice()) {
                                Device d = v.toDevice();
                                System.out.println("      device type="
                                        + d.type() + " idx=" + d.index());
                            }
                        } catch (Throwable t) {
                            System.out.println("      ival() 抛异常: " + t);
                        }
                        break;
                    }
                    case i:
                        System.out.println("      i()=" + n.i(s));
                        break;
                    case f:
                        System.out.println("      f()=" + n.f(s));
                        break;
                    default:
                        System.out.println("      (未展开)");
                }
            }
        }
    }
}
