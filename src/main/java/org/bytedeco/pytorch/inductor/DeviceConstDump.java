/*
 * 打印图里 Device 常量的**原始存储形式**。
 *
 * ★ 为什么怀疑 ★
 *
 * 生成出来的代码里 arange 的 device 是 `stable_from_device(0, -1)` ——
 * 也就是 CPU。但 eager 模型明明跑在 MPS 上。
 *
 * 说明 Device 常量被解析错了。原因可能是：
 *   - Device 存成字符串属性（"s"）→ 我们走 node.s(sym) 读
 *   - Device 存成 IValue 属性（"ival"）→ node.s(sym) 读不到 / 抛异常
 *     → catch 之后 deviceType 保持默认 0（CPU）
 *
 * 这个探针把每个 Device / 常量节点的属性 kind 和内容都打出来。
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.c10.Symbol;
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

public final class DeviceConstDump {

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
            String kind = JavaGraphWalker.kindOf(n);
            if (!kind.startsWith("prim::Constant")) continue;
            // 只看输出类型是 Device 的
            ValueArrayRef outs = n.outputs();
            boolean isDevice = false;
            for (int i = 0; i < outs.size(); i++) {
                String tn = InductorGraphCapture.typeName(outs.get(i));
                if ("Device".equals(tn) || "DeviceType".equals(tn)) {
                    isDevice = true;
                }
            }
            if (!isDevice) continue;
            if (shown++ > 4) break;

            System.out.println("=== Device 常量节点 ===");
            Symbol sym = Symbol.attr("value");
            System.out.println("  hasAttributeS(value) = "
                    + n.hasAttributeS("value"));
            System.out.println("  kindOfS(value) = " + n.kindOfS("value"));
            try {
                org.bytedeco.javacpp.BytePointer bp = n.s(sym);
                System.out.println("  node.s(value) = " +
                        (bp == null ? "<null>" : "'" + bp.getString() + "'"));
                if (bp != null) {
                    StringBuilder sb = new StringBuilder();
                    for (int k = 0; k < bp.capacity() && k < 32; k++) {
                        sb.append(String.format("%02x ", (int) bp.get(k) & 0xff));
                    }
                    System.out.println("  raw bytes = " + sb);
                }
            } catch (Throwable t) {
                System.out.println("  node.s(value) 抛异常: " + t);
            }
            try {
                IValue v = n.ival(sym);
                System.out.println("  node.ival(value).isDevice() = "
                        + (v != null && v.isDevice()));
                if (v != null && v.isDevice()) {
                    Device d = v.toDevice();
                    System.out.println("  device type = " + d.type()
                            + " (ordinal=" + (int) d.type().ordinal() + ")"
                            + " index = " + d.index());
                }
            } catch (Throwable t) {
                System.out.println("  node.ival(value) 抛异常: " + t);
            }
        }

        System.out.println();
        System.out.println("=== torch.DeviceType 枚举 ordinal 对照 ===");
        for (torch.DeviceType dt : torch.DeviceType.values()) {
            System.out.printf("  %-12s ordinal=%d%n", dt.name(), (int) dt.ordinal());
        }
    }
}
