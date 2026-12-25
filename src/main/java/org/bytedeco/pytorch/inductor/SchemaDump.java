/*
 * 打印 TorchScript 图里每个 aten 节点的
 *   kind（节点类型） + schema name + schema overload name
 *
 * 目的：dispatcher 找 schema 时 overload 名必须**精确**匹配
 * （findSchemaOrThrow("aten::transpose", "") 会抛异常 ——
 *  它只有 "int" 这个 overload）。
 *
 * 而且节点的 kind **不包含** overload：
 *   kind = "aten::transpose"，但 schema overload = "int"
 * 所以只能从 schema 里拿。
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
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
import java.util.TreeMap;
import java.util.TreeSet;

public final class SchemaDump {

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

        TreeMap<String, TreeSet<String>> info = new TreeMap<>();
        for (JitNode n : nodes) {
            if (n == null || n.isNull()) continue;
            String kind = JavaGraphWalker.kindOf(n);
            if (!kind.startsWith("aten::")) continue;
            String sname = "?";
            String ov = "?";
            int nArgs = -1;
            try {
                org.bytedeco.pytorch.c10.FunctionSchema fs = n.maybeSchema();
                if (fs != null && !fs.isNull()) {
                    sname = fs.name().getString();
                    ov = fs.overload_name().getString();
                    nArgs = (int) fs.arguments().size();
                }
            } catch (Throwable t) {
                sname = "(err " + t + ")";
            }
            info.computeIfAbsent(kind, k -> new TreeSet<>()).add(
                    "schema=" + sname + " overload=\"" + ov + "\" nargs=" + nArgs);
        }

        System.out.println("=== kind → schema / overload / 参数个数 ===");
        for (var e : info.entrySet()) {
            for (String s : e.getValue()) {
                System.out.printf("  %-42s %s%n", e.getKey(), s);
            }
        }
    }
}
