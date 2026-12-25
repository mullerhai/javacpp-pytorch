/*
 * 对比测试：eager MPS forward  vs  AOTI(MPS) 包的每步耗时。
 * 用来定位 AOTI 慢是因为「跑在 CPU 上」还是「没有融合」。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;

import java.nio.file.Path;

public final class AotiVsEager {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of("/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        int nLayer, nHeads, headDim;

        System.out.println("=== A) 加载 AOTI(MPS) 包 ===");
        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                "/Volumes/helen/tools/genaoti_mps/java_kv_mps/Qwen3KvMps.pt2",
                "Qwen3KvMps", false, 1L, (byte) -1, false);
        org.bytedeco.pytorch.inductor.AOTIModelContainerRunner runner = loader.get_runner();

        // ---- A) 查常量的 device ----
        try {
            org.bytedeco.pytorch.inductor.AOTIModelContainerRunner r = loader.get_runner();
            org.bytedeco.pytorch.ExtraFilesMap meta = loader.get_metadata();
            System.out.println("  metadata 键: " + meta.size());
        } catch (Throwable t) {
            System.out.println("  metadata 查询失败: " + t);
        }

        System.out.println("=== B) 加载 eager 模型（MPS）做对比 ===");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        PretrainedConfig cfg = bundle.config();
        nLayer = cfg.numHiddenLayers();
        nHeads = cfg.numAttentionHeads();
        headDim = cfg.headDim() > 0 ? cfg.headDim() : (int) (cfg.hiddenSize() / Math.max(1, nHeads));

        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        final Module target = (typed != null && !typed.isNull()) ? typed : model;
        final int L = nLayer;
        final int NH = nHeads;
        final int HD = headDim;

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        Tensor ids = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());

        // ================= eager =================
        System.out.println("=== C) eager MPS 增量解码（每步 1 token）===");
        Tensor[] pastK = new Tensor[L];
        Tensor[] pastV = new Tensor[L];
        for (int i = 0; i < L; i++) {
            pastK[i] = torch.zeros(new long[]{1, NH, 8, HD}, kvOpts);
            pastV[i] = torch.zeros(new long[]{1, NH, 8, HD}, kvOpts);
        }
        int steps = 20;
        long t0 = System.nanoTime();
        for (int s = 0; s < steps; s++) {
            CachedForwardResult r = ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                    .forwardCached(ids, 8, pastK, pastV);
            // 把 present 写回 cache（保持长度不变，只测前向开销时不改）
            for (int i = 0; i < L; i++) {
                pastK[i].copy_(r.newKs[i]);
                pastV[i].copy_(r.newVs[i]);
            }
        }
        double eagerMs = (System.nanoTime() - t0) / 1e6 / steps;
        System.out.printf("  ✓ eager 每步 %.2f ms  → %.1f tok/s%n", eagerMs, 1000.0 / eagerMs);

        // ================= AOTI =================
        System.out.println("=== D) AOTI(MPS) 增量解码（每步 1 token）===");
        Tensor[] pk = new Tensor[L];
        Tensor[] pv = new Tensor[L];
        for (int i = 0; i < L; i++) {
            pk[i] = torch.zeros(new long[]{1, NH, 8, HD}, kvOpts);
            pv[i] = torch.zeros(new long[]{1, NH, 8, HD}, kvOpts);
        }
        // 预热
        TensorVector warm = new TensorVector();
        warm.push_back(ids);
        for (int i = 0; i < L; i++) warm.push_back(pk[i]);
        for (int i = 0; i < L; i++) warm.push_back(pv[i]);
        runner.run(warm);

        long t1 = System.nanoTime();
        for (int s = 0; s < steps; s++) {
            TensorVector iv = new TensorVector();
            iv.push_back(ids);
            for (int i = 0; i < L; i++) iv.push_back(pk[i]);
            for (int i = 0; i < L; i++) iv.push_back(pv[i]);
            TensorVector o = runner.run(iv);
            for (int i = 0; i < L; i++) {
                pk[i].copy_(o.get(1 + i));
                pv[i].copy_(o.get(1 + L + i));
            }
        }
        double aotiMs = (System.nanoTime() - t1) / 1e6 / steps;
        System.out.printf("  ✓ AOTI 每步 %.2f ms  → %.1f tok/s%n", aotiMs, 1000.0 / aotiMs);
        System.out.printf("  ★ AOTI / eager = %.2f×%n", aotiMs / eagerMs);
        System.out.println("[完成]");
    }
}
