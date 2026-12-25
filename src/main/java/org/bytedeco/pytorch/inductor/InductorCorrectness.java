/*
 * ★ 正确性验证：Java Inductor 编译出来的 .pt2 vs eager Module ★
 *
 * 只看 tok/s 是不够的 —— 还得确认数值一致。
 * 做法：
 *   1) eager Qwen3 forwardCached(ids=[t], pastLen=8, 零 KV) → logits
 *   2) 同一个输入喂给 .pt2 → logits
 *   3) 比 max|diff| 和 argmax 是否一致
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;

import java.nio.file.Path;

public final class InductorCorrectness {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path pt2 = Path.of(args.length > 1 ? args[1]
                : "target/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");

        // ---------- 1) eager ----------
        System.out.println("=== 1) eager 前向 (MPS) ===");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        PretrainedConfig cfg = bundle.config();
        final int L = cfg.numHiddenLayers();
        final int NH = cfg.numAttentionHeads();
        final int HD = cfg.headDim() > 0 ? cfg.headDim()
                : (int) (cfg.hiddenSize() / Math.max(1, NH));
        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        final Module target = typed;

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        final int pastLen = 8;

        long[] idsArr = {151644L, 8948L, 198L, 9707L};  // "你好" 之类
        Tensor ids = torch.tensor(new long[][]{idsArr}).to(dev, torch.kLong());
        Tensor[] pk = new Tensor[L];
        Tensor[] pv = new Tensor[L];
        for (int i = 0; i < L; i++) {
            pk[i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
            pv[i] = torch.zeros(new long[]{1, NH, pastLen, HD}, kvOpts);
        }
        // eager 只吃 1 个 token（T=1）
        Tensor ids1 = ids.select(1, 0).unsqueeze(1);   // [1,1]
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                        .forwardCached(ids1, pastLen, pk, pv);
        Tensor eagerLogits = r.logits();
        System.out.println("  eager logits shape = "
                + java.util.Arrays.toString(eagerLogits.sizes().vec().get()));

        // ---------- 2) .pt2 ----------
        System.out.println("=== 2) .pt2 前向 ===");
        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();

        TensorVector in = new TensorVector();
        in.push_back(ids1);
        for (int i = 0; i < L; i++) in.push_back(pk[i]);
        for (int i = 0; i < L; i++) in.push_back(pv[i]);
        TensorVector out = runner.run(in);
        System.out.println("  .pt2 输出个数 = " + out.size());
        Tensor pt2Logits = out.get(0);
        System.out.println("  .pt2 logits shape = "
                + java.util.Arrays.toString(pt2Logits.sizes().vec().get()));

        // ---------- 3) 比对 ----------
        System.out.println("=== 3) 数值比对 ===");
        Tensor a = eagerLogits.to(torch.ScalarType.Float);
        Tensor b = pt2Logits.to(torch.ScalarType.Float);
        if (!java.util.Arrays.equals(a.sizes().vec().get(), b.sizes().vec().get())) {
            System.out.println("  ✗ shape 不一致！");
            return;
        }
        Tensor diff = a.sub(b).abs();
        double maxDiff = diff.max().item().toDouble();
        System.out.printf("  max|eager - pt2| = %.6e%n", maxDiff);

        long[] sa = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                a.select(1, a.size(1) - 1).select(0, 0).argmax());
        long[] sb = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                b.select(1, b.size(1) - 1).select(0, 0).argmax());
        System.out.println("  eager argmax = " + sa[0]);
        System.out.println("  pt2   argmax = " + sb[0]);
        System.out.println("  argmax " + (sa[0] == sb[0] ? "✓ 一致" : "✗ 不一致"));

        double refMax = a.abs().max().item().toDouble();
        System.out.printf("  相对误差 = %.3e (logits 幅值 %.3f)%n",
                maxDiff / Math.max(1e-9, refMax), refMax);

        // ---------- 4) 顺带测几个不同 token ----------
        System.out.println("=== 4) 多 token 一致性 ===");
        for (int t = 0; t < 4; t++) {
            Tensor one = torch.tensor(new long[][]{{idsArr[t]}}).to(dev, torch.kLong());
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r2 =
                    ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                            .forwardCached(one, pastLen, pk, pv);
            TensorVector iv = new TensorVector();
            iv.push_back(one);
            for (int i = 0; i < L; i++) iv.push_back(pk[i]);
            for (int i = 0; i < L; i++) iv.push_back(pv[i]);
            Tensor pl = runner.run(iv).get(0);
            Tensor ea = r2.logits().to(torch.ScalarType.Float);
            Tensor eb = pl.to(torch.ScalarType.Float);
            double md = ea.sub(eb).abs().max().item().toDouble();
            long[] aa = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                    ea.select(1, ea.size(1) - 1).select(0, 0).argmax());
            long[] bb = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                    eb.select(1, eb.size(1) - 1).select(0, 0).argmax());
            System.out.printf("  token[%d] maxdiff=%.3e argmax %d vs %d %s%n",
                    t, md, aa[0], bb[0], aa[0] == bb[0] ? "✓" : "✗");
        }
    }
}
