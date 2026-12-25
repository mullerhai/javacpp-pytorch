/*
 * ★ 探针 5：单步 decode 的图 vs eager 对比（隔离「图错」还是「harness 错」）★
 *
 * 流程：
 *   1. eager prefill（20 个 token）→ 得到 present K/V
 *   2. 用同一份 present 喂：
 *        a) 编译图一次 → logits_A
 *        b) eager 一次 → logits_B
 *   3. 比 logits_A vs logits_B
 *   4. 打印每步的 KV 长度，检查是否在增长（检查句柄被偷走/失效）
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

public final class InductorDecodeProbe {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path pt2 = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");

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
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        AOTIModelContainerRunner runner = AOTIPackageLoader.load(pt2.toAbsolutePath().toString(), modelName);
        

        // ---- 1. eager prefill（4 个 token，便于手算）----
        long[] prompt = {151644L, 8948L, 198L, 9707L};
        Tensor ids = torch.zeros(new long[]{1, prompt.length});
        ids = ids.to(torch.kLong());
        for (int i = 0; i < prompt.length; i++) {
            ids.select(1, i).fill_(new org.bytedeco.pytorch.Scalar(prompt[i]));
        }
        ids = ids.to(dev, torch.kLong());

        Tensor[] pastK = new Tensor[L];
        Tensor[] pastV = new Tensor[L];
        for (int i = 0; i < L; i++) {
            pastK[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            pastV[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
        }
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult pre =
                ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) typed)
                        .forwardCached(ids, 0L, pastK, pastV);

        Tensor[] curK = pre.newKs;
        Tensor[] curV = pre.newVs;
        System.out.println("prefill 完成。present K[0] shape = "
                + java.util.Arrays.toString(curK[0].sizes().vec().get())
                + "  dtype=" + curK[0].scalar_type());
        long argmaxPre = argmaxLast(pre.logits());
        System.out.println("prefill argmax = " + argmaxPre);

        // ---- 2. 编译图跑一步 ----
        long nextTok = argmaxPre;
        Tensor oneTok = torch.tensor(new long[][]{{nextTok}}).to(dev, torch.kLong());

        TensorVector in = new TensorVector();
        in.push_back(oneTok);
        for (int i = 0; i < L; i++) in.push_back(curK[i]);
        for (int i = 0; i < L; i++) in.push_back(curV[i]);

        long t0 = System.nanoTime();
        TensorVector outs = runner.run(in);
        double ms = (System.nanoTime() - t0) / 1e6;
        System.out.printf("编译图跑 1 步: %.2f ms，输出 %d 个%n", ms, outs.size());

        Tensor pt2Logits = outs.get(0).to(torch.ScalarType.Float);
        System.out.println("  pt2 logits shape = "
                + java.util.Arrays.toString(pt2Logits.sizes().vec().get()));
        System.out.println("  pt2 present K[0] shape = "
                + java.util.Arrays.toString(outs.get(1).sizes().vec().get()));

        // ---- 3. eager 跑同一步 ----
        Tensor[] pk2 = new Tensor[L];
        Tensor[] pv2 = new Tensor[L];
        for (int i = 0; i < L; i++) {
            pk2[i] = curK[i];
            pv2[i] = curV[i];
        }
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult e =
                ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) typed)
                        .forwardCached(oneTok, prompt.length, pk2, pv2);
        Tensor eagerLogits = e.logits().to(torch.ScalarType.Float);

        System.out.printf("  pt2  argmax = %d%n", argmaxLast(pt2Logits));
        System.out.printf("  eager argmax = %d%n", argmaxLast(eagerLogits));
        System.out.printf("  max|diff| = %.6e%n",
                eagerLogits.sub(pt2Logits).abs().max().item().toDouble());
        System.out.printf("  eager present K[0] shape = %s%n",
                java.util.Arrays.toString(e.newKs[0].sizes().vec().get()));

        // ---- 4. 连续 3 步，看 KV 长度是否增长 ----
        System.out.println("=== 连续 3 步，KV 长度应 4→5→6→7 ===");
        Tensor[] k = curK;
        Tensor[] v = curV;
        long tok = nextTok;
        for (int step = 0; step < 3; step++) {
            TensorVector iv = new TensorVector();
            iv.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
            for (int i = 0; i < L; i++) iv.push_back(k[i]);
            for (int i = 0; i < L; i++) iv.push_back(v[i]);
            TensorVector o = runner.run(iv);
            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = o.get(1 + i);
                nv[i] = o.get(1 + L + i);
            }
            System.out.printf("  step %d: in K[0] len=%d → out K[0] len=%d  "
                            + "logits argmax=%d%n",
                    step, k[0].size(2), nk[0].size(2),
                    argmaxLast(o.get(0)));
            k = nk;
            v = nv;
            tok = argmaxLast(o.get(0));
        }
        System.out.println("[完成]");
    }

    private static long argmaxLast(Tensor logits) {
        Tensor f = logits.to(torch.ScalarType.Float);
        long T = f.size(1);
        long[] a = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                f.select(1, T - 1).select(0, 0).argmax());
        return a[0];
    }
}
