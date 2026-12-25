/*
 * ★ 探针：编译出来的 .pt2 是否把「位置偏移 / 历史长度」烘焙死了 ★
 *
 * 背景：
 *   编译用的 trace 是 forwardCached(ids, positionOffset=8, pastLen=8)，
 *   RoPE 里 cos/sin 表的 narrow(0, posOffset, T) 偏移是**常量 8**。
 *
 *   如果这个常量被烘焙进图里，那么：
 *     - 喂 P=16 的 KV，pt2 仍然按 position 8 算 → 数值错
 *     - 增量解码时位置必须每步 +1 → 永远算不对
 *
 * 本探针对比三组：
 *   A) pt2(P=8)  vs eager(offset=8)
 *   B) pt2(P=16) vs eager(offset=16)   ← 关键：历史长度变了
 *   C) pt2(P=16) vs eager(offset=8)     ← 若 B≈C 说明偏移烘焙死了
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

public final class InductorPositionProbe {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path pt2 = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");

        System.out.println("=== 1) eager 模型 (MPS) ===");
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

        // 固定一个 token
        final long tok = 9707L;

        // ---------- 2) 加载 .pt2 ----------
        System.out.println("=== 2) 加载 .pt2 ===");
        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();

        // ---------- 3) 三组对比 ----------
        int[] lens = {8, 16, 24};
        for (int P : lens) {
            Tensor ids = torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong());
            Tensor[] pk = new Tensor[L];
            Tensor[] pv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                pk[i] = torch.zeros(new long[]{1, NH, P, HD}, kvOpts);
                pv[i] = torch.zeros(new long[]{1, NH, P, HD}, kvOpts);
            }

            // pt2
            TensorVector in = new TensorVector();
            in.push_back(ids);
            for (int i = 0; i < L; i++) in.push_back(pk[i]);
            for (int i = 0; i < L; i++) in.push_back(pv[i]);
            Tensor pt2Logits = runner.run(in).get(0).to(torch.ScalarType.Float);

            // eager，同 offset=P
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                            .forwardCached(ids, P, pk, pv);
            Tensor eSame = r.logits().to(torch.ScalarType.Float);

            System.out.printf("  P=%-3d  pt2 vs eager(offset=%d): maxdiff=%.3e  argmax %s%n",
                    P, P,
                    eSame.sub(pt2Logits).abs().max().item().toDouble(),
                    argmaxOf(pt2Logits) + " vs " + argmaxOf(eSame));
        }

        // ---------- 4) 关键检验：offset 烘焙 ----------
        //
        // 用同一个 pt2（P=16 的 KV），和 eager 的不同 offset 比。
        // 如果 pt2(P=16) ≈ eager(offset=8) 但 ≠ eager(offset=16)，
        // 说明图里烘焙的是 trace 时的 offset=8。
        System.out.println("=== 4) offset 是否烘焙 ===");
        int P = 16;
        Tensor ids = torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong());
        Tensor[] pk = new Tensor[L];
        Tensor[] pv = new Tensor[L];
        for (int i = 0; i < L; i++) {
            pk[i] = torch.zeros(new long[]{1, NH, P, HD}, kvOpts);
            pv[i] = torch.zeros(new long[]{1, NH, P, HD}, kvOpts);
        }
        TensorVector in = new TensorVector();
        in.push_back(ids);
        for (int i = 0; i < L; i++) in.push_back(pk[i]);
        for (int i = 0; i < L; i++) in.push_back(pv[i]);
        Tensor pt2Logits = runner.run(in).get(0).to(torch.ScalarType.Float);

        for (long off : new long[]{0, 4, 8, 16, 24}) {
            Tensor[] pk2 = new Tensor[L];
            Tensor[] pv2 = new Tensor[L];
            for (int i = 0; i < L; i++) {
                pk2[i] = torch.zeros(new long[]{1, NH, P, HD}, kvOpts);
                pv2[i] = torch.zeros(new long[]{1, NH, P, HD}, kvOpts);
            }
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) target)
                            .forwardCached(ids, off, pk2, pv2);
            Tensor e = r.logits().to(torch.ScalarType.Float);
            System.out.printf("  pt2(P=16) vs eager(offset=%-3d): maxdiff=%.3e  argmax %s vs %s%n",
                    off,
                    e.sub(pt2Logits).abs().max().item().toDouble(),
                    argmaxOf(e), argmaxOf(pt2Logits));
        }
        System.out.println("[完成]");
    }

    private static String argmaxOf(Tensor t) {
        long[] a = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                t.select(1, t.size(1) - 1).select(0, 0).argmax());
        return String.valueOf(a[0]);
    }
}
