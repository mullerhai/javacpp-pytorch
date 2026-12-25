/*
 * ★ 探针 18：验证「18.73 GiB」是 MPS 缓存上限，不是泄漏 ★
 *
 * 思路：
 *   1. 设 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 → 关掉 MPS 的上限
 *      如果能跑通 → 证明不是真泄漏，是 MPS 的 watermark 限制
 *   2. 定期调用 at::accelerator::emptyCache() → 强制归还缓存
 *      如果能跑通 → 同样证明是缓存问题
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorMpsCacheTest {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 300;
        boolean emptyCache = args.length > 2 && Boolean.parseBoolean(args[2]);
        int L = 28, NH = 16, HD = 128;

        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        Tensor[] k = new Tensor[L];
        Tensor[] v = new Tensor[L];
        for (int i = 0; i < L; i++) {
            k[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            v[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
        }
        TensorVector prevOut = null;
        long tok = 151644L;

        for (int s = 0; s < steps; s++) {
            Tensor idT = torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong());
            TensorVector in = new TensorVector();
            in.push_back(idT);
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);

            TensorVector out = runner.run(in);
            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            tok = out.get(0).view(new long[]{-1}).argmax().item().toLong();
            System.arraycopy(nk, 0, k, 0, L);
            System.arraycopy(nv, 0, v, 0, L);

            if (prevOut != null) { try { prevOut.close(); } catch (Throwable ignore) {} }
            prevOut = out;
            // ★ 注意：不关 in（元素是 k[i]/v[i] 的 @ByRef 引用）
            try { idT.close(); } catch (Throwable ignore) {}

            if (emptyCache && s % 32 == 31) {
                try { torch.emptyCache(); } catch (Throwable ignore) {}
                System.out.println("  step " + s + ": emptyCache() 已调用");
            }
            if (s % 50 == 0) {
                System.out.println("  step " + s + " ok");
                System.out.flush();
            }
        }
        System.out.println("★ " + steps + " 步全部跑完 ✓");
        System.out.println("[完成]");
    }
}
