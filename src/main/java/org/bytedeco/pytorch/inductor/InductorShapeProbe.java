/*
 * 探针：编译出来的 .pt2 支持哪些输入形状？
 *
 * 关键问题：
 *   - input_ids 的 T 能不能变（prefill 多 token）？
 *   - KV cache 的 past_len 能不能变（decode 时逐步增长）？
 *
 * 如果两者都固定（traced 时是 T=1 / pastLen=8），
 * 那就不能直接做生成循环 —— 需要重新 trace 成动态形状。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;
import java.util.Arrays;

public final class InductorShapeProbe {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();

        Device mps = new Device(torch.DeviceType.MPS);
        TensorOptions kv = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(mps));
        final int NH = 16, HD = 128, L = 28;

        System.out.println("=== 变 T（input_ids 长度），past_len 固定 8 ===");
        for (int T : new int[]{1, 2, 4, 8}) {
            try {
                long[] ids = new long[T];
                for (int i = 0; i < T; i++) ids[i] = 1000 + i;
                Tensor inputIds = torch.tensor(ids)
                        .reshape(new long[]{1, T})
                        .to(mps, torch.kLong());
                TensorVector in = new TensorVector();
                in.push_back(inputIds);
                for (int i = 0; i < L; i++) {
                    in.push_back(torch.zeros(new long[]{1, NH, 8, HD}, kv));
                }
                for (int i = 0; i < L; i++) {
                    in.push_back(torch.zeros(new long[]{1, NH, 8, HD}, kv));
                }
                TensorVector out = runner.run(in);
                System.out.println("  T=" + T + "  ✓ out shape = "
                        + Arrays.toString(out.get(0).sizes().vec().get()));
            } catch (Throwable t) {
                System.out.println("  T=" + T + "  ✗ " + shortErr(t));
            }
        }

        System.out.println("=== 变 past_len（KV cache 长度），T 固定 1 ===");
        for (int P : new int[]{0, 4, 8, 16}) {
            try {
                Tensor inputIds = torch.tensor(new long[]{1000L})
                        .reshape(new long[]{1, 1}).to(mps, torch.kLong());
                TensorVector in = new TensorVector();
                in.push_back(inputIds);
                for (int i = 0; i < L; i++) {
                    in.push_back(torch.zeros(new long[]{1, NH, P, HD}, kv));
                }
                for (int i = 0; i < L; i++) {
                    in.push_back(torch.zeros(new long[]{1, NH, P, HD}, kv));
                }
                TensorVector out = runner.run(in);
                System.out.println("  P=" + P + "  ✓ out shape = "
                        + Arrays.toString(out.get(0).sizes().vec().get()));
            } catch (Throwable t) {
                System.out.println("  P=" + P + "  ✗ " + shortErr(t));
            }
        }
    }

    private static String shortErr(Throwable t) {
        String m = t.getMessage();
        if (m == null) m = t.toString();
        if (m.length() > 150) m = m.substring(0, 150) + "…";
        return m.replace('\n', ' ');
    }
}
