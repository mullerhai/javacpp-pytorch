/*
 * ★ 探针 17：二分定位 OOM 是「生成器源码」还是「对话测试」★
 *
 * ★ 已知事实 ★
 *   A) InductorLeakIsolate（手写循环 + 释放）    → 512 步 ✓
 *   B) InductorFinalVerify（手写循环 + 释放）    → 1920 步 ✓
 *   C) InductorDialogue（用 InductorPureGenerate）→ 第 21 题 OOM ✗
 *
 * A/B 手写循环，C 用生成器类。
 * → 本探针用 **InductorPureGenerate.Generator** 跑 110 题，
 *   如果 OOM → 差异在生成器类的实现
 *   如果不 OOM → 差异在对话测试（tokenizer/chatTemplate/日志）
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorGeneratorIsolate {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int questions = args.length > 1 ? Integer.parseInt(args[1]) : 110;
        int perQ = args.length > 2 ? Integer.parseInt(args[2]) : 64;
        int L = 28, NH = 16, HD = 128;

        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();
        Device dev = new Device(torch.DeviceType.MPS);

        InductorPureGenerate.Generator gen = new InductorPureGenerate.Generator(
                runner, L, NH, HD, dev, 151645);

        System.out.println("题 | 步 | 堆MB | 累计步");
        long globalSteps = 0;
        for (int q = 0; q < questions; q++) {
            long[] prompt = new long[]{151644L, 872, 198, 151645};
            InductorPureGenerate.Result r =
                    gen.generate(prompt, perQ, null);
            globalSteps += r.numTokens;
            if ((q + 1) % 10 == 0) {
                long heap = (Runtime.getRuntime().totalMemory()
                        - Runtime.getRuntime().freeMemory()) / 1048576;
                System.out.printf("%3d | %4d | %5d | %d ✓%n",
                        q + 1, perQ, heap, globalSteps);
                System.out.flush();
            }
        }
        System.out.printf("★ 生成器 %d 题 / %d 步跑完，无 OOM ★%n", questions, globalSteps);
        System.out.println("[完成]");
    }
}
