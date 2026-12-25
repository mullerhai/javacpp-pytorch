/*
 * ★ 探针 19：用真实对话 prompt 跑生成器（隔离 tokenizer）★
 *
 * 已知：
 *   InductorGeneratorIsolate（prompt=4 tok）→ 30 题 ✓
 *   InductorDialogue（prompt=24~30 tok）    → 第 15-16 题 SIGKILL
 *
 * ★ 假设 ★
 *   prompt 越长 → KV 越长 → 每步 cat 拷贝的历史越大 → 内存峰值越高
 *   到第 15-16 题时，某个临界点撞上系统内存限制 → SIGKILL
 *
 * ★ 验证：只改 prompt 长度，其他完全一样 ★
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorPromptLenTest {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int promptLen = args.length > 1 ? Integer.parseInt(args[1]) : 30;
        int questions = args.length > 2 ? Integer.parseInt(args[2]) : 30;
        int perQ = args.length > 3 ? Integer.parseInt(args[3]) : 64;
        int L = 28, NH = 16, HD = 128;

        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();
        Device dev = new Device(torch.DeviceType.MPS);

        InductorPureGenerate.Generator gen = new InductorPureGenerate.Generator(
                runner, L, NH, HD, dev, 151645);

        long[] prompt = new long[promptLen];
        for (int i = 0; i < promptLen; i++) {
            prompt[i] = 151644L + (i % 100);
        }
        // ★ 真实对话 prompt 的 token 是普通文本，不是特殊 token ★
        // 用真实词表里的普通 token，避免模型立刻输出 EOS。
        // "你好，请介绍一下中国的义务教育阶段。" 的 token（近似）
        int[] real = {100264, 10461, 11196, 1079, 3838, 279, 7444, 3790,
                9759, 262, 3838, 279, 570, 7737, 1040, 243, 4562, 279, 7444};
        for (int i = 0; i < promptLen; i++) {
            prompt[i] = real[i % real.length];
        }

        System.out.printf("prompt=%d tok, %d 题 × %d 步%n", promptLen, questions, perQ);
        long globalSteps = 0;
        for (int q = 0; q < questions; q++) {
            InductorPureGenerate.Result r = gen.generate(prompt, perQ, null);
            globalSteps += r.numTokens;
            if ((q + 1) % 5 == 0) {
                long heap = (Runtime.getRuntime().totalMemory()
                        - Runtime.getRuntime().freeMemory()) / 1048576;
                System.out.printf("  题 %3d | 累计步 %5d | 堆 %4d MB ✓%n",
                        q + 1, globalSteps, heap);
                System.out.flush();
            }
        }
        System.out.printf("★ %d 题 / %d 步跑完 ✓%n", questions, globalSteps);
        System.out.println("[完成]");
    }
}
