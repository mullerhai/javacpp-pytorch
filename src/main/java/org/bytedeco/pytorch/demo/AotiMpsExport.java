/*
 * AOTI · MPS 导出（Java 侧驱动 + 独立 C++ 导出器）。
 *
 * ★ 为什么用独立 C++ 导出器 ★
 *   项目里预编译的 libjnitorch.dylib 是**旧版本**的 AOTI 导出实现：
 *     - include_weights=true → 权重字节写进 constants.bin（0.6B 模型 1.5GB）；
 *     - 与 ts_model.bin（1.5GB）+ .so 叠加，链接/打包峰值 3GB+，
 *       16GB 机器上直接被内核 SIGKILL。
 *   而 src/main/resources/.../aoti_export_impl.h 已经是新实现
 *   （include_weights=false，constants.bin 空占位，权重只在
 *   ts_model.bin 里存一份）。但重编 libjnitorch.dylib 需要完整
 *   Maven 离线构建，而仓库里有未跟踪的坏文件会卡住 reactor。
 *
 *   所以把**当前头文件**的 AOTI 导出逻辑编成一个独立小程序
 *   （aoti_export_cli.cpp），由本类通过 ProcessBuilder 调用：
 *     - 用的是最新实现；
 *     - 导出进程与 JVM 内存隔离，峰值不叠加；
 *     - 不需要重编 30MB 的 libjnitorch.dylib。
 *
 * 流程：
 *   1. 加载 eager 模型（直接在目标设备上建模块 + 绑权重，避免 2× 峰值）；
 *   2. make_jit_module_from_nn_module_dyn(seq_dim=1) → 动态形状图；
 *   3. JitModule.save() → TorchScript 归档；
 *   4. 调用 aoti_export_cli：搬常量到目标设备、生成 wrapper.cpp、
 *      clang++ 编 .so（-DUSE_MPS）、打包 .pt2。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleForwardBridge;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public final class AotiMpsExport {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path outDir = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/genaoti_mps/Qwen__Qwen3-0.6B");
        String device = args.length > 2 ? args[2] : "mps";
        String modelName = args.length > 3 ? args[3] : "Qwen__Qwen3_0_6B_mps";
        String cli = args.length > 4 ? args[4] : "/tmp/aoti_export_cli";

        Files.createDirectories(outDir);

        // ==================================================================
        // 0) 抬高 JavaCPP 的物理内存守卫阈值
        //
        // JavaCPP 的守卫阈值默认是 -Xmx 的 4 倍：
        // Pointer.physicalBytes() > Pointer.maxPhysicalBytes() 就抛
        // OutOfMemoryError: Physical memory usage is too high。
        //
        // 但吃内存的根本不是 Java 堆，而是 libtorch 的原生张量：
        // Qwen2.5-VL-3B 的权重是 7GB（bf16 6GB + bf16 副本），
        // 加上 MPS 统一内存、trace 出来的 TorchScript 归档，
        // 进程物理占用会到 5.6GB —— 超过 4×1400m = 5.6GB 的默认阈值，
        // 导出在加载模型阶段就被守卫拦下。
        //
        // 这里把阈值抬到 12GB：真正的安全网是 macOS 的 jetsam
        // （系统级 OOM killer），JavaCPP 守卫只是「提前一点报错」。
        //
        if (org.bytedeco.pytorch.llm.serving.MemoryGuard.isMac()) {
            try {
                // JavaCPP 的 maxPhysicalBytes 是 static final，只能用反射改。
                // （它的默认值 = 4 × -Xmx，见 Pointer 静态初始块。）
                java.lang.reflect.Field f =
                        org.bytedeco.javacpp.Pointer.class.getDeclaredField("maxPhysicalBytes");
                f.setAccessible(true);
                // 去掉 final 修饰，才能 set
                java.lang.reflect.Field mods =
                        org.bytedeco.javacpp.Pointer.class.getDeclaredField("maxPhysicalBytes");
                try {
                    mods.setAccessible(true);
                    java.lang.reflect.Field modField =
                            java.lang.reflect.Field.class.getDeclaredField("modifiers");
                    modField.setAccessible(true);
                    modField.setInt(mods, mods.getModifiers() & ~java.lang.reflect.Modifier.FINAL);
                } catch (Throwable ignored) {
                    // JDK 12+ 移除了 Field.modifiers —— 退回 Unsafe 或者直接放弃
                }
                f.setLong(null, 12L * 1024L * 1024L * 1024L);
                System.out.println("  · JavaCPP 物理内存守卫阈值 → "
                        + (org.bytedeco.javacpp.Pointer.maxPhysicalBytes() / 1073741824L) + " GB");
            } catch (Throwable t) {
                System.out.println("  · 设置守卫阈值失败（忽略）: " + t);
            }
        }

        // ==================================================================
        // 1) 设备可用性自检
        // ==================================================================
        System.out.println("=== 1) 设备可用性自检 (" + device + ") ===");
        boolean cpu = device.equals("cpu");
        if (!cpu) {
            boolean avail = org.bytedeco.pytorch.global.torch.is_available();
            System.out.println("  torch::mps::is_available() = " + avail);
            if (!avail) {
                System.out.println("  ✗ 本机 libtorch 无 MPS 支持，无法继续");
                return;
            }
        }
        Device target = new Device(cpu
                ? org.bytedeco.pytorch.global.torch.DeviceType.CPU
                : org.bytedeco.pytorch.global.torch.DeviceType.MPS);
        System.out.println("  目标设备 = " + target.str().getString());

        // ==================================================================
        // 2) 加载 eager 模型（直接在目标设备上建模块 + 绑权重）
        // ==================================================================
        System.out.println("=== 2) 加载模型 (device=" + device + ") ===");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = device;
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        System.out.println("  ✓ 模型加载完成");

        // ==================================================================
        // 3) 动态形状 JitModule（消除 T=3 特化）
        // ==================================================================
        System.out.println("=== 3) 动态形状 JitModule (seq_dim=1) ===");
        // ★ 示例输入必须和权重在同一个设备 ★
        //   权重在 MPS 而 input_ids 在 CPU 时，embedding 的 index_select
        //   会直接抛 "Passed CPU tensor to MPS op"。
        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(new long[]{1, 2, 3})
                .reshape(new long[]{1, 3})
                .to(target, org.bytedeco.pytorch.global.torch.ScalarType.Long);
        System.out.println("  示例输入 device = " + ids.device().str().getString());
        TensorVector traceInputs = new TensorVector();
        traceInputs.push_back(ids);

        JitModule dyn = org.bytedeco.pytorch.global.torch.make_jit_module_from_nn_module_dyn(
                model, traceInputs, "Qwen3MpsDyn",
                ModuleForwardBridge.create(model), 1L);
        System.out.println("  ✓ 动态 JitModule 构造完成");

        // ==================================================================
        // 4) 存 TorchScript 归档
        // ==================================================================
        System.out.println("=== 4) 保存 TorchScript 归档 ===");
        Path jitPath = outDir.resolve(modelName + ".jit.pt");
        dyn.save(jitPath.toAbsolutePath().toString());
        long jitSize = Files.size(jitPath);
        System.out.println("  ✓ 归档 " + jitPath + " (" + (jitSize / 1024 / 1024) + " MB)");

        // ==================================================================
        // 5) 调用独立 C++ 导出器
        // ==================================================================
        System.out.println("=== 5) 调用 aoti_export_cli (device=" + device + ") ===");
        List<String> cmd = new ArrayList<>();
        cmd.add(cli);
        cmd.add(jitPath.toAbsolutePath().toString());
        cmd.add(outDir.toAbsolutePath().toString());
        cmd.add(modelName);
        cmd.add(device);

        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(true);
        pb.environment().put("TORCH_HOME", torchHome());
        Process p = pb.start();
        // 实时透传输出（导出很慢，没有输出会像卡死）
        Thread pump = new Thread(() -> {
            try (java.io.BufferedReader br = new java.io.BufferedReader(
                    new java.io.InputStreamReader(p.getInputStream()))) {
                String l;
                while ((l = br.readLine()) != null) {
                    System.out.println("  [cli] " + l);
                    System.out.flush();
                }
            } catch (Exception e) {
                // 进程结束时的流关闭是正常的
            }
        });
        pump.setDaemon(true);
        pump.start();

        long t0 = System.currentTimeMillis();
        int rc = p.waitFor();
        System.out.println("  导出耗时 " + (System.currentTimeMillis() - t0) + " ms, rc=" + rc);
        if (rc != 0) {
            System.out.println("  ✗ 导出失败");
            return;
        }
        Path pt2 = outDir.resolve(modelName + ".pt2");
        System.out.println("  ✓ pt2 = " + pt2 + " (" + (Files.size(pt2) / 1024 / 1024) + " MB)");
        System.out.println("EXPORT_DONE " + pt2);
    }

    private static String torchHome() {
        String h = System.getenv("TORCH_HOME");
        if (h == null || h.isEmpty()) {
            h = "/Users/muller/miniconda3/lib/python3.13/site-packages/torch";
        }
        return h;
    }
}
