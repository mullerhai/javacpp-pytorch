/*
 * AOTI 产物诊断：加载 .pt2、跑一次前向、把真实报错打出来。
 *
 * 顺带验证 .pt2 的包结构是否符合 PyTorch PT2Archive 规范
 * （archive_format / archive_version / byteorder / .data/version）。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.ExtraFilesMap;
import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.inductor.AOTIExporter;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

public final class AotiDiagnose {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/genaoti/Qwen__Qwen3-0.6B/Qwen__Qwen3_0_6B.pt2");
        System.out.println("pt2 = " + pt2 + "  exists=" + Files.exists(pt2)
                + "  size=" + Files.size(pt2));

        System.out.println();
        System.out.println("=== 包结构 ===");
        List<String> entries = AOTIExporter.listEntries(pt2.toString());
        for (String e : entries) System.out.println("  " + e);
        for (String probe : new String[]{"archive_format", "archive_version", "byteorder",
                ".data/version", ".data/serialization_id"}) {
            try {
                String v = AOTIExporter.readTextEntry(pt2.toString(), probe);
                System.out.println("  " + probe + " = " + (v == null ? "null"
                        : v.replace("\n", "\\n")));
            } catch (Throwable t) {
                System.out.println("  " + probe + " = <读取失败: " + t + ">");
            }
        }

        System.out.println();
        System.out.println("=== 加载 ===");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        try {
            AOTIModelPackageLoader loader =
                    new AOTIModelPackageLoader(pt2.toAbsolutePath().toString(), modelName,
                            false, 1L, (byte) -1, false);
            System.out.println("  加载成功");
            try {
                ExtraFilesMap md = loader.get_metadata();
                System.out.println("  metadata 键数 = " + (md == null ? 0 : md.size()));
            } catch (Throwable t) {
                System.out.println("  metadata 读取失败: " + t);
            }
            try {
                StringVector spec = loader.get_call_spec();
                System.out.println("  call_spec size = " + (spec == null ? 0 : spec.size()));
                if (spec != null) {
                    for (int i = 0; i < spec.size(); i++) {
                        System.out.println("    [" + i + "] "
                                + spec.get(i).getString());
                    }
                }
            } catch (Throwable t) {
                System.out.println("  call_spec 读取失败: " + t);
            }

            System.out.println();
            System.out.println("=== 前向 ===");
            TensorVector in = new TensorVector();
            // ★ 用导出时的形状 [1,3]（导出时 exampleInput 是 3 个 token）★
            in.push_back(org.bytedeco.pytorch.global.torch.tensor(
                    new long[]{1, 2, 3}).to(
                    org.bytedeco.pytorch.global.torch.ScalarType.Long)
                    .reshape(new long[]{1, 3}));
            try {
                TensorVector out = loader.run(in);
                System.out.println("  ✓ 前向成功，输出个数 = " + out.size());
                for (int i = 0; i < out.size(); i++) {
                    System.out.println("    out[" + i + "] shape = "
                            + java.util.Arrays.toString(out.get(i).sizes().vec().get()));
                }
            } catch (Throwable t) {
                System.out.println("  ✗ 前向失败: " + t);
                Throwable c = t;
                while (c != null) {
                    System.out.println("    cause: " + c.getClass().getName()
                            + " : " + c.getMessage());
                    c = c.getCause();
                }
            }
        } catch (Throwable t) {
            System.out.println("  ✗ 加载失败: " + t);
            Throwable c = t;
            while (c != null) {
                System.out.println("    cause: " + c.getClass().getName()
                        + " : " + c.getMessage());
                c = c.getCause();
            }
        }
    }
}
