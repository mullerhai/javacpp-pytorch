package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.aot.AOTExporter;

import java.io.File;
import java.util.Arrays;
import java.util.Map;

/**
 * 调试探针：把 AOT / TorchScript 导出产物落盘，供 Python 侧分析。
 *
 * <p>用法：
 * <pre>
 *   java -cp ... org.bytedeco.pytorch.recommend.benchmarks.AotShapeProbe ranking/LiquidCell /tmp/dbg
 * </pre>
 */
public final class AotShapeProbe {

    public static void main(String[] args) throws Exception {
        String outDir = args.length > 1 ? args[1] : "/tmp/aotdbg";
        new File(outDir).mkdirs();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : MultiFormatExportVerify.catalog()) {
            if (args.length > 0 && !e.getKey().equals(args[0])) continue;
            System.out.println("========== " + e.getKey() + " ==========");
            MultiFormatExportVerify.Case kase = e.getValue();
            Module model = kase.build();
            model.eval();
            Map<String, Tensor> inputs = kase.inputs(model);
            Module exportable = kase.exportable(model);
            exportable.eval();
            Tensor[] argv = MultiFormatExportVerify.exportableInputsFor(exportable, inputs, kase);
            System.out.println("argv count=" + argv.length);
            for (int i = 0; i < argv.length; i++) {
                System.out.println("  argv[" + i + "] shape=" + Arrays.toString(argv[i].shape()));
            }
            File jitFile = new File(outDir, "jit.pt");
            try {
                org.bytedeco.pytorch.jit.JitModule jm = MultiFormatExportVerify.toJitPublic(exportable, argv);
                jm.save(jitFile.getAbsolutePath());
                System.out.println("JIT saved -> " + jitFile);
            } catch (Throwable t) {
                System.out.println("!!! JIT FAILED: " + t);
                t.printStackTrace(System.out);
            }
            File aotFile = new File(outDir, "aot.pt");
            try {
                AOTExporter.export(exportable, argv, new AOTExporter.Options().mobile(false), aotFile);
                System.out.println("AOT saved -> " + aotFile);
            } catch (Throwable t) {
                System.out.println("!!! AOT export FAILED: " + t);
                t.printStackTrace(System.out);
            }
            // eager 基准输入输出，供 Python 比对
            System.out.println("(dump jit.pt + aot.pt 完成)");
        }
    }
}
