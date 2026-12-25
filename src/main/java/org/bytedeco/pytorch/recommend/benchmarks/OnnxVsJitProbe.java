/*
 * 决定性对照：常量权重被 trace 进图后，数值到底在哪一步被改写？
 *
 * <p>同一份 forward，分别走两条导出路径：</p>
 * <ol>
 *   <li><b>ONNX 路径</b>：trace 图直接做 ONNX 转换
 *       （不经过 build_jit_module_from_graph 的图改写）；</li>
 *   <li><b>JIT 路径</b>：经过 canonicalize_linear_pattern /
 *       fold_constant_transposes / eliminate_dead_constants 之后建模块。</li>
 * </ol>
 *
 * <p>如果 ONNX 的 initializers 正确而 JIT 的常量错误 → bug 在
 * {@code build_jit_module_from_graph} 的图改写里；
 * 如果两者都错 → bug 在 trace / JNI 回调阶段。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.onnx.ExportOptions;

public class OnnxVsJitProbe {

    static final int IN = 64, OUT = 64;

    static class M extends Module {
        final float[] wf;
        M(float[] wf) { super("m"); this.wf = wf; }
        @Override public Tensor forward(Tensor x) {
            Tensor weight = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                    wf, new long[]{OUT, IN});
            Tensor bias = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                    new float[OUT], new long[]{OUT});
            Tensor x2 = x.view(-1, IN);
            return torch.addmm(bias, x2, weight.t()).view(x.size(0), x.size(1), -1);
        }
    }

    /** 调 Python 解释器跑脚本，返回 stdout。 */
    static String runPython(String script, java.nio.file.Path workDir) throws Exception {
        java.io.File scriptFile = workDir.resolve("probe.py").toFile();
        java.nio.file.Files.write(scriptFile.toPath(), script.getBytes("UTF-8"));
        ProcessBuilder pb = new ProcessBuilder(
                pythonBin(),
                scriptFile.getAbsolutePath());
        pb.directory(workDir.toFile());
        pb.redirectErrorStream(true);
        Process proc = pb.start();
        java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = proc.getInputStream().read(buf)) > 0) bos.write(buf, 0, n);
        proc.waitFor();
        return bos.toString("UTF-8");
    }

    static String pythonBin() {
        String home = System.getProperty("user.home");
        String[] cands = {
                home + "/miniconda3/bin/python3",
                home + "/anaconda3/bin/python3",
                "/usr/bin/python3"};
        for (String c : cands) {
            if (new java.io.File(c).canExecute()) return c;
        }
        return "python3";
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== ONNX 路径 vs JIT 路径 对照 ===");
        int B = 4, S = 8;
        float[] wf = new float[OUT * IN];
        for (int i = 0; i < wf.length; i++) wf[i] = (float) (Math.sin(i * 0.017) * 0.2);
        float[] xf = new float[B * S * IN];
        for (int i = 0; i < xf.length; i++) xf[i] = (float) Math.sin(i * 0.13);
        Tensor x = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(xf, new long[]{B, S, IN});

        M m = new M(wf);
        m.eval();
        Tensor eager = m.forward(x);

        // ---- 1) JIT 路径 ----
        JitModule jm = org.bytedeco.pytorch.onnx.ONNXExporter.script(m, new Tensor[]{x}, "M");
        IValueVector iv = new IValueVector();
        iv.push_back(new IValue(x));
        Tensor jit = jm.forward(iv).toTensor();
        System.out.printf("  JIT 路径   maxAbsDiff = %s%n",
                org.bytedeco.pytorch.global.torch.amax(jit.sub(eager).abs()).item_float());

        // ---- 2) ONNX 路径 ----
        try {
            java.io.File dir = java.nio.file.Files.createTempDirectory("onnxvsjit").toFile();
            ExportOptions o = new ExportOptions()
                    .inputNames("x").outputNames("y");
            byte[] onnxBytes = org.bytedeco.pytorch.onnx.ONNXExporter.export(
                    m, new Tensor[]{x}, o);
            java.io.File f = new java.io.File(dir, "M.onnx");
            java.nio.file.Files.write(f.toPath(), onnxBytes);
            System.out.println("  ONNX 已导出到 " + f.getAbsolutePath()
                    + "  (" + onnxBytes.length + " 字节)");

            StringBuilder sb = new StringBuilder();
            sb.append("import onnx, numpy as np\n");
            sb.append("m = onnx.load(r'").append(f.getAbsolutePath()).append("')\n");
            sb.append("for init in m.graph.initializer:\n");
            sb.append("    a = onnx.numpy_helper.to_array(init)\n");
            sb.append("    flat = a.reshape(-1)\n");
            sb.append("    print('  initializer', init.name, 'shape', a.shape)\n");
            sb.append("    print('     前 6 个:', flat[:6])\n");
            sb.append("    if flat.size == ").append(OUT * IN).append(":\n");
            sb.append("        print('     与原始权重 maxAbsDiff =', float(np.abs(flat - REF).max()))\n");
            sb.append("REF = None\n");
            String pyOut = runPython(sb.toString(), dir.toPath());
            System.out.println(pyOut);
        } catch (Throwable t) {
            System.out.println("  ONNX 路径失败: " + t.getMessage());
            t.printStackTrace();
        }

        System.out.println("\n  原始权重前 6 个:");
        StringBuilder sb2 = new StringBuilder();
        for (int i = 0; i < 6; i++) sb2.append(String.format("%.6f ", wf[i]));
        System.out.println("    " + sb2);
    }
}
