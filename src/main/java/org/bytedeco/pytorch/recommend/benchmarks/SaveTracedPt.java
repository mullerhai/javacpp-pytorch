/*
 * 把 Java trace 出来的 TorchScript 归档保存成文件，
 * 再用 Python 打开，把图里的常量全部打印出来，
 * 与原始权重逐元素比对 —— 定位「常量被改写」的确切位置。
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;

public class SaveTracedPt {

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

    public static void main(String[] args) throws Exception {
        int B = 4, S = 8;
        float[] wf = new float[OUT * IN];
        for (int i = 0; i < wf.length; i++) wf[i] = (float) (Math.sin(i * 0.017) * 0.2);
        float[] xf = new float[B * S * IN];
        for (int i = 0; i < xf.length; i++) xf[i] = (float) Math.sin(i * 0.13);
        Tensor x = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(xf, new long[]{B, S, IN});

        M m = new M(wf);
        m.eval();
        org.bytedeco.pytorch.jit.JitModule jm =
                org.bytedeco.pytorch.onnx.ONNXExporter.script(m, new Tensor[]{x}, "M");

        java.io.File out = new java.io.File(args.length > 0 ? args[0] : "/tmp/traced_m.pt");
        jm.save(out.getAbsolutePath());
        System.out.println("已保存到 " + out.getAbsolutePath()
                + "  (" + out.length() + " 字节)");

        StringBuilder sb = new StringBuilder();
        sb.append("import torch, numpy as np\n");
        sb.append("m = torch.jit.load(r'").append(out.getAbsolutePath()).append("')\n");
        sb.append("print('--- 图 ---')\n");
        sb.append("print(m.graph)\n");
        sb.append("print('--- 常量 ---')\n");
        sb.append("ref = np.array([float(np.sin(i*0.017)*0.2) for i in range(")
          .append(OUT * IN).append(")], dtype=np.float32)\n");
        sb.append("for n in m.graph.nodes():\n");
        sb.append("    if n.kind() == 'prim::Constant':\n");
        sb.append("        v = n.output().toIValue()\n");
        sb.append("        if isinstance(v, torch.Tensor):\n");
        sb.append("            f = v.reshape(-1)\n");
        sb.append("            print('  ', n.output().debugName(), tuple(v.shape), '前6:', f[:6].tolist())\n");
        sb.append("            if v.numel() == ").append(OUT * IN).append(":\n");
        sb.append("                fn = v.reshape(-1).numpy()\n");
        sb.append("                print('     maxAbsDiff vs 原始权重 =', float(np.abs(fn-ref).max()))\n");
        sb.append("                print('     原始前6:', ref[:6].tolist())\n");
        System.out.println(runPython(sb.toString()));
    }

    static String runPython(String script) throws Exception {
        java.io.File sf = new java.io.File("/tmp/traced_probe.py");
        java.nio.file.Files.write(sf.toPath(), script.getBytes("UTF-8"));
        ProcessBuilder pb = new ProcessBuilder(
                System.getProperty("user.home") + "/miniconda3/bin/python3",
                sf.getAbsolutePath());
        pb.redirectErrorStream(true);
        Process proc = pb.start();
        java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = proc.getInputStream().read(buf)) > 0) bos.write(buf, 0, n);
        proc.waitFor();
        return bos.toString("UTF-8");
    }
}
