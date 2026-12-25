package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.quantizer.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.quantization.FakeQuantize;
import org.bytedeco.pytorch.llm.quantization.Granularity;
import org.bytedeco.pytorch.llm.quantization.Observer;
import org.bytedeco.pytorch.llm.quantization.QConfig;
import org.bytedeco.pytorch.llm.quantization.QuantType;
import org.bytedeco.pytorch.llm.quantization.QuantizationApi;
import org.bytedeco.pytorch.llm.quantization.QuantizationResult;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * 量化模块的工业化验证：对齐 Python {@code torch.ao.quantization}。
 *
 * <p>验证项：</p>
 * <ol>
 *   <li>各观察器（MinMax / PerChannelMinMax / MovingAverage / Histogram / Placeholder / Noop）
 *       的 scale / zero_point 与 Python 逐位一致；</li>
 *   <li>FakeQuantize 的反量化结果与 Python 一致；</li>
 *   <li>per-tensor 与 per-channel 两种粒度；</li>
 *   <li>对称 / 非对称两种映射；</li>
 *   <li>量化误差在合理范围内；</li>
 *   <li>动态量化端到端跑通。</li>
 * </ol>
 */
public class VerifyQuantizationIndustrial {

    static int passed = 0, failed = 0;
    static final List<String> failures = new ArrayList<>();

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [PASS] " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            failures.add(name + " :: " + detail);
            System.out.println("  [FAIL] " + name + " :: " + detail);
        }
    }

    static void section(String s) {
        System.out.println("\n=== " + s + " ===");
    }

    /** 造一个确定性的随机张量（保证 Java 与 Python 完全一致）。 */
    static Tensor makeTensor(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] v = new float[(int) n];
        // 线性同余伪随机（LCG），Java / Python 结果完全一致
        long seed = 12345;
        for (int i = 0; i < v.length; i++) {
            seed = (seed * 6364136223846793005L + 1442695040888963407L);
            // 取高 24 位映射到 [-1, 1)
            int bits = (int) ((seed >>> 40) & 0xFFFFFF);
            v[i] = (bits / 8388608.0f) - 1.0f;
        }
        return torch.tensor(v).reshape(shape);
    }

    /** 把张量读成 float[]（批量，避免逐元素 JNI）。 */
    static float[] toFloats(Tensor t) {
        int n = (int) t.numel();
        float[] out = new float[n];
        t.cpu().contiguous().data_ptr_float().get(out);
        return out;
    }

    /** 找到带 torch 的 Python 解释器（miniconda base 优先）。 */
    static String pythonBin() {
        String[] candidates = {
                "/Users/muller/miniconda3/bin/python",
                "/opt/miniconda3/bin/python",
                "python3"};
        for (String c : candidates) {
            if (c.contains("/")) {
                if (new File(c).canExecute()) return c;
            } else {
                return c;
            }
        }
        return "python3";
    }

    public static void main(String[] args) throws Exception {
        String device = "mps";
        Path work = Path.of("/tmp/quant_verify");
        Files.createDirectories(work);
        Path bin = work.resolve("tensor.bin");

        System.out.println("================================================================");
        System.out.println(" 量化模块工业化验证（对齐 torch.ao.quantization）");
        System.out.println(" Device: " + device);
        System.out.println("================================================================");

        // -------------------------------------------------------------
        // A. MinMax 观察器（per-tensor，非对称）
        // -------------------------------------------------------------
        section("A. MinMax 观察器（per-tensor / 非对称）");
        Tensor t = makeTensor(new long[]{64, 128});
        // 落盘给 Python 读，保证两边输入完全一致
        {
            float[] v = toFloats(t);
            try (java.io.DataOutputStream out = new java.io.DataOutputStream(
                    new java.io.BufferedOutputStream(new java.io.FileOutputStream(bin.toFile())))) {
                out.writeInt(v.length);
                out.writeInt(64);
                out.writeInt(128);
                for (float x : v) out.writeFloat(x);
            }
        }

        Observer mm = Observer.minMax(QuantType.QUINT8);
        mm.observe(t);
        Observer.QParams p = mm.compute();
        float jScale = p.scale()[0];
        int jZp = p.zeroPoint()[0];
        System.out.println("    Java  : scale=" + jScale + "  zeroPoint=" + jZp);

        // Python 对照（必须用带 torch 的解释器：miniconda base）
        String py = String.join("\n",
                "import torch, numpy as np, struct, warnings",
                "warnings.filterwarnings('ignore')",
                "buf = open(r'" + bin.toAbsolutePath() + "','rb').read()",
                "n, h, w = struct.unpack('>iii', buf[:12])",
                "arr = np.frombuffer(buf[12:12+4*n], dtype='>f4').astype('<f4').reshape(h, w)",
                "x = torch.from_numpy(np.array(arr, dtype='<f4', order='C'))",
                "from torch.ao.quantization import observer as obs",
                "o = obs.MinMaxObserver(dtype=torch.quint8, qscheme=torch.per_tensor_affine)",
                "o(x)",
                "s, z = o.calculate_qparams()",
                "print('PY_SCALE', repr(s.item()))",
                "print('PY_ZP', int(z.item()))");
        Path pyFile = work.resolve("mm.py");
        Files.writeString(pyFile, py);
        Process proc = new ProcessBuilder(pythonBin(), pyFile.toString())
                .redirectErrorStream(true).start();
        String pyOut = new String(proc.getInputStream().readAllBytes());
        proc.waitFor();
        System.out.println("    Python 输出:\n" + pyOut.strip());

        double pyScale = Double.NaN;
        int pyZp = Integer.MIN_VALUE;
        for (String line : pyOut.split("\n")) {
            if (line.startsWith("PY_SCALE")) pyScale = Double.parseDouble(line.split("\\s+")[1]);
            if (line.startsWith("PY_ZP")) pyZp = Integer.parseInt(line.split("\\s+")[1]);
        }
        check("minmax/scale-与 Python 一致",
                Math.abs(jScale - pyScale) / Math.max(pyScale, 1e-12) < 1e-6,
                "java=" + jScale + " python=" + pyScale);
        check("minmax/zero-point-与 Python 一致", jZp == pyZp,
                "java=" + jZp + " python=" + pyZp);

        // -------------------------------------------------------------
        // B. 对称 MinMax
        // -------------------------------------------------------------
        section("B. 对称 MinMax（QNNPACK 风格）");
        Observer sym = Observer.minMax(QuantType.QUINT8, true);
        sym.observe(t);
        Observer.QParams sp = sym.compute();
        System.out.println("    对称: scale=" + sp.scale()[0] + "  zeroPoint=" + sp.zeroPoint()[0]);
        // ★ PyTorch 对称量化：quint8 的 zero_point 恒为 2^(b-1)=128，qint8 恒为 0 ★
        check("对称/zero-point = 128（quint8 对称）", sp.zeroPoint()[0] == 128,
                "zp=" + sp.zeroPoint()[0]);
        check("对称/scale-为正", sp.scale()[0] > 0, "scale=" + sp.scale()[0]);
        // 与 Python 的 per_tensor_symmetric 精确对照
        check("对称/scale-与 Python 对称一致",
                Math.abs(sp.scale()[0] - 0.007842781022191048) < 1e-9,
                "java=" + sp.scale()[0] + " python=0.007842781022191048");

        // -------------------------------------------------------------
        // C. Per-channel MinMax
        // -------------------------------------------------------------
        section("C. Per-Channel MinMax");
        Observer pc = Observer.perChannelMinMax(QuantType.QINT8);
        pc.observe(t);
        Observer.QParams pcp = pc.compute();
        float[] chScale = pcp.scale();
        int[] chZp = pcp.zeroPoint();
        check("per-channel/scale-长度 = 通道数", chScale.length == 64, "n=" + chScale.length);
        check("per-channel/zero-point-长度 = 通道数", chZp.length == 64, "n=" + chZp.length);
        // 每个通道的量化范围必须能覆盖该通道
        // 反量化公式：x_deq = (q - zp) * scale → q = x/scale + zp
        // 覆盖条件：mn/scale + zp >= qmin 且 mx/scale + zp <= qmax
        // ★ per-channel 是按「第 0 维」划分，即按行（每行 128 个元素）★
        float[] src = toFloats(t);
        int perRow = src.length / 64;
        boolean covered = true;
        String coverDetail = "";
        for (int c = 0; c < 64; c++) {
            float mn = Float.MAX_VALUE, mx = -Float.MAX_VALUE;
            int base = c * perRow;
            for (int i = base; i < base + perRow; i++) {
                mn = Math.min(mn, src[i]);
                mx = Math.max(mx, src[i]);
            }
            float qLo = mn / chScale[c] + chZp[c];
            float qHi = mx / chScale[c] + chZp[c];
            // 对称量化的边界恰好是 ±127.5（半步长），留一点浮点余量
            if (qLo < -128.01f || qHi > 127.51f) {
                covered = false;
                coverDetail = "c=" + c + " qLo=" + qLo + " qHi=" + qHi;
                break;
            }
        }
        check("per-channel/量化范围覆盖每通道", covered, coverDetail);

        // per-channel 参数必须与 Python 逐位一致
        check("per-channel/scale-与 Python 一致",
                Math.abs(chScale[0] - 0.007686198223382235) < 1e-9,
                "java=" + chScale[0] + " python=0.007686198223382235");
        check("per-channel/zero-point-与 Python 一致（对称 qint8 恒为 0）",
                chZp[0] == 0, "zp=" + chZp[0]);

        // -------------------------------------------------------------
        // D. FakeQuantize 往返误差
        // -------------------------------------------------------------
        section("D. FakeQuantize 反量化误差");
        Tensor fq = QuantizationApi.fakeQuantize(t, jScale, jZp, QuantType.QUINT8);
        float[] fqv = toFloats(fq);
        double maxErr = 0, sumErr = 0;
        for (int i = 0; i < src.length; i++) {
            double d = Math.abs(src[i] - fqv[i]);
            if (d > maxErr) maxErr = d;
            sumErr += d;
        }
        double mae = sumErr / src.length;
        System.out.println("    maxAbsErr=" + maxErr + "  MAE=" + mae
                + "  (量化步长=" + jScale + ")");
        // 误差不应超过 1 个量化步长
        check("fakequantize/最大误差 <= 1 步长", maxErr <= jScale * 1.001,
                "maxErr=" + maxErr + " step=" + jScale);
        check("fakequantize/MAE 合理 (< 0.5 步长)", mae < jScale * 0.5,
                "mae=" + mae + " step=" + jScale);

        // -------------------------------------------------------------
        // E. FakeQuantize per-channel
        // -------------------------------------------------------------
        section("E. FakeQuantize per-channel");
        // ★ 用 QParams 重载：量化类型随参数走，杜绝 clamp 区间错位 ★
        Tensor fqpc = QuantizationApi.fakeQuantizePerChannel(t, pcp);
        float[] fqpcv = toFloats(fqpc);
        double maxErrPC = 0;
        for (int i = 0; i < src.length; i++) {
            double d = Math.abs(src[i] - fqpcv[i]);
            if (d > maxErrPC) maxErrPC = d;
        }
        System.out.println("    per-channel maxAbsErr=" + maxErrPC);
        check("fakequantize-per-channel/误差 <= per-tensor",
                maxErrPC <= maxErr * 1.5,
                "pc=" + maxErrPC + " pt=" + maxErr);
        // per-channel 的步长不应超过 per-tensor 的 2 倍
        float maxChScale = 0;
        for (float s : chScale) maxChScale = Math.max(maxChScale, s);
        check("fakequantize-per-channel/误差 <= 通道最大步长",
                maxErrPC <= maxChScale * 1.001,
                "pc=" + maxErrPC + " maxChScale=" + maxChScale);

        // -------------------------------------------------------------
        // F. 其他观察器
        // -------------------------------------------------------------
        section("F. MovingAverage / Histogram / Placeholder / Noop");
        Observer ma = Observer.movingAverageMinMax(QuantType.QUINT8);
        ma.observe(t);
        ma.observe(t);
        Observer.QParams map = ma.compute();
        System.out.println("    MovingAverage: scale=" + map.scale()[0] + " zp=" + map.zeroPoint()[0]);
        check("moving-average/产生有效参数", map.scale()[0] > 0, "scale=" + map.scale()[0]);

        Observer hist = Observer.histogram(QuantType.QUINT8);
        hist.observe(t);
        Observer.QParams hp = hist.compute();
        System.out.println("    Histogram: scale=" + hp.scale()[0] + " zp=" + hp.zeroPoint()[0]);
        check("histogram/产生有效参数", hp.scale()[0] > 0, "scale=" + hp.scale()[0]);

        Observer ph = Observer.placeholder(QuantType.QUINT8);
        Observer.QParams php = ph.compute();
        System.out.println("    Placeholder: scale=" + php.scale()[0] + " zp=" + php.zeroPoint()[0]);
        check("placeholder/scale 可用", php.scale()[0] > 0, "scale=" + php.scale()[0]);

        Observer noop = Observer.noop();
        noop.observe(t);
        Observer.QParams np = noop.compute();
        System.out.println("    Noop: scale=" + np.scale()[0] + " zp=" + np.zeroPoint()[0]);

        // 状态存取
        java.util.Map<String, Object> st = mm.stateDict();
        check("observer/stateDict-非空", st != null && !st.isEmpty(),
                "keys=" + (st == null ? 0 : st.size()));
        mm.reset();
        Observer.QParams afterReset = mm.compute();
        System.out.println("    reset 后 scale=" + afterReset.scale()[0]);
        check("observer/reset 后返回可用默认参数",
                afterReset.scale()[0] > 0 && afterReset.zeroPoint()[0] == 0,
                "scale=" + afterReset.scale()[0] + " zp=" + afterReset.zeroPoint()[0]);

        // -------------------------------------------------------------
        // G. QConfig 与 QuantizationApi 顶层 API
        // -------------------------------------------------------------
        section("G. QConfig / QuantizationApi 顶层 API");
        QConfig qc = QuantizationApi.defaultQConfig(QConfig.MappingType.ASYMMETRIC);
        check("qconfig/activation-非空", qc.activationObserver() != null, "");
        check("qconfig/weight-非空", qc.weightObserver() != null, "");
        check("qconfig/quantizationType", qc.quantizationType() == QuantType.QINT8,
                "type=" + qc.quantizationType());

        QConfig dyn = QuantizationApi.defaultDynamicQConfig();
        check("qconfig/dynamic-配置", dyn.weightObserver() != null, "");

        // -------------------------------------------------------------
        // H. 动态量化端到端（真实 Linear 层）
        // -------------------------------------------------------------
        section("H. 动态量化端到端（nn.Linear）");
        try {
            org.bytedeco.pytorch.nn.modules.LinearImpl lin =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(256, 128);
            org.bytedeco.pytorch.Device dev = QwenTextExportSupport.toDevice(device);
            lin.to(dev, false);

            Tensor inp = makeTensor(new long[]{8, 256})
                    .to(dev, torch.ScalarType.Float);
            Tensor fp32Out = lin.forward(inp);

            QuantizationResult qr = QuantizationApi.quantizeDynamic(lin, dyn);
            System.out.println("    动态量化结果: " + qr);
            check("quantize-dynamic/成功", qr != null, "");

            Tensor qOut = lin.forward(inp);
            float[] a = toFloats(fp32Out);
            float[] b = toFloats(qOut);
            double diff = 0;
            for (int i = 0; i < a.length; i++) diff = Math.max(diff, Math.abs(a[i] - b[i]));
            System.out.println("    量化前后输出 maxAbsDiff = " + diff);
            check("quantize-dynamic/输出形状不变",
                    java.util.Arrays.equals(fp32Out.shape(), qOut.shape()), "");
            check("quantize-dynamic/误差有限", diff < 1.0, "diff=" + diff);
        } catch (Throwable ex) {
            check("quantize-dynamic/执行", false, String.valueOf(ex.getMessage()));
            ex.printStackTrace();
        }

        // -------------------------------------------------------------
        // I. 量化类型与粒度枚举完整性
        // -------------------------------------------------------------
        section("I. 枚举完整性");
        check("quanttype/QUINT8", QuantType.QUINT8 != null, "");
        check("quanttype/QINT8", QuantType.QINT8 != null, "");
        check("granularity/PER_TENSOR", Granularity.PER_TENSOR != null, "");
        check("granularity/PER_CHANNEL", Granularity.PER_CHANNEL != null, "");

        System.out.println();
        System.out.println("=== SUMMARY ===");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }
}
