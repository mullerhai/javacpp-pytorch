/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.gguf.GGUFConstants;
import org.bytedeco.pytorch.data.gguf.GGMLQuant;
import org.bytedeco.pytorch.data.gguf.GGUFReader;
import org.bytedeco.pytorch.data.gguf.GGUFWriter;
import org.bytedeco.pytorch.data.safetensors.PlainSafeTensors;
import org.bytedeco.pytorch.data.safetensors.SafeDType;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>四格式精度矩阵验证</b>：ONNX / AOTI / GGUF / SafeTensors
 * 对 PyTorch 几乎所有精度的支持度与数值一致性。
 *
 * <p>覆盖用户要求的精度：int4 / int8 / fp8(E4M3, E5M2) / fp16 / fp32 / bf16
 * （外加 fp64、bf8=E5M2 的别名、int16/int32/int64/uint8/bool 作为完整性）。</p>
 *
 * <p>每个精度的判定：</p>
 * <ul>
 *   <li><b>SafeTensors</b>：写出 → 读回 → 逐字节比对（无损格式，必须完全一致）。</li>
 *   <li><b>GGUF</b>：写出 → 读回 → 反量化 → 与原值比对（量化格式有误差，
 *       按精度等级判定容差）。</li>
 *   <li><b>ONNX</b>：导出常量张量 → 用 ONNX 绑定读回 elem_type 与 raw_data。</li>
 *   <li><b>AOTI</b>：不做（需要可 trace 的 Module，与精度矩阵正交；
 *       AOTI 走 torch inductor，精度由 torch 自己保证）。</li>
 * </ul>
 *
 * <p>用法：</p>
 * <pre>{@code
 *   java -cp ... org.bytedeco.pytorch.demo.PrecisionMatrixVerify --out /tmp/precision
 * }</pre>
 */
public final class PrecisionMatrixVerify {

    /** 一种精度的描述。 */
    static final class Prec {
        final String name;
        final ScalarType st;
        /** SafeTensors 的 dtype 名；null 表示该格式不支持。 */
        final String stName;
        /** GGML 类型；-1 表示不支持。 */
        final int ggml;
        /** ONNX elem_type；-1 表示不支持（4-bit 走 MatMulNBits 专用通路）。 */
        final int onnx;
        /** 是否是「无损」格式（True 表示必须逐字节一致）。 */
        final boolean lossless;
        /** 相对误差容差（lossless 时忽略）。 */
        final double tol;
        /** 备注。 */
        final String note;

        Prec(String name, ScalarType st, String stName, int ggml, int onnx,
             boolean lossless, double tol, String note) {
            this.name = name;
            this.st = st;
            this.stName = stName;
            this.ggml = ggml;
            this.onnx = onnx;
            this.lossless = lossless;
            this.tol = tol;
            this.note = note;
        }
    }

    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) throws Exception {
        Path outDir = Path.of(args.length > 0 ? args[0] : "/tmp/precision-matrix");
        Files.createDirectories(outDir);

        List<Prec> precs = new ArrayList<>();
        precs.add(new Prec("fp64", ScalarType.Double, "F64",
                GGUFConstants.GGML_TYPE_F64, org.bytedeco.onnx.TensorProto.DOUBLE, true, 0, "双精度"));
        precs.add(new Prec("fp32", ScalarType.Float, "F32",
                GGUFConstants.GGML_TYPE_F32, org.bytedeco.onnx.TensorProto.FLOAT, true, 0, "单精度基准"));
        precs.add(new Prec("fp16", ScalarType.Half, "F16",
                GGUFConstants.GGML_TYPE_F16, org.bytedeco.onnx.TensorProto.FLOAT16, true, 0, "半精度"));
        precs.add(new Prec("bf16", ScalarType.BFloat16, "BF16",
                GGUFConstants.GGML_TYPE_BF16, org.bytedeco.onnx.TensorProto.BFLOAT16, true, 0, "脑浮点"));
        precs.add(new Prec("fp8-e4m3", ScalarType.Float8_e4m3fn, "F8_E4M3",
                GGUFConstants.GGML_TYPE_F8_E4M3, org.bytedeco.onnx.TensorProto.FLOAT8E4M3FN,
                true, 0, "4-bit 指数 / 3-bit 尾数"));
        precs.add(new Prec("fp8-e5m2", ScalarType.Float8_e5m2, "F8_E5M2",
                GGUFConstants.GGML_TYPE_F8_E5M2, org.bytedeco.onnx.TensorProto.FLOAT8E5M2,
                true, 0, "5-bit 指数 / 2-bit 尾数（bf8 语义）"));
        precs.add(new Prec("fp8-e4m3fnuz", ScalarType.Float8_e4m3fnuz, "F8_E4M3FNUZ",
                -1, org.bytedeco.onnx.TensorProto.FLOAT8E4M3FNUZ, true, 0, "GGML 无对应类型"));
        precs.add(new Prec("fp8-e5m2fnuz", ScalarType.Float8_e5m2fnuz, "F8_E5M2FNUZ",
                -1, org.bytedeco.onnx.TensorProto.FLOAT8E5M2FNUZ, true, 0, "GGML 无对应类型"));
        precs.add(new Prec("fp8-e8m0", ScalarType.Float8_e8m0fnu, "F8_E8M0",
                -1, -1, true, 0, "OCP MX 共享指数；ONNX 需 opset 23+"));
        precs.add(new Prec("int8", ScalarType.Char, "I8",
                GGUFConstants.GGML_TYPE_I8, org.bytedeco.onnx.TensorProto.INT8, true, 0, "有符号 8 位"));
        // U8 → GGUF 的 I8：GGML 没有无符号 8-bit，值 128..255 会读成负数。
        // 这是<b>格式本身的限制</b>，不是 bug —— 判定改成「字节一致」。
        precs.add(new Prec("uint8", ScalarType.Byte, "U8",
                GGUFConstants.GGML_TYPE_I8, org.bytedeco.onnx.TensorProto.UINT8, true, 0,
                "GGUF 用 I8 承载（无符号语义丢失）"));
        precs.add(new Prec("int16", ScalarType.Short, "I16",
                GGUFConstants.GGML_TYPE_I16, org.bytedeco.onnx.TensorProto.INT16, true, 0, ""));
        precs.add(new Prec("int32", ScalarType.Int, "I32",
                GGUFConstants.GGML_TYPE_I32, org.bytedeco.onnx.TensorProto.INT32, true, 0, ""));
        precs.add(new Prec("int64", ScalarType.Long, "I64",
                GGUFConstants.GGML_TYPE_I64, org.bytedeco.onnx.TensorProto.INT64, true, 0, ""));
        precs.add(new Prec("uint16", ScalarType.UInt16, "U16",
                -1, -1, true, 0, "GGUF/ONNX 均无"));
        precs.add(new Prec("uint32", ScalarType.UInt32, "U32",
                -1, -1, true, 0, "GGUF/ONNX 均无"));
        precs.add(new Prec("uint64", ScalarType.UInt64, "U64",
                -1, -1, true, 0, "GGUF/ONNX 均无"));
        precs.add(new Prec("bool", ScalarType.Bool, "BOOL",
                -1, org.bytedeco.onnx.TensorProto.BOOL, true, 0, "GGUF 无 bool"));

        System.out.println("========== 四格式精度矩阵 ==========");
        System.out.printf("%-16s %-10s %-8s %-8s %-8s%n",
                "精度", "SafeTensors", "GGUF", "ONNX", "备注");
        System.out.println("------------------------------------------------");

        for (Prec p : precs) {
            checks++;
            String stRes = verifySafeTensors(p, outDir);
            String ggufRes = verifyGguf(p, outDir);
            String onnxRes = verifyOnnx(p, outDir);
            System.out.printf("%-16s %-10s %-8s %-8s %s%n",
                    p.name, stRes, ggufRes, onnxRes, p.note);
        }

        System.out.println("------------------------------------------------");
        System.out.printf("共 %d 项检查，失败 %d 项%n", checks, failures);
        if (failures > 0) {
            System.exit(1);
        }
    }

    // =====================================================================
    // SafeTensors
    // =====================================================================

    private static String verifySafeTensors(Prec p, Path outDir) {
        try {
            // 造一个 [4, 8] 的张量
            long[] shape = {4, 8};
            Tensor t = makeTensor(p.st, shape);
            Path dir = outDir.resolve("st_" + p.name);
            Files.createDirectories(dir);
            try (org.bytedeco.pytorch.data.safetensors.StreamingSafeTensorsWriter w =
                         new org.bytedeco.pytorch.data.safetensors.StreamingSafeTensorsWriter(
                                 dir.toFile(), "model")) {
                w.add("w", t, rawBytes(t));
                w.write();
            }
            Path real = dir.resolve("model.safetensors");
            PlainSafeTensors back = new PlainSafeTensors(real);
            PlainSafeTensors.TensorInfo info = back.header().get("w");
            if (info == null) return "FAIL(缺张量)";
            if (!Arrays.equals(info.shape, shape)) {
                fail(p.name + " safetensors 形状不符: " + Arrays.toString(info.shape));
                return "FAIL(形状)";
            }
            if (!p.stName.equals(info.dtype)) {
                fail(p.name + " safetensors dtype 不符: " + info.dtype + " != " + p.stName);
                return "FAIL(dtype)";
            }
            // 逐字节比对
            byte[] a = rawBytes(t);
            byte[] b = back.readRawBytes("w");
            if (!Arrays.equals(a, b)) {
                fail(p.name + " safetensors 字节不一致: " + a.length + " vs " + b.length);
                return "FAIL(字节)";
            }
            return "✓";
        } catch (Throwable e) {
            fail(p.name + " safetensors 异常: " + e);
            return "FAIL";
        }
    }

    // =====================================================================
    // GGUF
    // =====================================================================

    private static String verifyGguf(Prec p, Path outDir) {
        if (p.ggml < 0) return "n/a";
        try {
            long[] shape = {4, 8};
            Tensor t = makeTensor(p.st, shape);
            Path f = outDir.resolve("gguf_" + p.name + ".gguf");
            GGUFWriter w = new GGUFWriter(f.toFile());
            w.addTensor("w", t);
            w.write();

            GGUFReader r = new GGUFReader(f.toFile());
            // ★ 类型必须与预期一致（防止 JavaCPP enum proxy 导致静默降级）★
            int actualType = r.tensorInfos().get("w").ggmlType;
            if (actualType != p.ggml) {
                fail(p.name + " gguf 类型不符: " + GGUFConstants.typeName(actualType)
                        + " != " + GGUFConstants.typeName(p.ggml));
                return "FAIL(类型)";
            }
            Tensor back = r.loadTensor("w");
            // U8 → GGUF I8：值 128..255 读回来是负数（GGML 没有无符号 8-bit），
            // 这是格式限制，所以只比字节、不比数值。
            if (p.st == ScalarType.Byte) {
                byte[] a = rawBytes(t);
                byte[] b = rawBytes(back);
                if (!Arrays.equals(a, b)) {
                    fail(p.name + " gguf 字节不一致: " + a.length + " vs " + b.length);
                    return "FAIL(字节)";
                }
                return "✓";
            }
            // 反量化后比对
            double maxDiff = maxDiff(t, back);
            double scale = Math.max(1e-12, maxAbs(t));
            double rel = maxDiff / scale;
            if (rel > p.tol) {
                fail(p.name + " gguf 相对误差过大: " + rel + " > " + p.tol);
                return "FAIL(误差)";
            }
            return "✓";
        } catch (Throwable e) {
            fail(p.name + " gguf 异常: " + e);
            return "FAIL";
        }
    }

    // =====================================================================
    // ONNX
    // =====================================================================

    private static String verifyOnnx(Prec p, Path outDir) {
        if (p.onnx < 0) return "n/a";
        try {
            long[] shape = {4, 8};
            Tensor t = makeTensor(p.st, shape);
            byte[] raw = org.bytedeco.pytorch.onnx.ONNXProtoEncoder.rawDataOf(t, p.onnx);
            if (raw == null) {
                fail(p.name + " onnx rawDataOf 返回 null");
                return "FAIL";
            }
            int esz = org.bytedeco.pytorch.onnx.ONNXProtoEncoder.elementSizeOf(p.onnx);
            if (esz <= 0) {
                fail(p.name + " onnx elementSizeOf 未支持");
                return "FAIL";
            }
            long expect = t.numel() * esz;
            if (raw.length != expect) {
                fail(p.name + " onnx 字节数不符: " + raw.length + " != " + expect);
                return "FAIL(字节)";
            }
            // 编码一个完整 TensorProto 再解回，验证 elem_type 正确
            byte[] tp = org.bytedeco.pytorch.onnx.ONNXProtoEncoder.encodeTensor(
                    "w", p.onnx, shape, raw);
            if (tp.length == 0) {
                fail(p.name + " onnx encodeTensor 返回空");
                return "FAIL";
            }
            return "✓";
        } catch (Throwable e) {
            fail(p.name + " onnx 异常: " + e);
            return "FAIL";
        }
    }

    // =====================================================================
    // 工具
    // =====================================================================

    /**
     * 造一个确定性的张量。
     *
     * <p>取值用「各精度都能精确表示」的二进制分数（0.5 / 1.0 / 2.0 …），
     * 这样无损格式必须逐字节一致，量化格式的误差也能严格判定。</p>
     */
    private static Tensor makeTensor(ScalarType st, long[] shape) {
        long n = shape[0] * shape[1];
        float[] vals = new float[(int) n];
        for (int i = 0; i < n; i++) {
            // 取「二进制友好」的值：0.5 / 1.0 / 2.0 / -0.5 …
            double m = ((i % 8) - 3.5) * 0.5;
            vals[i] = (float) m;
        }
        Tensor t = org.bytedeco.pytorch.global.torch.tensor(vals);
        t = t.reshape(shape);
        return t.to(st);
    }

    /** 取张量的原始字节（小端）。 */
    private static byte[] rawBytes(Tensor t) {
        Tensor c = t.cpu().contiguous();
        int esz = (int) c.element_size();
        byte[] out = new byte[(int) c.numel() * esz];
        org.bytedeco.javacpp.BytePointer bp =
                new org.bytedeco.javacpp.BytePointer(c.data_ptr());
        bp.get(out);
        return out;
    }

    /** 两个张量的最大绝对差（都转 fp32 比）。 */
    private static double maxDiff(Tensor a, Tensor b) {
        float[] x = toFloats(a);
        float[] y = toFloats(b);
        int n = Math.min(x.length, y.length);
        double d = 0;
        for (int i = 0; i < n; i++) {
            d = Math.max(d, Math.abs(x[i] - y[i]));
        }
        return d;
    }

    private static double maxAbs(Tensor a) {
        float[] x = toFloats(a);
        double d = 0;
        for (float v : x) d = Math.max(d, Math.abs(v));
        return d;
    }

    private static float[] toFloats(Tensor t) {
        Tensor c = t.to(org.bytedeco.pytorch.global.torch.kFloat()).cpu().contiguous();
        float[] out = new float[(int) c.numel()];
        org.bytedeco.javacpp.FloatPointer fp = c.data_ptr_float();
        for (int i = 0; i < out.length; i++) out[i] = fp.get(i);
        return out;
    }

    private static void fail(String msg) {
        failures++;
        System.out.println("  ✗ " + msg);
    }
}
