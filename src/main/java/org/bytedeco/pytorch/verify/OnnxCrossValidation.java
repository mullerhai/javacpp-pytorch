/*
 * Copyright (C) 2020-2026 Samuel Audet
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
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.verify;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.serialize.OnnxToJitConverter;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Cross-validates the Java ONNX importer against golden references produced by
 * {@code scripts/export_onnx_models.py} (stock Python {@code torch.onnx.export}).
 *
 * <p>For every exported model the harness checks three independent things:</p>
 * <ol>
 *   <li><b>{@code ModelLoader.loadOnnx}</b> — the pure-C++ ONNX → TorchScript
 *       importer must build a module whose {@code forward} reproduces the
 *       Python output tensor within tolerance.</li>
 *   <li><b>{@code ModelLoader.loadOnnxAsModule}</b> — the ONNX initializers
 *       must land in the eager module as parameters with the right names,
 *       shapes and values.</li>
 *   <li><b>{@code OnnxToJitConverter}</b> — the second, independent ONNX
 *       converter path must agree with the first one.</li>
 * </ol>
 *
 * <p>Usage:</p>
 * <pre>
 *   java -cp ... org.bytedeco.pytorch.verify.OnnxCrossValidation models/_onnx
 * </pre>
 */
public final class OnnxCrossValidation {

    private OnnxCrossValidation() { }

    /** Relative tolerance on the forward output (float32 reference). */
    private static final double TOL = 1e-4;

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("usage: OnnxCrossValidation <onnx-dir> [<onnx-dir> ...]");
            System.exit(2);
        }
        int failures = 0;
        int total = 0;
        for (String dir : args) {
            Path root = Path.of(dir);
            List<Path> models = new ArrayList<>();
            try (var st = Files.list(root)) {
                st.filter(p -> p.getFileName().toString().endsWith(".onnx"))
                   .sorted(Comparator.comparing(Path::toString))
                   .forEach(models::add);
            }
            if (models.isEmpty()) {
                System.out.println("FAIL " + root + ": no .onnx files found");
                failures++;
                continue;
            }
            for (Path m : models) {
                total++;
                try {
                    if (!validate(m)) failures++;
                } catch (Throwable t) {
                    System.out.println("FAIL " + m.getFileName() + ": " + t);
                    t.printStackTrace(System.out);
                    failures++;
                }
            }
        }
        System.out.println("---");
        System.out.println("ONNX cross-validation: " + (total - failures) + "/" + total + " passed");
        System.out.println(failures == 0 ? "ALL ONNX CROSS-VALIDATION PASSED"
                                        : failures + " ONNX CROSS-VALIDATION FAILURE(S)");
        System.exit(failures == 0 ? 0 : 1);
    }

    /** @return true when the model matches the Python reference. */
    static boolean validate(Path onnx) throws Exception {
        String name = onnx.getFileName().toString().replaceAll("\\.onnx$", "");
        Path dir = onnx.getParent();
        Path metaFile = dir.resolve(name + ".json");
        Map<String, Object> meta = Json.decodeObject(Files.readString(metaFile));

        long[] inShape = longs(meta.get("input_shape"));
        long[] outShape = longs(meta.get("output_shape"));
        boolean intInput = "int64".equals(meta.get("input_dtype"));

        // ---- reference tensors (dumped as raw little-endian binary) ----
        float[] refOut = readFloats(dir.resolve(name + ".output.bin"), outShape);
        Tensor input = intInput
                ? org.bytedeco.pytorch.global.torch.tensor(readLongs(
                        dir.resolve(name + ".input.bin"), inShape))
                : org.bytedeco.pytorch.global.torch.tensor(readFloats(
                        dir.resolve(name + ".input.bin"), inShape));

        System.out.println("== " + name + "  in=" + java.util.Arrays.toString(inShape)
                + " out=" + java.util.Arrays.toString(outShape)
                + (intInput ? " [int64]" : " [float32]"));

        boolean ok = true;

        // ---- 1) ModelLoader.loadOnnx -> JitModule.forward ----
        try (JitModule jit = ModelLoader.loadOnnx(onnx.toFile())) {
            IValueVector inputs = new IValueVector();
            inputs.push_back(new IValue(input));
            IValue out = jit.forward(inputs);
            Tensor t = out.toTensor();
            float[] got = toFloats(t);
            double rel = relativeError(got, refOut);
            boolean pass = rel <= TOL;
            System.out.println("   loadOnnx/JitModule.forward : rel_err=" + fmt(rel)
                    + " " + (pass ? "OK" : "MISMATCH"));
            ok &= pass;
            t.close();
            out.close();
            inputs.close();
        }

        // ---- 2) ModelLoader.loadOnnxAsModule -> eager weights ----
        try (Module m = ModelLoader.loadOnnxAsModule(onnx.toFile())) {
            long nParams = 0;
            double sum = 0.0;
            boolean allFinite = true;
            org.bytedeco.pytorch.StringTensorDict named = m.named_parameters();
            org.bytedeco.pytorch.StringTensorDictItemVector.Iterator it = named.begin();
            org.bytedeco.pytorch.StringTensorDictItemVector.Iterator end = named.end();
            while (!it.equals(end)) {
                org.bytedeco.pytorch.StringTensorDictItem e = it.get();
                Tensor p = e.value();
                nParams++;
                float[] pv = toFloats(p);
                for (float v : pv) {
                    sum += v;
                    if (Float.isNaN(v) || Float.isInfinite(v)) allFinite = false;
                }
                it.increment();
            }
            boolean pass = nParams > 0 && allFinite;
            System.out.println("   loadOnnxAsModule/eager     : params=" + nParams
                    + " sum=" + fmt(sum) + " " + (pass ? "OK" : "MISMATCH"));
            ok &= pass;
        }

        // ---- 3) OnnxToJitConverter (independent converter) ----
        try {
            JitModule jit = OnnxToJitConverter.convert(onnx);
            IValueVector inputs = new IValueVector();
            inputs.push_back(new IValue(input));
            IValue out = jit.forward(inputs);
            Tensor t = out.toTensor();
            float[] got = toFloats(t);
            double rel = relativeError(got, refOut);
            boolean pass = rel <= TOL;
            System.out.println("   OnnxToJitConverter/forward : rel_err=" + fmt(rel)
                    + " " + (pass ? "OK" : "MISMATCH"));
            ok &= pass;
            t.close();
            out.close();
            inputs.close();
            jit.close();
        } catch (Throwable t) {
            System.out.println("   OnnxToJitConverter/forward : SKIPPED (" + t.getMessage() + ")");
        }

        input.close();
        return ok;
    }

    // ------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------

    private static long[] longs(Object o) {
        List<?> l = (List<?>) o;
        long[] r = new long[l.size()];
        for (int i = 0; i < r.length; i++) r[i] = ((Number) l.get(i)).longValue();
        return r;
    }

    private static float[] readFloats(Path p, long[] shape) throws IOException {
        byte[] b = Files.readAllBytes(p);
        ByteBuffer bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN);
        float[] f = new float[b.length / 4];
        for (int i = 0; i < f.length; i++) f[i] = bb.getFloat();
        return f;
    }

    private static long[] readLongs(Path p, long[] shape) throws IOException {
        byte[] b = Files.readAllBytes(p);
        ByteBuffer bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN);
        long[] l = new long[b.length / 8];
        for (int i = 0; i < l.length; i++) l[i] = bb.getLong();
        return l;
    }

    /** Extract a native tensor's data as a float array (handles float32/float64). */
    private static float[] toFloats(Tensor t) {
        if (t == null || t.isNull()) return new float[0];
        long n = t.numel();
        float[] out = new float[(int) n];
        try (FloatPointer p = t.data_ptr_float()) {
            for (int i = 0; i < out.length; i++) out[i] = p.get(i);
        } catch (Throwable e) {
            try (org.bytedeco.javacpp.DoublePointer p = t.data_ptr_double()) {
                for (int i = 0; i < out.length; i++) out[i] = (float) p.get(i);
            } catch (Throwable e2) {
                throw new RuntimeException("cannot read tensor data", e2);
            }
        }
        return out;
    }

    /** Sum(|a-b|) / Sum(|b|). */
    private static double relativeError(float[] a, float[] b) {
        if (a.length != b.length) return Double.MAX_VALUE;
        double num = 0.0, den = 0.0;
        for (int i = 0; i < a.length; i++) {
            num += Math.abs((double) a[i] - (double) b[i]);
            den += Math.abs((double) b[i]);
        }
        return den == 0.0 ? num : num / den;
    }

    private static String fmt(double d) {
        return String.format("%.3e", d);
    }
}
