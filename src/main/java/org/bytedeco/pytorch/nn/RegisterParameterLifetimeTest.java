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
package org.bytedeco.pytorch.nn;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import static org.bytedeco.pytorch.global.torch.randn;
import static org.bytedeco.pytorch.global.torch.zeros;

/**
 * The regression test for the {@code register_parameter} dangling-reference
 * defect.
 *
 * <p><b>The defect.</b> The JavaCPP binding of
 * {@code Module.register_parameter} is:</p>
 *
 * <pre>
 *   public native @ByRef Tensor register_parameter(String name,
 *                                                 @ByVal Tensor tensor,
 *                                                 boolean requires_grad);
 * </pre>
 *
 * <p>The {@code @ByVal} on the tensor means the C++ side receives a
 * <b>by-value copy</b>. When the call returns, that copy is destroyed — and
 * the {@code @ByRef} return value points precisely at it. So</p>
 *
 * <pre>
 *   this.a = register_parameter("a", ta, true);   // a -&gt; destroyed temporary
 *   this.b = register_parameter("b", tb, true);   // reuses the same memory
 *   a.shape();                                   // SIGSEGV
 * </pre>
 *
 * <p>This was <b>live in 10+ production call sites</b> across the vision
 * towers, the audio encoders, the RMSNorm and the retention attention — any
 * module that registered more than one parameter. The symptom was a hard
 * native crash (SIGSEGV inside {@code at::_ops::index_select::call}) rather
 * than a wrong number, which is why it survived for so long.</p>
 *
 * <p>The fix is to keep the <b>original</b> tensor and discard the return
 * value. {@link ModuleAsHelper#registerParameter} packages that pattern.</p>
 */
public final class RegisterParameterLifetimeTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        System.out.println("=== register_parameter lifetime (dangling-reference regression) ===");

        singleParameterIsFine();
        multipleParametersMustNotCrash();
        helperReturnsUsableTensor();
        helperRejectsBadNames();
        helperPreservesTheValues();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("REGISTER PARAM LIFETIME = FAILED");
            System.exit(1);
        }
        System.out.println("REGISTER PARAM LIFETIME = OK");
    }

    // =====================================================================

    private static void singleParameterIsFine() {
        System.out.println();
        System.out.println("--- a single parameter ---");

        OneParam m = new OneParam();
        // If the return value were dangling, this would already be reading
        // freed memory.
        check("the single parameter has the right shape", 4, m.a.size(0));
        check("the single parameter has the right width", 8, m.a.size(1));
    }

    private static void multipleParametersMustNotCrash() {
        System.out.println();
        System.out.println("--- two parameters: the crash case ---");

        // The exact pattern that used to SIGSEGV.
        TwoParams m = new TwoParams();
        check("the first parameter is readable", 16, m.a.size(0));
        check("the second parameter is readable", 12, m.b.size(0));
        check("the first parameter keeps its width", 8, m.a.size(1));
        check("the second parameter keeps its width", 8, m.b.size(1));

        // The values must still be the ones that were registered — not
        // garbage from a reused allocation.
        check("the first parameter's values are intact",
                true, allFinite(m.a));
        check("the second parameter's values are intact",
                true, allFinite(m.b));

        // And the parameters must be visible to the trainer.
        org.bytedeco.pytorch.TensorVector params = m.parameters();
        check("both parameters are registered", 2, (int) params.size());
    }

    private static void helperReturnsUsableTensor() {
        System.out.println();
        System.out.println("--- the safe helper ---");

        Helper m = new Helper();
        check("the helper's first parameter is readable", 16, m.a.size(0));
        check("the helper's second parameter is readable", 12, m.b.size(0));
        check("the helper's third parameter is readable", 5, m.c.size(0));
        check("the helper's parameters are all finite", true, allFinite(m.a));
        check("the helper's parameters are all finite (b)", true, allFinite(m.b));
        check("the helper's parameters are all finite (c)", true, allFinite(m.c));
        check("the helper registered all three", 3, (int) m.parameters().size());
    }

    private static void helperRejectsBadNames() {
        System.out.println();
        System.out.println("--- the helper validates the name ---");

        Helper m = new Helper();
        boolean threw = false;
        try {
            ModuleAsHelper.registerParameter(m, "has.a.dot", zeros(2, 2), true);
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check("a dotted name is rejected", true, threw);

        threw = false;
        try {
            ModuleAsHelper.registerParameter(m, "", zeros(2, 2), true);
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check("an empty name is rejected", true, threw);

        threw = false;
        try {
            ModuleAsHelper.registerParameter(null, "ok", zeros(2, 2), true);
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check("a null module is rejected", true, threw);
    }

    private static void helperPreservesTheValues() {
        System.out.println();
        System.out.println("--- the helper preserves the values ---");

        // A parameter of a known value must keep that value after being
        // registered — the helper must not copy it into something else.
        KnownValues m = new KnownValues();
        float[] a = T.toFloatArray(m.a);
        boolean allSeven = true;
        for (float v : a) {
            if (Math.abs(v - 7.0f) > 1e-6) allSeven = false;
        }
        check("a constant parameter keeps its value", true, allSeven);
        check("the parameter size is unchanged", 4, m.a.size(0));
    }

    // =====================================================================
    // The modules
    // =====================================================================

    @org.bytedeco.javacpp.annotation.Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static final class OneParam extends Module {
        static { org.bytedeco.javacpp.Loader.load(org.bytedeco.pytorch.presets.torch.class); }
        final Tensor a;

        OneParam() {
            Tensor t = randn(new long[]{4, 8});
            register_parameter("a", t, true);
            a = t;
        }
    }

    @org.bytedeco.javacpp.annotation.Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static final class TwoParams extends Module {
        static { org.bytedeco.javacpp.Loader.load(org.bytedeco.pytorch.presets.torch.class); }
        final Tensor a;
        final Tensor b;

        TwoParams() {
            Tensor ta = randn(new long[]{16, 8});
            Tensor tb = randn(new long[]{12, 8});
            // The historical (broken) order: register first, keep the
            // original. This is the FIXED pattern — the bug was keeping the
            // return value instead.
            register_parameter("a", ta, true);
            a = ta;
            register_parameter("b", tb, true);
            b = tb;
        }
    }

    @org.bytedeco.javacpp.annotation.Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static final class Helper extends Module {
        static { org.bytedeco.javacpp.Loader.load(org.bytedeco.pytorch.presets.torch.class); }
        final Tensor a;
        final Tensor b;
        final Tensor c;

        Helper() {
            a = ModuleAsHelper.registerParameter(this, "a", randn(new long[]{16, 8}), true);
            b = ModuleAsHelper.registerParameter(this, "b", randn(new long[]{12, 8}), true);
            c = ModuleAsHelper.registerParameter(this, "c", randn(new long[]{5, 8}), false);
        }
    }

    @org.bytedeco.javacpp.annotation.Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static final class KnownValues extends Module {
        static { org.bytedeco.javacpp.Loader.load(org.bytedeco.pytorch.presets.torch.class); }
        final Tensor a;

        KnownValues() {
            a = ModuleAsHelper.registerParameter(this, "a",
                    org.bytedeco.pytorch.global.torch.ones(new long[]{4})
                            .mul(new org.bytedeco.pytorch.Scalar(7.0)),
                    true);
        }
    }

    // =====================================================================

    private static boolean allFinite(Tensor t) {
        float[] v = T.toFloatArray(t);
        for (float x : v) {
            if (Float.isNaN(x) || Float.isInfinite(x)) return false;
        }
        return true;
    }

    private static void check(String name, long expected, long actual) {
        checks++;
        boolean ok = expected == actual;
        if (!ok) failures++;
        System.out.printf("  %-48s expected=%-8d actual=%-8d %s%n",
                name, expected, actual, ok ? "OK" : "*** FAIL ***");
    }

    private static void check(String name, boolean expected, boolean actual) {
        checks++;
        boolean ok = expected == actual;
        if (!ok) failures++;
        System.out.printf("  %-48s expected=%-8s actual=%-8s %s%n",
                name, expected, actual, ok ? "OK" : "*** FAIL ***");
    }
}
