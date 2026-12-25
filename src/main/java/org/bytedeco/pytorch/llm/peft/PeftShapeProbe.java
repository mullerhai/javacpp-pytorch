/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * or as provided in the accompanying LICENSE.txt file that accompanied this code.
 * If you did not receive a copy of the License, see the LICENSE.txt file.
 */
package org.bytedeco.pytorch.llm.peft;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.peft.tuners.lora.LoraLinear;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

/**
 * Probes the shapes of the LoRA adapter's {@code A} and {@code B} matrices.
 *
 * <p>For a base weight {@code W ∈ R^{out×in}} and rank {@code r}, the
 * adapter must be:</p>
 *
 * <pre>
 *   A ∈ R^{r×in}
 *   B ∈ R^{out×r}
 *   ΔW = B · A ∈ R^{out×in}
 * </pre>
 *
 * <p>A {@code LinearImpl} created as {@code LinearOptions(in_features,
 * out_features)} has a weight of shape {@code [out_features, in_features]}.
 * Getting the two arguments in the wrong order silently produces a
 * transposed adapter, which then cannot be multiplied into a {@code [out,in]}
 * delta.</p>
 */
public final class PeftShapeProbe {

    public static void main(String[] args) {
        System.out.println("=== LoRA A/B shape probe ===");

        int in = 12, out = 16, r = 4;

        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        System.out.printf("base weight shape = [%d, %d]  (expect [out=%d, in=%d])%n",
                base.weight().size(0), base.weight().size(1), out, in);

        LoraLinear layer = new LoraLinear(base, "probe");
        LoraConfig cfg = LoraConfig.builder()
                .r(r).alpha((double) r)
                .targetModules(new String[]{"linear"})
                .build();
        layer.updateLayer("a", r, (double) r, false, 0.0, false, null);

        Tensor aW = ((LinearImpl) layer.loraA().get("a")).weight();
        Tensor bW = ((LinearImpl) layer.loraB().get("a")).weight();
        System.out.printf("A weight shape = [%d, %d]  (expect [r=%d, in=%d])%n",
                aW.size(0), aW.size(1), r, in);
        System.out.printf("B weight shape = [%d, %d]  (expect [out=%d, r=%d])%n",
                bW.size(0), bW.size(1), out, r);

        boolean aOk = aW.size(0) == r && aW.size(1) == in;
        boolean bOk = bW.size(0) == out && bW.size(1) == r;
        System.out.println("A shape correct: " + aOk);
        System.out.println("B shape correct: " + bOk);

        System.out.println("\n-- getDeltaWeight --");
        try {
            Tensor d = layer.getDeltaWeight("a");
            System.out.printf("delta shape = [%d, %d]  (expect [out=%d, in=%d])%n",
                    d.size(0), d.size(1), out, in);
        } catch (Throwable t) {
            System.out.println("getDeltaWeight THREW: " + t.getMessage());
        }

        System.out.println("\n-- forward --");
        try {
            Tensor x = org.bytedeco.pytorch.global.torch.randn(
                    new long[]{2, 3, in},
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.kFloat())));
            Tensor y = layer.forward(x);
            System.out.printf("forward output shape = [%s]%n", java.util.Arrays.toString(y.shape()));
        } catch (Throwable t) {
            System.out.println("forward THREW: " + t.getMessage());
        }
    }
}
