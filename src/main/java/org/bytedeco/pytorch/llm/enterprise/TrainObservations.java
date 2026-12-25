/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.enterprise;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.List;

/**
 * <b>TrainObservations</b>: reads the runtime metrics of a training step
 * back to the host <b>in a single GPU→CPU transfer</b>.
 *
 * <p>This class exists because of the project's iron law R4: "one
 * forward pass ⇒ at most one GPU→CPU synchronisation". A naive
 * implementation would call {@code rewards.mean().item_double()},
 * {@code entropy.mean().item_double()} and
 * {@code lengths.mean().item_double()} — three separate command-buffer
 * flushes on MPS, each of which costs a full pipeline stall.</p>
 *
 * <p>The implementation stacks the per-metric means into a single 1-D
 * tensor, moves it to the host <b>once</b>, and reads the values out of
 * the resulting buffer. The means themselves are computed by LibTorch
 * (no Java-level arithmetic — iron law R2).</p>
 */
public final class TrainObservations {

    /** The indices of the values in the flattened observation vector. */
    public static final int REWARD = 0;
    public static final int ENTROPY = 1;
    public static final int LENGTH = 2;
    public static final int KL = 3;

    private TrainObservations() {}

    /**
     * Computes the mean of each supplied tensor and reads them back in a
     * single transfer.
     *
     * <p>A null (or undefined) tensor yields NaN for that slot, so the
     * caller can distinguish "not measured" from "measured as zero".</p>
     *
     * @param tensors the tensors to average (in the order of the
     *                {@code REWARD}/{@code ENTROPY}/{@code LENGTH}/{@code KL}
     *                indices)
     * @return the means, with NaN for the missing slots
     */
    public static double[] means(Tensor... tensors) {
        int n = tensors == null ? 0 : tensors.length;
        double[] out = new double[n];
        java.util.Arrays.fill(out, Double.NaN);
        if (n == 0) return out;

        List<Tensor> valid = new ArrayList<>();
        List<Integer> slots = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            Tensor t = tensors[i];
            if (t != null && t.defined() && t.numel() > 0) {
                valid.add(t.mean());
                slots.add(i);
            }
        }
        if (valid.isEmpty()) return out;

        try (TensorVector vec = new TensorVector()) {
            for (Tensor t : valid) vec.put(t);
            Tensor stacked = torch.stack(vec, 0)
                    .to(torch.ScalarType.Float).contiguous();
            try {
                Tensor cpu = stacked.to(new org.bytedeco.pytorch.Device(torch.kCPU()),
                        torch.ScalarType.Float).contiguous();
                try {
                    FloatPointer p = cpu.data_ptr_float();
                    for (int k = 0; k < slots.size(); k++) {
                        out[slots.get(k)] = p.get(k);
                    }
                } finally {
                    cpu.close();
                }
            } finally {
                stacked.close();
            }
        }
        return out;
    }

    /**
     * The mean of a single tensor, or NaN when it is absent.
     */
    public static double mean(Tensor t) {
        double[] v = means(t);
        return v.length == 0 ? Double.NaN : v[0];
    }
}
