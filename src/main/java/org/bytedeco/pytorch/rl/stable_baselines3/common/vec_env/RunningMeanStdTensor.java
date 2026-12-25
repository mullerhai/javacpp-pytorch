/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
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
package org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env;

import java.io.Serializable;
import java.util.Arrays;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

/**
 * Online running mean and variance over a tensor batch, expressed as a {@link Tensor} pair
 * ({@code mean}, {@code var}) plus a {@code count} (parallel algorithm).
 *
 * <p>Mirrors the {@code RunningMeanStd} class used by sb3's VecNormalize but stores the
 * statistics as floating-point tensors so they can be used inside {@link Tensor} arithmetic
 * without a CPU&lt;-&gt;Tensor round-trip.</p>
 *
 * <p>Serialization: {@link #mean}, {@link #var} and {@link #count} are stored as plain
 * {@code float[]} for portability, and rebuilt to tensors lazily.</p>
 */
public class RunningMeanStdTensor implements Serializable {

    private static final long serialVersionUID = 1L;

    private transient Tensor mean;
    private transient Tensor var;
    private float count;
    private long[] shape;

    public RunningMeanStdTensor(long[] shape) {
        this.shape = shape == null ? new long[0] : shape.clone();
        this.count = 1e-4f;
        this.mean = torch.zeros(this.shape);
        this.var = torch.ones(this.shape);
    }

    /** Restore the tensors after deserialization. */
    private void readObject(java.io.ObjectInputStream in) throws java.io.IOException, ClassNotFoundException {
        in.defaultReadObject();
        float[] meanArr = (float[]) in.readObject();
        float[] varArr = (float[]) in.readObject();
        this.mean = tensorFromArray(meanArr, shape);
        this.var = tensorFromArray(varArr, shape);
    }

    private void writeObject(java.io.ObjectOutputStream out) throws java.io.IOException {
        out.defaultWriteObject();
        out.writeObject(tensorToFloatArray(mean));
        out.writeObject(tensorToFloatArray(var));
    }

    /**
     * Update the running stats with a single batch of {@code numEnvs} observations stacked
     * along axis 0.
     */
    public void update(Tensor batch) {
        if (batch == null) return;
        long n = batch.size(0);
        if (n <= 0) return;

        Tensor batchMean = batch.mean(new long[]{0});
        Tensor diff = batch.sub(batchMean);
        Tensor batchVar = diff.pow(new Scalar(2.0)).mean(new long[]{0});
        updateFromMoments(batchMean, batchVar, n);
    }

    /**
     * Update the running stats with multiple envs' tensors independently (assumes each
     * tensor already represents one env's sample).
     */
    public void update(Tensor[] batches) {
        if (batches == null || batches.length == 0) return;
        try {
            TensorVector vec = new TensorVector(batches);
            Tensor stacked = torch.stack(vec, 0);
            update(stacked);
        } catch (Throwable t) {
            // Fall back to iterating.
            for (Tensor b : batches) update(b);
        }
    }

    /**
     * Parallel algorithm (Chan 1979). Combines existing stats with new batch statistics.
     */
    public void updateFromMoments(Tensor batchMean, Tensor batchVar, long batchCount) {
        if (batchMean == null || batchVar == null || batchCount <= 0) return;

        double totCount = this.count + batchCount;
        if (totCount <= 0) return;

        Tensor delta = batchMean.sub(mean);
        Tensor mA = var.mul(new Scalar(this.count));
        Tensor mB = batchVar.mul(new Scalar((double) batchCount));
        Tensor m2 = mA.add(mB).add(delta.pow(new Scalar(2.0)).mul(new Scalar(this.count * batchCount / totCount)));
        Tensor newMean = mean.add(delta.mul(new Scalar(batchCount / totCount)));
        Tensor newVar = m2.div(new Scalar(totCount));

        this.mean = newMean;
        this.var = newVar;
        this.count = (float) totCount;
    }

    public Tensor getMean() { return mean; }
    public Tensor getVar() { return var; }
    public float getCount() { return count; }
    public long[] getShape() { return shape == null ? new long[0] : shape.clone(); }

    public void setMean(Tensor m) { this.mean = m; }
    public void setVar(Tensor v) { this.var = v; }
    public void setCount(float c) { this.count = c; }

    @Override
    public String toString() {
        return "RunningMeanStdTensor(shape=" + Arrays.toString(shape) + ", count=" + count + ")";
    }

    /** Build a tensor of the given shape filled from a {@code float[]} payload. */
    private static Tensor tensorFromArray(float[] data, long[] shape) {
        Tensor t = torch.zeros(shape);
        try {
            int n = data.length;
            for (int i = 0; i < n; i++) {
                t.select(0, (long) i).fill_(new Scalar(data[i]));
            }
        } catch (Throwable ignored) {}
        return t;
    }

    /** Extract the data of a 1-D-ish tensor as a {@code float[]}. */
    private static float[] tensorToFloatArray(Tensor t) {
        if (t == null) return new float[0];
        try {
            long n = t.numel();
            float[] arr = new float[(int) n];
            for (int i = 0; i < n; i++) {
                arr[i] = t.reshape(-1).select(0, (long) i).item_float();
            }
            return arr;
        } catch (Throwable e) {
            return new float[0];
        }
    }
}