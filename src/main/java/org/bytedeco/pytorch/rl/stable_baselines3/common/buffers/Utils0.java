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
package org.bytedeco.pytorch.rl.stable_baselines3.common.buffers;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * Small tensor helpers shared by the SB3 buffers.
 *
 * <p>These live in their own class so that the buffer implementations stay
 * readable; {@code org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils}
 * already carries the higher-level helpers.</p>
 */
final class Utils0 {

    private Utils0() {
    }

    /**
     * Read a single float out of a tensor.
     *
     * @param t the tensor; may be null
     * @return the value, or 0 when the tensor is null / empty / unreadable
     */
    static float toFloat(Tensor t) {
        if (t == null || t.isNull() || t.numel() == 0) {
            return 0f;
        }
        try {
            if (t.numel() == 1) {
                return t.item_float();
            }
            return t.reshape(-1).select(0, 0).item_float();
        } catch (Throwable e) {
            try {
                return (float) t.item().toDouble();
            } catch (Throwable ex) {
                return 0f;
            }
        }
    }

    /**
     * Build a Long tensor from an int array.
     */
    static Tensor toLongTensor(int[] values) {
        long[] data = new long[values.length];
        for (int i = 0; i < values.length; i++) {
            data[i] = values[i];
        }
        return torch.tensor(data);
    }

    /**
     * Read a tensor into a flat float array.
     *
     * @param t the tensor; may be null
     * @return the values, or an empty array when the tensor is null / unreadable
     */
    static float[] toFloatArray(Tensor t) {
        if (t == null || t.isNull() || t.numel() == 0) {
            return new float[0];
        }
        try {
            Tensor flat = t.contiguous().cpu().reshape(-1);
            int n = (int) flat.numel();
            float[] out = new float[n];
            org.bytedeco.javacpp.FloatPointer p = flat.data_ptr_float();
            for (int i = 0; i < n; i++) {
                out[i] = p.get(i);
            }
            return out;
        } catch (Throwable e) {
            try {
                int n = (int) t.numel();
                float[] out = new float[n];
                for (int i = 0; i < n; i++) {
                    out[i] = t.reshape(-1).select(0, (long) i).item_float();
                }
                return out;
            } catch (Throwable ex) {
                return new float[0];
            }
        }
    }
}
