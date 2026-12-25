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

/**
 * Interface for buffer samples.
 *
 * <p>Declares the accessors every sample container provides, so that an
 * algorithm can consume a {@link ReplayBufferSamples} or a
 * {@link RolloutBufferSamples} without knowing which one it got. The
 * previous version was an empty marker interface, which forced every
 * algorithm to downcast and made it impossible to write a generic
 * training loop over any buffer.</p>
 *
 * <p>Dict-observation buffers keep their own map-based accessors, so the
 * tensor accessors are provided as defaults that return {@code null}: an
 * algorithm that only supports flat observations can check for {@code null}
 * and fail loudly rather than silently mis-training.</p>
 */
public interface BufferSamples {

    /** The observations of the sampled transitions. */
    Tensor observations();

    /** The actions of the sampled transitions. */
    Tensor actions();

    /** The rewards of the sampled transitions. */
    Tensor rewards();

    /** The value estimates, or {@code null} when the buffer has none. */
    default Tensor values() {
        return null;
    }

    /** The next observations, or {@code null} when the buffer has none. */
    default Tensor nextObservations() {
        return null;
    }

    /** The done flags, or {@code null} when the buffer has none. */
    default Tensor dones() {
        return null;
    }

    /** The advantages, or {@code null} when the buffer has none. */
    default Tensor advantages() {
        return null;
    }

    /** The returns, or {@code null} when the buffer has none. */
    default Tensor returns() {
        return null;
    }

    /** The log-probabilities, or {@code null} when the buffer has none. */
    default Tensor logProbs() {
        return null;
    }
}
