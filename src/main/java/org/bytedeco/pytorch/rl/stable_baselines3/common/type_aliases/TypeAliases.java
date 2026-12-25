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
package org.bytedeco.pytorch.rl.stable_baselines3.common.type_aliases;

import java.util.Map;

import org.bytedeco.pytorch.Tensor;

/**
 * Type-aliases used across Stable Baselines3.
 *
 * <p>This class centralises the Java-friendly type aliases for tensors and dict-of-tensors
 * which mirror the Python {@code common.type_aliases} module.</p>
 */
public final class TypeAliases {

    private TypeAliases() {}

    /** Equivalent to sb3's {@code TensorDict} = {@code dict[str, th.Tensor]}. */
    public static class TensorDict extends java.util.HashMap<String, Tensor> {
        public TensorDict() { super(); }
        public TensorDict(Map<String, Tensor> m) { super(m); }
    }

    /** Convenience: train frequency unit. */
    public enum TrainFrequencyUnit {
        STEP("step"),
        EPISODE("episode");

        public final String name;
        TrainFrequencyUnit(String name) { this.name = name; }

        @Override
        public String toString() { return name; }
    }

    /** Convenience: train frequency specification. */
    public static class TrainFreq {
        public final int frequency;
        public final TrainFrequencyUnit unit;
        public TrainFreq(int frequency, TrainFrequencyUnit unit) {
            this.frequency = frequency;
            this.unit = unit;
        }
        public static TrainFreq ofSteps(int freq) { return new TrainFreq(freq, TrainFrequencyUnit.STEP); }
        public static TrainFreq ofEpisodes(int freq) { return new TrainFreq(freq, TrainFrequencyUnit.EPISODE); }

        @Override
        public String toString() { return "TrainFreq(" + frequency + " " + unit + ")"; }
    }

    /**
     * Helper: should we collect more steps/episodes?
     */
    public static boolean shouldCollectMoreSteps(TrainFreq trainFreq, int numCollectedSteps, int numCollectedEpisodes) {
        if (trainFreq.unit == TrainFrequencyUnit.STEP) return numCollectedSteps < trainFreq.frequency;
        if (trainFreq.unit == TrainFrequencyUnit.EPISODE) return numCollectedEpisodes < trainFreq.frequency;
        throw new IllegalArgumentException("Unknown train freq unit: " + trainFreq.unit);
    }
}
