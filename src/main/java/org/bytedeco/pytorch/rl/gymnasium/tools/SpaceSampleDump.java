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
package org.bytedeco.pytorch.rl.gymnasium.tools;

import java.util.Arrays;

import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;

/**
 * Emits the sample sequences of the Gymnasium spaces so that they can be
 * diffed against the reference Python implementation.
 *
 * <p>Usage:</p>
 *
 * <pre>{@code
 *   java -cp ... org.bytedeco.pytorch.rl.gymnasium.tools.SpaceSampleDump
 * }</pre>
 *
 * <p>The output format is one sample per line, {@code space.sample()} calls
 * in a fixed order, so the file can be compared byte-for-byte with the
 * output of the equivalent Python script.</p>
 */
public final class SpaceSampleDump {

    private SpaceSampleDump() {
        // Utility class
    }

    /**
     * Print the samples of every space for a fixed seed.
     *
     * @param args ignored
     */
    public static void main(String[] args) {
        // ---- Box, float32, bounded ----
        Box box32 = new Box(-1.0f, 1.0f, new long[]{3}, "float32");
        box32.seed(42);
        for (int i = 0; i < 5; i++) {
            System.out.println("box32 " + Arrays.toString(box32.sample()));
        }

        // ---- Box, float64, bounded ----
        Box box64 = new Box(-1.0f, 1.0f, new long[]{3}, "float64");
        box64.seed(42);
        for (int i = 0; i < 5; i++) {
            System.out.println("box64 " + Arrays.toString(box64.sample()));
        }

        // ---- Box, float32, unbounded below ----
        Box boxLow = new Box(Float.NEGATIVE_INFINITY, 1.0f, new long[]{3}, "float32");
        boxLow.seed(42);
        for (int i = 0; i < 3; i++) {
            System.out.println("boxlow " + Arrays.toString(boxLow.sample()));
        }

        // ---- Box, float32, unbounded above ----
        Box boxHigh = new Box(-1.0f, Float.POSITIVE_INFINITY, new long[]{3}, "float32");
        boxHigh.seed(42);
        for (int i = 0; i < 3; i++) {
            System.out.println("boxhigh " + Arrays.toString(boxHigh.sample()));
        }

        // ---- Box, float32, fully unbounded ----
        Box boxInf = new Box(Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, new long[]{3}, "float32");
        boxInf.seed(42);
        for (int i = 0; i < 3; i++) {
            System.out.println("boxinf " + Arrays.toString(boxInf.sample()));
        }

        // ---- Discrete ----
        Discrete discrete = new Discrete(3);
        discrete.seed(42);
        for (int i = 0; i < 10; i++) {
            System.out.println("discrete " + discrete.sample());
        }

        // ---- Discrete with start ----
        Discrete discreteStart = new Discrete(3, -1);
        discreteStart.seed(42);
        for (int i = 0; i < 5; i++) {
            System.out.println("discretestart " + discreteStart.sample());
        }
    }
}
