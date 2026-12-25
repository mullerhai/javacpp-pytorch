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
package org.bytedeco.pytorch.samples;

import java.io.File;
import java.nio.file.Path;
import java.nio.file.Paths;

import javax.imageio.ImageIO;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.AcrobotEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.MountainCarEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.PendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.CliffWalkingEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.FrozenLakeEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.TaxiEnv;

/**
 * Dumps the Java renderer's frames as PNG files so that they can be
 * compared visually against Python's output.
 *
 * <pre>{@code
 *   java -cp ... org.bytedeco.pytorch.samples.GymnasiumRenderDump <out-dir> [env-id]
 * }</pre>
 */
public final class GymnasiumRenderDump {

    private GymnasiumRenderDump() {}

    /**
     * Dump the frames.
     *
     * @param args the output directory and an optional environment id
     * @throws Exception if the frames cannot be written
     */
    public static void main(String[] args) throws Exception {
        Path outDir = Paths.get(args.length > 0 ? args[0] : "build/render_dump");
        String only = args.length > 1 ? args[1] : null;
        new File(outDir.toString()).mkdirs();

        java.util.Map<String, Env> envs = new java.util.LinkedHashMap<>();
        envs.put("CartPole-v1", new CartPoleEnv("rgb_array", 500, null));
        envs.put("MountainCar-v0", new MountainCarEnv("rgb_array", 200, null));
        envs.put("Pendulum-v1", new PendulumEnv("rgb_array", 200, null));
        envs.put("Acrobot-v1", new AcrobotEnv("rgb_array", 500, null));
        envs.put("FrozenLake-v1", new FrozenLakeEnv("rgb_array", "4x4", true));
        envs.put("CliffWalking-v1", new CliffWalkingEnv("rgb_array", false));
        envs.put("Taxi-v4", new TaxiEnv("rgb_array"));

        for (java.util.Map.Entry<String, Env> e : envs.entrySet()) {
            if (only != null && !only.equals(e.getKey())) {
                continue;
            }
            Env<?, ?> env = e.getValue();
            env.reset(12345, null);
            for (int i = 0; i < 3; i++) {
                Object frame = env.render();
                if (frame instanceof byte[]) {
                    byte[] b = (byte[]) frame;
                    int h = 0, w = 0;
                    // Infer the shape from the known renderer sizes.
                    if (e.getKey().startsWith("CartPole")
                            || e.getKey().startsWith("MountainCar")) {
                        w = 600; h = 400;
                    } else if (e.getKey().startsWith("Pendulum")
                            || e.getKey().startsWith("Acrobot")) {
                        w = 500; h = 500;
                    } else if (e.getKey().startsWith("FrozenLake")) {
                        w = 256; h = 256;
                    } else if (e.getKey().startsWith("CliffWalking")) {
                        w = 768; h = 256;
                    } else {
                        w = 536; h = 456;
                    }
                    java.awt.image.BufferedImage img =
                            new java.awt.image.BufferedImage(w, h,
                                    java.awt.image.BufferedImage.TYPE_INT_RGB);
                    int o = 0;
                    for (int y = 0; y < h; y++) {
                        for (int x = 0; x < w; x++) {
                            int r = b[o++] & 0xFF;
                            int g = b[o++] & 0xFF;
                            int bl = b[o++] & 0xFF;
                            img.setRGB(x, y, (r << 16) | (g << 8) | bl);
                        }
                    }
                    Path p = outDir.resolve(e.getKey() + "_" + i + ".png");
                    ImageIO.write(img, "png", p.toFile());
                    System.out.println("wrote " + p);
                }
            }
        }
    }
}
