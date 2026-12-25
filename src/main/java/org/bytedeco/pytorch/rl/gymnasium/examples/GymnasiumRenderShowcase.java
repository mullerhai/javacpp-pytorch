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
package org.bytedeco.pytorch.rl.gymnasium.examples;

import java.awt.image.BufferedImage;
import java.io.File;

import javax.imageio.ImageIO;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;

/**
 * Renders every ported Gymnasium environment to a PNG file.
 *
 * <p>Each frame is produced by the <b>Java</b> renderer, which draws the
 * <b>official Farama / Gymnasium PNG assets</b> bundled under
 * {@code org/bytedeco/pytorch/rl/gymnasium/assets}.  Nothing here shells out
 * to Python.</p>
 *
 * <p>Usage: {@code java ... GymnasiumRenderShowcase [output-dir]}</p>
 */
public final class GymnasiumRenderShowcase {

    /** The environments to render. */
    private static final String[] ENV_IDS = {
        "CartPole-v1",
        "MountainCar-v0",
        "MountainCarContinuous-v0",
        "Pendulum-v1",
        "Acrobot-v1",
        "FrozenLake-v1",
        "FrozenLake8x8-v1",
        "CliffWalking-v1",
        "Taxi-v4",
        "Blackjack-v1",
    };

    /** Whether the environment takes a discrete or a continuous action. */
    private static final boolean[] DISCRETE = {
        true, true, false, false, true, true, true, true, true, true,
    };

    /** How many frames to capture per environment. */
    private static final int FRAMES = 6;

    private GymnasiumRenderShowcase() {}

    public static void main(String[] args) throws Exception {
        File outDir = new File(args.length > 0 ? args[0] : "build/render-showcase");
        outDir.mkdirs();

        for (int i = 0; i < ENV_IDS.length; i++) {
            try {
                renderEnv(ENV_IDS[i], DISCRETE[i], outDir);
            } catch (Throwable t) {
                System.out.println("[SKIP] " + ENV_IDS[i] + ": " + t.getMessage());
            }
        }
        System.out.println("Done -> " + outDir.getAbsolutePath());
    }

    /**
     * Render one environment.
     *
     * <p>The environment is used through the raw {@link Env} interface so
     * that environments whose observation type differs (float arrays for the
     * continuous ones, {@code int} / {@code double[]} for the grid-world
     * ones) can all be driven by the same code.</p>
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void renderEnv(String envId, boolean discrete, File outDir) throws Exception {
        Env env = (Env) Gymnasium.make(envId, "rgb_array");
        env.reset(42, null);

        for (int f = 0; f < FRAMES; f++) {
            // Advance the environment a little so the scene is not static.
            Object action = chooseAction(env, discrete);
            Object stepResult = env.step(action);
            if (stepResult instanceof org.bytedeco.pytorch.rl.gymnasium.core.StepResult) {
                org.bytedeco.pytorch.rl.gymnasium.core.StepResult sr =
                        (org.bytedeco.pytorch.rl.gymnasium.core.StepResult) stepResult;
                if (sr.terminated() || sr.truncated()) {
                    env.reset(-1, null);
                }
            }

            Object frame = env.render();
            if (frame instanceof byte[]) {
                byte[] rgb = (byte[]) frame;
                int w, h;
                int[] declared = env.getRenderFrameSize();
                if (declared != null && declared.length == 2
                        && declared[0] > 0 && declared[1] > 0) {
                    // `getRenderFrameSize()` returns {width, height}.
                    w = declared[0];
                    h = declared[1];
                } else {
                    int[] shape = org.bytedeco.pytorch.rl.gymnasium.render.FrameShape
                            .resolve(rgb);
                    h = shape[0];
                    w = shape[1];
                }
                BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
                int o = 0;
                for (int y = 0; y < h; y++) {
                    for (int x = 0; x < w; x++) {
                        int rr = rgb[o++] & 0xFF;
                        int gg = rgb[o++] & 0xFF;
                        int bb = rgb[o++] & 0xFF;
                        img.setRGB(x, y, (rr << 16) | (gg << 8) | bb);
                    }
                }
                File png = new File(outDir, envId.replace("-", "_") + "_" + f + ".png");
                ImageIO.write(img, "PNG", png);
                System.out.println("[OK] " + envId + " frame " + png + " (" + w + "x" + h + ")");
            } else {
                System.out.println("[SKIP] " + envId + ": no rgb_array frame ("
                        + (frame == null ? "null" : frame.getClass().getSimpleName()) + ")");
                break;
            }
        }
        env.close();
    }

    private static Object chooseAction(Env env, boolean discrete) {
        Object space = env.getActionSpace();
        if (discrete) {
            int n = (space instanceof org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete)
                    ? ((org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete) space).getN() : 0;
            return n <= 0 ? Integer.valueOf(0) : Integer.valueOf(n - 1);
        }
        int n = (int) ((org.bytedeco.pytorch.rl.gymnasium.spaces.Box) space).getShape()[0];
        // The continuous environments take a `float[]` action.
        float[] action = new float[n];
        // A slow constant push keeps the scene moving.
        for (int k = 0; k < n; k++) {
            action[k] = (k % 2 == 0) ? 0.6f : -0.4f;
        }
        return action;
    }
}
