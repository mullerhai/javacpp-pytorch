package org.bytedeco.pytorch.rl.gymnasium.examples;

import java.awt.image.BufferedImage;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Verifies that the live gallery window really repaints with changing
 * pixels — i.e. that the animation is genuinely visible and not a frozen
 * picture.
 *
 * <p>★ The check ★ — for each environment the test</p>
 *
 * <ol>
 *   <li>opens the live back-end,</li>
 *   <li>draws a number of frames,</li>
 *   <li>reads the pixels back off the Swing canvas by painting it into an
 *       off-screen image, and</li>
 *   <li>compares consecutive frames.</li>
 * </ol>
 *
 * <p>If the canvas never repaints, or if the simulation is frozen, the
 * frames are pixel-identical and the test fails.</p>
 */
public final class LiveGalleryCheck {

    /** The environments to check. */
    private static final String[] ENVS = {
            "CartPole-v1",
            "Acrobot-v1",
            "Taxi-v4",
            "MountainCar-v0",
            "FrozenLake-v1",
            "InvertedPendulum-v4",
            "Ant-v4",
            "HalfCheetah-v4",
            "Humanoid-v4",
            "Walker2d-v4",
    };

    /** How many frames to draw per environment. */
    private static final int FRAMES = 20;

    private LiveGalleryCheck() {
    }

    /**
     * Run the check.
     *
     * @param args ignored
     * @throws Exception if the check fails
     */
    public static void main(String[] args) throws Exception {
        int pass = 0;
        int fail = 0;
        for (String envId : ENVS) {
            try {
                String verdict = check(envId);
                System.out.println("[OK]   " + envId + " — " + verdict);
                pass++;
            } catch (Throwable t) {
                System.out.println("[FAIL] " + envId + " — " + t);
                fail++;
            }
        }
        System.out.println();
        System.out.println("=== " + pass + " animated, " + fail + " failed ===");
        if (fail > 0) {
            System.exit(1);
        }
    }

    /**
     * Check a single environment.
     *
     * @param envId the environment id
     * @return a human readable verdict
     * @throws Exception if the environment cannot be created
     */
    private static String check(String envId) throws Exception {
        Env<?, ?> env = Gymnasium.make(envId, "rgb_array");
        LiveGalleryWindow.Backend window = null;
        try {
            env.reset(0, null);
            Env<?, ?> base = env instanceof org.bytedeco.pytorch.rl.gymnasium.core.Wrapper
                    ? env.unwrapped() : env;

            LiveGalleryWindow.Backend backend;
            if (GymnasiumGallery.isMujoco(base)) {
                backend = new LiveGalleryWindow.Mujoco(base);
            } else {
                backend = new LiveGalleryWindow.Pygame(env);
            }
            window = backend;
            window.open(envId);

            // ★ The window must be big enough to show the scene. ★
            //
            // A window that is only as tall as its title bar looks like
            // "the animation flashed by" — the user sees a header and
            // nothing else.  Assert the real on-screen size.
            java.awt.Dimension size = window.windowSize();
            if (size == null || size.width < 100 || size.height < 100) {
                throw new IllegalStateException(
                        "the window is too small to show anything: " + size);
            }

            BufferedImage prev = null;
            int changed = 0;
            for (int f = 0; f < FRAMES; f++) {
                StepResult<?> r = GymnasiumGallery.step(env);
                if (r != null && (r.terminated() || r.truncated())) {
                    env.reset(-1, null);
                }
                window.draw(f, 0, 0.0);

                BufferedImage shot = window.grab();
                if (shot == null) {
                    throw new IllegalStateException("the window has no canvas");
                }
                if (prev != null && !identical(prev, shot)) {
                    changed++;
                }
                prev = shot;
            }
            if (changed == 0) {
                throw new IllegalStateException(
                        "the canvas never changed — the window is frozen");
            }
            return changed + "/" + FRAMES + " frames differ (animation is live)";
        } finally {
            if (window != null) {
                window.close();
            }
            env.close();
        }
    }

    /**
     * Compare two images.
     *
     * @param a the first image
     * @param b the second image
     * @return {@code true} if they are pixel-identical
     */
    private static boolean identical(BufferedImage a, BufferedImage b) {
        if (a.getWidth() != b.getWidth() || a.getHeight() != b.getHeight()) {
            return false;
        }
        for (int y = 0; y < a.getHeight(); y++) {
            for (int x = 0; x < a.getWidth(); x++) {
                if (a.getRGB(x, y) != b.getRGB(x, y)) {
                    return false;
                }
            }
        }
        return true;
    }
}
