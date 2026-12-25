package org.bytedeco.pytorch.rl.gymnasium.examples;

import java.awt.Dimension;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;

/**
 * Prints the real on-screen size of the live gallery window for every
 * environment.
 *
 * <p>★ Why this exists ★ — the symptom "the window only shows a title
 * bar" is a <i>layout</i> bug, not a timing bug.  A {@code JPanel} has no
 * intrinsic size, so a frame packed around it collapses to the height of
 * its title bar.  This test measures the frame that the window server
 * actually gave us, so the regression cannot come back unnoticed.</p>
 */
public final class LiveGallerySizeCheck {

    /** The environments to measure. */
    private static final String[] ENVS = {
            "CartPole-v1", "Acrobot-v1", "Taxi-v4", "FrozenLake-v1",
            "InvertedPendulum-v4", "Ant-v4", "Humanoid-v4",
    };

    private LiveGallerySizeCheck() {
    }

    /**
     * Run the measurement.
     *
     * @param args ignored
     * @throws Exception if an environment cannot be created
     */
    public static void main(String[] args) throws Exception {
        int bad = 0;
        for (String envId : ENVS) {
            Env<?, ?> env = Gymnasium.make(envId, "rgb_array");
            LiveGalleryWindow.Backend window = null;
            try {
                env.reset(0, null);
                Env<?, ?> base = env instanceof org.bytedeco.pytorch.rl.gymnasium.core.Wrapper
                        ? env.unwrapped() : env;
                window = GymnasiumGallery.isMujoco(base)
                        ? new LiveGalleryWindow.Mujoco(base)
                        : new LiveGalleryWindow.Pygame(env);
                window.open(envId);
                window.draw(1, 0, 0.0);

                Dimension size = window.windowSize();
                boolean ok = size != null && size.width >= 300 && size.height >= 200;
                if (!ok) {
                    bad++;
                }
                System.out.printf("%-8s %-24s window=%s%n",
                        ok ? "[OK]" : "[BAD]", envId, size);
            } finally {
                if (window != null) {
                    window.close();
                }
                env.close();
            }
        }
        System.out.println();
        System.out.println(bad == 0
                ? "=== all windows have a usable size ==="
                : "=== " + bad + " windows are too small ===");
        if (bad > 0) {
            System.exit(1);
        }
    }
}
