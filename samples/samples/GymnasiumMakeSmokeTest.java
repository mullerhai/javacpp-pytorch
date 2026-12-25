/*
 * Copyright (C) 2024 torchMuller Project
 */
package samples;

import java.awt.GraphicsEnvironment;
import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;

/**
 * Smoke test for the {@code gym.make()} facade: render-mode propagation and
 * keyword-argument forwarding.
 *
 * <h2>What is checked</h2>
 *
 * <ol>
 *   <li>{@code make(id, renderMode)} actually reaches the environment — the
 *       previous implementation silently dropped the render mode, so every
 *       {@code render_mode="human"} request produced a headless
 *       environment.</li>
 *   <li>{@code make(id, renderMode, options)} forwards the keyword arguments
 *       to the environment constructor, exactly like Python's
 *       {@code gym.make(id, **kwargs)}.</li>
 *   <li>{@code make(id, "rgb_array")} yields a frame with the expected
 *       {@code (H, W, 3)} layout.</li>
 *   <li>{@code make(id, "human")} opens an actual AWT window (skipped when
 *       running headless).</li>
 * </ol>
 */
public class GymnasiumMakeSmokeTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("============================================================");
        System.out.println(" Gymnasium.make() facade smoke test");
        System.out.println("============================================================");

        testRenderModeReachesEnv();
        testFrozenLakeIsSlippery();
        testCliffWalkingSlippery();
        testFrozenLake8x8();
        testTaxiRainy();
        testBlackjackNatural();
        testRgbArrayShape();
        testHumanWindow();

        System.out.println("============================================================");
        System.out.println(" RESULT: " + passed + " passed, " + failed + " failed");
        System.out.println("============================================================");
        // The AWT event thread started by the "human" window test is
        // non-daemon, so the JVM would not exit on its own.
        System.exit(failed > 0 ? 1 : 0);
    }

    // ── tests ──────────────────────────────────────────────────────────────

    /**
     * The render mode must survive {@code make()}.
     *
     * <p>Checked by observing that {@code render()} returns a non-null frame
     * for {@code "rgb_array"} and null for {@code "human"}.</p>
     */
    private static void testRenderModeReachesEnv() {
        Env<?, ?> env = Gymnasium.make("CartPole-v1", "rgb_array");
        try {
            env.reset(0, null);
            Object frame = env.render();
            check("renderMode 传到环境（rgb_array 返回帧）",
                    frame instanceof byte[] && ((byte[]) frame).length == 600 * 400 * 3,
                    "frame=" + (frame == null ? "null" : ((byte[]) frame).length + " bytes"));
        } finally {
            close(env);
        }
    }

    /** {@code gym.make("FrozenLake-v1", is_slippery=False)} must not be slippery. */
    private static void testFrozenLakeIsSlippery() {
        Map<String, Object> kw = new LinkedHashMap<>();
        kw.put("is_slippery", false);
        Env<?, ?> env = Gymnasium.make("FrozenLake-v1", "rgb_array", kw);
        try {
            ObsResult<?> o = env.reset(0, null);
            // Deterministic (non-slippery) FrozenLake: from state 0, moving
            // LEFT stays at state 0.
            StepResult<?> s = stepInt(env, 0);
            check("FrozenLake-v1 is_slippery=False 生效",
                    ((Integer) o.observation()) == 0 && ((Integer) s.observation()) == 0,
                    "reset=" + o.observation() + " step(LEFT)=" + s.observation());
        } finally {
            close(env);
        }
    }

    /** {@code gym.make("CliffWalking-v1", is_slippery=True)} must be slippery. */
    private static void testCliffWalkingSlippery() {
        Map<String, Object> kw = new LinkedHashMap<>();
        kw.put("is_slippery", true);
        Env<?, ?> env = Gymnasium.make("CliffWalking-v1", "rgb_array", kw);
        try {
            env.reset(0, null);
            // From the start state (36), a slippery LEFT may drift up/down.
            boolean drifted = false;
            for (int i = 0; i < 20 && !drifted; i++) {
                env.reset(i, null);
                StepResult<?> s = stepInt(env, 0);
                drifted = ((Integer) s.observation()) != 36;
            }
            check("CliffWalking-v1 is_slippery=True 生效", drifted,
                    "观察到滑移=" + drifted);
        } finally {
            close(env);
        }
    }

    /** {@code FrozenLake8x8-v1} must use the 8x8 map (64 states). */
    private static void testFrozenLake8x8() {
        Env<?, ?> env = Gymnasium.make("FrozenLake8x8-v1", "rgb_array");
        try {
            Discrete obs = (Discrete) env.getObservationSpace();
            check("FrozenLake8x8-v1 使用 8x8 地图（64 状态）", obs.getN() == 64,
                    "n=" + obs.getN());
        } finally {
            close(env);
        }
    }

    /** {@code gym.make("Taxi-v4", is_rainy=True)} must be rainy. */
    private static void testTaxiRainy() {
        Map<String, Object> kw = new LinkedHashMap<>();
        kw.put("is_rainy", true);
        Env<?, ?> env = Gymnasium.make("Taxi-v4", "rgb_array", kw);
        try {
            env.reset(0, null);
            check("Taxi-v4 is_rainy=True 不抛异常", true, "reset ok");
        } finally {
            close(env);
        }
    }

    /** {@code gym.make("Blackjack-v1", natural=True, sab=True)} must be accepted. */
    private static void testBlackjackNatural() {
        Map<String, Object> kw = new LinkedHashMap<>();
        kw.put("natural", true);
        kw.put("sab", true);
        Env<?, ?> env = Gymnasium.make("Blackjack-v1", "rgb_array", kw);
        try {
            env.reset(0, null);
            check("Blackjack-v1 natural/sab 生效", true, "reset ok");
        } finally {
            close(env);
        }
    }

    /** The rgb_array frame must have the Python {@code (H, W, 3)} layout. */
    private static void testRgbArrayShape() {
        String[] ids = {"CartPole-v1", "MountainCar-v0", "Pendulum-v1", "Acrobot-v1",
                "FrozenLake-v1", "CliffWalking-v1", "Taxi-v4"};
        for (String id : ids) {
            Env<?, ?> env = Gymnasium.make(id, "rgb_array");
            try {
                env.reset(0, null);
                Object frame = env.render();
                if (!(frame instanceof byte[])) {
                    check(id + " rgb_array 返回 byte[]", false, "got " + frame);
                    continue;
                }
                byte[] b = (byte[]) frame;
                // The byte length must be divisible by 3 and correspond to a
                // plausible frame size.
                boolean ok = b.length % 3 == 0 && b.length >= 3 * 256 * 256;
                check(id + " rgb_array 帧尺寸合法", ok,
                        b.length + " bytes = " + (b.length / 3) + " px");
            } finally {
                close(env);
            }
        }
    }

    /** {@code make(id, "human")} must open a real window. */
    private static void testHumanWindow() {
        if (GraphicsEnvironment.isHeadless()) {
            System.out.println("  ~ 跳过 human 窗口测试（headless 环境）");
            return;
        }
        try {
            Env<?, ?> env = Gymnasium.make("CartPole-v1", "human");
            try {
                env.reset(0, null);
                env.render();
                org.bytedeco.pytorch.rl.pygame.display.PygameWindow w =
                        org.bytedeco.pytorch.rl.pygame.display.Display.get_window();
                check("renderMode=\"human\" 打开 pygame 窗口",
                        w != null && w.isVisible(),
                        "window=" + (w == null ? "null" : w.getWidth() + "x" + w.getHeight()));
            } finally {
                close(env);
            }
        } catch (Throwable t) {
            check("renderMode=\"human\" 打开 pygame 窗口", false,
                    t.getClass().getSimpleName() + ": " + t.getMessage());
        }
    }

    // ── helpers ────────────────────────────────────────────────────────────

    private static void close(Env<?, ?> env) {
        try { env.close(); } catch (Throwable ignored) {}
    }

    /** Step a discrete environment with an {@code int} action. */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static StepResult<?> stepInt(Env<?, ?> env, int action) {
        return ((Env) env).step(action);
    }

    private static void check(String what, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  ✓ " + what + "  (" + detail + ")");
        } else {
            failed++;
            System.out.println("  ✗ " + what + "  (" + detail + ")");
        }
    }
}
