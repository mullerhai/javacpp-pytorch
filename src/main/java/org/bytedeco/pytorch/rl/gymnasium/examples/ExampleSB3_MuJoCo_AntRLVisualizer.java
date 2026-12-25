/*
 * Copyright (C) 2024-2025 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.rl.gymnasium.examples;

import java.nio.ByteBuffer;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

import org.bytedeco.mujoco.global.mujoco;
import org.bytedeco.mujoco.mjvCamera;
import org.bytedeco.mujoco.render.MuJoCoAwt;
import org.bytedeco.mujoco.render.MuJoCoHudOverlay;
import org.bytedeco.mujoco.render.MuJoCoRenderer;
import org.bytedeco.mujoco.render.MuJoCoWindowBlitter;

import org.lwjgl.glfw.GLFW;
import org.lwjgl.opengl.GL;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL30;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.adapters.GymnasiumAdapter;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.AntEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HopperEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HumanoidEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.InvertedPendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.MujocoEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.Walker2dEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.BaseCallback;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.ppo.PPO;
import org.bytedeco.pytorch.rl.stable_baselines3.utils.VecEnvFactory;

import static org.lwjgl.system.MemoryUtil.NULL;

/**
 * ★★ MuJoCo Reinforcement-Learning Live Visualizer ★★
 *
 * <p>A complete, runnable example that puts a <b>PPO agent</b> inside a
 * <b>MuJoCo</b> environment and shows the agent's behaviour <b>live, while it
 * is still learning</b>, in an on-screen window.</p>
 *
 * <h2>What it does</h2>
 *
 * <ol>
 *   <li>Builds a Gymnasium MuJoCo environment ({@link AntEnv} by default) —
 *       the physics runs through the JavaCPP MuJoCo preset, i.e. the very
 *       same native library Python uses;</li>
 *   <li>Opens a GLFW window <b>before</b> training starts;</li>
 *   <li>Trains a PPO policy on it (Stable-Baselines3 Java port) and renders
 *       every environment step through MuJoCo's own
 *       {@code mjv_updateScene} / {@code mjr_render} / {@code mjr_readPixels}
 *       pipeline;</li>
 *   <li>Draws a live HUD with the training step, the episode reward, the
 *       episode length and the mean episode reward so far — so you can
 *       literally watch the ant go from "falling over" to "walking".</li>
 * </ol>
 *
 * <h2>Usage</h2>
 *
 * <pre>
 *   java -XstartOnFirstThread -cp ... ExampleSB3_MuJoCo_AntRLVisualizer [env] [timesteps] [renderEvery]
 * </pre>
 *
 * <p>where {@code env} is one of {@code Ant}, {@code Hopper},
 * {@code Humanoid}, {@code Walker2d}, {@code InvertedPendulum}.</p>
 *
 * <p><b>Note:</b> GLFW requires the JVM to be started with
 * {@code -XstartOnFirstThread}.</p>
 */
public class ExampleSB3_MuJoCo_AntRLVisualizer {

    /** The environment to run. */
    private static String envName = "Ant";

    /** The total number of training timesteps. */
    private static long totalTimesteps = 100_000;

    /** The window width in pixels. */
    private static final int WINDOW_WIDTH = 1100;

    /** The window height in pixels. */
    private static final int WINDOW_HEIGHT = 800;

    /** The render resolution (the MuJoCo offscreen buffer size). */
    private static final int RENDER_WIDTH = 960;

    /** The render resolution (the MuJoCo offscreen buffer size). */
    private static final int RENDER_HEIGHT = 700;

    /** Render every N-th environment step (1 = every step). */
    private static int renderEvery = 1;

    public static void main(String[] args) {
        if (args.length > 0) {
            envName = args[0];
        }
        if (args.length > 1) {
            totalTimesteps = Long.parseLong(args[1]);
        }
        if (args.length > 2) {
            renderEvery = Math.max(1, Integer.parseInt(args[2]));
        }

        System.out.println("╔══════════════════════════════════════════════════════════╗");
        System.out.println("║   MuJoCo Reinforcement Learning Visualizer                ║");
        System.out.println("╚══════════════════════════════════════════════════════════╝");
        System.out.println("  environment : " + envName);
        System.out.println("  timesteps  : " + totalTimesteps);
        System.out.println("  renderEvery: " + renderEvery);
        System.out.println();

        try {
            // ── 1. build the environment ─────────────────────────────
            Env<double[], double[]> env = createEnv(envName);
            MujocoEnv mjEnv = (MujocoEnv) env;
            System.out.println("  model       : nq=" + mjEnv.getModel().nq()
                    + " nv=" + mjEnv.getModel().nv()
                    + " nu=" + mjEnv.getModel().nu()
                    + " nbody=" + mjEnv.getModel().nbody());
            System.out.println("  obs space  : " + env.getObservationSpace());
            System.out.println("  act space  : " + env.getActionSpace());
            System.out.println();

            // ── 2. open the window ───────────────────────────────────
            Viewer viewer = new Viewer(mjEnv, envName);
            viewer.open();

            // The recording adapter observes every environment step so the
            // HUD can show live reward / episode statistics.
            RecordingEnv recording = new RecordingEnv(
                    new GymnasiumAdapter<>(env), viewer);

            // ── 3. train PPO, rendering live ─────────────────────────
            PPO model = train(recording, viewer);

            // ── 4. keep the window open showing the trained policy ──
            viewer.showFinalPolicy(model, recording);

            viewer.close();
            env.close();
        } catch (Throwable t) {
            System.err.println("Error: " + t);
            t.printStackTrace();
        }
    }

    /**
     * Create the environment for the given name.
     *
     * @param name the environment name
     * @return the environment
     */
    private static Env<double[], double[]> createEnv(String name) {
        switch (name) {
            case "Ant":
                return new AntEnv(null, null);
            case "Hopper":
                return new HopperEnv(null, null);
            case "Humanoid":
                return new HumanoidEnv(null, null);
            case "Walker2d":
                return new Walker2dEnv(null, null);
            case "InvertedPendulum":
                return new InvertedPendulumEnv(null, null);
            default:
                throw new IllegalArgumentException("Unknown environment: " + name
                        + " (try Ant, Hopper, Humanoid, Walker2d, InvertedPendulum)");
        }
    }

    /**
     * Train a PPO policy on the environment while the viewer renders live.
     *
     * @param env    the recording environment
     * @param viewer the live viewer
     * @return the trained model
     */
    private static PPO train(RecordingEnv env, Viewer viewer) {
        System.out.println("─── Training PPO (the window shows the agent live) ───");

        VecEnv vecEnv = VecEnvFactory.fromTensorEnv(env);

        PPO model = new PPO(
                "MlpPolicy", vecEnv,
                3e-4f,   // learning rate
                1024,    // n_steps
                64,      // batch size
                10,      // n_epochs
                0.99f,   // gamma
                0.95f,   // gae lambda
                0.2f,    // clip range
                null,    // clip range vf
                true,    // normalize advantage
                0.0f,    // ent_coef
                0.5f,    // vf_coef
                0.5f,    // max_grad_norm
                null,    // target kl
                42,      // seed
                new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.DeviceType.CPU),
                1        // verbose
        );

        // The callback lets the trainer stop early if the user closes the
        // window, and keeps the HUD's step counter in sync.
        BaseCallback cb = new BaseCallback() {
            @Override
            public void onTrainingStart(Map<String, Object> locals, Map<String, Object> globals) {
                viewer.onTrainingStart();
            }

            @Override
            public boolean onStep() {
                return !viewer.isClosed();
            }
        };

        long start = System.currentTimeMillis();
        model.learn(totalTimesteps, cb, 10, true);
        long elapsed = System.currentTimeMillis() - start;

        System.out.printf("  trained in %.1f s%n", elapsed / 1000.0);
        System.out.println();

        return model;
    }

    /**
     * A thin {@link Env} wrapper that reports every step to the viewer, so
     * the HUD can show the live reward and the episode statistics.
     */
    static class RecordingEnv implements Env<Tensor, Tensor> {

        private final Env<Tensor, Tensor> inner;
        private final Viewer viewer;

        RecordingEnv(Env<Tensor, Tensor> inner, Viewer viewer) {
            this.inner = inner;
            this.viewer = viewer;
        }

        @Override
        public StepResult<Tensor> step(Tensor action) {
            StepResult<Tensor> r = inner.step(action);
            viewer.onStep(r.reward(), r.terminated(), r.truncated());
            return r;
        }

        @Override
        public ObsResult<Tensor> reset(int seed, Options options) {
            ObsResult<Tensor> r = inner.reset(seed, options);
            viewer.onReset();
            return r;
        }

        @Override
        public org.bytedeco.pytorch.rl.gymnasium.spaces.Space<Tensor> getObservationSpace() {
            return inner.getObservationSpace();
        }

        @Override
        public org.bytedeco.pytorch.rl.gymnasium.spaces.Space<Tensor> getActionSpace() {
            return inner.getActionSpace();
        }

        @Override
        public void close() {
            inner.close();
        }
    }

    /**
     * The interactive MuJoCo window: renders the environment and overlays a
     * live HUD with the training statistics.
     */
    static class Viewer {

        private final MujocoEnv env;
        private final String envName;
        private MuJoCoRenderer renderer;
        private long window = NULL;

        /** The HUD, drawn with Java2D (the Filament back-end has no mjr_overlay). */
        private final MuJoCoHudOverlay hud = new MuJoCoHudOverlay();

        /** The framebuffer size in pixels — it differs from the window size on Retina. */
        private int framebufferWidth = RENDER_WIDTH;
        private int framebufferHeight = RENDER_HEIGHT;

        // ── HUD state ────────────────────────────────────────────────
        private long globalStep = 0;
        private int episode = 0;
        private int episodeStep = 0;
        private double episodeReward = 0.0;
        private double lastReward = 0.0;
        private double meanReward = 0.0;
        private int finishedEpisodes = 0;
        private boolean closed = false;
        private boolean training = true;
        private long lastRenderMs = 0;
        private final long renderIntervalMs;

        Viewer(MujocoEnv env, String envName) {
            this.env = env;
            this.envName = envName;
            // Cap the visual refresh at ~30 fps so the rendering never
            // dominates the rollout collection.
            this.renderIntervalMs = 1000L / 30L;
        }

        /** Open the GLFW window and create the MuJoCo offscreen renderer. */
        void open() {
            // ★ Warm up Java2D BEFORE GLFW is initialised. ★
            //
            // GLFW's event loop on macOS shares the process' main run loop
            // with AppKit, which AWT also drives.  When AWT initialises
            // *after* GLFW, AppKit takes the run loop over and GLFW's
            // glfwPollEvents never returns again — the window is drawn once
            // and then freezes.  Initialising AWT first makes it hand the
            // run loop over to GLFW instead.
            MuJoCoAwt.warmUp();

            // GLFW must run on the process' first thread.
            if (!GLFW.glfwInit()) {
                throw new IllegalStateException("GLFW could not be initialised");
            }
            try {
                GLFW.glfwDefaultWindowHints();
                GLFW.glfwWindowHint(GLFW.GLFW_VISIBLE, GLFW.GLFW_FALSE);
                GLFW.glfwWindowHint(GLFW.GLFW_RESIZABLE, GLFW.GLFW_TRUE);
                GLFW.glfwWindowHint(GLFW.GLFW_DOUBLEBUFFER, GLFW.GLFW_TRUE);
                GLFW.glfwWindowHint(GLFW.GLFW_SAMPLES, 4);
                // ★ Compatibility profile (not core) — MuJoCo reads the legacy
                //   GL_EXTENSIONS string to check for GL_ARB_framebuffer_object,
                //   and the core profile returns NULL for it on macOS.
                window = GLFW.glfwCreateWindow(
                        WINDOW_WIDTH, WINDOW_HEIGHT, "MuJoCo RL — " + envName, NULL, NULL);
                if (window == NULL) {
                    throw new IllegalStateException("GLFW could not create a window");
                }
                GLFW.glfwMakeContextCurrent(window);
                GLFW.glfwSwapInterval(1);
                GL.createCapabilities();

                renderer = MuJoCoRenderer.create(
                        RENDER_WIDTH, RENDER_HEIGHT, env.getModel(), env.getSimulation());

                // ★ Render at the FRAMEBUFFER size, not at the window size. ★
                // On a Retina display the framebuffer is twice the window size
                // in points; rendering at the point size would put the whole
                // picture into the bottom-left corner of the window.
                int[] fbW = new int[1];
                int[] fbH = new int[1];
                GLFW.glfwGetFramebufferSize(window, fbW, fbH);
                framebufferWidth = fbW[0] > 0 ? fbW[0] : RENDER_WIDTH;
                framebufferHeight = fbH[0] > 0 ? fbH[0] : RENDER_HEIGHT;
                renderer.resize(framebufferWidth, framebufferHeight);

                // ★ Apply the environment's default_camera_config (Ant: distance 4.0)
                mjvCamera cam = renderer.camera();
                cam.type(mujoco.mjCAMERA_FREE);
                cam.distance(AntEnv.DEFAULT_CAMERA_DISTANCE);
                cam.azimuth(90.0);
                cam.elevation(-45.0);

                GLFW.glfwSetKeyCallback(window, (w, key, sc, action, mods) -> {
                    if (action == GLFW.GLFW_PRESS && key == GLFW.GLFW_KEY_ESCAPE) {
                        GLFW.glfwSetWindowShouldClose(w, true);
                    }
                });

                GLFW.glfwShowWindow(window);
                GLFW.glfwFocusWindow(window);

                System.out.println("  Controls: ESC = quit");
                System.out.println("  The ant you see IS the policy being trained —");
                System.out.println("  watch it learn to walk (the reward goes up).");
                System.out.println();
            } catch (Throwable t) {
                GLFW.glfwTerminate();
                throw t;
            }
        }

        /** Called once at the start of the training. */
        void onTrainingStart() {
            episode = 0;
            episodeStep = 0;
            episodeReward = 0.0;
            training = true;
        }

        /** Called after every environment step. */
        void onStep(double reward, boolean terminated, boolean truncated) {
            globalStep++;
            episodeStep++;
            lastReward = reward;
            episodeReward += reward;

            if (terminated || truncated) {
                finishedEpisodes++;
                meanReward = (meanReward * (finishedEpisodes - 1) + episodeReward)
                        / finishedEpisodes;
                System.out.printf(Locale.US,
                        "  episode %-4d steps=%-5d reward=%9.2f   mean=%9.2f%n",
                        episode, episodeStep, episodeReward, meanReward);
                episode++;
                episodeStep = 0;
                episodeReward = 0.0;
            }

            render();
        }

        /** Called after every environment reset. */
        void onReset() {
            episodeStep = 0;
            episodeReward = 0.0;
        }

        /** Whether the user has closed the window. */
        boolean isClosed() {
            if (closed) {
                return true;
            }
            GLFW.glfwPollEvents();
            closed = GLFW.glfwWindowShouldClose(window);
            return closed;
        }

        /** Render one frame: the MuJoCo scene plus the live HUD. */
        private void render() {
            if (window == NULL || renderer == null) {
                return;
            }
            // ★ Throttle: a full mjr_render + mjr_readPixels of a 960×700
            //   buffer costs several milliseconds, so rendering every single
            //   training step would slow the rollout down by an order of
            //   magnitude.  Cap the visual refresh at ~30 fps.
            long now = System.currentTimeMillis();
            if (now - lastRenderMs < renderIntervalMs) {
                return;
            }

            GLFW.glfwPollEvents();
            if (GLFW.glfwWindowShouldClose(window)) {
                closed = true;
                return;
            }

            int[] fbW = new int[1];
            int[] fbH = new int[1];
            GLFW.glfwGetFramebufferSize(window, fbW, fbH);
            if (fbW[0] > 0 && fbH[0] > 0
                    && (fbW[0] != framebufferWidth || fbH[0] != framebufferHeight)) {
                framebufferWidth = fbW[0];
                framebufferHeight = fbH[0];
                renderer.resize(fbW[0], fbH[0]);
            }

            // ★ Bind the WINDOW framebuffer — MuJoCo's offscreen FBO may still
            //   be bound from the previous frame.
            GL30.glBindFramebuffer(GL30.GL_FRAMEBUFFER, 0);
            GL11.glViewport(0, 0, fbW[0], fbH[0]);
            GL11.glClearColor(0.10f, 0.12f, 0.16f, 1.0f);
            GL11.glClear(GL11.GL_COLOR_BUFFER_BIT | GL11.GL_DEPTH_BUFFER_BIT);

            // ---- the HUD ------------------------------------------------
            String line1 = String.format(Locale.US,
                    "Step %d   Episode %d%n"
                    + "Episode reward : %9.2f%n"
                    + "Last reward    : %9.4f%n"
                    + "Mean reward    : %9.2f   (%d episodes)%n"
                    + "Environment    : %s",
                    globalStep, episode, episodeReward, lastReward,
                    meanReward, finishedEpisodes, envName);
            String line2 = String.format(Locale.US,
                    "%s%n"
                    + "PPO policy (MlpPolicy)%n"
                    + "Physics: MuJoCo 4.1.0 via JavaCPP%n"
                    + "Rendering: mjv_updateScene / mjr_render%n"
                    + "[ESC] quit",
                    training ? "*** TRAINING ***" : "--- FINAL POLICY ---");

            // ★ Render the scene off-screen and read the pixels back. ★
            // The HUD is composited with Java2D rather than with MuJoCo's
            // own mjr_overlay, because the Filament back-end has no
            // overlay support at all (the call only logs a warning).
            byte[] pixels = renderer.renderRaw();
            pixels = hud.composite(pixels, renderer.width(), renderer.height(),
                    line1, line2);

            // ---- blit into the window -----------------------------------
            // ★ The call must be glDrawPixels(width, height, GL_RGB,
            //   GL_UNSIGNED_BYTE, buf). ★  OpenGL's glDrawPixels has NO x/y
            //   origin argument, so glDrawPixels(0, 0, w, h, buf) passed
            //   the width as the pixel *format* and the height as the pixel
            //   *type*.  OpenGL rejected it with GL_INVALID_ENUM and drew
            //   nothing at all — the window showed only the clear colour.
            MuJoCoWindowBlitter.blit(pixels, renderer.width(), renderer.height());

            GLFW.glfwSwapBuffers(window);
            lastRenderMs = System.currentTimeMillis();
        }

        /** Run the trained policy in the window until the user closes it. */
        void showFinalPolicy(PPO model, RecordingEnv env) {
            training = false;
            System.out.println("─── Trained policy (the window now shows the learned behaviour) ───");

            VecEnv vecEnv = VecEnvFactory.fromTensorEnv(env);
            Tensor obs = vecEnv.reset()[0];

            while (!isClosed()) {
                org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction pred =
                        model.predict(obs, true);
                StepResult<Tensor> r = vecEnv.step(new Tensor[]{pred.action()})[0];
                obs = r.observation();
                if (r.terminated() || r.truncated()) {
                    obs = vecEnv.reset()[0];
                }
            }
        }

        /** Close the window and the renderer. */
        void close() {
            if (renderer != null) {
                renderer.close();
                renderer = null;
            }
            if (window != NULL) {
                GLFW.glfwDestroyWindow(window);
                window = NULL;
            }
            GLFW.glfwTerminate();
        }
    }
}
