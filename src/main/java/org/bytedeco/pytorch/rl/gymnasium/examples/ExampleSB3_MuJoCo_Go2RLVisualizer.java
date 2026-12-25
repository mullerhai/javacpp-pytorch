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
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.UnitreeGo2Env;
import org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks.BaseCallback;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.ppo.PPO;
import org.bytedeco.pytorch.rl.stable_baselines3.utils.VecEnvFactory;

import static org.lwjgl.system.MemoryUtil.NULL;

/**
 * ★★ Unitree Go2 quadruped — RL live training visualizer ★★
 *
 * <p>Trains a PPO policy on the <b>Unitree Go2 robot dog</b> (the 12-DOF
 * quadruped from the MuJoCo Menagerie) and shows it <b>live</b> in an
 * on-screen window while it learns.</p>
 *
 * <h2>What you see</h2>
 *
 * <p>The robot dog starts by collapsing (a random policy cannot walk), and
 * over the training run it learns to walk forward — you can follow the
 * reward curve in the HUD and the gait in the window.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>
 *   java -XstartOnFirstThread -cp ... ExampleSB3_MuJoCo_Go2RLVisualizer [timesteps]
 * </pre>
 *
 * <p><b>Note:</b> GLFW requires the JVM to be started with
 * {@code -XstartOnFirstThread}.</p>
 */
public class ExampleSB3_MuJoCo_Go2RLVisualizer {

    /** The total number of training timesteps. */
    private static long totalTimesteps = 300_000;

    /** The window width in points. */
    private static final int WINDOW_WIDTH = 1100;

    /** The window height in points. */
    private static final int WINDOW_HEIGHT = 800;

    public static void main(String[] args) {
        if (args.length > 0) {
            totalTimesteps = Long.parseLong(args[0]);
        }

        System.out.println("╔══════════════════════════════════════════════════════════╗");
        System.out.println("║   Unitree Go2 Robot Dog — RL Live Visualizer             ║");
        System.out.println("╚══════════════════════════════════════════════════════════╝");
        System.out.println("  environment : UnitreeGo2");
        System.out.println("  timesteps  : " + totalTimesteps);
        System.out.println();

        try {
            // ── 1. build the environment ─────────────────────────────
            UnitreeGo2Env env = new UnitreeGo2Env(null, null);
            System.out.println("  model       : nq=" + env.getModel().nq()
                    + " nv=" + env.getModel().nv()
                    + " nu=" + env.getModel().nu()
                    + " nbody=" + env.getModel().nbody()
                    + " ngeom=" + env.getModel().ngeom());
            System.out.println("  obs space  : " + env.getObservationSpace());
            System.out.println("  act space  : " + env.getActionSpace());
            System.out.println();

            // ── 2. open the window ───────────────────────────────────
            Viewer viewer = new Viewer(env);
            viewer.open();

            RecordingEnv recording = new RecordingEnv(new GymnasiumAdapter<>(env), viewer);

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
     * Train a PPO policy on the Go2 while the viewer renders live.
     *
     * @param env    the recording environment
     * @param viewer the live viewer
     * @return the trained model
     */
    private static PPO train(RecordingEnv env, Viewer viewer) {
        System.out.println("─── Training PPO (the window shows the robot dog live) ───");

        VecEnv vecEnv = VecEnvFactory.fromTensorEnv(env);

        PPO model = new PPO(
                "MlpPolicy", vecEnv,
                3e-4f,   // learning rate
                2048,    // n_steps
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

        // ★ Persist the trained policy. ★
        // Without this the whole run is lost when the process ends.
        String checkpoint = System.getProperty("go2.checkpoint",
                "output/go2_ppo_checkpoint");
        try {
            model.save(checkpoint);
        } catch (Throwable t) {
            System.err.println("could not save the checkpoint: " + t.getMessage());
        }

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
     * The interactive MuJoCo window: renders the robot dog and overlays a
     * live HUD with the training statistics.
     */
    static class Viewer {

        private final UnitreeGo2Env env;
        private MuJoCoRenderer renderer;
        private long window = NULL;

        /** The HUD, drawn with Java2D (the Filament back-end has no mjr_overlay). */
        private final MuJoCoHudOverlay hud = new MuJoCoHudOverlay();

        /** The framebuffer size in pixels — it differs from the window size on Retina. */
        private int framebufferWidth = WINDOW_WIDTH;
        private int framebufferHeight = WINDOW_HEIGHT;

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

        Viewer(UnitreeGo2Env env) {
            this.env = env;
            // Cap the visual refresh at ~30 fps so the rendering never
            // dominates the rollout collection.
            this.renderIntervalMs = 1000L / 30L;
        }

        /** Open the GLFW window and create the MuJoCo offscreen renderer. */
        void open() {
            // ★ Warm up Java2D BEFORE GLFW is initialised. ★
            //
            // GLFW's event loop on macOS shares the process's main run loop
            // with AppKit, which AWT also drives.  When AWT initialises
            // *after* GLFW, AppKit takes the run loop over and GLFW's
            // glfwPollEvents never returns again — the window is drawn once
            // and then freezes, no key responds and it cannot be resized.
            // Initialising AWT first makes it hand the run loop over to
            // GLFW instead.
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
                        WINDOW_WIDTH, WINDOW_HEIGHT, "Unitree Go2 — MuJoCo RL", NULL, NULL);
                if (window == NULL) {
                    throw new IllegalStateException("GLFW could not create a window");
                }
                GLFW.glfwMakeContextCurrent(window);
                GLFW.glfwSwapInterval(1);
                GL.createCapabilities();

                // ★ Render at the FRAMEBUFFER size, not at the window size. ★
                // On a Retina display the framebuffer is twice the window size
                // in points.  Rendering at the point size and then blitting
                // would put the whole picture into the bottom-left corner of
                // the window, leaving most of it the clear colour.
                int[] fbW = new int[1];
                int[] fbH = new int[1];
                GLFW.glfwGetFramebufferSize(window, fbW, fbH);
                framebufferWidth = fbW[0] > 0 ? fbW[0] : WINDOW_WIDTH;
                framebufferHeight = fbH[0] > 0 ? fbH[0] : WINDOW_HEIGHT;

                renderer = MuJoCoRenderer.create(
                        framebufferWidth, framebufferHeight,
                        env.getModel(), env.getSimulation());

                // ★ Apply the environment's default_camera_config
                mjvCamera cam = renderer.camera();
                cam.type(mujoco.mjCAMERA_FREE);
                cam.distance(UnitreeGo2Env.DEFAULT_CAMERA_DISTANCE);
                cam.lookat().put(UnitreeGo2Env.DEFAULT_CAMERA_LOOKAT, 0, 3);
                cam.azimuth(135.0);
                cam.elevation(UnitreeGo2Env.DEFAULT_CAMERA_ELEVATION);

                // ★ Resize the offscreen buffer when the window changes. ★
                // Without this the scene keeps being rendered into the old,
                // smaller framebuffer and the picture does not grow.
                GLFW.glfwSetFramebufferSizeCallback(window, (w, width, height) -> {
                    if (width > 0 && height > 0) {
                        framebufferWidth = width;
                        framebufferHeight = height;
                        if (renderer != null) {
                            renderer.resize(width, height);
                        }
                    }
                });

                GLFW.glfwSetKeyCallback(window, (w, key, sc, action, mods) -> {
                    if (action == GLFW.GLFW_PRESS && key == GLFW.GLFW_KEY_ESCAPE) {
                        GLFW.glfwSetWindowShouldClose(w, true);
                    }
                });

                GLFW.glfwShowWindow(window);
                GLFW.glfwFocusWindow(window);

                System.out.println("  Controls: ESC = quit");
                System.out.println("  The robot dog you see IS the policy being trained —");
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
            //   be bound from the previous frame.  Only the classic OpenGL
            //   back-end has one; the Filament back-end never binds an
            //   OpenGL FBO, and calling glBindFramebuffer without a current
            //   OpenGL context aborts the JVM on macOS.
            if (renderer.usesOpenGLFramebuffer()) {
                GL30.glBindFramebuffer(GL30.GL_FRAMEBUFFER, 0);
            }
            GL11.glViewport(0, 0, fbW[0], fbH[0]);
            GL11.glClearColor(0.10f, 0.12f, 0.16f, 1.0f);
            GL11.glClear(GL11.GL_COLOR_BUFFER_BIT | GL11.GL_DEPTH_BUFFER_BIT);

            // ---- the HUD ------------------------------------------------
            String line1 = String.format(Locale.US,
                    "Step %d   Episode %d%n"
                    + "Episode reward : %9.2f%n"
                    + "Last reward    : %9.4f%n"
                    + "Mean reward    : %9.2f   (%d episodes)%n"
                    + "Robot          : Unitree Go2 (12 DoF)",
                    globalStep, episode, episodeReward, lastReward,
                    meanReward, finishedEpisodes);
            String line2 = String.format(Locale.US,
                    "%s%n"
                    + "PPO policy (MlpPolicy)%n"
                    + "Physics: MuJoCo 4.1.0 via JavaCPP%n"
                    + "Model: MuJoCo Menagerie unitree_go2%n"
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
            //   origin argument, so the old glDrawPixels(0, 0, w, h, buf)
            //   passed the width as the pixel *format* and the height as the
            //   pixel *type*.  OpenGL rejected it with GL_INVALID_ENUM and
            //   drew nothing at all — the window showed only the clear
            //   colour, which is exactly the "blue screen" symptom.
            MuJoCoWindowBlitter.blit(pixels, renderer.width(), renderer.height());

            GLFW.glfwSwapBuffers(window);
            lastRenderMs = System.currentTimeMillis();
        }

        /** Run the trained policy in the window until the user closes it. */
        void showFinalPolicy(PPO model, RecordingEnv env) {
            training = false;
            System.out.println("─── Trained policy (the window now shows the learned gait) ───");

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
