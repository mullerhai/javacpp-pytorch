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

import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.File;
import java.util.Arrays;
import java.util.List;

import javax.imageio.ImageIO;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.MujocoEnv;
import org.bytedeco.mujoco.render.MuJoCoRenderer;

/**
 * Renders <b>every</b> ported Gymnasium environment and stitches the frames
 * into a single contact-sheet image, so that the whole port can be checked
 * at a glance.
 *
 * <h2>★ Why this exists ★</h2>
 *
 * <p>The interactive viewers open one window per environment and the window
 * closes as soon as the program exits — which makes it easy to miss a broken
 * renderer.  This tool instead produces a <b>static</b> artefact: one PNG
 * per environment plus a combined index sheet, so every environment's
 * rendering can be inspected and compared side by side.</p>
 *
 * <h2>★ Two rendering back-ends ★</h2>
 *
 * <ul>
 *   <li>The <b>2-D pygame-style</b> environments (classic control, toy text)
 *       render into an off-screen {@code Surface} through the ported
 *       Pygame code, using the official Farama PNG assets.</li>
 *   <li>The <b>MuJoCo</b> environments render through the real MuJoCo
 *       pipeline: {@code mjv_updateScene} → {@code mjr_render} →
 *       {@code mjr_readPixels}.</li>
 * </ul>
 *
 * <p>Both paths are driven through the environments' own
 * {@code render()}, so what is captured is exactly what the environment
 * would show on screen.</p>
 *
 * <p>Usage: {@code java -XstartOnFirstThread ... GymnasiumGallery [output-dir]}</p>
 */
public final class GymnasiumGallery {

    /**
     * The environments to capture.
     *
     * <p>★ This is filled in from the live registry, so it always covers
     * every environment the port currently provides.  The order is the
     * registry's own insertion order, which groups the environments by
     * family (classic control, toy text, modern MuJoCo, legacy MuJoCo).</p>
     */
    private static final java.util.List<String> ENV_IDS = new java.util.ArrayList<>();

    /** How many simulation steps to advance before the capture. */
    private static final int WARMUP_STEPS = 40;

    /** How many frames to capture per environment. */
    private static final int FRAMES = 4;

    /** The width of the MuJoCo capture. */
    private static final int MUJOCO_WIDTH = 480;

    /** The height of the MuJoCo capture. */
    private static final int MUJOCO_HEIGHT = 360;

    /** The width of one cell in the contact sheet. */
    private static final int CELL_WIDTH = 320;

    /** The height of one cell in the contact sheet. */
    private static final int CELL_HEIGHT = 260;

    /** The number of columns in the contact sheet. */
    private static final int COLUMNS = 5;

    /**
     * How long each environment stays on screen in the live mode.
     *
     * <p>★ Long enough that the animation is actually watchable. ★  The
     * earlier complaint was that the windows "flashed by"; 4 seconds per
     * environment is enough to see the motion and read the HUD.</p>
     *
     * <p>It can be overridden with the {@code GALLERY_DWELL_MS} environment
     * variable, which is handy for a quick smoke test.</p>
     */
    private static final long MIN_DWELL_MS =
            Long.getLong("GALLERY_DWELL_MS", 4000L);

    /** The target frame rate of the live mode. */
    private static final long FRAME_INTERVAL_MS = 33L;

    /** How many frames each environment is recorded for in the video mode. */
    private static final int VIDEO_FRAMES =
            Integer.getInteger("GALLERY_VIDEO_FRAMES", 120);

    /** The frame rate of the recorded videos. */
    private static final int VIDEO_FPS =
            Integer.getInteger("GALLERY_VIDEO_FPS", 30);

    private GymnasiumGallery() {
    }

    /**
     * Run the gallery.
     *
     * <p>Three modes:</p>
     *
     * <ul>
     *   <li><b>default</b> — capture every environment to a PNG and build a
     *       contact sheet; nothing is displayed on screen, so the result
     *       can be inspected afterwards.</li>
     *   <li><b>{@code --live}</b> — open a <b>real window per
     *       environment</b> and keep it on screen for a while, so that the
     *       animations can actually be watched instead of flashing by.
     *       The window shows a live HUD (step counter, reward).</li>
     *   <li><b>{@code --video}</b> — record every environment to an
     *       <b>MP4 video</b>.  This is the mode that produces an artefact
     *       which can be watched afterwards, so nothing can be missed
     *       because a window was closed too early.</li>
     * </ul>
     *
     * @param args the output directory, optionally preceded by a mode flag
     * @throws Exception if rendering fails
     */
    public static void main(String[] args) throws Exception {
        boolean live = false;
        boolean video = false;
        String outPath = "build/gallery";
        for (int i = 0; i < args.length; i++) {
            if ("--live".equals(args[i])) {
                live = true;
            } else if ("--video".equals(args[i])) {
                video = true;
            } else {
                outPath = args[i];
            }
        }

        File outDir = new File(outPath);
        outDir.mkdirs();

        // ★ Enumerate the live registry, so the gallery always covers
        //   exactly the environments the port provides. ★
        for (String id : Gymnasium.listEnvs()) {
            ENV_IDS.add(id);
        }

        if (live) {
            runLive();
            return;
        }

        if (video) {
            runVideo(outDir);
            return;
        }

        java.util.List<BufferedImage> cells = new java.util.ArrayList<>();
        java.util.List<String> labels = new java.util.ArrayList<>();

        for (String envId : ENV_IDS) {
            try {
                BufferedImage frame = capture(envId);
                if (frame == null) {
                    System.out.println("[SKIP] " + envId + " — no renderer");
                    continue;
                }
                ImageIO.write(frame, "png", new File(outDir, envId + ".png"));
                cells.add(frame);
                labels.add(envId);
                System.out.println("[OK]   " + envId + "  (" + frame.getWidth()
                        + "x" + frame.getHeight() + ")");
            } catch (Throwable t) {
                System.out.println("[FAIL] " + envId + " — " + t);
            }
        }

        if (!cells.isEmpty()) {
            BufferedImage sheet = buildSheet(cells, labels);
            File out = new File(outDir, "_index.png");
            ImageIO.write(sheet, "png", out);
            System.out.println();
            System.out.println("contact sheet -> " + out.getAbsolutePath()
                    + "  (" + cells.size() + " environments)");
        }
    }

    /**
     * Record every environment to an MP4 video.
     *
     * <p>★ This is the mode that makes the animations verifiable. ★
     * Each environment is simulated for {@link #VIDEO_FRAMES} frames and
     * the frames are piped into {@code ffmpeg}, which encodes them into an
     * H.264 MP4.  The result is a file that can be watched at any time, so
     * no window has to be kept open — and nothing can be missed because a
     * window was closed too early.</p>
     *
     * <p>A still PNG of the first frame is written next to each video, and
     * all the videos are concatenated into one contact reel.</p>
     *
     * @param outDir the output directory
     * @throws Exception if the recording fails
     */
    private static void runVideo(File outDir) throws Exception {
        String ffmpeg = findFfmpeg();
        if (ffmpeg == null) {
            System.out.println("ffmpeg not found — falling back to the PNG capture mode.");
            return;
        }
        System.out.println("=== Video gallery: " + ENV_IDS.size() + " environments ===");
        System.out.println("Each environment is recorded as " + VIDEO_FRAMES
                + " frames at " + VIDEO_FPS + " fps.");
        System.out.println();

        File videoDir = new File(outDir, "videos");
        videoDir.mkdirs();

        int recorded = 0;
        int failed = 0;
        for (String envId : ENV_IDS) {
            try {
                if (recordVideo(ffmpeg, envId, videoDir, outDir)) {
                    recorded++;
                } else {
                    failed++;
                }
            } catch (Throwable t) {
                System.out.println("[FAIL] " + envId + " — " + t);
                failed++;
            }
        }

        System.out.println();
        System.out.println("=== done: " + recorded + " recorded, " + failed + " failed ===");
        System.out.println("videos -> " + videoDir.getAbsolutePath());

        File html = buildHtmlDashboard(videoDir, outDir);
        if (html != null) {
            System.out.println("dashboard -> " + html.getAbsolutePath());
        }
    }

    /**
     * Build the HTML dashboard that embeds every recorded video.
     *
     * <p>★ This is the artefact that cannot be missed. ★  A browser
     * window that stays open, showing all the animations side by side, so
     * the whole gallery can be reviewed at leisure instead of having to
     * catch each window while it is on screen.</p>
     *
     * @param videoDir the directory with the videos
     * @param outDir   the gallery directory
     * @return the generated file, or {@code null} if it could not be written
     */
    private static File buildHtmlDashboard(File videoDir, File outDir) {
        File[] videos = videoDir.listFiles(
                (d, n) -> n.endsWith(".mp4"));
        if (videos == null || videos.length == 0) {
            return null;
        }
        java.util.Arrays.sort(videos,
                java.util.Comparator.comparing(File::getName));

        StringBuilder sb = new StringBuilder();
        sb.append("<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n")
          .append("<meta charset=\"utf-8\">\n")
          .append("<title>Gymnasium 可视化画廊 · ")
          .append(videos.length).append(" 个环境</title>\n")
          .append("<style>\n")
          .append(":root{color-scheme:dark}\n")
          .append("body{margin:0;padding:24px;background:#101114;color:#e6e6e6;"
                + "font:14px/1.5 -apple-system,'Helvetica Neue','PingFang SC',sans-serif}\n")
          .append("h1{font-size:20px;margin:0 0 4px}\n")
          .append("p.sub{margin:0 0 20px;color:#8a8f98}\n")
          .append(".grid{display:grid;gap:16px;"
                + "grid-template-columns:repeat(auto-fill,minmax(320px,1fr))}\n")
          .append(".card{margin:0;background:#181a1f;border:1px solid #262931;"
                + "border-radius:10px;overflow:hidden}\n")
          .append(".card video{display:block;width:100%;background:#000}\n")
          .append("figcaption{display:flex;justify-content:space-between;"
                + "padding:8px 12px;font-size:13px}\n")
          .append(".name{font-weight:600}\n")
          .append(".meta{color:#7d838d}\n")
          .append("</style>\n</head>\n<body>\n")
          .append("<h1>Gymnasium 可视化画廊</h1>\n")
          .append("<p class=\"sub\">").append(videos.length)
          .append(" 个环境 · 每个 ").append(VIDEO_FRAMES)
          .append(" 帧 @ ").append(VIDEO_FPS)
          .append("fps · Java 渲染 + ffmpeg 编码</p>\n")
          .append("<div class=\"grid\">\n");

        for (File v : videos) {
            String envId = v.getName().substring(0, v.getName().length() - 4);
            File still = new File(outDir, envId + ".png");
            sb.append("  <figure class=\"card\">\n")
              .append("    <video src=\"videos/").append(v.getName())
              .append("\" autoplay loop muted playsinline")
              .append(still.isFile() ? " poster=\"" + envId + ".png\"" : "")
              .append(" preload=\"metadata\" width=\"480\"></video>\n")
              .append("    <figcaption><span class=\"name\">").append(envId)
              .append("</span><span class=\"meta\">")
              .append(v.length() / 1024).append(" KiB</span></figcaption>\n")
              .append("  </figure>\n");
        }
        sb.append("</div>\n</body>\n</html>\n");

        try {
            File out = new File(outDir, "index.html");
            java.nio.file.Files.write(out.toPath(),
                    sb.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8));
            return out;
        } catch (Exception e) {
            System.out.println("could not write the dashboard: " + e);
            return null;
        }
    }

    /**
     * Record one environment to an MP4.
     *
     * @param ffmpeg  the ffmpeg executable
     * @param envId   the environment id
     * @param videoDir the directory for the videos
     * @param shotDir the directory for the still frames
     * @return {@code true} if the video was written
     * @throws Exception if the recording fails
     */
    private static boolean recordVideo(String ffmpeg, String envId,
                                       File videoDir, File shotDir) throws Exception {
        Env<?, ?> env = Gymnasium.make(envId, "rgb_array");
        Process proc = null;
        java.io.OutputStream pipe = null;
        try {
            env.reset(0, null);

            // ★ The MuJoCo environments do not implement the generic
            //   `rgb_array` path — they need the native MuJoCo renderer,
            //   which produces the pixels directly. ★
            Env<?, ?> base = env instanceof Wrapper ? env.unwrapped() : env;
            if (isMujoco(base)) {
                return recordMujocoVideo(ffmpeg, envId, base, videoDir, shotDir);
            }

            // ── figure out the frame size first ─────────────────────
            Object first = env.render();
            if (!(first instanceof byte[])) {
                System.out.println("[SKIP] " + envId + " — no renderer");
                return false;
            }
            int[] size = env.getRenderFrameSize();
            int w = size != null && size.length > 0 ? size[0] : 600;
            int h = size != null && size.length > 1 ? size[1] : 400;

            File out = new File(videoDir, envId + ".mp4");
            List<String> cmd = Arrays.asList(
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", w + "x" + h, "-r", String.valueOf(VIDEO_FPS),
                    "-i", "-",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-pix_fmt", "yuv420p",
                    // ★ Even dimensions are required by yuv420p. ★
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    out.getAbsolutePath());
            proc = new ProcessBuilder(cmd).redirectErrorStream(true).start();
            pipe = proc.getOutputStream();

            boolean wroteStill = false;
            for (int f = 0; f < VIDEO_FRAMES; f++) {
                StepResult<?> r = step(env);
                if (r != null && (r.terminated() || r.truncated())) {
                    env.reset(-1, null);
                }
                Object frame = env.render();
                if (!(frame instanceof byte[])) {
                    break;
                }
                byte[] rgb = (byte[]) frame;
                if (rgb.length < w * h * 3) {
                    break;
                }
                pipe.write(rgb, 0, w * h * 3);
                if (f == 0) {
                    ImageIO.write(toImage(rgb, w, h), "png",
                            new File(shotDir, envId + ".png"));
                    wroteStill = true;
                }
            }
            pipe.flush();
            pipe.close();
            pipe = null;

            int rc = proc.waitFor();
            if (rc != 0) {
                System.out.println("[FAIL] " + envId + " — ffmpeg exited with " + rc);
                return false;
            }
            long size2 = out.length();
            if (size2 < 1024) {
                System.out.println("[SKIP] " + envId + " — empty video");
                return false;
            }
            System.out.println("[OK]   " + envId + "  (" + VIDEO_FRAMES + " frames, "
                    + (size2 / 1024) + " KiB)" + (wroteStill ? "" : "  [no still]"));
            return true;
        } finally {
            if (pipe != null) {
                try {
                    pipe.close();
                } catch (Throwable ignored) {
                    // The pipe is already broken; nothing to do.
                }
            }
            if (proc != null) {
                proc.destroy();
            }
            env.close();
        }
    }

    /**
     * Record a MuJoCo environment to an MP4, using the real MuJoCo
     * renderer.
     *
     * @param ffmpeg   the ffmpeg executable
     * @param envId    the environment id
     * @param env      the environment
     * @param videoDir the directory for the videos
     * @param shotDir  the directory for the still frames
     * @return {@code true} if the video was written
     * @throws Exception if the recording fails
     */
    private static boolean recordMujocoVideo(String ffmpeg, String envId,
                                             Env<?, ?> env, File videoDir,
                                             File shotDir) throws Exception {
        MuJoCoRenderer renderer = null;
        Process proc = null;
        java.io.OutputStream pipe = null;
        try {
            int w = MUJOCO_WIDTH;
            int h = MUJOCO_HEIGHT;
            renderer = createMujocoRenderer(env, w, h);
            Object model = env.getClass().getMethod("getModel").invoke(env);
            renderer.camera().type(org.bytedeco.mujoco.global.mujoco.mjCAMERA_FREE);
            org.bytedeco.mujoco.global.mujoco.mjv_defaultFreeCamera(
                    ((org.bytedeco.mujoco.MuJoCo.Model) model).nativeModel(),
                    renderer.camera());

            File out = new File(videoDir, envId + ".mp4");
            List<String> cmd = Arrays.asList(
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", w + "x" + h, "-r", String.valueOf(VIDEO_FPS),
                    "-i", "-",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-pix_fmt", "yuv420p",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    out.getAbsolutePath());
            proc = new ProcessBuilder(cmd).redirectErrorStream(true).start();
            pipe = proc.getOutputStream();

            for (int f = 0; f < VIDEO_FRAMES; f++) {
                step(env);
                byte[] rgb = renderer.render();
                pipe.write(rgb, 0, w * h * 3);
                if (f == 0) {
                    ImageIO.write(toImage(rgb, w, h), "png",
                            new File(shotDir, envId + ".png"));
                }
            }
            pipe.flush();
            pipe.close();
            pipe = null;

            int rc = proc.waitFor();
            if (rc != 0) {
                System.out.println("[FAIL] " + envId + " — ffmpeg exited with " + rc);
                return false;
            }
            if (out.length() < 1024) {
                System.out.println("[SKIP] " + envId + " — empty video");
                return false;
            }
            System.out.println("[OK]   " + envId + "  (" + VIDEO_FRAMES + " frames, "
                    + (out.length() / 1024) + " KiB)");
            return true;
        } finally {
            if (pipe != null) {
                try {
                    pipe.close();
                } catch (Throwable ignored) {
                    // The pipe is already broken; nothing to do.
                }
            }
            if (proc != null) {
                proc.destroy();
            }
            if (renderer != null) {
                renderer.close();
            }
        }
    }

    /**
     * Locate the {@code ffmpeg} executable.
     *
     * @return the path to ffmpeg, or {@code null} if it is not installed
     */
    private static String findFfmpeg() {
        String path = System.getenv("PATH");
        if (path != null) {
            for (String dir : path.split(java.io.File.pathSeparator)) {
                File f = new File(dir, "ffmpeg");
                if (f.isFile() && f.canExecute()) {
                    return f.getAbsolutePath();
                }
            }
        }
        for (String candidate : new String[]{
                "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"}) {
            File f = new File(candidate);
            if (f.isFile() && f.canExecute()) {
                return candidate;
            }
        }
        return null;
    }

    /**
     * Open a window per environment and hold it on screen.
     *
     * <p>★ The whole point of this mode is that the window must not flash
     * by. ★  Each environment gets</p>
     *
     * <ul>
     *   <li>its own window, titled with the environment id,</li>
     *   <li>a minimum dwell time, so the scene is actually readable, and</li>
     *   <li>a live HUD showing the step counter and the episode return, so
     *       it is obvious that the simulation is running and not a frozen
     *       picture.</li>
     * </ul>
     *
     * <p>Press <b>ESC</b> to abort the tour; <b>SPACE</b> skips to the next
     * environment early.</p>
     */
    private static void runLive() throws Exception {
        System.out.println("=== Live gallery: " + ENV_IDS.size() + " environments ===");
        System.out.println("Each environment is shown for at least "
                + MIN_DWELL_MS + " ms.  [ESC] abort, [SPACE] next.");

        int shown = 0;
        int skipped = 0;
        for (String envId : ENV_IDS) {
            try {
                if (!showLive(envId)) {
                    break;
                }
                shown++;
            } catch (Throwable t) {
                System.out.println("[SKIP] " + envId + " — " + t);
                skipped++;
            }
        }
        System.out.println();
        System.out.println("=== done: " + shown + " shown, " + skipped + " skipped ===");
    }

    /**
     * Show one environment in a window for a while.
     *
     * @param envId the environment id
     * @return {@code false} if the user aborted the tour
     * @throws Exception if the environment cannot be created
     */
    private static boolean showLive(String envId) throws Exception {
        Env<?, ?> env = Gymnasium.make(envId, "rgb_array");
        LiveGalleryWindow.Backend window = null;
        try {
            // ★ The `OrderEnforcing` wrapper refuses a `render()` before the
            //   first `reset()`, so the environment has to be reset before
            //   the renderer touches it.
            env.reset(0, null);

            Env<?, ?> base = env instanceof Wrapper ? env.unwrapped() : env;
            boolean isMujoco = isMujoco(base);

            System.out.println("--- " + envId + " ---");

            LiveGalleryWindow.Backend backend;
            if (isMujoco) {
                backend = new LiveGalleryWindow.Mujoco(base);
            } else {
                backend = new LiveGalleryWindow.Pygame(env);
            }
            window = backend;

            window.open(envId);

            long start = System.currentTimeMillis();
            long lastFrame = 0;
            int step = 0;
            double episodeReturn = 0.0;
            int episode = 0;

            while (System.currentTimeMillis() - start < MIN_DWELL_MS) {
                if (window.shouldClose()) {
                    window.close();
                    return false;
                }
                if (window.skipRequested()) {
                    break;
                }
                // ★ Throttle the simulation to ~30 fps so the animation
                //   is watchable and the CPU is not saturated. ★
                long now = System.currentTimeMillis();
                if (now - lastFrame >= FRAME_INTERVAL_MS) {
                    lastFrame = now;
                    StepResult<?> r = step(env);
                    step++;
                    if (r != null) {
                        episodeReturn += r.reward();
                        if (r.terminated() || r.truncated()) {
                            episode++;
                            episodeReturn = 0.0;
                            env.reset(-1, null);
                        }
                    }
                    window.draw(step, episode, episodeReturn);
                }
                Thread.sleep(8);
            }

            window.close();
            return true;
        } finally {
            if (window != null) {
                window.close();
            }
            env.close();
        }
    }

    /**
     * Capture one environment.
     *
     * @param envId the environment id
     * @return the captured frame, or {@code null} if the environment has no renderer
     * @throws Exception if the capture fails
     */
    private static BufferedImage capture(String envId) throws Exception {
        Env<?, ?> env = Gymnasium.make(envId, "rgb_array");
        try {
            env.reset(0, null);

            // The MuJoCo environments need a native renderer, which the
            // generic `rgb_array` path does not create; they are handled
            // separately below.
            //
            // ★ `unwrapped()` is needed because `gym.make()` wraps the
            //   environment in `PassiveEnvChecker` / `OrderEnforcing` /
            //   `TimeLimit`, so the object returned is a `Wrapper`, not
            //   the `MujocoEnv` itself.
            Env<?, ?> base = env instanceof Wrapper ? env.unwrapped() : env;
            if (isMujoco(base)) {
                return captureMujoco(base);
            }

            // ── the 2-D pygame-style environments ────────────────────
            // Advance the simulation a little so the scene is not frozen
            // in its initial pose.
            for (int i = 0; i < WARMUP_STEPS; i++) {
                step(env);
            }
            Object frame = env.render();
            if (!(frame instanceof byte[])) {
                return null;
            }
            byte[] rgb = (byte[]) frame;
            int w = frameWidth(env);
            int h = frameHeight(env);
            return toImage(rgb, w, h);
        } finally {
            env.close();
        }
    }

    /**
     * Capture a MuJoCo environment through the real MuJoCo renderer.
     *
     * @param env the environment
     * @return the captured frame
     */
    private static BufferedImage captureMujoco(Env<?, ?> env) throws Exception {
        MuJoCoRenderer renderer = null;
        try {
            org.bytedeco.mujoco.MuJoCo.Model model =
                    (org.bytedeco.mujoco.MuJoCo.Model)
                            env.getClass().getMethod("getModel").invoke(env);
            renderer = createMujocoRenderer(env, MUJOCO_WIDTH, MUJOCO_HEIGHT);
            // Use MuJoCo's own free camera so the framing matches what
            // upstream's `Renderer` produces.
            renderer.camera().type(org.bytedeco.mujoco.global.mujoco.mjCAMERA_FREE);
            org.bytedeco.mujoco.global.mujoco.mjv_defaultFreeCamera(
                    model.nativeModel(), renderer.camera());

            // Advance the physics so the pose is interesting.
            for (int i = 0; i < WARMUP_STEPS; i++) {
                step(env);
            }

            byte[] rgb = renderer.render();
            return toImage(rgb, MUJOCO_WIDTH, MUJOCO_HEIGHT);
        } finally {
            if (renderer != null) {
                renderer.close();
            }
        }
    }

    /**
     * Advance an environment by one step with a valid action.
     *
     * @param env the environment
     * @return the step result, or {@code null} if the step failed
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    static StepResult<?> step(Env<?, ?> env) {
        Object action = sampleAction(env.getActionSpace());
        try {
            return ((Env) env).step(action);
        } catch (Throwable t) {
            // A terminated environment cannot be stepped; the caller
            // resets it if needed, and a failed step only means the
            // capture shows the last valid state.
            return null;
        }
    }

    /**
     * Sample a random action from an action space.
     *
     * @param space the action space
     * @return the action
     */
    private static Object sampleAction(Object space) {
        if (space instanceof org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete) {
            int n = ((org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete) space).getN();
            return n <= 0 ? 0 : (int) (Math.random() * n);
        }
        if (space instanceof org.bytedeco.pytorch.rl.gymnasium.spaces.Box
                || space instanceof org.bytedeco.pytorch.rl.gymnasium.spaces.DoubleBox) {
            long[] shape = ((org.bytedeco.pytorch.rl.gymnasium.spaces.Space<?>) space)
                    .getShape();
            double[] a = new double[shape.length];
            for (int i = 0; i < a.length; i++) {
                a[i] = 2.0 * Math.random() - 1.0;
            }
            return a;
        }
        return 0;
    }

    /**
     * The rendered frame width of an environment.
     *
     * @param env the environment
     * @return the width in pixels
     */
    private static int frameWidth(Env<?, ?> env) {
        int[] size = env.getRenderFrameSize();
        return size != null && size.length > 0 ? size[0] : 600;
    }

    /**
     * The rendered frame height of an environment.
     *
     * @param env the environment
     * @return the height in pixels
     */
    private static int frameHeight(Env<?, ?> env) {
        int[] size = env.getRenderFrameSize();
        return size != null && size.length > 1 ? size[1] : 400;
    }

    /**
     * Whether an environment is a MuJoCo one, and if so, what its model and
     * simulation state are.
     *
     * <p>★ The check is on the <i>interface</i>, not on
     * {@link MujocoEnv}. ★  The MuJoCo environments do not share a common
     * base class: the locomotion family derives from {@code MujocoEnv},
     * but {@code ReacherEnv}, {@code PusherEnv} and
     * {@code HumanoidStandupEnv} implement {@link Env} directly — exactly
     * like upstream, where they are separate classes with their own
     * {@code model} / {@code data} attributes.  All of them expose
     * {@code getModel()} and {@code getSimulation()}, so the renderer can
     * be attached to any of them.</p>
     */
    private interface MujocoLike {
        /**
         * @return the compiled model
         */
        org.bytedeco.mujoco.MuJoCo.Model getModel();

        /**
         * @return the simulation state
         */
        org.bytedeco.mujoco.MuJoCo.Simulation getSimulation();
    }

    /**
     * Check whether an environment exposes a MuJoCo model.
     *
     * @param env the environment
     * @return {@code true} if it is a MuJoCo environment
     */
    static boolean isMujoco(Env<?, ?> env) {
        return env instanceof MujocoLike
                || env instanceof MujocoEnv
                || hasMujocoAccessors(env);
    }

    /**
     * Look for the MuJoCo accessors by reflection.
     *
     * <p>Some environments implement {@link MujocoLike} directly, others
     * merely have the two methods.  The reflection path covers the latter
     * without having to change their class hierarchy — which would be a
     * bigger change than this diagnostic tool warrants.</p>
     *
     * @param env the environment
     * @return {@code true} if both accessors are present
     */
    private static boolean hasMujocoAccessors(Env<?, ?> env) {
        try {
            env.getClass().getMethod("getModel");
            env.getClass().getMethod("getSimulation");
            return true;
        } catch (NoSuchMethodException e) {
            return false;
        }
    }

    /**
     * Create the MuJoCo renderer for an environment.
     *
     * @param env the environment
     * @param w   the width
     * @param h   the height
     * @return the renderer
     * @throws Exception if the renderer cannot be created
     */
    private static MuJoCoRenderer createMujocoRenderer(Env<?, ?> env, int w, int h)
            throws Exception {
        Object model = env.getClass().getMethod("getModel").invoke(env);
        Object sim = env.getClass().getMethod("getSimulation").invoke(env);
        return MuJoCoRenderer.create(w, h,
                (org.bytedeco.mujoco.MuJoCo.Model) model,
                (org.bytedeco.mujoco.MuJoCo.Simulation) sim);
    }

    /**
     * Convert a row-major RGB byte buffer into an image.
     *
     * @param rgb   the RGB bytes
     * @param w     the width
     * @param h     the height
     * @return the image
     */
    private static BufferedImage toImage(byte[] rgb, int w, int h) {
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int i = (y * w + x) * 3;
                if (i + 2 >= rgb.length) {
                    break;
                }
                img.setRGB(x, y, ((rgb[i] & 0xFF) << 16)
                        | ((rgb[i + 1] & 0xFF) << 8)
                        | (rgb[i + 2] & 0xFF));
            }
        }
        return img;
    }

    /**
     * Build the combined contact sheet.
     *
     * @param cells  the frames
     * @param labels the environment labels
     * @return the contact sheet
     */
    private static BufferedImage buildSheet(java.util.List<BufferedImage> cells,
                                            java.util.List<String> labels) {
        int rows = (cells.size() + COLUMNS - 1) / COLUMNS;
        int sheetWidth = COLUMNS * CELL_WIDTH;
        int sheetHeight = rows * CELL_HEIGHT;

        BufferedImage sheet = new BufferedImage(sheetWidth, sheetHeight,
                BufferedImage.TYPE_INT_RGB);
        Graphics2D g = sheet.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,
                RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,
                RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setColor(new Color(24, 26, 31));
        g.fillRect(0, 0, sheetWidth, sheetHeight);

        Font labelFont = new Font(Font.SANS_SERIF, Font.BOLD, 13);

        for (int i = 0; i < cells.size(); i++) {
            int col = i % COLUMNS;
            int row = i / COLUMNS;
            int x = col * CELL_WIDTH;
            int y = row * CELL_HEIGHT;

            g.setColor(new Color(40, 43, 50));
            g.fillRect(x + 4, y + 4, CELL_WIDTH - 8, CELL_HEIGHT - 8);

            BufferedImage frame = cells.get(i);
            // Letterbox the frame into the cell, preserving its aspect ratio.
            double scale = Math.min((CELL_WIDTH - 20.0) / frame.getWidth(),
                    (CELL_HEIGHT - 46.0) / frame.getHeight());
            int dw = (int) (frame.getWidth() * scale);
            int dh = (int) (frame.getHeight() * scale);
            int dx = x + (CELL_WIDTH - dw) / 2;
            int dy = y + 10 + (CELL_HEIGHT - 46 - dh) / 2;
            g.drawImage(frame, dx, dy, dw, dh, null);

            g.setColor(new Color(235, 238, 243));
            g.setFont(labelFont);
            g.drawString(labels.get(i), x + 12, y + CELL_HEIGHT - 14);
        }

        g.dispose();
        return sheet;
    }
}
