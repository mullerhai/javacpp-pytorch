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
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.event.KeyEvent;
import java.awt.image.BufferedImage;

import javax.swing.JFrame;
import javax.swing.JPanel;
import javax.swing.KeyStroke;

import org.bytedeco.mujoco.render.MuJoCoRenderer;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.MujocoEnv;

/**
 * The live-showcase window used by {@code GymnasiumGallery --live}.
 *
 * <p>★ Two back-ends, one per rendering technology: ★</p>
 *
 * <ul>
 *   <li>{@link Pygame} — for the 2-D environments.  It drives the ported
 *       Pygame renderer, which draws into a {@code Surface} using the
 *       official Farama assets, and blits that surface into a Swing
 *       window.</li>
 *   <li>{@link Mujoco} — for the MuJoCo environments.  It drives the real
 *       MuJoCo pipeline ({@code mjv_updateScene} → {@code mjr_render} →
 *       {@code mjr_readPixels}) and blits the pixels into a Swing
 *       window.</li>
 * </ul>
 *
 * <p>★ Why Swing rather than a native GLFW window? ★  The MuJoCo
 * renderer needs a real OpenGL context for the <i>classic</i> back-end,
 * but the Filament back-end renders on the CPU and returns a plain RGB
 * buffer.  Using Swing for the window means one code path works for both
 * back-ends and for the 2-D Pygame renderer — and the window is a plain
 * AWT window that always appears on screen, which is exactly what was
 * missing when the windows "flashed by".</p>
 *
 * <p>Each window shows a HUD with the step counter and the episode
 * return, so it is obvious that the simulation is really running and not
 * showing a still picture.</p>
 */
final class LiveGalleryWindow {

    /** The smallest window width that still shows a scene comfortably. */
    private static final int MIN_WINDOW_W = 560;

    /** The smallest window height that still shows a scene comfortably. */
    private static final int MIN_WINDOW_H = 420;

    /**
     * The common interface of the two live-window back-ends.
     */
    interface Backend {

        /**
         * Open the window.
         *
         * @param title the window title
         * @throws Exception if the window cannot be created
         */
        void open(String title) throws Exception;

        /**
         * Draw one frame with the given statistics.
         *
         * @param step          the step counter
         * @param episode       the episode counter
         * @param episodeReturn the return of the current episode
         */
        void draw(int step, int episode, double episodeReturn);

        /**
         * @return {@code true} if the user asked to close the window
         */
        boolean shouldClose();

        /**
         * @return {@code true} if the user asked to skip to the next env
         */
        boolean skipRequested();

        /** Close the window and release its resources. */
        void close();

        /**
         * Read back the pixels that are currently on the canvas.
         *
         * <p>★ Used by the self-test ★ — this is the only way to prove
         * that the window really shows a moving animation rather than a
         * frozen picture: paint the canvas into an off-screen image and
         * compare the frames.</p>
         *
         * @return the current canvas contents
         */
        java.awt.image.BufferedImage grab();

        /**
         * Get the size of the on-screen window.
         *
         * @return the window size, or {@code null} if there is no window
         */
        java.awt.Dimension windowSize();
    }

    /**
     * The shared Swing window: a frame with a canvas and a key handler.
     */
    static final class SwingStage {

        /** The Swing frame. */
        private final JFrame frame;

        /** The canvas that paints the frame. */
        private final Canvas canvas;

        /** The key handler. */
        private final Keys keys = new Keys();

        /**
         * Create the stage.
         *
         * @param width  the canvas width
         * @param height the canvas height
         */
        SwingStage(int width, int height) {
            // ★ Scale small renders up to a comfortable viewing size. ★
            //
            // Some environments render at a tiny native resolution —
            // `FrozenLake` is 256×256, for example.  Shown at 1:1 in a
            // 256×256 window that is dwarfed by the title bar, which is
            // not what anybody wants to look at.  Scaling up keeps every
            // environment legible and, just as importantly, keeps every
            // window the same comfortable size.
            int w = Math.max(1, width);
            int h = Math.max(1, height);
            if (w < MIN_WINDOW_W || h < MIN_WINDOW_H) {
                double s = Math.max(
                        (double) MIN_WINDOW_W / w, (double) MIN_WINDOW_H / h);
                w = (int) Math.round(w * s);
                h = (int) Math.round(h * s);
            }
            canvas = new Canvas(w, h);

            frame = new JFrame("Gymnasium");
            frame.setDefaultCloseOperation(JFrame.DO_NOTHING_ON_CLOSE);
            frame.add(canvas);
            frame.pack();
            // ★ Pin the size explicitly. ★
            //
            // `pack()` is supposed to size the frame to the preferred size
            // of its content, but the content here is a plain `JPanel`,
            // and the frame manager on macOS is free to shrink it further.
            // Setting the size explicitly guarantees that the scene is
            // actually visible instead of being clipped to the title bar.
            frame.setSize(canvas.getPreferredSize());
            frame.setResizable(false);
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
            // ★ Make sure the window actually comes to the front and gets
            //   the keyboard focus. ★
            //
            // Without these two calls the window can be created *behind*
            // the terminal that launched it — the user then sees nothing at
            // all, which looks exactly like "the animation flashed by".
            // `toFront()` raises it above the other windows;
            // `requestFocus()` gives it the keyboard, so that SPACE and
            // ESC actually reach the frame.
            frame.toFront();
            frame.requestFocus();
            canvas.setFocusable(true);
            canvas.requestFocusInWindow();
            frame.getRootPane().registerKeyboardAction(
                    (e) -> keys.skip = true,
                    KeyStroke.getKeyStroke(KeyEvent.VK_SPACE, 0),
                    JPanel.WHEN_IN_FOCUSED_WINDOW);
            frame.getRootPane().registerKeyboardAction(
                    (e) -> keys.close = true,
                    KeyStroke.getKeyStroke(KeyEvent.VK_ESCAPE, 0),
                    JPanel.WHEN_IN_FOCUSED_WINDOW);
        }

        /**
         * Set the window title.
         *
         * @param title the title
         */
        void setTitle(String title) {
            frame.setTitle(title);
        }

        /**
         * Get the canvas.
         *
         * @return the canvas
         */
        Canvas canvas() {
            return canvas;
        }

        /**
         * Get the key state.
         *
         * @return the key state
         */
        Keys keys() {
            return keys;
        }

        /**
         * Dispose the frame.
         */
        void dispose() {
            frame.setVisible(false);
            frame.dispose();
        }

        /**
         * Read back the pixels that are currently on the canvas.
         *
         * @return the current canvas contents
         */
        java.awt.image.BufferedImage grab() {
            int w = Math.max(1, canvas.getWidth());
            int h = Math.max(1, canvas.getHeight());
            java.awt.image.BufferedImage out =
                    new java.awt.image.BufferedImage(
                            w, h, java.awt.image.BufferedImage.TYPE_INT_RGB);
            java.awt.Graphics2D g = out.createGraphics();
            canvas.paint(g);
            g.dispose();
            return out;
        }

        /**
         * Get the size of the window as it is actually on screen.
         *
         * <p>★ The frame's size, not the canvas's preferred size. ★
         * The preferred size is what the frame <i>should</i> be; the real
         * size is what the window server gave it.  Checking the real size
         * is the only way to catch a window that collapsed to its title
         * bar.</p>
         *
         * @return the on-screen window size
         */
        java.awt.Dimension size() {
            return frame.getSize();
        }
    }

    /**
     * The key state of the window.
     */
    static final class Keys {
        /** The user asked to close the window. */
        boolean close;

        /** The user asked to skip to the next environment. */
        boolean skip;
    }

    /**
     * A canvas that paints a {@link BufferedImage}.
     */
    static final class Canvas extends JPanel {
        /** The serial version UID. */
        private static final long serialVersionUID = 1L;

        /** The image to paint. */
        private BufferedImage image;

        /** The HUD text. */
        private String hud = "";

        /**
         * Create the canvas.
         *
         * @param width  the width
         * @param height the height
         */
        Canvas(int width, int height) {
            // ★ The panel must know its own size. ★
            //
            // `JPanel` is a `JComponent` and therefore has no intrinsic
            // size; `getPreferredSize()` returns (0, 0) until somebody
            // sets it.  A frame that is packed around a zero-sized panel
            // collapses to nothing but its title bar — which is exactly
            // the "I only see a header" symptom.
            super();
            setPreferredSize(new java.awt.Dimension(
                    Math.max(1, width), Math.max(1, height)));
            setMinimumSize(getPreferredSize());
            setMaximumSize(getPreferredSize());
            setOpaque(true);
        }

        /**
         * Set the image to paint.
         *
         * @param image the image
         */
        void setImage(BufferedImage image) {
            this.image = image;
        }

        /**
         * Set the HUD text.
         *
         * @param hud the text
         */
        void setHud(String hud) {
            this.hud = hud;
        }

        @Override
        protected void paintComponent(Graphics g) {
            super.paintComponent(g);
            Graphics2D g2 = (Graphics2D) g;
            int w = getWidth();
            int h = getHeight();
            g2.setColor(new Color(18, 19, 23));
            g2.fillRect(0, 0, w, h);
            if (image != null) {
                g2.drawImage(image, 0, 0, w, h, null);
            }
            if (!hud.isEmpty()) {
                g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,
                        RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
                g2.setFont(new Font(Font.MONOSPACED, Font.BOLD, 13));
                g2.setColor(new Color(0, 0, 0, 170));
                g2.fillRect(0, 0, w, 24);
                g2.setColor(new Color(235, 238, 243));
                g2.drawString(hud, 8, 17);
            }
        }
    }

    /**
     * The live window for the 2-D (Pygame-style) environments.
     */
    static final class Pygame implements Backend {

        /** The environment. */
        private final Env<?, ?> env;

        /** The Swing stage. */
        private SwingStage stage;

        /** The environment id, shown in the HUD. */
        private String title = "";

        /**
         * Create the back-end.
         *
         * @param env the environment
         */
        Pygame(Env<?, ?> env) {
            this.env = env;
        }

        @Override
        public void open(String title) throws Exception {
            this.title = title;
            // Render one frame first, so the canvas knows the size.
            env.render();
            int[] size = env.getRenderFrameSize();
            int w = size != null && size.length > 0 ? size[0] : 600;
            int h = size != null && size.length > 1 ? size[1] : 400;
            stage = new SwingStage(w, h);
            stage.setTitle(title);
        }

        @Override
        public void draw(int step, int episode, double episodeReturn) {
            Object frame = env.render();
            if (!(frame instanceof byte[])) {
                return;
            }
            int[] size = env.getRenderFrameSize();
            int w = size != null && size.length > 0 ? size[0] : 600;
            int h = size != null && size.length > 1 ? size[1] : 400;
            stage.canvas().setImage(toImage((byte[]) frame, w, h));
            stage.canvas().setHud(String.format("%-26s step %-6d episode %-4d return %.1f",
                    title, step, episode, episodeReturn));
            stage.canvas().repaint();
        }

        @Override
        public boolean shouldClose() {
            return stage != null && stage.keys().close;
        }

        @Override
        public boolean skipRequested() {
            return stage != null && stage.keys().skip;
        }

        @Override
        public void close() {
            if (stage != null) {
                stage.dispose();
                stage = null;
            }
        }

        @Override
        public         java.awt.image.BufferedImage grab() {
            return stage != null ? stage.grab() : null;
        }

        @Override
        public java.awt.Dimension windowSize() {
            return stage != null ? stage.size() : null;
        }
    }

    /**
     * The live window for the MuJoCo environments.
     */
    static final class Mujoco implements Backend {

        /** The environment. */
        private final Env<?, ?> env;

        /** The renderer. */
        private MuJoCoRenderer renderer;

        /** The Swing stage. */
        private SwingStage stage;

        /** The environment id, shown in the HUD. */
        private String title = "";

        /**
         * Create the back-end.
         *
         * @param env the environment
         */
        Mujoco(Env<?, ?> env) {
            this.env = env;
        }

        @Override
        public void open(String title) throws Exception {
            this.title = title;
            int w = 640;
            int h = 480;
            org.bytedeco.mujoco.MuJoCo.Model model =
                    (org.bytedeco.mujoco.MuJoCo.Model)
                            env.getClass().getMethod("getModel").invoke(env);
            org.bytedeco.mujoco.MuJoCo.Simulation sim =
                    (org.bytedeco.mujoco.MuJoCo.Simulation)
                            env.getClass().getMethod("getSimulation").invoke(env);
            renderer = MuJoCoRenderer.create(w, h, model, sim);
            renderer.camera().type(org.bytedeco.mujoco.global.mujoco.mjCAMERA_FREE);
            org.bytedeco.mujoco.global.mujoco.mjv_defaultFreeCamera(
                    model.nativeModel(), renderer.camera());
            stage = new SwingStage(w, h);
            stage.setTitle(title);
        }

        @Override
        public void draw(int step, int episode, double episodeReturn) {
            if (renderer == null) {
                return;
            }
            byte[] rgb = renderer.render();
            stage.canvas().setImage(toImage(rgb, renderer.width(), renderer.height()));
            stage.canvas().setHud(String.format("%-26s step %-6d episode %-4d return %.1f",
                    title, step, episode, episodeReturn));
            stage.canvas().repaint();
        }

        @Override
        public boolean shouldClose() {
            return stage != null && stage.keys().close;
        }

        @Override
        public boolean skipRequested() {
            return stage != null && stage.keys().skip;
        }

        @Override
        public void close() {
            if (renderer != null) {
                renderer.close();
                renderer = null;
            }
            if (stage != null) {
                stage.dispose();
                stage = null;
            }
        }

        @Override
        public java.awt.image.BufferedImage grab() {
            return stage != null ? stage.grab() : null;
        }

        @Override
        public java.awt.Dimension windowSize() {
            return stage != null ? stage.size() : null;
        }
    }

    /**
     * Convert a row-major RGB byte buffer into an image.
     *
     * @param rgb the RGB bytes
     * @param w   the width
     * @param h   the height
     * @return the image
     */
    static BufferedImage toImage(byte[] rgb, int w, int h) {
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
}
