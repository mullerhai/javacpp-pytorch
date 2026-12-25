/*
 * Copyright (C) 2024 torchMuller Project
 *
 * AWT-backed window wrapper used by the pygame Java port.
 */
package org.bytedeco.pytorch.rl.pygame.display;

import java.awt.Canvas;
import java.awt.Dimension;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferInt;

import javax.swing.JFrame;

/**
 * Pure-Java port of pygame's internal SDL_Window wrapper. Holds a
 * {@link JFrame} with a {@link PygameCanvas} for AWT-based rendering.
 * The pixel data is stored in the bound {@link Surface}; this class only
 * manages the OS window.
 *
 * <p>★ Rendering pipeline ★ — the frame is <b>not</b> drawn with
 * {@link Canvas#getGraphics()}. That method hands out a short-lived
 * graphics context which the window system discards on the next
 * repaint, so a directly-drawn frame flashes once and vanishes.
 * Instead the window owns a persistent back buffer
 * ({@link BufferedImage}); {@link #present(int[], int, int)} blits the
 * surface pixels into that buffer and schedules an AWT repaint, which
 * then blits the buffer onto the screen — the classic double-buffered
 * scheme that mirrors SDL's {@code SDL_GL_SwapWindow}.</p>
 */
public final class PygameWindow {

    /** The canvas that blits the back buffer onto the screen. */
    public static final class PygameCanvas extends Canvas {
        private final BufferedImage backBuffer;
        private final int[] backBufferPixels;

        PygameCanvas(int width, int height) {
            this.backBuffer = new BufferedImage(
                Math.max(1, width), Math.max(1, height),
                BufferedImage.TYPE_INT_ARGB);
            this.backBufferPixels =
                ((DataBufferInt) backBuffer.getRaster().getDataBuffer()).getData();
            setSize(new Dimension(width, height));
            // ★ Do NOT call setIgnoreRepaint(true) here. ★
            //
            // `setIgnoreRepaint(true)` tells the AWT event queue to stop
            // dispatching repaint requests to this component — which is
            // what a game loop that drives the painting itself would
            // want.  But this class *does* drive the painting itself:
            // `present()` fills the back buffer and then calls
            // `repaint()`.  With the ignore flag set, that `repaint()` is
            // silently dropped, so the window keeps showing whatever was
            // on screen the very first time and never updates again —
            // the classic "the window flashes once and then freezes"
            // symptom.
            //
            // Instead the flag is left at its default (false) so that
            // `repaint()` actually schedules the AWT repaint, and
            // `update()` is overridden to skip the background clearing
            // that would otherwise flicker between frames.
        }

        /** Blit the given ARGB pixels into the back buffer. */
        void updateBuffer(int[] argb, int offset, int w, int h) {
            for (int y = 0; y < h && y < backBufferPixels.length / backBuffer.getWidth(); y++) {
                int src = offset + y * w;
                int dst = y * backBuffer.getWidth();
                System.arraycopy(argb, src, backBufferPixels, dst,
                    Math.min(w, backBuffer.getWidth()));
            }
        }

        @Override
        public void update(Graphics g) {
            paint(g);
        }

        @Override
        public void paint(Graphics g) {
            Graphics2D g2 = (Graphics2D) g;
            g2.setRenderingHint(RenderingHints.KEY_INTERPOLATION,
                RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);
            g2.drawImage(backBuffer, 0, 0, null);
        }
    }

    private final JFrame frame;
    private final PygameCanvas canvas;
    private final int width;
    private final int height;
    private final int flags;
    private final String title;
    private boolean visible;

    public PygameWindow(int width, int height, int flags, String title) {
        this.width = width;
        this.height = height;
        this.flags = flags;
        this.title = title;
        this.frame = new JFrame(title != null ? title : "pygame");
        this.frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
        this.canvas = new PygameCanvas(width, height);
        this.frame.getContentPane().add(canvas);
        this.frame.pack();
        this.frame.setLocationRelativeTo(null);
        this.frame.addWindowListener(new WindowAdapter() {
            @Override public void windowClosing(WindowEvent e) {
                DisplayEnvironment.quit();
            }
        });
    }

    public void show() {
        frame.setVisible(true);
        canvas.setVisible(true);
        visible = true;
    }

    public void hide() {
        frame.setVisible(false);
        visible = false;
    }

    public void dispose() {
        frame.dispose();
        visible = false;
    }

    public void setTitle(String t) {
        frame.setTitle(t);
    }

    public String getTitle() {
        return frame.getTitle();
    }

    public Canvas getCanvas() { return canvas; }
    public JFrame getFrame()   { return frame; }
    public int getWidth()      { return width; }
    public int getHeight()     { return height; }
    public int getFlags()      { return flags; }
    public boolean isVisible() { return visible; }

    /**
     * Push the given surface pixels to the screen.
     *
     * @param argb   the ARGB pixel buffer
     * @param offset the index of the first pixel
     * @param w      the frame width
     * @param h      the frame height
     */
    public void present(int[] argb, int offset, int w, int h) {
        canvas.updateBuffer(argb, offset, w, h);
        canvas.repaint();
    }

    /** Poll the AWT event queue (we use EventQueue instead, this is a
     *  no-op for compatibility). */
    public void pumpEvents() { /* no-op: AWT events handled in event package */ }
}
