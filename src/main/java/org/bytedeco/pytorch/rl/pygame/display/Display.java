/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Module-level static API mirroring pygame.display.
 */
package org.bytedeco.pytorch.rl.pygame.display;

import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Pure-Java port of pygame.display: init/set_mode/get_surface/flip/
 * update/set_caption/get_caption/set_icon/get_init/info.
 */
public final class Display {

    public static final int SWSURFACE  = 0x00000000;
    public static final int HWSURFACE  = 0x00000001;
    public static final int OPENGL     = 0x00000002;
    public static final int RESIZABLE  = 0x00000004;
    public static final int NOFRAME    = 0x00000008;
    public static final int DOUBLEBUF  = 0x00000010;
    public static final int FULLSCREEN = 0x00000020;
    public static final int SCALED     = 0x00000200;

    private Display() {}

    public static void init() {
        DisplayEnvironment.init();
    }

    public static void quit() {
        DisplayEnvironment.quit();
    }

    public static boolean getInit() {
        return DisplayEnvironment.isInitialized();
    }

    public static Surface set_mode(int width, int height) {
        return set_mode(width, height, 0, "");
    }

    public static Surface set_mode(int width, int height, int flags) {
        return set_mode(width, height, flags, "");
    }

    public static Surface set_mode(int width, int height, int flags, String title) {
        DisplayEnvironment.init();
        if (DisplayEnvironment.getWindow() != null) {
            DisplayEnvironment.getWindow().dispose();
        }
        PygameWindow window = new PygameWindow(width, height, flags, title);
        DisplayEnvironment.setWindow(window);
        window.show();
        Surface screen = new Surface(width, height);
        DisplayEnvironment.setScreenSurface(screen);
        return screen;
    }

    public static Surface get_surface() {
        return DisplayEnvironment.getScreenSurface();
    }

    public static PygameWindow get_window() {
        return DisplayEnvironment.getWindow();
    }

    public static void flip() {
        // In a headless environment the screen surface just renders to
        // its internal buffer; if a window is bound, blit it to the
        // canvas. This is a simplified version of pygame.display.flip().
        Surface screen = DisplayEnvironment.getScreenSurface();
        if (screen != null) screen.present();
    }

    public static void update() {
        flip();
    }

    public static void update(java.awt.Rectangle r) {
        flip();
    }

    public static void set_caption(String title) {
        set_caption(title, "");
    }

    public static void set_caption(String title, String icon) {
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w != null) w.setTitle(title != null ? title : "");
    }

    public static String[] get_caption() {
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w == null) return new String[] { "", "" };
        return new String[] { w.getTitle(), "" };
    }

    public static void set_icon(Surface icon) {
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w != null && icon != null) {
            w.getFrame().setIconImage(icon.toBufferedImage());
        }
    }

    /** Static info object (analog of pygame.display.Info()). */
    public static VideoInfo info() {
        return new VideoInfo();
    }

    /** Lightweight value object mirroring pygame.display.Info(). */
    public static final class VideoInfo {
        public int current_w = 0;
        public int current_h = 0;
        public int bitsize   = 32;
        public int bytesize  = 4;
        public int flags     = 0;
        public int hw        = 0;
        public int wm        = 1;       // window manager available
        public boolean blit_hw = false; // no hw-accel in the Java port
        public boolean blit_sw = true;

        @Override public String toString() {
            return "VideoInfo(" + current_w + "x" + current_h + ")";
        }
    }
}