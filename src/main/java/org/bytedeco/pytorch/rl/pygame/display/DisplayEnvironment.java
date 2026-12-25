/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Singleton replacement for pygame's C global display state.
 */
package org.bytedeco.pytorch.rl.pygame.display;

import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Pure-Java singleton holding the active window and the currently bound
 * screen surface. Replaces the SDL-style globals pygame used to
 * expose via {@code pg_GetDefaultWindow()} etc.
 */
public final class DisplayEnvironment {

    private static volatile PygameWindow window;
    private static volatile Surface screenSurface;
    private static volatile boolean initialized;
    private static volatile String lastError = "";
    private static final Object LOCK = new Object();

    private DisplayEnvironment() {}

    public static PygameWindow getWindow() {
        synchronized (LOCK) { return window; }
    }
    public static void setWindow(PygameWindow w) {
        synchronized (LOCK) { window = w; }
    }
    public static Surface getScreenSurface() {
        synchronized (LOCK) { return screenSurface; }
    }
    public static void setScreenSurface(Surface s) {
        synchronized (LOCK) { screenSurface = s; }
    }
    public static boolean isInitialized() {
        synchronized (LOCK) { return initialized; }
    }
    public static void init() {
        synchronized (LOCK) {
            // Touch Toolkit to ensure AWT is initialized.
            java.awt.Toolkit.getDefaultToolkit();
            initialized = true;
        }
    }
    public static void quit() {
        synchronized (LOCK) {
            if (window != null) window.dispose();
            window = null;
            screenSurface = null;
            initialized = false;
        }
    }
    public static String getLastError() {
        synchronized (LOCK) { return lastError; }
    }
    public static void setLastError(String e) {
        synchronized (LOCK) { lastError = e; }
    }
}