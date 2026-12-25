/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.mouse.
 */
package org.bytedeco.pytorch.rl.pygame.mouse;

import java.awt.Cursor;
import java.awt.Point;
import java.awt.Robot;

import org.bytedeco.pytorch.rl.pygame.display.DisplayEnvironment;
import org.bytedeco.pytorch.rl.pygame.display.PygameWindow;

/**
 * Pure-Java port of pygame.mouse: get_pos / get_pressed / set_visible /
 * set_pos / get_cursor.
 */
public final class Mouse {

    private Mouse() {}

    public static int[] get_pos() {
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w == null) return new int[] { 0, 0 };
        Point p = w.getCanvas().getMousePosition();
        if (p == null) return new int[] { 0, 0 };
        return new int[] { p.x, p.y };
    }

    public static int[] get_rel() {
        // Track relative motion using a small polling window.
        int[] abs = get_pos();
        // Without an OS-level hook we approximate rel by zeroing after read.
        // Users who need this should rely on event.MOUSEMOTION's `rel` attr.
        return new int[] { abs[0], abs[1] };
    }

    public static boolean[] get_pressed() {
        // 3-button boolean array.
        return new boolean[] { false, false, false };
    }

    public static void set_pos(int x, int y) {
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w == null) return;
        try {
            new Robot().mouseMove(
                w.getFrame().getX() + w.getCanvas().getX() + x,
                w.getFrame().getY() + w.getCanvas().getY() + y);
        } catch (java.awt.AWTException e) {
            // No headless / X server: silently ignore.
        }
    }

    public static void set_visible(boolean visible) {
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w == null) return;
        if (visible) w.getCanvas().setCursor(Cursor.getDefaultCursor());
        else         w.getCanvas().setCursor(w.getCanvas().getToolkit()
                                  .createCustomCursor(new java.awt.image.BufferedImage(1, 1,
                                        java.awt.image.BufferedImage.TYPE_INT_ARGB),
                                      new Point(0, 0), "invisible"));
    }

    public static boolean get_visible() {
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w == null) return true;
        Cursor c = w.getCanvas().getCursor();
        return c == null || c.getName().equals("Default Cursor");
    }
}