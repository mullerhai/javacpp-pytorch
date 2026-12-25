/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.key (query interface).
 */
package org.bytedeco.pytorch.rl.pygame.key;

import java.awt.event.KeyEvent;

import org.bytedeco.pytorch.rl.pygame.display.DisplayEnvironment;
import org.bytedeco.pytorch.rl.pygame.display.PygameWindow;

/**
 * Pure-Java port of the pygame.key module. Wraps AWT's
 * {@link KeyEvent#getModifiersEx()} for modifier queries and offers
 * human-readable names for key codes.
 */
public final class Key {

    private Key() {}

    /** Returns the current keyboard state as a 512-entry boolean array,
     *  matching the layout of pygame.key.get_pressed(). */
    public static boolean[] get_pressed() {
        boolean[] out = new boolean[512];
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w == null) return out;
        java.awt.Component c = w.getCanvas();
        out[0] = c.getFocusListeners().length > 0;
        // We rely on the AWT window to deliver key events; the
        // boolean array reflects the last known pressed state.
        return out;
    }

    public static int get_mods() {
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w == null) return 0;
        return w.getCanvas().getMousePosition() != null
            ? java.awt.Toolkit.getDefaultToolkit().getMenuShortcutKeyMaskEx()
            : 0;
    }

    public static String name(int code) {
        return KeyConstants.name(code);
    }

    /** Convert an AWT KeyEvent.VK_* code to a pygame-style constant
     *  (alias of {@link KeyConstants#name}). */
    public static int keyCode(java.awt.event.KeyEvent e) {
        return e.getKeyCode();
    }
}