/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Keyboard constants (K_*) used by pygame.key.
 *
 * We use the AWT VK_* codes directly; the mapping is 1:1 for ASCII
 * and modifier keys. pygame.name() and pygame.key.name() are mapped
 * to a small Java-friendly lookup table.
 */
package org.bytedeco.pytorch.rl.pygame.key;

import java.awt.event.KeyEvent;

/**
 * Pure-Java port of pygame's K_* constants (a subset covering letters,
 * digits, function keys, and modifiers).
 */
public final class KeyConstants {

    private KeyConstants() {}

    public static final int K_TAB       = KeyEvent.VK_TAB;
    public static final int K_RETURN    = KeyEvent.VK_ENTER;
    public static final int K_ESCAPE    = KeyEvent.VK_ESCAPE;
    public static final int K_BACKSPACE = KeyEvent.VK_BACK_SPACE;
    public static final int K_SPACE     = KeyEvent.VK_SPACE;

    public static final int K_F1  = KeyEvent.VK_F1;
    public static final int K_F2  = KeyEvent.VK_F2;
    public static final int K_F3  = KeyEvent.VK_F3;
    public static final int K_F4  = KeyEvent.VK_F4;
    public static final int K_F5  = KeyEvent.VK_F5;
    public static final int K_F6  = KeyEvent.VK_F6;
    public static final int K_F7  = KeyEvent.VK_F7;
    public static final int K_F8  = KeyEvent.VK_F8;
    public static final int K_F9  = KeyEvent.VK_F9;
    public static final int K_F10 = KeyEvent.VK_F10;
    public static final int K_F11 = KeyEvent.VK_F11;
    public static final int K_F12 = KeyEvent.VK_F12;

    public static final int K_LEFT  = KeyEvent.VK_LEFT;
    public static final int K_RIGHT = KeyEvent.VK_RIGHT;
    public static final int K_UP    = KeyEvent.VK_UP;
    public static final int K_DOWN  = KeyEvent.VK_DOWN;

    public static final int K_LSHIFT   = KeyEvent.VK_SHIFT;
    public static final int K_RSHIFT   = KeyEvent.VK_SHIFT;
    public static final int K_LCTRL    = KeyEvent.VK_CONTROL;
    public static final int K_RCTRL    = KeyEvent.VK_CONTROL;
    public static final int K_LALT     = KeyEvent.VK_ALT;
    public static final int K_RALT     = KeyEvent.VK_ALT;

    /** Map an AWT key code to a human-readable name. */
    public static String name(int code) {
        try {
            return KeyEvent.getKeyText(code);
        } catch (Exception e) {
            return "unknown(" + code + ")";
        }
    }
}