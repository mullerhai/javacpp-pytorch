/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Event types (port of pygame.event constants).
 */
package org.bytedeco.pytorch.rl.pygame.event;

/**
 * Pure-Java port of pygame.event constants.
 * See {@code pygame.event} for the canonical values.
 */
public final class EventType {
    private EventType() {}

    public static final int QUIT             = 0x100;
    public static final int KEYDOWN          = 0x302;
    public static final int KEYUP            = 0x303;
    public static final int MOUSEMOTION      = 0x400;
    public static final int MOUSEBUTTONDOWN  = 0x401;
    public static final int MOUSEBUTTONUP    = 0x402;
    public static final int MOUSEWHEEL       = 0x404;
    public static final int WINDOWEVENT      = 0x329;
    public static final int USEREVENT        = 0x8000;
}