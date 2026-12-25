/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Main entry point for the pygame Java port. Mirrors pygame's top-level
 * module with init/quit/version/register_quit semantics.
 */
package org.bytedeco.pytorch.rl.pygame;

import org.bytedeco.pytorch.rl.pygame.display.DisplayEnvironment;

/**
 * Top-level facade for the pygame Java port. Mirrors
 * {@code pygame.init()}, {@code pygame.quit()}, {@code pygame.version.ver},
 * and {@code pygame.register_quit()} from the Python API.
 */
public final class Pygame {
    public static final String VERSION = "2.5.0-java";
    public static final String SDL_VERSION = "java.awt";
    private static boolean initialized = false;

    private Pygame() {}

    public static void init() {
        if (!initialized) {
            DisplayEnvironment.init();
            initialized = true;
        }
    }

    public static void quit() {
        DisplayEnvironment.quit();
        initialized = false;
    }

    public static boolean getInit() {
        return initialized;
    }

    /** A no-op shutdown hook registrar (Python's
     *  {@code pygame.register_quit(func)}). Java cleans up via
     *  {@link #quit()} explicitly. */
    public static void registerQuit(Runnable func) {
        Runtime.getRuntime().addShutdownHook(new Thread(func::run));
    }

    public static String getError() {
        return DisplayEnvironment.getLastError();
    }
}