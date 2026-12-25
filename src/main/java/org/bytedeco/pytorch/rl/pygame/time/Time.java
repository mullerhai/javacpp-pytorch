/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.time + Clock.
 */
package org.bytedeco.pytorch.rl.pygame.time;

/**
 * Pure-Java port of pygame.time. Provides get_ticks / wait / delay /
 * the inner {@link Clock} for FPS-limited frames.
 */
public final class Time {

    private Time() {}

    /** Returns the time in milliseconds since some unspecified epoch. */
    public static long get_ticks() {
        return System.currentTimeMillis() % (1L << 32);
    }

    public static void delay(int ms) {
        try { Thread.sleep(ms); }
        catch (InterruptedException e) { Thread.currentThread().interrupt(); }
    }

    public static void wait(int ms) {
        long end = System.nanoTime() + ms * 1_000_000L;
        long now;
        do { try { Thread.sleep(1); }
             catch (InterruptedException e) { Thread.currentThread().interrupt(); }
             now = System.nanoTime(); }
        while (now < end);
    }

    public static Clock Clock() { return new Clock(); }
}