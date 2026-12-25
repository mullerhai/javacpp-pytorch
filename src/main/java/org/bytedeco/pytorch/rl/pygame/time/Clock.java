/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.time.Clock.
 */
package org.bytedeco.pytorch.rl.pygame.time;

/**
 * Pure-Java port of pygame.time.Clock. Tracks FPS via {@link #tick(int)}
 * and computes the milliseconds needed to maintain the requested FPS.
 */
public final class Clock {

    private long lastTick = -1;
    private int passedTicks = 0;
    private double fps = 0.0;

    /** Update the clock and compute ms-to-sleep to maintain {@code fps}.
     *  Returns the milliseconds actually slept. */
    public int tick(int fps) {
        long now = System.nanoTime();
        int targetMs = 1000 / Math.max(1, fps);
        if (lastTick < 0) {
            lastTick = now;
            return 0;
        }
        long elapsedMs = (now - lastTick) / 1_000_000L;
        int sleepMs = (int) (targetMs - elapsedMs);
        if (sleepMs > 0) {
            try { Thread.sleep(sleepMs); }
            catch (InterruptedException e) { Thread.currentThread().interrupt(); }
        }
        long newNow = System.nanoTime();
        long frameMs = (newNow - lastTick) / 1_000_000L;
        lastTick = newNow;
        this.fps = frameMs <= 0 ? 0.0 : (1000.0 / frameMs);
        passedTicks++;
        return sleepMs > 0 ? sleepMs : 0;
    }

    public int tick_busy_loop(int fps) { return tick(fps); }

    public double get_fps() { return fps; }
    public int get_time() { return passedTicks; }
}