/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Micro-benchmark suite for the pygame Java port.
 */
package org.bytedeco.pytorch.rl.pygame.benchmarks;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.draw.Draw;
import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;
import org.bytedeco.pytorch.rl.pygame.transform.Transform;

/**
 * Simple in-JVM micro-benchmarks. The methods print throughput
 * numbers and are intended to be runnable on any machine.
 */
public final class PygameBenchmark {

    private static final int WARMUP = 5;
    private static final int ITER   = 100;

    private PygameBenchmark() {}

    public static void main(String[] args) {
        benchmarkFill();
        benchmarkBlit();
        benchmarkDrawRect();
        benchmarkDrawCircle();
        benchmarkRectCollide();
        benchmarkTransformRotate();
    }

    public static void benchmarkFill() {
        Surface s = new Surface(1920, 1080);
        for (int w = 0; w < WARMUP; w++) s.fill(new Color(0, 0, 0));
        long t0 = System.nanoTime();
        for (int i = 0; i < ITER; i++) s.fill(new Color(0, 0, 0));
        long elapsed = System.nanoTime() - t0;
        double ms = elapsed / 1e6 / ITER;
        double megapix = 1920.0 * 1080.0 / 1e6;
        System.out.printf("Fill 1920x1080: %.3f ms (%.2f MPix/s)%n",
            ms, megapix * 1000.0 / ms);
    }

    public static void benchmarkBlit() {
        Surface dst = new Surface(800, 600);
        Surface src = new Surface(80, 60);
        src.fill(new Color(128, 200, 64));
        for (int w = 0; w < WARMUP; w++) dst.blit(src, 100, 100);
        long t0 = System.nanoTime();
        for (int i = 0; i < ITER * 100; i++) dst.blit(src, 100, 100);
        long elapsed = System.nanoTime() - t0;
        double ms = elapsed / 1e6 / (ITER * 100);
        System.out.printf("Blit 80x60 -> 800x600: %.3f ms%n", ms);
    }

    public static void benchmarkDrawRect() {
        Surface s = new Surface(800, 600);
        Color c = new Color(255, 0, 0);
        Rect r = new Rect(100, 100, 200, 200);
        for (int w = 0; w < WARMUP; w++) Draw.rect(s, c, r);
        long t0 = System.nanoTime();
        for (int i = 0; i < ITER * 100; i++) Draw.rect(s, c, r);
        long elapsed = System.nanoTime() - t0;
        double ms = elapsed / 1e6 / (ITER * 100);
        System.out.printf("Draw.rect (filled, 200x200): %.3f ms%n", ms);
    }

    public static void benchmarkDrawCircle() {
        Surface s = new Surface(800, 600);
        Color c = new Color(0, 255, 0);
        for (int w = 0; w < WARMUP; w++)
            Draw.circle(s, c, 400, 300, 100);
        long t0 = System.nanoTime();
        for (int i = 0; i < ITER * 10; i++)
            Draw.circle(s, c, 400, 300, 100);
        long elapsed = System.nanoTime() - t0;
        double ms = elapsed / 1e6 / (ITER * 10);
        System.out.printf("Draw.circle (r=100): %.3f ms%n", ms);
    }

    public static void benchmarkRectCollide() {
        Rect a = new Rect(0, 0, 100, 100);
        Rect b = new Rect(50, 50, 100, 100);
        for (int w = 0; w < WARMUP; w++) a.colliderect(b);
        long t0 = System.nanoTime();
        for (int i = 0; i < ITER * 10000; i++) a.colliderect(b);
        long elapsed = System.nanoTime() - t0;
        double ns = (double) elapsed / (ITER * 10000);
        System.out.printf("Rect.colliderect: %.0f ns/call%n", ns);
    }

    public static void benchmarkTransformRotate() {
        Surface s = new Surface(64, 64);
        s.fill(new Color(255, 255, 255));
        for (int w = 0; w < WARMUP; w++) Transform.rotate(s, 45);
        long t0 = System.nanoTime();
        for (int i = 0; i < ITER; i++) Transform.rotate(s, 45);
        long elapsed = System.nanoTime() - t0;
        double ms = elapsed / 1e6 / ITER;
        System.out.printf("Transform.rotate 64x64: %.3f ms%n", ms);
    }
}