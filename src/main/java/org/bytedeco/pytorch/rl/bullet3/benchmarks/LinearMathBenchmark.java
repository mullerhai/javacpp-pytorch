/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Benchmark for the bullet3 LinearMath port: measures throughput of the
 * core operations against naive reference implementations.
 */
package org.bytedeco.pytorch.rl.bullet3.benchmarks;

import java.util.Random;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btQuaternion;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btScalar;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Micro-benchmark that exercises every public operation of the
 * {@code linearmath} package. Designed to be invoked from the command
 * line (the example runner will pick it up too).
 */
public final class LinearMathBenchmark {

    private static final int N = 200_000;

    public static void main(String[] args) {
        System.out.println("bullet3 LinearMath benchmark, N=" + N);
        benchVector3();
        benchQuaternion();
        benchMatrix3x3();
        benchTransform();
    }

    private static void benchVector3() {
        Random r = new Random(42);
        btVector3[] vs = new btVector3[N];
        for (int i = 0; i < N; i++) {
            vs[i] = new btVector3(r.nextDouble(), r.nextDouble(), r.nextDouble());
        }
        long t0 = System.nanoTime();
        double sum = 0.0;
        for (int i = 0; i + 1 < N; i++) {
            sum += vs[i].dot(vs[i + 1]);
            vs[i].add(vs[i + 1]);
            vs[i].normalize();
        }
        long t1 = System.nanoTime();
        double ms = (t1 - t0) / 1.0e6;
        System.out.printf("btVector3 add+dot+normalize : %,d ops in %.2f ms (checksum=%.4f)%n",
            N - 1, ms, sum);
    }

    private static void benchQuaternion() {
        Random r = new Random(7);
        btQuaternion[] qs = new btQuaternion[N];
        for (int i = 0; i < N; i++) {
            btVector3 axis = new btVector3(r.nextDouble() - 0.5,
                                           r.nextDouble() - 0.5,
                                           r.nextDouble() - 0.5).normalize();
            double angle = (r.nextDouble() - 0.5) * 2.0 * btScalar.SIMD_PI;
            qs[i] = new btQuaternion(axis, angle);
        }
        long t0 = System.nanoTime();
        for (int i = 0; i + 1 < N; i++) {
            qs[i].mul(qs[i + 1]).normalize();
        }
        long t1 = System.nanoTime();
        System.out.printf("btQuaternion mul+normalize : %,d ops in %.2f ms%n",
            N - 1, (t1 - t0) / 1.0e6);

        btVector3 v = new btVector3(1, 2, 3);
        long t2 = System.nanoTime();
        double cx = 0, cy = 0, cz = 0;
        for (int i = 0; i < N; i++) {
            btVector3 rotated = qs[i].rotate(v);
            cx += rotated.x(); cy += rotated.y(); cz += rotated.z();
        }
        long t3 = System.nanoTime();
        System.out.printf("btQuaternion rotate        : %,d ops in %.2f ms (checksum=%.4f)%n",
            N, (t3 - t2) / 1.0e6, cx + cy + cz);
    }

    private static void benchMatrix3x3() {
        Random r = new Random(11);
        btMatrix3x3[] ms = new btMatrix3x3[N];
        for (int i = 0; i < N; i++) {
            btVector3 axis = new btVector3(r.nextDouble() - 0.5,
                                           r.nextDouble() - 0.5,
                                           r.nextDouble() - 0.5).normalize();
            ms[i] = new btMatrix3x3(new btQuaternion(axis,
                                                     (r.nextDouble() - 0.5) * 2.0 * btScalar.SIMD_PI));
        }
        long t0 = System.nanoTime();
        for (int i = 0; i + 1 < N; i++) {
            ms[i].mul(ms[i + 1]);
        }
        long t1 = System.nanoTime();
        System.out.printf("btMatrix3x3 mul            : %,d ops in %.2f ms%n",
            N - 1, (t1 - t0) / 1.0e6);

        btVector3 v = new btVector3(1, 2, 3);
        long t2 = System.nanoTime();
        double cx = 0, cy = 0, cz = 0;
        for (int i = 0; i < N; i++) {
            btVector3 transformed = ms[i].transform(v);
            cx += transformed.x(); cy += transformed.y(); cz += transformed.z();
        }
        long t3 = System.nanoTime();
        System.out.printf("btMatrix3x3 transform      : %,d ops in %.2f ms (checksum=%.4f)%n",
            N, (t3 - t2) / 1.0e6, cx + cy + cz);
    }

    private static void benchTransform() {
        Random r = new Random(17);
        btTransform[] ts = new btTransform[N];
        for (int i = 0; i < N; i++) {
            btVector3 axis = new btVector3(r.nextDouble() - 0.5,
                                           r.nextDouble() - 0.5,
                                           r.nextDouble() - 0.5).normalize();
            ts[i] = new btTransform(
                new btQuaternion(axis, (r.nextDouble() - 0.5) * 2.0 * btScalar.SIMD_PI),
                new btVector3(r.nextDouble() * 100, r.nextDouble() * 100, r.nextDouble() * 100));
        }
        long t0 = System.nanoTime();
        for (int i = 0; i + 1 < N; i++) {
            ts[i].mul(ts[i + 1]);
        }
        long t1 = System.nanoTime();
        System.out.printf("btTransform mul            : %,d ops in %.2f ms%n",
            N - 1, (t1 - t0) / 1.0e6);

        btVector3 v = new btVector3(1, 2, 3);
        long t2 = System.nanoTime();
        double cx = 0, cy = 0, cz = 0;
        for (int i = 0; i < N; i++) {
            btVector3 transformed = ts[i].transform(v);
            cx += transformed.x(); cy += transformed.y(); cz += transformed.z();
        }
        long t3 = System.nanoTime();
        System.out.printf("btTransform transform      : %,d ops in %.2f ms (checksum=%.4f)%n",
            N, (t3 - t2) / 1.0e6, cx + cy + cz);

        long t4 = System.nanoTime();
        for (int i = 0; i < N; i++) {
            ts[i].getInverse();
        }
        long t5 = System.nanoTime();
        System.out.printf("btTransform getInverse     : %,d ops in %.2f ms%n",
            N, (t5 - t4) / 1.0e6);
    }
}