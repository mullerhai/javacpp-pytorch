/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Benchmark for the rigid-body dynamics layer: spawns N bodies, runs
 * K simulation steps, and reports wall-clock throughput (steps/sec).
 */
package org.bytedeco.pytorch.rl.bullet3.benchmarks;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btDbvtBroadphase;
import org.bytedeco.pytorch.rl.bullet3.collision.btBoxShape;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btDiscreteDynamicsWorld;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

public final class DynamicsBenchmark {

    public static void run(int numBodies, int numSteps) {
        btDbvtBroadphase bp = new btDbvtBroadphase();
        btDiscreteDynamicsWorld world = new btDiscreteDynamicsWorld(bp);
        world.setGravity(new btVector3(0, -9.81, 0));

        btBoxShape shape = new btBoxShape(0.25, 0.25, 0.25);
        // Ground.
        btRigidBody ground = new btRigidBody(btRigidBody.FIXED_MASS, shape);
        ground.m_worldTransform.setOrigin(new btVector3(0, -1, 0));
        world.addRigidBody(ground);

        // Spawn bodies in a 4xN grid.
        int cols = (int) Math.sqrt(numBodies);
        for (int i = 0; i < numBodies; i++) {
            btRigidBody b = new btRigidBody(1.0, shape);
            int cx = i % cols;
            int cz = i / cols;
            b.m_worldTransform.setOrigin(new btVector3(cx * 0.6, 0.5 + i * 0.55, cz * 0.6));
            world.addRigidBody(b);
        }

        // Warmup.
        for (int i = 0; i < 5; i++) world.stepSimulation();

        long t0 = System.nanoTime();
        for (int i = 0; i < numSteps; i++) world.stepSimulation();
        long elapsed = System.nanoTime() - t0;

        double sps = numSteps / (elapsed / 1e9);
        System.out.printf("Dynamics: %d bodies, %d steps -> %.0f steps/sec (%.2f ms/step)%n",
            numBodies + 1, numSteps, sps, (elapsed / 1e6) / numSteps);
    }

    public static void main(String[] args) {
        run(20, 100);
        run(50, 100);
    }
}