/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Demonstrates a simple rigid-body simulation: a 1m³ cube falling
 * under gravity onto a static ground plane.
 */
package org.bytedeco.pytorch.rl.bullet3.examples;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btDbvtBroadphase;
import org.bytedeco.pytorch.rl.bullet3.collision.btBoxShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btStaticPlaneShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btDiscreteDynamicsWorld;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;

public final class FallingBoxExample {
    public static void main(String[] args) {
        btDbvtBroadphase bp = new btDbvtBroadphase();
        btDiscreteDynamicsWorld world = new btDiscreteDynamicsWorld(bp);
        world.setGravity(new btVector3(0, -9.81, 0));

        // Static ground plane at y = 0 with upward normal.
        btStaticPlaneShape ground = new btStaticPlaneShape(new btVector3(0, 1, 0), 0);
        btRigidBody groundBody = new btRigidBody(btRigidBody.FIXED_MASS, ground);
        groundBody.m_worldTransform.setIdentity();
        world.addRigidBody(groundBody);

        // Falling cube.
        btBoxShape boxShape = new btBoxShape(0.5, 0.5, 0.5);
        btRigidBody box = new btRigidBody(1.0, boxShape);
        box.m_worldTransform.setOrigin(new btVector3(0, 5, 0));
        world.addRigidBody(box);

        // 240 steps (~4 seconds at 60Hz).
        for (int i = 0; i < 240; i++) {
            world.stepSimulation();
            if (i % 30 == 0) {
                btTransform t = box.m_worldTransform;
                System.out.printf("t=%5.2fs pos=(%6.2f, %6.2f, %6.2f)%n",
                    i * world.getFixedTimeStep(),
                    t.m_origin.x(), t.m_origin.y(), t.m_origin.z());
            }
        }
        System.out.println("Final y: " + box.m_worldTransform.m_origin.y());
    }

    public static double getFixedTimeStep() {
        // convenience accessor used above; mirrors world.setFixedTimeStep
        return 1.0 / 60.0;
    }
}