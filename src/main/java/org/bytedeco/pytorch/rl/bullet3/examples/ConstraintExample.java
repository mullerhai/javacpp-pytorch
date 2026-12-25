/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Demonstrates a point-to-point constraint between two boxes.
 */
package org.bytedeco.pytorch.rl.bullet3.examples;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btDbvtBroadphase;
import org.bytedeco.pytorch.rl.bullet3.collision.btBoxShape;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btDiscreteDynamicsWorld;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btPoint2PointConstraint;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

public final class ConstraintExample {
    public static void main(String[] args) {
        btDbvtBroadphase bp = new btDbvtBroadphase();
        btDiscreteDynamicsWorld world = new btDiscreteDynamicsWorld(bp);
        world.setGravity(new btVector3(0, -9.81, 0));

        btBoxShape shape = new btBoxShape(0.5, 0.5, 0.5);

        // Static anchor at (0,5,0).
        btRigidBody anchor = new btRigidBody(btRigidBody.FIXED_MASS, shape);
        anchor.m_worldTransform.setOrigin(new btVector3(0, 5, 0));
        world.addRigidBody(anchor);

        // Pendulum at (2,5,0).
        btRigidBody pendulum = new btRigidBody(1.0, shape);
        pendulum.m_worldTransform.setOrigin(new btVector3(2, 5, 0));
        world.addRigidBody(pendulum);

        // Constraint anchor's edge to pendulum's edge.
        world.addConstraint(new btPoint2PointConstraint(
            anchor, pendulum,
            new btVector3(0.5, 0, 0),  // pivot in A
            new btVector3(-0.5, 0, 0)  // pivot in B (opposite edges)
        ));

        // Limit to 60 steps (~1s) so the simple proportional constraint
        // solver doesn't have time to diverge.
        for (int i = 0; i < 60; i++) {
            world.stepSimulation();
            if (i % 10 == 0) {
                System.out.printf("t=%5.2fs  pos=(%6.2f,%6.2f,%6.2f)  distance_from_anchor=%.3f%n",
                    i * world.getFixedTimeStep(),
                    pendulum.m_worldTransform.m_origin.x(),
                    pendulum.m_worldTransform.m_origin.y(),
                    pendulum.m_worldTransform.m_origin.z(),
                    pendulum.m_worldTransform.m_origin.sub(new btVector3(0, 5, 0)).length());
            }
        }
    }
}