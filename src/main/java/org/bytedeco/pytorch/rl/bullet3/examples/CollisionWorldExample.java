/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Example program that builds a small world of colliding objects and
 * runs collision detection, printing the discovered overlap pairs.
 */
package org.bytedeco.pytorch.rl.bullet3.examples;

import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btDbvtBroadphase;
import org.bytedeco.pytorch.rl.bullet3.collision.btBoxShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionWorld;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Builds a world with several spheres and boxes, then queries for
 * overlapping pairs and prints the contact info.
 */
public final class CollisionWorldExample {

    public static void main(String[] args) {
        btDbvtBroadphase bp = new btDbvtBroadphase();
        btCollisionWorld world = new btCollisionWorld(bp);

        // Two overlapping spheres.
        btCollisionObject s1 = makeSphere(0, 0, 0, 1.0);
        btCollisionObject s2 = makeSphere(0.5, 0, 0, 1.0);
        // One isolated sphere.
        btCollisionObject s3 = makeSphere(10, 0, 0, 1.0);
        // A box at origin (touches sphere).
        btCollisionObject box = makeBox(1.5, 0, 0, 0.5, 0.5, 0.5);
        // Another box far away.
        btCollisionObject box2 = makeBox(-5, -5, 0, 0.4, 0.4, 0.4);

        world.addCollisionObject(s1);
        world.addCollisionObject(s2);
        world.addCollisionObject(s3);
        world.addCollisionObject(box);
        world.addCollisionObject(box2);

        List<btPersistentManifold> manifolds = world.performDiscreteCollisionDetection();

        System.out.println("Found " + manifolds.size() + " overlap pairs:");
        for (btPersistentManifold m : manifolds) {
            btCollisionObject a = (btCollisionObject) m.m_body0;
            btCollisionObject b = (btCollisionObject) m.m_body1;
            System.out.printf("  %s @ (%5.2f,%5.2f,%5.2f) <-> %s @ (%5.2f,%5.2f,%5.2f)%n",
                a.m_shape.getClass().getSimpleName(),
                a.m_worldTransform.m_origin.x(),
                a.m_worldTransform.m_origin.y(),
                a.m_worldTransform.m_origin.z(),
                b.m_shape.getClass().getSimpleName(),
                b.m_worldTransform.m_origin.x(),
                b.m_worldTransform.m_origin.y(),
                b.m_worldTransform.m_origin.z());
        }
    }

    private static btCollisionObject makeSphere(double x, double y, double z, double r) {
        btCollisionObject o = new btCollisionObject(new btSphereShape(r));
        o.m_worldTransform.setOrigin(new btVector3(x, y, z));
        return o;
    }

    private static btCollisionObject makeBox(double x, double y, double z,
                                             double hx, double hy, double hz) {
        btCollisionObject o = new btCollisionObject(new btBoxShape(hx, hy, hz));
        o.m_worldTransform.setOrigin(new btVector3(x, y, z));
        return o;
    }
}