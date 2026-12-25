/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Example program exercising every collision-shape primitive: builds a
 * small "robot" with a sphere, three box links, and a static ground
 * plane, then computes their world AABBs and inertia tensors and prints
 * them out.
 */
package org.bytedeco.pytorch.rl.bullet3.examples;

import org.bytedeco.pytorch.rl.bullet3.collision.btBoxShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btCapsuleShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btCompoundShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btConeShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btConvexHullShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btCylinderShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btStaticPlaneShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btTriangleMesh;
import org.bytedeco.pytorch.rl.bullet3.collision.btTriangleMeshShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Prints AABBs and inertia tensors for every supported primitive
 * collision shape, plus a compound "robot" example.
 *
 * Run with: {@code java org.bytedeco.pytorch.bullet3.examples.CollisionShapesExample}.
 */
public final class CollisionShapesExample {
    public static void main(String[] args) {
        // The ground plane: y >= 0.
        printShape("GroundPlane",
            new btStaticPlaneShape(new btVector3(0, 1, 0), 0.0));

        // 1m sphere.
        printShape("Sphere", new btSphereShape(1.0));

        // 2x1x3 box.
        printShape("Box", new btBoxShape(2.0, 1.0, 3.0));

        // Cylinder radius 0.5, height 2.0 (along Y).
        printShape("Cylinder", new btCylinderShape(0.5, 2.0));

        // Capsule.
        printShape("Capsule", new btCapsuleShape(0.3, 1.0));

        // Cone.
        printShape("Cone", new btConeShape(0.8, 1.6));

        // Convex hull — tetrahedron.
        btVector3[] tetra = new btVector3[] {
            new btVector3(1, 1, 1),
            new btVector3(-1, -1, 1),
            new btVector3(-1, 1, -1),
            new btVector3(1, -1, -1)
        };
        printShape("ConvexHull(tetra)", new btConvexHullShape(tetra));

        // Triangle mesh — two triangles forming a quad.
        btTriangleMesh mesh = new btTriangleMesh();
        mesh.addTriangle(new btVector3(0, 0, 0),
                         new btVector3(1, 0, 0),
                         new btVector3(1, 1, 0));
        mesh.addTriangle(new btVector3(0, 0, 0),
                         new btVector3(1, 1, 0),
                         new btVector3(0, 1, 0));
        printShape("TriangleMesh(quad)", new btTriangleMeshShape(mesh));

        // Compound body: a sphere body with a boxy "head".
        btCompoundShape robot = new btCompoundShape();
        robot.addChildShape(
            new btTransform(),
            new btSphereShape(0.5));
        btTransform headLocal = new btTransform();
        headLocal.setOrigin(new btVector3(0, 0.7, 0));
        robot.addChildShape(headLocal, new btBoxShape(0.4, 0.4, 0.4));
        printShape("Robot(Compound)", robot);
    }

    private static void printShape(String name, btCollisionShape shape) {
        btTransform id = new btTransform();
        id.setIdentity();
        btVector3 mn = new btVector3();
        btVector3 mx = new btVector3();
        shape.getAabb(id, mn, mx);
        btVector3 inertia = new btVector3();
        shape.calculateLocalInertia(1.0, inertia);
        System.out.printf("%-22s type=%-20s aabb=[(%.3f,%.3f,%.3f),(%.3f,%.3f,%.3f)] "
                        + "inertia=(%.3f,%.3f,%.3f) bsr=%.3f%n",
            name,
            shape.getShapeType(),
            mn.x(), mn.y(), mn.z(),
            mx.x(), mx.y(), mx.z(),
            inertia.x(), inertia.y(), inertia.z(),
            shape.boundingSphereRadius());
    }
}