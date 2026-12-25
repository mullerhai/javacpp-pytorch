/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Micro-benchmark for the bullet3 collision-shape port. Run with:
 * {@code java org.bytedeco.pytorch.bullet3.benchmarks.CollisionShapesBenchmark}.
 */
package org.bytedeco.pytorch.rl.bullet3.benchmarks;

import org.bytedeco.pytorch.rl.bullet3.collision.btBoxShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btCapsuleShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btConeShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btConvexHullShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btConvexInternalShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btCylinderShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Times AABB, support, and inertia-tensor operations for the common
 * primitive shapes. Times are wall-clock; absolute numbers depend on
 * hardware, but the ratios are useful for relative comparison.
 */
public final class CollisionShapesBenchmark {

    private static final int N = 1_000_000;

    public static void main(String[] args) {
        System.out.println("bullet3 collision-shape benchmark, N=" + N);
        benchAabb("Box(2,1,3)", new btBoxShape(2.0, 1.0, 3.0));
        benchAabb("Sphere(1)", new btSphereShape(1.0));
        benchAabb("Capsule(0.5,2)", new btCapsuleShape(0.5, 2.0));
        benchAabb("Cylinder(0.5,2)", new btCylinderShape(0.5, 2.0));
        benchAabb("Cone(1,2)", new btConeShape(1.0, 2.0));
        System.out.println();
        benchSupport(new btBoxShape(2.0, 1.0, 3.0));
        benchSupport(new btSphereShape(1.0));
        benchSupport(new btCylinderShape(0.5, 2.0));
        benchSupport(new btCapsuleShape(0.5, 2.0));
        System.out.println();
        benchHullSupport();
        benchInertia();
    }

    private static void benchAabb(String name, btCollisionShape s) {
        btTransform t = new btTransform();
        btVector3 mn = new btVector3();
        btVector3 mx = new btVector3();
        long t0 = System.nanoTime();
        for (int i = 0; i < N; i++) s.getAabb(t, mn, mx);
        long t1 = System.nanoTime();
        System.out.printf("%-22s getAabb       : %,d ops in %.2f ms%n", name, N, (t1 - t0) / 1e6);
    }

    private static void benchSupport(btConvexInternalShape s) {
        btVector3 v = new btVector3(1, 2, 3);
        long t0 = System.nanoTime();
        double sx = 0, sy = 0, sz = 0;
        for (int i = 0; i < N; i++) {
            btVector3 sup = s.localGetSupportingVertexWithoutMargin(v);
            sx += sup.x(); sy += sup.y(); sz += sup.z();
        }
        long t1 = System.nanoTime();
        System.out.printf("%-22s support       : %,d ops in %.2f ms (checksum=%.4f)%n",
            s.getClass().getSimpleName(), N, (t1 - t0) / 1e6, sx + sy + sz);
    }

    private static void benchHullSupport() {
        btVector3[] verts = new btVector3[200];
        for (int i = 0; i < verts.length; i++) {
            verts[i] = new btVector3(Math.sin(i), Math.cos(i * 0.3), Math.sin(i * 0.7));
        }
        btConvexHullShape hull = new btConvexHullShape(verts);
        btVector3 v = new btVector3(1, 1, 1);
        long t0 = System.nanoTime();
        double sx = 0;
        for (int i = 0; i < N; i++) {
            btVector3 sup = hull.localGetSupportingVertexWithoutMargin(v);
            sx += sup.x();
        }
        long t1 = System.nanoTime();
        System.out.printf("%-22s support       : %,d ops in %.2f ms (checksum=%.4f)%n",
            "ConvexHull(200)", N, (t1 - t0) / 1e6, sx);
    }

    private static void benchInertia() {
        btVector3 inertia = new btVector3();
        btBoxShape box = new btBoxShape(2, 1, 3);
        long t0 = System.nanoTime();
        double s = 0;
        for (int i = 0; i < N; i++) {
            box.calculateLocalInertia(1.0, inertia);
            s += inertia.x();
        }
        long t1 = System.nanoTime();
        System.out.printf("%-22s inertiaTensor : %,d ops in %.2f ms (checksum=%.4f)%n",
            "Box", N, (t1 - t0) / 1e6, s);
    }
}