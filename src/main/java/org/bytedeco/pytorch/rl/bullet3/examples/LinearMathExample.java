/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Concrete example for the bullet3 LinearMath port: a simple "robot arm"
 * composed of two rigid transforms. Demonstrates forward kinematics,
 * inverse kinematics-style composition, and quaternion-to-matrix
 * round-trip.
 */
package org.bytedeco.pytorch.rl.bullet3.examples;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btMatrix3x3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btQuaternion;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btScalar;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Forward-kinematics demo using only the {@code linearmath} package.
 * Run with: {@code java org.bytedeco.pytorch.bullet3.examples.LinearMathExample}.
 */
public final class LinearMathExample {
    public static void main(String[] args) {
        // Two-link arm: link 0 is the base, link 1 attaches 1.5 units up
        // along link 0's local Z axis with a 30 deg pitch.
        btTransform base = new btTransform(btQuaternion.IDENTITY, btVector3.ZERO);
        btTransform link0 = new btTransform(
            new btQuaternion(btVector3.Y_AXIS, btScalar.SIMD_PI / 6), // 30 deg
            new btVector3(0, 0, 0.5));
        btTransform link1 = new btTransform(
            new btQuaternion(btVector3.X_AXIS, btScalar.SIMD_PI / 4), // 45 deg
            new btVector3(0, 0, 1.5));

        btTransform endEffector = base.copy().mul(link0).mul(link1);
        System.out.println("End-effector world transform:");
        System.out.println(endEffector);
        System.out.println("End-effector origin = " + endEffector.m_origin);

        // Verify quaternion-to-matrix round-trip
        btQuaternion q = endEffector.getRotation();
        btMatrix3x3 recovered = new btMatrix3x3(q);
        System.out.println("\nRecovered rotation matrix:\n" + recovered);

        // Verify: applying the recovered rotation to a unit vector gives
        // the same result as applying the original transform's basis.
        btVector3 testPoint = new btVector3(1, 0, 0);
        btVector3 a = recovered.transform(testPoint);
        btVector3 b = endEffector.m_basis.transform(testPoint);
        double err = a.distance(b);
        System.out.printf("Rotation round-trip error: %.2e%n", err);
    }
}