/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Bullet3-backed robot arm environment.
 *
 * A planar 2-DOF arm constructed from rigid bodies connected by
 * point-to-point constraints. The agent applies torques to the
 * two joints which the point-to-point constraints transmit as
 * constraint forces.
 *
 * Differences vs. RobotArmEnv:
 *   - Physics is delegated to Bullet3 (btDiscreteDynamicsWorld).
 *   - Bodies are boxes linked with btPoint2PointConstraint at
 *     link tips, with gravity acting downward in -Y (plane is XY).
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.manipulator;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseInterface;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btDbvtBroadphase;
import org.bytedeco.pytorch.rl.bullet3.collision.btBoxShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btStaticPlaneShape;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btDiscreteDynamicsWorld;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btPoint2PointConstraint;
import org.bytedeco.pytorch.rl.bullet3.dynamics.btRigidBody;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btQuaternion;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

import java.util.Random;

/**
 * Bullet3 physics-backed 2-DOF planar arm.
 *
 * <p>Uses:
 * <ul>
 *   <li>btDbvtBroadphase</li>
 *   <li>btDiscreteDynamicsWorld (fixed timestep 1/240)</li>
 *   <li>btBoxShape for each link, btStaticPlaneShape for the ground</li>
 *   <li>btPoint2PointConstraint at the joint pivots</li>
 *   <li>External torque applied via {@code applyTorque}</li>
 * </ul>
 */
public class Bullet3RobotArmEnv
        implements Env<float[], float[]> {
    /**
     * Get the string representation of this environment.
     *
     * <p>★ Python parity ★ — direct port of {@code Env.__str__}:</p>
     *
     * <pre>{@code
     * def __str__(self) -> str:
     *     if self.spec is None:
     *         return f"<{type(self).__name__} instance>"
     *     else:
     *         return f"<{type(self).__name__}<{self.spec.id}>>"
     * }</pre>
     *
     * <p>★ Java note ★ — Java forbids an interface from providing a default
     * {@code toString()}, so the shared implementation lives in
     * {@link Env#envToString()} and this method delegates to it.</p>
     *
     * @return a string identifying the environment
     */
    @Override
    public String toString() {
        return envToString();
    }


    // Arm parameters
    private static final double L1 = 0.5;
    private static final double L2 = 0.4;
    private static final double MASS1 = 1.0;
    private static final double MASS2 = 0.5;
    private static final double THICK = 0.04;
    private static final double TAU_MAX = 5.0;

    private btBroadphaseInterface broadphase;
    private btDiscreteDynamicsWorld world;
    private btRigidBody base;     // fixed mount
    private btRigidBody link1;
    private btRigidBody link2;
    private btPoint2PointConstraint joint1;
    private btPoint2PointConstraint joint2;

    // Target
    private double tx, ty;

    private int steps;
    private int maxSteps;
    private Random rng;
    private double totalReward;

    private final Box observationSpace = new Box(-1.0f, 1.0f, new long[]{10});
    private final Box actionSpace = new Box(-1.0f, 1.0f, new long[]{2});
    private final String renderMode;

    private float[] lastObservation;
    private double lastReward;
    private boolean lastTerminated;
    private boolean lastTruncated;

    public Bullet3RobotArmEnv(Options options, int maxSteps, String renderMode) {
        this.maxSteps = maxSteps > 0 ? maxSteps : 500;
        this.rng = new Random(System.nanoTime());
        this.renderMode = renderMode;
        buildWorld();
    }

    public Bullet3RobotArmEnv() {
        this(null, 500, null);
    }

    private void buildWorld() {
        broadphase = new btDbvtBroadphase();
        world = new btDiscreteDynamicsWorld(broadphase);
        world.setFixedTimeStep(1.0 / 240.0);
        // Gravity along -Z. The plane is in XY at Z=0 so motion is in XY.
        world.setGravity(new btVector3(0, 0, -9.81));

        // Ground plane (normal +Z, plane at Z=0)
        btStaticPlaneShape ground = new btStaticPlaneShape(new btVector3(0, 0, 1), 0);
        btRigidBody groundBody = new btRigidBody(0.0, ground);
        world.addRigidBody(groundBody);

        // Base mount (fixed, at origin)
        btCollisionShape baseShape = new btBoxShape(0.05, 0.05, 0.05);
        base = new btRigidBody(0.0, baseShape);
        world.addRigidBody(base);

        // Link 1: from origin in +X with thickness
        btCollisionShape link1Shape = new btBoxShape(L1 / 2.0, THICK / 2.0, THICK / 2.0);
        btTransform link1Start = new btTransform();
        link1Start.setIdentity();
        link1Start.setOrigin(new btVector3(L1 / 2.0, 0, THICK));
        link1 = new btRigidBody(MASS1, link1Shape);
        link1.m_worldTransform.setValue(link1Start);
        world.addRigidBody(link1);

        // Link 2: continues from end of link 1
        btCollisionShape link2Shape = new btBoxShape(L2 / 2.0, THICK / 2.0, THICK / 2.0);
        btTransform link2Start = new btTransform();
        link2Start.setIdentity();
        link2Start.setOrigin(new btVector3(L1 + L2 / 2.0, 0, THICK));
        link2 = new btRigidBody(MASS2, link2Shape);
        link2.m_worldTransform.setValue(link2Start);
        world.addRigidBody(link2);

        // Joint 1: connect base pivot to link1's left end
        joint1 = new btPoint2PointConstraint(
            base, link1,
            new btVector3(0, 0, 0),
            new btVector3(-L1 / 2.0, 0, 0)
        );
        world.addConstraint(joint1);

        // Joint 2: connect link1's right end to link2's left end
        joint2 = new btPoint2PointConstraint(
            link1, link2,
            new btVector3(L1 / 2.0, 0, 0),
            new btVector3(-L2 / 2.0, 0, 0)
        );
        world.addConstraint(joint2);
    }

    // ---- Env interface ----

    @Override
    public Space<float[]> getObservationSpace() { return observationSpace; }

    @Override
    public Space<float[]> getActionSpace() { return actionSpace; }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        if (seed >= 0) this.rng = new Random(seed);
        steps = 0;
        totalReward = 0;

        // Random target in reachable workspace
        double angle = rng.nextDouble() * Math.PI * 2;
        double radius = 0.3 + rng.nextDouble() * 0.5;
        tx = (L1 + L2 * 0.5) * Math.cos(angle);
        ty = (L1 + L2 * 0.5) * Math.sin(angle);

        // Reset arm to a horizontal pose in XY plane at Z=THICK
        btTransform t1 = new btTransform();
        t1.setIdentity();
        t1.setOrigin(new btVector3(L1 / 2.0, 0, THICK));
        link1.m_worldTransform.setValue(t1);
        link1.m_linearVelocity.setZero();
        link1.m_angularVelocity.setZero();
        link1.m_totalForce.setZero();
        link1.m_totalTorque.setZero();

        btTransform t2 = new btTransform();
        t2.setIdentity();
        t2.setOrigin(new btVector3(L1 + L2 / 2.0, 0, THICK));
        link2.m_worldTransform.setValue(t2);
        link2.m_linearVelocity.setZero();
        link2.m_angularVelocity.setZero();
        link2.m_totalForce.setZero();
        link2.m_totalTorque.setZero();

        // Settle the world
        for (int i = 0; i < 30; i++) {
            world.stepSimulation();
        }

        float[] obs = buildObservation();
        lastObservation = obs;
        lastTerminated = false;
        lastTruncated = false;
        return ObsResult.of(obs);
    }

    @Override
    public StepResult<float[]> step(float[] action) {
        if (action == null || action.length < 2) action = new float[]{0, 0};

        double tau1 = action[0] * TAU_MAX;  // torque around Z
        double tau2 = action[1] * TAU_MAX;

        // Apply torques around Z axis
        link1.applyTorque(new btVector3(0, 0, tau1));
        link2.applyTorque(new btVector3(0, 0, tau2));

        world.stepSimulation();

        steps++;
        double reward = computeReward();
        totalReward += reward;
        boolean truncated = steps >= maxSteps;

        float[] obs = buildObservation();
        lastObservation = obs;
        lastReward = reward;
        lastTruncated = truncated;
        lastTerminated = false;

        return StepResult.of(obs, (float) reward, false, truncated);
    }

    @Override
    public Object render() {
        return renderAnsi();
    }

    @Override
    public void close() {
        // No native resources to release
    }

    private double computeReward() {
        double[] ee = getEndEffectorPosition();
        double dx = tx - ee[0];
        double dy = ty - ee[1];
        double dist = Math.sqrt(dx * dx + dy * dy);
        return -dist * 10 - 0.01;
    }

    private float[] buildObservation() {
        double[] qa = getJointAngles();
        double[] ee = getEndEffectorPosition();
        double dx = tx - ee[0];
        double dy = ty - ee[1];
        return new float[]{
            (float) Math.cos(qa[0]),
            (float) Math.sin(qa[0]),
            (float) Math.cos(qa[1]),
            (float) Math.sin(qa[1]),
            0f, 0f,
            (float) dx,
            (float) dy,
            0f, 0f
        };
    }

    // ---- Public getters ----

    /** Returns end-effector world position. */
    public double[] getEndEffectorPosition() {
        btTransform t = link2.m_worldTransform;
        btVector3 origin = t.getOrigin();
        // End-effector is at link2's right end (in local +X)
        btVector3 localEnd = new btVector3(L2 / 2.0, 0, 0);
        btVector3 worldEnd = t.m_basis.transform(localEnd);
        worldEnd.add(origin);
        return new double[]{worldEnd.x(), worldEnd.y()};
    }

    /** Returns joint angles [q1, q2] as Z-rotation. */
    public double[] getJointAngles() {
        btQuaternion q1 = link1.m_worldTransform.getRotation();
        btQuaternion q2 = link2.m_worldTransform.getRotation();
        return new double[]{quatToZ(q1), quatToZ(q2)};
    }

    private static double quatToZ(btQuaternion q) {
        return Math.atan2(2 * (q.w() * q.z() + q.x() * q.y()),
                          1 - 2 * (q.y() * q.y() + q.z() * q.z()));
    }

    /** Returns base position of each link in world space. */
    public double[][] getLinkBasePositions() {
        btTransform t1 = link1.m_worldTransform;
        btTransform t2 = link2.m_worldTransform;
        return new double[][]{
            {t1.getOrigin().x(), t1.getOrigin().y()},
            {t2.getOrigin().x(), t2.getOrigin().y()}
        };
    }

    public double getTx() { return tx; }
    public double getTy() { return ty; }
    public double getL1() { return L1; }
    public double getL2() { return L2; }
    public int getSteps() { return steps; }
    public int getMaxSteps() { return maxSteps; }
    public double getLastReward() { return lastReward; }
    public float[] getLastObservation() { return lastObservation; }
    public boolean isTerminated() { return lastTerminated; }
    public boolean isTruncated() { return lastTruncated; }

    private String renderAnsi() {
        double[] ee = getEndEffectorPosition();
        return String.format(
            "Bullet3RobotArm | step=%d | EE=(%.2f, %.2f) | target=(%.2f, %.2f)%n",
            steps, ee[0], ee[1], tx, ty);
    }
}
