/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSimpleDynamicsWorld}.
 */
package org.bytedeco.pytorch.rl.bullet3.dynamics;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseInterface;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionConfiguration;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionDispatcher;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionWorld;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Pure-Java port of Bullet3's {@code btSimpleDynamicsWorld}.
 */
public class btSimpleDynamicsWorld extends btCollisionWorld {
    
    protected final List<btRigidBody> m_bodies = new ArrayList<>();
    protected final List<btTypedConstraint> m_constraints = new ArrayList<>();
    protected final List<btActionInterface> m_actions = new ArrayList<>();
    
    public final btVector3 m_gravity = new btVector3(0, -9.81, 0);
    protected double m_fixedTimeStep = 1.0 / 60.0;
    protected double m_maxSubSteps = 1.0;
    
    public btSimpleDynamicsWorld(
            btCollisionDispatcher dispatcher,
            btBroadphaseInterface broadphasePairCache,
            btCollisionConfiguration collisionConfiguration) {
        super(dispatcher, broadphasePairCache, collisionConfiguration);
    }
    
    /**
     * Add a rigid body to the world.
     */
    public void addRigidBody(btRigidBody body) {
        body.updateInertiaTensor();
        addCollisionObject(body);
        m_bodies.add(body);
    }
    
    /**
     * Remove a rigid body from the world.
     */
    public void removeRigidBody(btRigidBody body) {
        removeCollisionObject(body);
        m_bodies.remove(body);
    }
    
    /**
     * Add a constraint.
     */
    public void addConstraint(btTypedConstraint constraint) {
        m_constraints.add(constraint);
    }
    
    /**
     * Remove a constraint.
     */
    public void removeConstraint(btTypedConstraint constraint) {
        m_constraints.remove(constraint);
    }
    
    /**
     * Add an action.
     */
    public void addAction(btActionInterface action) {
        m_actions.add(action);
    }
    
    /**
     * Remove an action.
     */
    public void removeAction(btActionInterface action) {
        m_actions.remove(action);
    }
    
    /**
     * Get number of rigid bodies.
     */
    public int getNumRigidBodies() {
        return m_bodies.size();
    }
    
    /**
     * Get rigid body by index.
     */
    public btRigidBody getRigidBody(int index) {
        return m_bodies.get(index);
    }
    
    /**
     * Get number of constraints.
     */
    public int getNumConstraints() {
        return m_constraints.size();
    }
    
    /**
     * Set gravity.
     */
    public void setGravity(btVector3 gravity) {
        m_gravity.set(gravity);
    }
    
    /**
     * Get gravity.
     */
    public btVector3 getGravity() {
        return m_gravity;
    }
    
    /**
     * Set fixed time step.
     */
    public void setFixedTimeStep(double timeStep) {
        m_fixedTimeStep = timeStep;
    }
    
    /**
     * Get fixed time step.
     */
    public double getFixedTimeStep() {
        return m_fixedTimeStep;
    }
    
    /**
     * Step simulation.
     */
    public void stepSimulation(double timeStep) {
        stepSimulation(timeStep, m_maxSubSteps, m_fixedTimeStep);
    }
    
    /**
     * Step simulation with substeps.
     */
    public void stepSimulation(double timeStep, double maxSubSteps, double fixedTimeStep) {
        // Update actions
        for (btActionInterface action : m_actions) {
            action.updateAction(this, timeStep);
        }

        // Apply constraints
        applyConstraints();

        // Update velocities
        for (btRigidBody body : m_bodies) {
            body.updateVelocity(fixedTimeStep, m_gravity);
        }

        // Collision detection
        List<btPersistentManifold> manifolds = performDiscreteCollisionDetection();

        // Resolve contacts
        resolveContacts();

        // Commit positions
        for (btRigidBody body : m_bodies) {
            body.commitPosition(fixedTimeStep);
        }
    }

    /**
     * Apply constraints.
     */
    protected void applyConstraints() {
        for (btTypedConstraint constraint : m_constraints) {
            for (int i = 0; i < 4; i++) {
                constraint.applyImpulse();
            }
        }
    }

    /**
     * Resolve contacts.
     */
    protected void resolveContacts() {
        // Simplified contact resolution
    }

    @Override
    public List<btPersistentManifold> performDiscreteCollisionDetection() {
        return super.performDiscreteCollisionDetection();
    }
}
