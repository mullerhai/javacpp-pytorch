/*
 * Copyright (C) 2024 torchMuller Project
 *
 * One collision object participating in a {@link btCollisionWorld}.
 * Mirrors Bullet3's {@code btCollisionObject}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.collision.ShapeType;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;

/** A body + shape + world transform + filter info. */
public class btCollisionObject {
    
    // Collision flags
    public static final int CF_STATIC_OBJECT = 1;
    public static final int CF_KINEMATIC_OBJECT = 2;
    public static final int CF_NO_CONTACT_RESPONSE = 4;
    public static final int CF_CUSTOM_MATERIAL_CALLBACK = 8;
    public static final int CF_CHARACTER_OBJECT = 16;
    
    // Activation state constants
    public static final int ACTIVE_TAG = 1;
    public static final int ISLAND_SLEEPING = 2;
    public static final int WANTS_DEACTIVATION = 3;
    public static final int DISABLE_DEACTIVATION = 4;
    public static final int DISABLE_SIMULATION = 5;
    
    public btCollisionShape m_shape;
    public btTransform m_worldTransform = new btTransform();
    public btTransform m_interpolationWorldTransform = new btTransform();
    public int m_group = 1;
    public int m_mask  = 1;
    public final btBroadphaseProxy m_proxy = new btBroadphaseProxy();
    public Object m_userPointer;
    public int m_collisionFlags = 0;
    
    // Anisotropic friction
    public int m_anisotropicFriction = 0;
    public double m_contactProcessingThreshold = 1e30;
    public double m_ccdSquareMotionThreshold = 0.0;
    
    // Broadphase handle
    public btBroadphaseProxy m_broadphaseHandle = null;
    
    // Activation state
    protected int m_activationState = ACTIVE_TAG;
    protected double m_deactivationTime = 0;
    
    // Island tag for simulation island manager
    protected int m_islandTag = -1;
    
    // Activation parameters
    protected double m_deactivationTimeThreshold = 0.2;
    protected double m_forceActivationThreshold = 0.8;
    
    public btCollisionObject() {
        m_proxy.m_collisionFilterGroup = 1;
        m_proxy.m_collisionFilterMask  = 1;
    }
    public btCollisionObject(btCollisionShape shape) { this(); m_shape = shape; }
    
    /**
     * Get the broadphase proxy.
     */
    public btBroadphaseProxy getBroadphaseHandle() {
        return m_broadphaseHandle != null ? m_broadphaseHandle : m_proxy;
    }
    
    /**
     * Get collision shape.
     */
    public btCollisionShape getCollisionShape() {
        return m_shape;
    }
    
    /**
     * Get world transform.
     */
    public btTransform getWorldTransform() {
        return m_worldTransform;
    }
    
    /**
     * Set world transform.
     */
    public void setWorldTransform(btTransform t) {
        m_worldTransform.setValue(t);
    }
    
    /**
     * Get interpolation world transform (for continuous collision detection).
     */
    public btTransform getInterpolationWorldTransform() {
        return m_interpolationWorldTransform;
    }
    
    /**
     * Get CCD square motion threshold.
     */
    public double getCcdSquareMotionThreshold() {
        return m_ccdSquareMotionThreshold;
    }
    
    /**
     * Get collision shape type.
     */
    public int getCollisionShapeType() {
        return m_shape != null ? m_shape.getShapeType().ordinal() : ShapeType.UNKNOWN.ordinal();
    }
    
    /**
     * Get collision flags.
     */
    public int getCollisionFlags() {
        return m_collisionFlags;
    }
    
    /**
     * Set collision flags.
     */
    public void setCollisionFlags(int flags) {
        m_collisionFlags = flags;
    }
    
    /**
     * Get internal type.
     */
    public int getInternalType() {
        return 0;
    }
    
    /**
     * Check if has anisotropic friction.
     */
    public boolean hasAnisotropicFriction(int flags) {
        return (m_anisotropicFriction & flags) != 0;
    }
    
    /**
     * Set anisotropic friction.
     */
    public void setAnisotropicFriction(double friction, int flags) {
        m_anisotropicFriction = flags;
    }
    
    /**
     * Check if this is a static object.
     */
    public boolean isStaticObject() {
        return (m_collisionFlags & CF_STATIC_OBJECT) != 0;
    }
    
    /**
     * Check if this is a kinematic object.
     */
    public boolean isKinematicObject() {
        return (m_collisionFlags & CF_KINEMATIC_OBJECT) != 0;
    }
    
    /**
     * Check if this is a static or kinematic object.
     */
    public boolean isStaticOrKinematicObject() {
        return isStaticObject() || isKinematicObject();
    }
    
    /**
     * Get activation state.
     */
    public int getActivationState() {
        return m_activationState;
    }
    
    /**
     * Set activation state.
     */
    public void setActivationState(int state) {
        m_activationState = state;
    }
    
    /**
     * Activate the object.
     */
    public void activate() {
        setActivationState(ACTIVE_TAG);
        m_deactivationTime = 0;
    }
    
    /**
     * Force activation.
     */
    public void forceActivationState(int newState) {
        m_activationState = newState;
        m_deactivationTime = 0;
    }
    
    /**
     * Wake up the object.
     */
    public void wakeUp() {
        forceActivationState(ACTIVE_TAG);
    }
    
    /**
     * Put the object to sleep.
     */
    public void setSleepStates() {
        setActivationState(ISLAND_SLEEPING);
    }
    
    /**
     * Get island tag.
     */
    public int getIslandTag() {
        return m_islandTag;
    }
    
    /**
     * Set island tag.
     */
    public void setIslandTag(int tag) {
        m_islandTag = tag;
    }
    
    /**
     * Check if activation is required.
     */
    public boolean isActivationRequired() {
        return m_activationState == WANTS_DEACTIVATION;
    }
}