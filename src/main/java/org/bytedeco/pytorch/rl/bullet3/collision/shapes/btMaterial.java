/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btMaterial}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.shapes;

/**
 * Pure-Java port of Bullet3's {@code btMaterial}.
 * 
 * Material properties for collision shapes.
 */
public class btMaterial {
    
    public double m_friction = 0.5;
    public double m_restitution = 0.0;
    
    public btMaterial() {
    }
    
    public btMaterial(double friction, double restitution) {
        m_friction = friction;
        m_restitution = restitution;
    }
    
    /**
     * Get friction coefficient.
     */
    public double getFriction() {
        return m_friction;
    }
    
    /**
     * Set friction coefficient.
     */
    public void setFriction(double friction) {
        m_friction = friction;
    }
    
    /**
     * Get restitution coefficient.
     */
    public double getRestitution() {
        return m_restitution;
    }
    
    /**
     * Set restitution coefficient.
     */
    public void setRestitution(double restitution) {
        m_restitution = restitution;
    }
}
