/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCollisionObjectWrapper}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;

/**
 * Pure-Java port of Bullet3's {@code btCollisionObjectWrapper}.
 * 
 * Internal data structure for collision object traversal.
 */
public class btCollisionObjectWrapper {
    
    public final btCollisionObjectWrapper m_parent;
    public final btCollisionShape m_shape;
    public final btCollisionObject m_collisionObject;
    public final btTransform m_worldTransform;
    public final btTransform m_preTransform;
    public int m_partId;
    public int m_index;
    
    public btCollisionObjectWrapper(
            btCollisionObjectWrapper parent,
            btCollisionShape shape,
            btCollisionObject collisionObject,
            btTransform worldTransform,
            int partId,
            int index) {
        this.m_parent = parent;
        this.m_shape = shape;
        this.m_collisionObject = collisionObject;
        this.m_worldTransform = worldTransform;
        this.m_preTransform = null;
        this.m_partId = partId;
        this.m_index = index;
    }
    
    public btCollisionObjectWrapper(
            btCollisionObjectWrapper parent,
            btCollisionShape shape,
            btCollisionObject collisionObject,
            btTransform worldTransform,
            btTransform preTransform,
            int partId,
            int index) {
        this.m_parent = parent;
        this.m_shape = shape;
        this.m_collisionObject = collisionObject;
        this.m_worldTransform = worldTransform;
        this.m_preTransform = preTransform;
        this.m_partId = partId;
        this.m_index = index;
    }
    
    /**
     * Create a wrapper for a collision object.
     */
    public static btCollisionObjectWrapper createFor(
            btCollisionObject collisionObject,
            int partId,
            int index) {
        return new btCollisionObjectWrapper(
            null,
            collisionObject.getCollisionShape(),
            collisionObject,
            collisionObject.getWorldTransform(),
            partId,
            index
        );
    }
    
    public btTransform getWorldTransform() {
        return m_worldTransform;
    }
    
    public btCollisionObject getCollisionObject() {
        return m_collisionObject;
    }
    
    public btCollisionShape getCollisionShape() {
        return m_shape;
    }
}
