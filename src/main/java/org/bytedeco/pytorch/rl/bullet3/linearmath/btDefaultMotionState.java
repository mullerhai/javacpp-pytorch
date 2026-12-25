/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's btDefaultMotionState.
 * Reference: bullet3-master/src/LinearMath/btMotionState.h.
 */
package org.bytedeco.pytorch.rl.bullet3.linearmath;

/**
 * Simple default motion state that stores the transform in memory. Equivalent
 * to Bullet3's {@code btDefaultMotionState}.
 */
public class btDefaultMotionState implements btMotionState {
    protected final btTransform m_graphicsWorldTrans = new btTransform();
    protected final btTransform m_centerOfMassOffset = new btTransform();
    protected final btTransform m_userPtr = new btTransform();
    protected btTransform m_startWorldTrans = new btTransform();

    public btDefaultMotionState() {
        this(new btTransform(), new btTransform());
    }

    public btDefaultMotionState(btTransform startTrans) {
        this(startTrans, new btTransform());
    }

    public btDefaultMotionState(btTransform startTrans, btTransform centerOfMassOffset) {
        m_startWorldTrans.setValue(startTrans);
        m_graphicsWorldTrans.setValue(startTrans);
        m_centerOfMassOffset.setValue(centerOfMassOffset);
    }

    @Override
    public void getWorldTransform(btTransform worldTrans) {
        worldTrans.setValue(m_graphicsWorldTrans);
    }

    @Override
    public void setWorldTransform(btTransform worldTrans) {
        m_graphicsWorldTrans.setValue(worldTrans);
        m_userPtr.setValue(worldTrans);
    }

    public btTransform getGraphicsWorldTransform() {
        return new btTransform(m_graphicsWorldTrans);
    }

    public btTransform getCenterOfMassOffset() {
        return new btTransform(m_centerOfMassOffset);
    }

    public btTransform getStartWorldTransform() {
        return new btTransform(m_startWorldTrans);
    }
}