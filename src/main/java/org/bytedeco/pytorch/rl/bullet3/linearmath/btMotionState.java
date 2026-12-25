/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's btMotionState.
 * Reference: bullet3-master/src/LinearMath/btMotionState.h.
 */
package org.bytedeco.pytorch.rl.bullet3.linearmath;

/**
 * Callback interface that Bullet3 invokes to read/write the body's current
 * world transform. Java implementations (renderers, ROS bridges, etc.) can
 * subclass this to obtain position/orientation updates each step.
 */
public interface btMotionState {

    /** Called once per simulation step to query the current world transform. */
    void getWorldTransform(btTransform worldTrans);

    /** Called once per simulation step after the body has been integrated. */
    void setWorldTransform(btTransform worldTrans);
}