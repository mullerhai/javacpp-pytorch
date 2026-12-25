/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Bounding-volume tree node. Mirrors Bullet3's {@code btDbvtNode}.
 */
package org.bytedeco.pytorch.rl.bullet3.broadphase;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/** One node in {@link btDbvt}. */
public final class btDbvtNode {
    public final btVector3 m_aabbMin = new btVector3();
    public final btVector3 m_aabbMax = new btVector3();
    public btDbvtNode m_parent;
    public btDbvtNode m_child0;
    public btDbvtNode m_child1;
    /** The proxy carried by leaf nodes. Null for internal nodes. */
    public btBroadphaseProxy m_proxy;

    public boolean isLeaf() { return m_child0 == null; }
}