/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Child entry for {@link btCompoundShape}. Mirrors Bullet3's
 * {@code btCompoundShapeChild}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;

/** One child entry of a {@link btCompoundShape}. */
public final class btCompoundShapeChild {
    public final btTransform m_transform = new btTransform();
    public btCollisionShape m_childShape;
    public int m_childShapeType;
    public double m_childMargin;

    public btCompoundShapeChild(btTransform t, btCollisionShape shape) {
        m_transform.setValue(t);
        m_childShape = shape;
        m_childShapeType = shape.getShapeType().ordinal();
        m_childMargin = shape.getMargin();
    }
}