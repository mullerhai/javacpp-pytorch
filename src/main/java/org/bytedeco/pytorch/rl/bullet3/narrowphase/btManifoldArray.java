/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btManifoldArray}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import java.util.ArrayList;

/**
 * Pure-Java port of Bullet3's {@code btManifoldArray}.
 */
public class btManifoldArray extends ArrayList<btPersistentManifold> {
    
    public btManifoldArray() {
        super();
    }
    
    public btManifoldArray(int capacity) {
        super(capacity);
    }
}
