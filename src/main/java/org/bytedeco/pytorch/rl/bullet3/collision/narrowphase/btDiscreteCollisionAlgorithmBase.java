/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.bytedeco.pytorch.rl.bullet3.collision.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionObjectWrapper;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btManifoldResult;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionAlgorithm;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionAlgorithmConstructionInfo;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Default implementation of the discrete collision algorithm interface.
 *
 * <p>This abstract class provides a base implementation for collision
 * algorithms following the narrowphase collision detection pipeline.
 * Subclasses can override specific methods while inheriting common
 * functionality.</p>
 *
 * <p>Reference: Bullet3's collision algorithm base implementation patterns.</p>
 *
 * @see btDiscreteCollisionAlgorithmInterface
 * @see btCollisionAlgorithm
 */
public abstract class btDiscreteCollisionAlgorithmBase extends btCollisionAlgorithm
        implements btDiscreteCollisionAlgorithmInterface {

    /** Associated persistent manifold, if any */
    protected btPersistentManifold m_manifoldPtr = null;

    /** Whether this algorithm owns its manifold */
    protected boolean m_ownManifold = false;

    /** Whether this algorithm has valid contact results */
    protected boolean m_hasResult = false;

    /**
     * Default constructor.
     */
    protected btDiscreteCollisionAlgorithmBase() {
    }

    /**
     * Constructor with construction info.
     *
     * @param ci Collision algorithm construction info
     */
    protected btDiscreteCollisionAlgorithmBase(btCollisionAlgorithmConstructionInfo ci) {
        if (ci != null && ci.m_manifold != null) {
            m_manifoldPtr = ci.m_manifold;
        }
    }

    @Override
    public int getNumContactManifolds() {
        return m_manifoldPtr != null ? 1 : 0;
    }

    @Override
    public btPersistentManifold getContactManifold(int index) {
        if (index == 0 && m_manifoldPtr != null) {
            return m_manifoldPtr;
        }
        return null;
    }

    @Override
    public void clearContactManifolds() {
        if (m_manifoldPtr != null && m_ownManifold) {
            m_manifoldPtr.clearManifold();
        }
        m_hasResult = false;
    }

    /**
     * Set the manifold for this algorithm.
     *
     * @param manifold The manifold to use
     */
    public void setManifold(btPersistentManifold manifold) {
        m_manifoldPtr = manifold;
        m_hasResult = manifold != null && manifold.getNumContacts() > 0;
    }

    /**
     * Get the manifold used by this algorithm.
     *
     * @return The manifold, or null if none
     */
    public btPersistentManifold getManifold() {
        return m_manifoldPtr;
    }

    /**
     * Check if this algorithm owns its manifold.
     *
     * @return true if this algorithm created and owns the manifold
     */
    public boolean isOwningManifold() {
        return m_ownManifold;
    }

    /**
     * Check if this algorithm has a valid result.
     *
     * @return true if contacts have been generated
     */
    public boolean hasResult() {
        return m_hasResult;
    }

    /**
     * Allocate a new manifold if needed.
     *
     * <p>If no manifold is set, this method creates one. Callers
     * can check isOwningManifold() to determine if they are responsible
     * for cleaning up the manifold.</p>
     *
     * @return The manifold to use
     */
    protected btPersistentManifold getOrCreateManifold() {
        if (m_manifoldPtr == null) {
            m_manifoldPtr = new btPersistentManifold();
            m_ownManifold = true;
        }
        return m_manifoldPtr;
    }

    /**
     * Set up the manifold for contact generation.
     *
     * <p>This method ensures a manifold is available and attaches it
     * to the result for contact reporting.</p>
     *
     * @param result       The manifold result to configure
     * @param sharedManifold Optional shared manifold to use
     */
    protected void setupManifold(btManifoldResult result, btPersistentManifold sharedManifold) {
        if (sharedManifold != null) {
            m_manifoldPtr = sharedManifold;
            m_ownManifold = false;
        } else {
            getOrCreateManifold();
            m_ownManifold = true;
        }
        result.setPersistentManifold(m_manifoldPtr);
    }

    /**
     * Refresh contacts in the manifold.
     *
     * <p>Called after collision detection to update the manifold
     * with fresh contact information.</p>
     *
     * @param body0Wrap Transform wrapper for body 0
     * @param body1Wrap Transform wrapper for body 1
     */
    protected void refreshManifold(btCollisionObjectWrapper body0Wrap,
                                   btCollisionObjectWrapper body1Wrap) {
        if (m_manifoldPtr != null && m_ownManifold) {
            // The manifold should refresh its contacts based on new transforms
            // This is typically handled by the manifold itself
            m_hasResult = m_manifoldPtr.getNumContacts() > 0;
        }
    }

    /**
     * Clean up resources held by this algorithm.
     *
     * <p>Subclasses should override this method to release any
     * additional resources they hold.</p>
     */
    public void cleanup() {
        clearContactManifolds();
        m_manifoldPtr = null;
        m_ownManifold = false;
    }
}
