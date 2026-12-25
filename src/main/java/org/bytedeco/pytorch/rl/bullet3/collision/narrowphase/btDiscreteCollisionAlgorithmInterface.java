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
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionDispatcherInfo;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Interface for discrete collision detection algorithms in the narrowphase
 * collision pipeline.
 *
 * <p>This interface defines the contract for algorithms that perform
 * collision detection between pairs of collision objects. Implementations
 * are responsible for detecting contacts and reporting them through the
 * result mechanism.</p>
 *
 * <p>Discrete collision detection checks for intersections at a single
 * point in time, as opposed to continuous collision detection which
 * accounts for motion between time steps.</p>
 *
 * <p>Reference: Bullet3's {@code btDiscreteCollisionAlgorithmInterface}
 * and collision detection pipeline architecture.</p>
 *
 * @see btCollisionAlgorithm
 * @see btCollisionDispatcherInfo
 * @see btManifoldResult
 */
public interface btDiscreteCollisionAlgorithmInterface {

    /**
     * Process collision between two collision objects.
     *
     * <p>This method performs the actual collision detection between the
     * two provided collision objects and reports contact points through
     * the result output parameter.</p>
     *
     * @param body0Wrap      Wrapper for the first collision object
     * @param body1Wrap      Wrapper for the second collision object
     * @param dispatchInfo   Information for collision dispatching
     * @param resultOut      Output parameter for contact results
     */
    void processCollision(
            btCollisionObjectWrapper body0Wrap,
            btCollisionObjectWrapper body1Wrap,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut);

    /**
     * Calculate the time of impact between two moving objects.
     *
     * <p>This method determines the earliest time at which the two
     * collision objects will come into contact, assuming linear
     * motion between their current positions and interpolations.</p>
     *
     * @param body0        First collision object
     * @param body1        Second collision object
     * @param dispatchInfo Information for collision dispatching
     * @param resultOut    Output parameter for contact results at TOI
     * @return Time of impact in the range [0, 1], or 1.0 if no collision
     */
    double calculateTimeOfImpact(
            btCollisionObject body0,
            btCollisionObject body1,
            btCollisionDispatcherInfo dispatchInfo,
            btManifoldResult resultOut);

    /**
     * Get the number of contact manifolds produced by this algorithm.
     *
     * @return Number of contact manifolds
     */
    int getNumContactManifolds();

    /**
     * Get a specific contact manifold produced by this algorithm.
     *
     * @param index Index of the manifold to retrieve
     * @return The contact manifold at the specified index, or null if
     *         the index is out of range
     */
    btPersistentManifold getContactManifold(int index);

    /**
     * Clear all contact manifolds and reset the algorithm state.
     */
    void clearContactManifolds();
}
