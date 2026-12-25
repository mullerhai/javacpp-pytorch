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
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionAlgorithm;

/**
 * Visitor pattern interface for traversing and processing collision
 * algorithms in the narrowphase collision pipeline.
 *
 * <p>The Visitor pattern allows operations to be performed on the
 * elements of an object structure without changing the classes on
 * which it operates. In the context of collision detection, this
 * enables:</p>
 *
 * <ul>
 *   <li>Collecting statistics about collision algorithms</li>
 *   <li>Applying transformations to algorithm data</li>
 *   <li>Performing batch operations across multiple algorithms</li>
 *   <li>Debugging and visualization of collision data</li>
 * </ul>
 *
 * <p>Reference: Bullet3's visitor pattern for collision algorithm
 * traversal and processing.</p>
 *
 * @see btCollisionAlgorithm
 * @see btConvexConvexAlgorithm
 * @see btSphereSphereCollisionAlgorithm
 */
public interface btCollisionAlgorithmVisitor {

    /**
     * Result codes for visitor operations.
     */
    enum VisitResult {
        /** Continue visiting other elements */
        CONTINUE,
        /** Stop visiting and return immediately */
        ABORT,
        /** Skip children/related elements */
        SKIP
    }

    /**
     * Visit a collision algorithm instance.
     *
     * <p>This method is called for each collision algorithm encountered
     * during traversal. The visitor can inspect the algorithm's state
     * and optionally modify it or collect information.</p>
     *
     * @param algorithm The collision algorithm being visited
     * @param body0Wrap Wrapper for the first collision object
     * @param body1Wrap Wrapper for the second collision object
     * @return VisitResult indicating how to continue traversal
     */
    VisitResult visit(btCollisionAlgorithm algorithm,
                      btCollisionObjectWrapper body0Wrap,
                      btCollisionObjectWrapper body1Wrap);

    /**
     * Called before traversal begins.
     *
     * <p>Subclasses can override this method to perform initialization
     * or validation before processing any algorithms.</p>
     */
    default void onTraversalBegin() {
        // Default implementation does nothing
    }

    /**
     * Called after traversal completes.
     *
     * <p>Subclasses can override this method to perform cleanup or
     * finalization after all algorithms have been processed.</p>
     *
     * @param numVisited Total number of algorithms visited
     */
    default void onTraversalEnd(int numVisited) {
        // Default implementation does nothing
    }

    /**
     * Get the current depth in the traversal hierarchy.
     *
     * @return Current traversal depth (0 = root level)
     */
    int getTraversalDepth();

    /**
     * Reset the visitor state for a new traversal.
     *
     * <p>This method is called to prepare the visitor for a fresh
     * traversal pass.</p>
     */
    default void reset() {
        // Default implementation does nothing
    }
}
