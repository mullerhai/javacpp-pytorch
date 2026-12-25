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

import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;

/**
 * Callback interface for raycast (ray intersection) operations in
 * the narrowphase collision pipeline.
 *
 * <p>Raycast callbacks are invoked during ray intersection tests
 * to report hits and allow the caller to filter, process, or terminate
 * the raycast based on application-specific criteria.</p>
 *
 * <p>The callback can control the raycast behavior by returning
 * different flags:</p>
 *
 * <ul>
 *   <li>{@link #RAY_CAST_RETURN_NONE} - Skip this shape, continue raycast</li>
 *   <li>{@link #RAY_CAST_RETURN_HIT} - Report this as a valid hit</li>
 *   <li>{@link #RAY_CAST_TERMINATE} - Stop raycast immediately</li>
 *   <li>{@link #RAY_CAST_AABB_MULTIPLE} - Report all hits in aabb</li>
 * </ul>
 *
 * <p>Reference: Bullet3's raycast callback architecture and
 * {@code btRaycastCallback} interface.</p>
 *
 * @see btCollisionWorld
 * @see btCollisionObject
 * @see btRaycastResult
 */
@FunctionalInterface
public interface btRaycastCallback {

    /**
     * Callback return values controlling raycast behavior.
     */
    int RAY_CAST_RETURN_NONE = 1;
    int RAY_CAST_RETURN_HIT = 2;
    int RAY_CAST_TERMINATE = 3;
    int RAY_CAST_AABB_MULTIPLE = 4;

    /**
     * Process a raycast hit.
     *
     * <p>This method is called for each potential intersection
     * detected during the raycast. The callback examines the hit
     * information and returns a flag indicating how to proceed.</p>
     *
     * <p>Common implementation patterns:</p>
     *
     * <pre>{@code
     * // Report closest hit only
     * return (result.m_fraction < closestFraction)
     *     ? RAY_CAST_RETURN_HIT : RAY_CAST_RETURN_NONE;
     *
     * // Accept all hits
     * return RAY_CAST_RETURN_HIT;
     *
     * // Terminate on first hit
     * return RAY_CAST_TERMINATE;
     * }</pre>
     *
     * @param ray   The ray being cast
     * @param result Information about the potential hit
     * @return Callback flags controlling raycast behavior
     */
    int addSingleResult(btRaycastResult result, boolean fromA);

    /**
     * Default raycast callback that accepts all hits.
     *
     * <p>This callback reports all intersections found during
     * the raycast. It can be used as a base for more specialized
     * callbacks or for debugging purposes.</p>
     */
    static btRaycastCallback acceptAll() {
        return (result, fromA) -> RAY_CAST_RETURN_HIT;
    }

    /**
     * Create a closest-hit raycast callback.
     *
     * <p>This callback reports only the closest intersection along
     * the ray, which is the most common use case for raycasting.</p>
     *
     * @return A callback that reports only the closest hit
     */
    static btRaycastCallback closestHit() {
        return new btRaycastCallback() {
            private double closestFraction = 1.0;

            @Override
            public int addSingleResult(btRaycastResult result, boolean fromA) {
                if (result.m_fraction < closestFraction) {
                    closestFraction = result.m_fraction;
                    return RAY_CAST_RETURN_HIT;
                }
                return RAY_CAST_RETURN_NONE;
            }
        };
    }

    /**
     * Create a raycast callback that filters by object type.
     *
     * <p>This factory method creates a callback that only reports
     * hits on objects matching the specified collision flags.</p>
     *
     * @param collidesWithMask Mask of collision groups to accept
     * @return A filtering callback
     */
    static btRaycastCallback filterByCollisionGroup(int collidesWithMask) {
        return (result, fromA) -> {
            if (result.m_collisionObject instanceof btCollisionObject) {
                btCollisionObject colObj = (btCollisionObject) result.m_collisionObject;
                int collisionFilterGroup = colObj.getBroadphaseHandle().m_collisionFilterGroup;
                int collisionFilterMask = colObj.getBroadphaseHandle().m_collisionFilterMask;
                if ((collisionFilterGroup & collidesWithMask) != 0 ||
                    (collidesWithMask & collisionFilterMask) != 0) {
                    return RAY_CAST_RETURN_HIT;
                }
            }
            return RAY_CAST_RETURN_NONE;
        };
    }
}
