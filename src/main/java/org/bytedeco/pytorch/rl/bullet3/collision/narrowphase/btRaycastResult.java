/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, writing
 * software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.bytedeco.pytorch.rl.bullet3.collision.narrowphase;

import java.io.Serializable;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Result structure for raycast (ray intersection) queries in the
 * narrowphase collision pipeline.
 *
 * <p>This class stores all information about a ray intersection,
 * including the hit point, normal, distance, and metadata about
 * the hit surface and object.</p>
 *
 * <p>Raycast results are typically filled by the collision detection
 * system and passed to raycast callbacks for processing.</p>
 *
 * <p>Reference: Bullet3's {@code btRaycastResult} and raycast
 * result structures.</p>
 *
 * @see btRaycastCallback
 * @see btCollisionWorld
 */
public final class btRaycastResult implements Serializable {

    private static final long serialVersionUID = 1L;

    /** Fraction along the ray where the hit occurred [0, 1] */
    public double m_fraction = 1.0;

    /** Hit point in world coordinates */
    public final btVector3 m_hitPoint = new btVector3();

    /** Surface normal at the hit point, pointing outward from the surface */
    public final btVector3 m_hitNormal = new btVector3();

    /** Hit normal in local space of the hit object */
    public final btVector3 m_hitNormalLocal = new btVector3();

    /** Collision object that was hit */
    public Object m_collisionObject = null;

    /** Part ID of the hit shape within a compound */
    public int m_partId = -1;

    /** Index of the hit shape within a compound or mesh */
    public int m_index = -1;

    /** Distance from ray origin to hit point */
    public double m_distance = Double.MAX_VALUE;

    /** Whether this result represents a valid hit */
    public boolean m_isHit = false;

    /** Transform of the hit object at the time of intersection */
    public btTransform m_hitTransform = new btTransform();

    /** Name or identifier of the hit shape */
    public String m_shapeName = "";

    /** Material ID of the hit surface (if available) */
    public int m_materialId = -1;

    /** UV coordinates at the hit point (for mesh hits) */
    public double m_uvU = 0.0;
    public double m_uvV = 0.0;

    /** Whether UV coordinates are valid */
    public boolean m_hasUV = false;

    /**
     * Default constructor creating an empty result.
     */
    public btRaycastResult() {
        reset();
    }

    /**
     * Reset the result to initial state.
     *
     * @return This result for method chaining
     */
    public btRaycastResult reset() {
        m_fraction = 1.0;
        m_hitPoint.setZero();
        m_hitNormal.setZero();
        m_hitNormalLocal.setZero();
        m_collisionObject = null;
        m_partId = -1;
        m_index = -1;
        m_distance = Double.MAX_VALUE;
        m_isHit = false;
        m_hitTransform.setIdentity();
        m_shapeName = "";
        m_materialId = -1;
        m_uvU = 0.0;
        m_uvV = 0.0;
        m_hasUV = false;
        return this;
    }

    /**
     * Check if this result represents a valid hit.
     *
     * @return true if a hit was recorded
     */
    public boolean hasHit() {
        return m_isHit && m_fraction < 1.0;
    }

    /**
     * Set the hit fraction and update derived values.
     *
     * @param fraction Fraction along the ray [0, 1]
     * @return This result for method chaining
     */
    public btRaycastResult setFraction(double fraction) {
        m_fraction = Math.max(0.0, Math.min(1.0, fraction));
        if (m_fraction < 1.0) {
            m_isHit = true;
        }
        return this;
    }

    /**
     * Set the hit point in world coordinates.
     *
     * @param point Hit point
     * @return This result for method chaining
     */
    public btRaycastResult setHitPoint(btVector3 point) {
        m_hitPoint.setValue(point);
        return this;
    }

    /**
     * Set the hit point coordinates.
     *
     * @param x X coordinate
     * @param y Y coordinate
     * @param z Z coordinate
     * @return This result for method chaining
     */
    public btRaycastResult setHitPoint(double x, double y, double z) {
        m_hitPoint.setValue(x, y, z);
        return this;
    }

    /**
     * Set the surface normal at the hit point.
     *
     * @param normal Surface normal (must be normalized)
     * @return This result for method chaining
     */
    public btRaycastResult setHitNormal(btVector3 normal) {
        m_hitNormal.setValue(normal);
        return this;
    }

    /**
     * Set both hit normals.
     *
     * @param worldNormal Normal in world space
     * @param localNormal Normal in local space
     * @return This result for method chaining
     */
    public btRaycastResult setHitNormals(btVector3 worldNormal, btVector3 localNormal) {
        m_hitNormal.setValue(worldNormal);
        m_hitNormalLocal.setValue(localNormal);
        return this;
    }

    /**
     * Set the collision object that was hit.
     *
     * @param collisionObject The hit collision object
     * @return This result for method chaining
     */
    public btRaycastResult setCollisionObject(Object collisionObject) {
        m_collisionObject = collisionObject;
        return this;
    }

    /**
     * Set the part and index identifiers.
     *
     * @param partId Part ID within compound
     * @param index  Index within mesh or compound
     * @return This result for method chaining
     */
    public btRaycastResult setIndices(int partId, int index) {
        m_partId = partId;
        m_index = index;
        return this;
    }

    /**
     * Set UV coordinates for mesh hits.
     *
     * @param u U coordinate
     * @param v V coordinate
     * @return This result for method chaining
     */
    public btRaycastResult setUV(double u, double v) {
        m_uvU = u;
        m_uvV = v;
        m_hasUV = true;
        return this;
    }

    /**
     * Set the material ID.
     *
     * @param materialId Material identifier
     * @return This result for method chaining
     */
    public btRaycastResult setMaterialId(int materialId) {
        m_materialId = materialId;
        return this;
    }

    /**
     * Set the shape name.
     *
     * @param name Shape identifier string
     * @return This result for method chaining
     */
    public btRaycastResult setShapeName(String name) {
        m_shapeName = name != null ? name : "";
        return this;
    }

    /**
     * Set the hit transform.
     *
     * @param transform World transform of the hit object
     * @return This result for method chaining
     */
    public btRaycastResult setHitTransform(btTransform transform) {
        m_hitTransform.setValue(transform);
        return this;
    }

    /**
     * Calculate the distance from ray origin to hit point.
     *
     * @param rayOrigin Starting point of the ray
     * @return Distance to hit point
     */
    public double calculateDistance(btVector3 rayOrigin) {
        m_distance = m_hitPoint.distance(rayOrigin);
        return m_distance;
    }

    /**
     * Update the result from another result, taking the closest hit.
     *
     * <p>If the other result has a closer hit fraction, copy its
     * data into this result.</p>
     *
     * @param other The other raycast result
     * @return true if the other result was closer and copied
     */
    public boolean takeClosest(btRaycastResult other) {
        if (other.m_fraction < m_fraction) {
            m_fraction = other.m_fraction;
            m_hitPoint.setValue(other.m_hitPoint);
            m_hitNormal.setValue(other.m_hitNormal);
            m_hitNormalLocal.setValue(other.m_hitNormalLocal);
            m_collisionObject = other.m_collisionObject;
            m_partId = other.m_partId;
            m_index = other.m_index;
            m_distance = other.m_distance;
            m_isHit = other.m_isHit;
            m_hitTransform.setValue(other.m_hitTransform);
            m_shapeName = other.m_shapeName;
            m_materialId = other.m_materialId;
            m_hasUV = other.m_hasUV;
            if (m_hasUV) {
                m_uvU = other.m_uvU;
                m_uvV = other.m_uvV;
            }
            return true;
        }
        return false;
    }

    /**
     * Create a copy of this result.
     *
     * @return A new btRaycastResult with the same values
     */
    public btRaycastResult copy() {
        btRaycastResult result = new btRaycastResult();
        result.m_fraction = this.m_fraction;
        result.m_hitPoint.setValue(this.m_hitPoint);
        result.m_hitNormal.setValue(this.m_hitNormal);
        result.m_hitNormalLocal.setValue(this.m_hitNormalLocal);
        result.m_collisionObject = this.m_collisionObject;
        result.m_partId = this.m_partId;
        result.m_index = this.m_index;
        result.m_distance = this.m_distance;
        result.m_isHit = this.m_isHit;
        result.m_hitTransform.setValue(this.m_hitTransform);
        result.m_shapeName = this.m_shapeName;
        result.m_materialId = this.m_materialId;
        result.m_hasUV = this.m_hasUV;
        if (m_hasUV) {
            result.m_uvU = this.m_uvU;
            result.m_uvV = this.m_uvV;
        }
        return result;
    }

    @Override
    public String toString() {
        return "btRaycastResult{" +
               "fraction=" + m_fraction +
               ", hitPoint=" + m_hitPoint +
               ", hitNormal=" + m_hitNormal +
               ", isHit=" + m_isHit +
               ", distance=" + m_distance +
               ", partId=" + m_partId +
               ", index=" + m_index +
               '}';
    }
}
