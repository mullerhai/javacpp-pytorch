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

package org.bytedeco.pytorch.rl.bullet3.collision.broadphase;

import java.io.Serializable;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * DBVT (Dynamic Bounding Volume Tree) specific proxy implementation
 * for the collision detection pipeline.
 *
 * <p>This class extends {@link btBroadphaseProxy} with additional
 * fields and methods specific to DBVT-based broadphase collision
 * detection. It maintains references to the DBVT tree nodes and
 * provides efficient AABB update mechanisms.</p>
 *
 * <p>Reference: bullet3-master/src/BulletCollision/BroadphaseCollision/
 * and bullet3-master/src/LinearMath/btDbvt.h</p>
 *
 * @see btBroadphaseProxy
 * @see btCollisionBroadphase
 */
public class btDbvtBroadphaseProxy extends btBroadphaseProxy implements Serializable {

    /**
     * Serialization version identifier.
     */
    private static final long serialVersionUID = 1L;

    /**
     * Proxy types for DBVT broadphase.
     */
    public static final byte DYNAMIC_PROXY = 0;
    public static final byte STATIC_PROXY = 1;
    public static final byte KINEMATIC_PROXY = 2;
    public static final byte TRIGGER_PROXY = 3;
    public static final byte CHARACTER_PROXY = 4;

    /**
     * Flags for proxy state.
     */
    public static final int PENDING_REMOVE = 0x01;
    public static final int AABB_DIRTY = 0x02;
    public static final int NEEDS_UPDATE = 0x04;
    public static final int IS_LEAF = 0x08;

    /**
     * The client object associated with this proxy.
     * This is typically a btCollisionObject or btCollisionShape.
     */
    public Object clientObject;

    /**
     * Type of proxy (dynamic, static, kinematic, etc.).
     */
    public byte proxyType = DYNAMIC_PROXY;

    /**
     * State flags for this proxy.
     */
    public int flags = 0;

    /**
     * Unique ID within the broadphase.
     */
    public int broadphaseHandle;

    /**
     * Reference count for the proxy.
     */
    public int refCount;

    /**
     * Time of last update (for temporal coherence).
     */
    public double timeOfLastUpdate;

    /**
     * Constructor for a leaf proxy with explicit AABB.
     *
     * @param aabbMin the minimum corner of the AABB
     * @param aabbMax the maximum corner of the AABB
     * @param clientObject the client object (e.g., btCollisionObject)
     * @param proxyType the type of proxy
     */
    public btDbvtBroadphaseProxy(btVector3 aabbMin, btVector3 aabbMax, 
                                   Object clientObject, byte proxyType) {
        super(aabbMin, aabbMax, clientObject);
        this.clientObject = clientObject;
        this.proxyType = proxyType;
        this.broadphaseHandle = 0;
        this.refCount = 0;
        this.timeOfLastUpdate = 0.0;
    }

    /**
     * Constructor for a leaf proxy with default AABB.
     *
     * @param clientObject the client object
     * @param proxyType the type of proxy
     */
    public btDbvtBroadphaseProxy(Object clientObject, byte proxyType) {
        this(new btVector3(), new btVector3(), clientObject, proxyType);
    }

    /**
     * Default constructor.
     */
    public btDbvtBroadphaseProxy() {
        this(null, DYNAMIC_PROXY);
    }

    /**
     * Sets the proxy type.
     *
     * @param type the new proxy type
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy setType(byte type) {
        this.proxyType = type;
        return this;
    }

    /**
     * Gets the proxy type.
     *
     * @return the proxy type
     */
    public byte getType() {
        return proxyType;
    }

    /**
     * Checks if this is a static proxy.
     *
     * @return true if the proxy is static
     */
    public boolean isStatic() {
        return proxyType == STATIC_PROXY;
    }

    /**
     * Checks if this is a dynamic proxy.
     *
     * @return true if the proxy is dynamic
     */
    public boolean isDynamic() {
        return proxyType == DYNAMIC_PROXY;
    }

    /**
     * Checks if this is a kinematic proxy.
     *
     * @return true if the proxy is kinematic
     */
    public boolean isKinematic() {
        return proxyType == KINEMATIC_PROXY;
    }

    /**
     * Checks if this is a trigger proxy.
     *
     * @return true if the proxy is a trigger
     */
    public boolean isTrigger() {
        return proxyType == TRIGGER_PROXY;
    }

    /**
     * Checks if this is a character proxy.
     *
     * @return true if the proxy represents a character
     */
    public boolean isCharacter() {
        return proxyType == CHARACTER_PROXY;
    }

    /**
     * Sets a state flag.
     *
     * @param flag the flag to set
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy setFlag(int flag) {
        this.flags |= flag;
        return this;
    }

    /**
     * Clears a state flag.
     *
     * @param flag the flag to clear
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy clearFlag(int flag) {
        this.flags &= ~flag;
        return this;
    }

    /**
     * Checks if a flag is set.
     *
     * @param flag the flag to check
     * @return true if the flag is set
     */
    public boolean hasFlag(int flag) {
        return (this.flags & flag) != 0;
    }

    /**
     * Checks if the proxy is pending removal.
     *
     * @return true if the proxy is pending removal
     */
    public boolean isPendingRemove() {
        return hasFlag(PENDING_REMOVE);
    }

    /**
     * Checks if the proxy's AABB is dirty.
     *
     * @return true if the AABB needs update
     */
    public boolean isAabbDirty() {
        return hasFlag(AABB_DIRTY);
    }

    /**
     * Checks if the proxy needs update.
     *
     * @return true if the proxy needs to be updated
     */
    public boolean needsUpdate() {
        return hasFlag(NEEDS_UPDATE);
    }

    /**
     * Marks the proxy as dirty.
     *
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy markDirty() {
        return setFlag(AABB_DIRTY | NEEDS_UPDATE);
    }

    /**
     * Clears the dirty flag.
     *
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy clearDirty() {
        return clearFlag(AABB_DIRTY | NEEDS_UPDATE);
    }

    /**
     * Marks the proxy for removal.
     *
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy markForRemoval() {
        return setFlag(PENDING_REMOVE);
    }

    /**
     * Increments the reference count.
     *
     * @return the new reference count
     */
    public int addRef() {
        return ++refCount;
    }

    /**
     * Decrements the reference count.
     *
     * @return the new reference count
     */
    public int release() {
        return --refCount;
    }

    /**
     * Gets the current reference count.
     *
     * @return the reference count
     */
    public int getRefCount() {
        return refCount;
    }

    /**
     * Checks if the proxy should be deleted (refCount is zero).
     *
     * @return true if the proxy can be deleted
     */
    public boolean shouldDelete() {
        return refCount <= 0;
    }

    /**
     * Gets the time of the last update.
     *
     * @return the time of the last update
     */
    public double getTimeOfLastUpdate() {
        return timeOfLastUpdate;
    }

    /**
     * Sets the time of the last update.
     *
     * @param time the new update time
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy setTimeOfLastUpdate(double time) {
        this.timeOfLastUpdate = time;
        return this;
    }

    /**
     * Updates the time of the last update to the current time.
     *
     * @param currentTime the current simulation time
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy touch(double currentTime) {
        this.timeOfLastUpdate = currentTime;
        clearFlag(PENDING_REMOVE);
        return this;
    }

    /**
     * Gets the client object.
     *
     * @return the client object, or null if not set
     */
    public Object getClientObject() {
        return clientObject;
    }

    /**
     * Sets the client object.
     *
     * @param client the new client object
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy setClientObject(Object client) {
        this.clientObject = client;
        return this;
    }

    /**
     * Gets the broadphase handle.
     *
     * @return the broadphase handle
     */
    public int getBroadphaseHandle() {
        return broadphaseHandle;
    }

    /**
     * Sets the broadphase handle.
     *
     * @param handle the new broadphase handle
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy setBroadphaseHandle(int handle) {
        this.broadphaseHandle = handle;
        return this;
    }

    /**
     * Calculates the surface area of the AABB.
     *
     * <p>The surface area is used by DBVT for efficient
     * spatial queries and tree balancing.</p>
     *
     * @return the surface area of the AABB
     */
    public double surfaceArea() {
        double dx = m_aabbMax.x() - m_aabbMin.x();
        double dy = m_aabbMax.y() - m_aabbMin.y();
        double dz = m_aabbMax.z() - m_aabbMin.z();
        return 2.0 * (dx * dy + dy * dz + dz * dx);
    }

    /**
     * Calculates the volume of the AABB.
     *
     * @return the volume of the AABB
     */
    public double volume() {
        double dx = m_aabbMax.x() - m_aabbMin.x();
        double dy = m_aabbMax.y() - m_aabbMin.y();
        double dz = m_aabbMax.z() - m_aabbMin.z();
        return dx * dy * dz;
    }

    /**
     * Gets the center of the AABB.
     *
     * @param center the vector to store the center (output)
     * @return the center vector
     */
    public btVector3 getCenter(btVector3 center) {
        center.setValue(
            (m_aabbMin.x() + m_aabbMax.x()) * 0.5,
            (m_aabbMin.y() + m_aabbMax.y()) * 0.5,
            (m_aabbMin.z() + m_aabbMax.z()) * 0.5
        );
        return center;
    }

    /**
     * Gets a new vector containing the center of the AABB.
     *
     * @return a new vector containing the center
     */
    public btVector3 getCenter() {
        return getCenter(new btVector3());
    }

    /**
     * Gets the extent (half-size) of the AABB.
     *
     * @param extent the vector to store the extent (output)
     * @return the extent vector
     */
    public btVector3 getExtent(btVector3 extent) {
        extent.setValue(
            (m_aabbMax.x() - m_aabbMin.x()) * 0.5,
            (m_aabbMax.y() - m_aabbMin.y()) * 0.5,
            (m_aabbMax.z() - m_aabbMin.z()) * 0.5
        );
        return extent;
    }

    /**
     * Gets a new vector containing the extent of the AABB.
     *
     * @return a new vector containing the extent
     */
    public btVector3 getExtent() {
        return getExtent(new btVector3());
    }

    /**
     * Expands the AABB by a given margin.
     *
     * @param margin the amount to expand on each side
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy expand(double margin) {
        m_aabbMin.add(-margin, -margin, -margin);
        m_aabbMax.add(margin, margin, margin);
        return this;
    }

    /**
     * Merges this AABB with another AABB.
     *
     * @param other the other AABB to merge with
     * @return this proxy for method chaining
     */
    public btDbvtBroadphaseProxy merge(btBroadphaseProxy other) {
        m_aabbMin.setValue(
            Math.min(m_aabbMin.x(), other.m_aabbMin.x()),
            Math.min(m_aabbMin.y(), other.m_aabbMin.y()),
            Math.min(m_aabbMin.z(), other.m_aabbMin.z())
        );
        m_aabbMax.setValue(
            Math.max(m_aabbMax.x(), other.m_aabbMax.x()),
            Math.max(m_aabbMax.y(), other.m_aabbMax.y()),
            Math.max(m_aabbMax.z(), other.m_aabbMax.z())
        );
        return this;
    }

    /**
     * Merges this AABB with another AABB, storing the result.
     *
     * @param other the other AABB to merge with
     * @param result the AABB to store the result
     * @return the result AABB
     */
    public btDbvtBroadphaseProxy merge(btBroadphaseProxy other, btDbvtBroadphaseProxy result) {
        result.m_aabbMin.setValue(
            Math.min(m_aabbMin.x(), other.m_aabbMin.x()),
            Math.min(m_aabbMin.y(), other.m_aabbMin.y()),
            Math.min(m_aabbMin.z(), other.m_aabbMin.z())
        );
        result.m_aabbMax.setValue(
            Math.max(m_aabbMax.x(), other.m_aabbMax.x()),
            Math.max(m_aabbMax.y(), other.m_aabbMax.y()),
            Math.max(m_aabbMax.z(), other.m_aabbMax.z())
        );
        return result;
    }

    /**
     * Checks if this AABB contains another AABB.
     *
     * @param other the other AABB to check
     * @return true if this AABB contains the other AABB
     */
    public boolean contains(btBroadphaseProxy other) {
        return m_aabbMin.x() <= other.m_aabbMin.x() &&
               m_aabbMin.y() <= other.m_aabbMin.y() &&
               m_aabbMin.z() <= other.m_aabbMin.z() &&
               m_aabbMax.x() >= other.m_aabbMax.x() &&
               m_aabbMax.y() >= other.m_aabbMax.y() &&
               m_aabbMax.z() >= other.m_aabbMax.z();
    }

    /**
     * Calculates the squared distance from a point to the AABB.
     *
     * @param point the point
     * @return the squared distance from the point to the AABB
     */
    public double distanceSquared(btVector3 point) {
        double dx = Math.max(m_aabbMin.x() - point.x(), Math.max(0.0, point.x() - m_aabbMax.x()));
        double dy = Math.max(m_aabbMin.y() - point.y(), Math.max(0.0, point.y() - m_aabbMax.y()));
        double dz = Math.max(m_aabbMin.z() - point.z(), Math.max(0.0, point.z() - m_aabbMax.z()));
        return dx * dx + dy * dy + dz * dz;
    }

    /**
     * Calculates the closest point on the AABB to a point.
     *
     * @param point the point
     * @param closest the vector to store the closest point (output)
     * @return the closest point on the AABB
     */
    public btVector3 closestPoint(btVector3 point, btVector3 closest) {
        closest.setValue(
            Math.max(m_aabbMin.x(), Math.min(point.x(), m_aabbMax.x())),
            Math.max(m_aabbMin.y(), Math.min(point.y(), m_aabbMax.y())),
            Math.max(m_aabbMin.z(), Math.min(point.z(), m_aabbMax.z()))
        );
        return closest;
    }

    /**
     * Ray intersects AABB test.
     *
     * @param rayFrom the starting point of the ray
     * @param rayTo the ending point of the ray
     * @return true if the ray intersects the AABB
     */
    public boolean rayTest(btVector3 rayFrom, btVector3 rayTo) {
        double tmin = 0.0;
        double tmax = Double.MAX_VALUE;

        for (int i = 0; i < 3; i++) {
            if (Math.abs(rayTo.get(i) - rayFrom.get(i)) < 1e-8) {
                if (rayFrom.get(i) < m_aabbMin.get(i) || rayFrom.get(i) > m_aabbMax.get(i)) {
                    return false;
                }
            } else {
                double invD = 1.0 / (rayTo.get(i) - rayFrom.get(i));
                double t1 = (m_aabbMin.get(i) - rayFrom.get(i)) * invD;
                double t2 = (m_aabbMax.get(i) - rayFrom.get(i)) * invD;

                if (t1 > t2) {
                    double temp = t1;
                    t1 = t2;
                    t2 = temp;
                }

                tmin = Math.max(tmin, t1);
                tmax = Math.min(tmax, t2);

                if (tmin > tmax) {
                    return false;
                }
            }
        }

        return true;
    }

    /**
     * Ray intersects AABB test with hit fraction.
     *
     * @param rayFrom the starting point of the ray
     * @param rayTo the ending point of the ray
     * @param hitFraction the hit fraction (output)
     * @return true if the ray intersects the AABB
     */
    public boolean rayTest(btVector3 rayFrom, btVector3 rayTo, double[] hitFraction) {
        double tmin = 0.0;
        double tmax = Double.MAX_VALUE;

        for (int i = 0; i < 3; i++) {
            if (Math.abs(rayTo.get(i) - rayFrom.get(i)) < 1e-8) {
                if (rayFrom.get(i) < m_aabbMin.get(i) || rayFrom.get(i) > m_aabbMax.get(i)) {
                    if (hitFraction != null) hitFraction[0] = tmax;
                    return false;
                }
            } else {
                double invD = 1.0 / (rayTo.get(i) - rayFrom.get(i));
                double t1 = (m_aabbMin.get(i) - rayFrom.get(i)) * invD;
                double t2 = (m_aabbMax.get(i) - rayFrom.get(i)) * invD;

                if (t1 > t2) {
                    double temp = t1;
                    t1 = t2;
                    t2 = temp;
                }

                tmin = Math.max(tmin, t1);
                tmax = Math.min(tmax, t2);

                if (tmin > tmax) {
                    if (hitFraction != null) hitFraction[0] = tmax;
                    return false;
                }
            }
        }

        if (hitFraction != null) hitFraction[0] = tmin;
        return true;
    }

    @Override
    public btDbvtBroadphaseProxy clone() {
        btDbvtBroadphaseProxy copy = new btDbvtBroadphaseProxy(
            new btVector3(m_aabbMin),
            new btVector3(m_aabbMax),
            clientObject,
            proxyType
        );
        copy.m_collisionFilterGroup = this.m_collisionFilterGroup;
        copy.m_collisionFilterMask = this.m_collisionFilterMask;
        copy.m_uniqueId = this.m_uniqueId;
        copy.m_handle = this.m_handle;
        copy.flags = this.flags;
        copy.broadphaseHandle = this.broadphaseHandle;
        copy.refCount = this.refCount;
        copy.timeOfLastUpdate = this.timeOfLastUpdate;
        return copy;
    }

    @Override
    public String toString() {
        return "btDbvtBroadphaseProxy{" +
               "type=" + proxyType +
               ", aabbMin=" + m_aabbMin +
               ", aabbMax=" + m_aabbMax +
               ", handle=" + broadphaseHandle +
               '}';
    }
}
