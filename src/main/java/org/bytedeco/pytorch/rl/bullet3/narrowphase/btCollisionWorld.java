/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCollisionWorld}.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseInterface;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphasePair;
import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphaseProxy;
import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btSphereShape;
import org.bytedeco.pytorch.rl.bullet3.collision.btStaticPlaneShape;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Top-level collision world. Holds collision objects, runs the
 * broadphase, and dispatches narrow-phase contact computation.
 */
public class btCollisionWorld {

    private final btBroadphaseInterface m_broadphase;
    private final btCollisionDispatcher m_dispatcher;
    private final List<btCollisionObject> m_objects = new ArrayList<>();
    private final Map<btCollisionObject, btPersistentManifold> m_manifolds = new HashMap<>();
    private final btGjkEpa2 m_gjk = new btGjkEpa2();

    public btCollisionWorld(btBroadphaseInterface broadphase) {
        m_broadphase = broadphase;
        m_dispatcher = new btCollisionDispatcher();
    }

    /**
     * Constructor with dispatcher and configuration.
     */
    public btCollisionWorld(btCollisionDispatcher dispatcher, btBroadphaseInterface broadphase,
                           Object collisionConfiguration) {
        m_dispatcher = dispatcher;
        m_broadphase = broadphase;
    }

    public void addCollisionObject(btCollisionObject obj) {
        // Note: m_shape is not directly accessible on btBroadphaseProxy
        // The shape should be set via m_clientObject
        obj.m_proxy.m_clientObject = obj;
        obj.m_proxy.m_collisionFilterGroup = obj.m_group;
        obj.m_proxy.m_collisionFilterMask  = obj.m_mask;
        btVector3 mn = new btVector3();
        btVector3 mx = new btVector3();
        obj.m_shape.getAabb(obj.m_worldTransform, mn, mx);
        m_broadphase.setAabb(obj.m_proxy, mn, mx);
        m_broadphase.createProxy(obj.m_proxy);
        m_objects.add(obj);
    }

    public void removeCollisionObject(btCollisionObject obj) {
        m_broadphase.destroyProxy(obj.m_proxy);
        m_objects.remove(obj);
    }

    public int getNumCollisionObjects() { return m_objects.size(); }

    public btCollisionObject getCollisionObject(int i) { return m_objects.get(i); }

    /**
     * Performs one collision-detection pass: broadphase overlap query,
     * then narrow-phase (GJK) for each pair. Returns the list of
     * contact manifolds.
     */
    public List<btPersistentManifold> performDiscreteCollisionDetection() {
        List<btBroadphasePair> pairs = new ArrayList<>();
        m_broadphase.computeOverlappingPairs(pairs);

        Map<Long, btPersistentManifold> manifoldsByPair = new HashMap<>();
        List<btPersistentManifold> result = new ArrayList<>();

        for (btBroadphasePair pair : pairs) {
            btBroadphaseProxy pa = pair.m_pProxy0;
            btBroadphaseProxy pb = pair.m_pProxy1;
            btCollisionObject objA = findByProxy(pa);
            btCollisionObject objB = findByProxy(pb);
            if (objA == null || objB == null) continue;

            long key = pa.m_uniqueId < pb.m_uniqueId
                     ? ((long) pa.m_uniqueId << 32) | pb.m_uniqueId
                     : ((long) pb.m_uniqueId << 32) | pa.m_uniqueId;

            btPersistentManifold manifold = manifoldsByPair.get(key);
            if (manifold == null) {
                manifold = m_manifolds.get(objA);
                if (manifold == null || !(manifold.m_body1 == objB || manifold.m_body0 == objB)) {
                    manifold = new btPersistentManifold(objA, objB,
                        m_dispatcher.getManifoldUid(objA, objB));
                    m_manifolds.put(objA, manifold);
                }
                manifoldsByPair.put(key, manifold);
                manifold.clearManifold();
            }

            // Run narrow-phase (GJK) to populate contact info.
            // Special case: static-plane vs convex. GJK doesn't converge for
            // infinite half-spaces, so do signed-distance from plane to
            // deepest convex vertex directly.
            if (isStaticPlanePair(objA.m_shape, objB.m_shape)) {
                handleStaticPlanePair(objA, objB, manifold, result);
                continue;
            }

            // ★ V2 (Python/Bullet parity): Bullet3 does **not** run GJK for
            // two spheres — `btSphereSphereCollisionAlgorithm` computes the
            // contact analytically.  GJK/EPA on spheres is numerically
            // fragile (the support function is discontinuous at the origin),
            // which produced a wrong contact normal and a zero penetration
            // depth.  The analytic path is exact and much cheaper.
            if (objA.m_shape instanceof btSphereShape && objB.m_shape instanceof btSphereShape) {
                handleSphereSpherePair(objA, objB, manifold, result);
                continue;
            }

            btGjkEpa2.Input in = new btGjkEpa2.Input();
            in.m_shapeA = (d, out) -> objA.m_shape.localGetSupportingVertexLocal(d, out);
            in.m_shapeB = (d, out) -> objB.m_shape.localGetSupportingVertexLocal(d, out);
            in.m_transformA_origin.setValue(objA.m_worldTransform.m_origin);
            in.m_transformB_origin.setValue(objB.m_worldTransform.m_origin);
            in.m_radiusA = objA.m_shape.getMargin();
            in.m_radiusB = objB.m_shape.getMargin();
            btGjkEpa2.Output out = m_gjk.run(in);
            if (out.status == btGjkEpa2.Output.Status.SEPARATED) continue;
            if (out.status == btGjkEpa2.Output.Status.FAILED) continue;

            manifold.addContactPoint(out.normal, out.pointOnB, out.pointOnA, out.depth);
            result.add(manifold);
        }
        return result;
    }

    private static boolean isStaticPlanePair(btCollisionShape a,
                                             btCollisionShape b) {
        return a instanceof btStaticPlaneShape
            || b instanceof btStaticPlaneShape;
    }

    /**
     * Analytic sphere-vs-sphere contact generation.
     *
     * <p>★ V2 ★ — mirrors Bullet3's
     * {@code btSphereSphereCollisionAlgorithm::processCollision}:</p>
     *
     * <pre>
     *   d      = centerA − centerB
     *   dist   = |d|
     *   rSum   = radiusA + radiusB
     *   if dist &gt; rSum → no contact
     *
     *   normalOnB = d / dist             (points from B towards A)
     *   depth     = rSum − dist          (positive = penetration)
     *   pointOnB  = centerB + normalOnB · radiusB
     *   pointOnA  = centerA − normalOnB · radiusA
     * </pre>
     *
     * <p>The degenerate case of two coincident centres is handled with the
     * x axis as the normal.</p>
     */
    private void handleSphereSpherePair(btCollisionObject objA, btCollisionObject objB,
                                        btPersistentManifold manifold,
                                        List<btPersistentManifold> result) {
        double radiusA = ((btSphereShape) objA.m_shape).getRadius();
        double radiusB = ((btSphereShape) objB.m_shape).getRadius();
        double rSum = radiusA + radiusB;

        btVector3 centerA = objA.m_worldTransform.m_origin;
        btVector3 centerB = objB.m_worldTransform.m_origin;
        btVector3 d = btVector3.sub(centerA, centerB);
        double dist = d.length();

        if (dist > rSum) {
            return;     // separated
        }

        btVector3 normal;
        if (dist > 1e-9) {
            normal = btVector3.mul(d, 1.0 / dist);
        } else {
            normal = new btVector3(1, 0, 0);
        }

        btVector3 pointOnB = btVector3.add(centerB, btVector3.mul(normal, radiusB));
        btVector3 pointOnA = btVector3.sub(centerA, btVector3.mul(normal, radiusA));
        double depth = rSum - dist;

        manifold.addContactPoint(normal, pointOnB, pointOnA, depth);
        result.add(manifold);
    }

    private static void handleStaticPlanePair(btCollisionObject objA, btCollisionObject objB,
                                              btPersistentManifold manifold,
                                              List<btPersistentManifold> result) {
        btStaticPlaneShape plane;
        btCollisionObject convexObj;
        if (objA.m_shape instanceof btStaticPlaneShape) {
            plane = (btStaticPlaneShape) objA.m_shape;
            convexObj = objB;
        } else {
            plane = (btStaticPlaneShape) objB.m_shape;
            convexObj = objA;
        }
        // Plane is defined by: {x : dot(normal, x) + constant <= 0}.
        // We need to find the vertex of `convexObj` with the smallest
        // (most negative) signed distance to the plane. That's the
        // support along -plane normal.
        btVector3 negNormal = plane.getPlaneNormal().copy().negate();
        btVector3 deep = convexObj.m_shape.localGetSupportingVertexLocal(negNormal, new btVector3());
        // Transform to world: apply rotation then translation.
        btVector3 rot = convexObj.m_worldTransform.m_basis.transform(deep);
        btVector3 world = btVector3.add(convexObj.m_worldTransform.m_origin, rot, new btVector3());
        double signed = plane.getPlaneNormal().dot(world) + plane.getPlaneConstant();
        if (signed > 0.0) {
            // Above plane - no contact.
            return;
        }
        // ★ V2: unify the contact convention with the rest of the narrowphase.
        //
        //  * `m_normalWorldOnB` points **from B towards A** (this is what
        //    Bullet3's `btManifoldPoint::m_normalWorldOnB` means, and what
        //    the sequential-impulse solver assumes when it computes
        //    `relVel = n · (vA − vB)`).
        //  * `m_distance1` is the **penetration depth** and is positive
        //    while the shapes overlap.
        //
        // The static plane is object A, the convex body is object B, so the
        // normal must point from the body back down into the plane, i.e.
        // opposite to the plane's own (outward) normal.
        btVector3 normalOnB = plane.getPlaneNormal().copy().negate();
        double depth = -signed;
        manifold.addContactPoint(normalOnB, world, world, depth);
        result.add(manifold);
    }

    private btCollisionObject findByProxy(btBroadphaseProxy proxy) {
        for (btCollisionObject o : m_objects) {
            if (o.m_proxy == proxy) return o;
        }
        return null;
    }

    public btBroadphaseInterface getBroadphase() { return m_broadphase; }
    public btCollisionDispatcher getDispatcher() { return m_dispatcher; }
}