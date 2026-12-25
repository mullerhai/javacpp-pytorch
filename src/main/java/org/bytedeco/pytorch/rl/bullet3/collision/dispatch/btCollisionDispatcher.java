/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btCollisionDispatcher}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.broadphase.btBroadphasePair;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionAlgorithmConstructionInfo;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionAlgorithm;
import org.bytedeco.pytorch.rl.bullet3.collision.ShapeType;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;

/**
 * Pure-Java port of Bullet3's {@code btCollisionDispatcher}.
 * 
 * Supports algorithms that handle ConvexConvex and ConvexConcave collision pairs.
 * Handles Time of Impact, Closest Points and Penetration Depth calculations.
 */
public class btCollisionDispatcher implements btDispatcher {
    
    public static final int MAX_BROADPHASE_COLLISION_TYPES = ShapeType.LAST_SHAPE_TYPE + 1;
    
    public static final int CD_STATIC_STATIC_REPORTED = 1;
    public static final int CD_USE_RELATIVE_CONTACT_BREAKING_THRESHOLD = 2;
    public static final int CD_DISABLE_CONTACTPOOL_DYNAMIC_ALLOCATION = 4;
    
    protected int m_dispatcherFlags = 0;
    protected final List<btPersistentManifold> m_manifoldsPtr = new ArrayList<>();
    protected btNearCallback m_nearCallback = null;
    protected btPoolAllocator m_collisionAlgorithmPoolAllocator;
    protected btPoolAllocator m_persistentManifoldPoolAllocator;
    protected final btCollisionAlgorithmCreateFunc[][] m_doubleDispatchContactPoints;
    protected final btCollisionAlgorithmCreateFunc[][] m_doubleDispatchClosestPoints;
    protected btCollisionConfiguration m_collisionConfiguration;
    
    public interface btNearCallback {
        void callback(btBroadphasePair collisionPair, btCollisionDispatcher dispatcher, btDispatcherInfo dispatchInfo);
    }
    
    public btCollisionDispatcher(btCollisionConfiguration collisionConfiguration) {
        m_collisionConfiguration = collisionConfiguration;
        
        m_persistentManifoldPoolAllocator = collisionConfiguration.getPersistentManifoldPool();
        m_collisionAlgorithmPoolAllocator = collisionConfiguration.getCollisionAlgorithmPool();
        
        m_doubleDispatchContactPoints = new btCollisionAlgorithmCreateFunc[MAX_BROADPHASE_COLLISION_TYPES][MAX_BROADPHASE_COLLISION_TYPES];
        m_doubleDispatchClosestPoints = new btCollisionAlgorithmCreateFunc[MAX_BROADPHASE_COLLISION_TYPES][MAX_BROADPHASE_COLLISION_TYPES];
        
        // Register default collision algorithms
        for (int i = 0; i < MAX_BROADPHASE_COLLISION_TYPES; i++) {
            for (int j = 0; j < MAX_BROADPHASE_COLLISION_TYPES; j++) {
                m_doubleDispatchContactPoints[i][j] = collisionConfiguration.getCollisionAlgorithmCreateFunc(i, j);
                m_doubleDispatchClosestPoints[i][j] = collisionConfiguration.getClosestPointsAlgorithmCreateFunc(i, j);
            }
        }
    }
    
    /**
     * Register a collision create function for a pair of proxy types.
     */
    public void registerCollisionCreateFunc(int proxyType0, int proxyType1, btCollisionAlgorithmCreateFunc createFunc) {
        if (proxyType0 >= 0 && proxyType0 < MAX_BROADPHASE_COLLISION_TYPES &&
            proxyType1 >= 0 && proxyType1 < MAX_BROADPHASE_COLLISION_TYPES) {
            m_doubleDispatchContactPoints[proxyType0][proxyType1] = createFunc;
            createFunc.setSwapped(false);
        }
    }
    
    /**
     * Register a closest points create function for a pair of proxy types.
     */
    public void registerClosestPointsCreateFunc(int proxyType0, int proxyType1, btCollisionAlgorithmCreateFunc createFunc) {
        if (proxyType0 >= 0 && proxyType0 < MAX_BROADPHASE_COLLISION_TYPES &&
            proxyType1 >= 0 && proxyType1 < MAX_BROADPHASE_COLLISION_TYPES) {
            m_doubleDispatchClosestPoints[proxyType0][proxyType1] = createFunc;
            createFunc.setSwapped(false);
        }
    }
    
    @Override
    public int getNumManifolds() {
        return m_manifoldsPtr.size();
    }
    
    @Override
    public btPersistentManifold[] getInternalManifoldPointer() {
        return m_manifoldsPtr.toArray(new btPersistentManifold[0]);
    }
    
    @Override
    public btPersistentManifold getManifoldByIndexInternal(int index) {
        if (index >= 0 && index < m_manifoldsPtr.size()) {
            return m_manifoldsPtr.get(index);
        }
        return null;
    }
    
    @Override
    public btPersistentManifold getNewManifold(Object b0, Object b1) {
        btPersistentManifold manifold = new btPersistentManifold();
        m_manifoldsPtr.add(manifold);
        return manifold;
    }
    
    @Override
    public void releaseManifold(btPersistentManifold manifold) {
        m_manifoldsPtr.remove(manifold);
    }
    
    @Override
    public void clearManifold(btPersistentManifold manifold) {
        manifold.clearManifold();
    }
    
    @Override
    public btCollisionAlgorithm findAlgorithm(
            btCollisionObjectWrapper body0Wrap,
            btCollisionObjectWrapper body1Wrap,
            btPersistentManifold sharedManifold,
            int queryType) {
        // Find appropriate collision algorithm based on shape types
        int proxyType0 = body0Wrap.m_collisionObject.getCollisionShapeType();
        int proxyType1 = body1Wrap.m_collisionObject.getCollisionShapeType();
        
        btCollisionAlgorithmCreateFunc createFunc = m_doubleDispatchContactPoints[proxyType0][proxyType1];
        if (createFunc != null) {
            btCollisionAlgorithmConstructionInfo ci =
                new btCollisionAlgorithmConstructionInfo();
            return createFunc.CreateCollisionAlgorithm(ci, body0Wrap, body1Wrap);
        }
        return null;
    }
    
    @Override
    public boolean needsCollision(
            btCollisionObject body0,
            btCollisionObject body1) {
        boolean collides = (body0.getBroadphaseHandle().m_collisionFilterGroup & 
                           body1.getBroadphaseHandle().m_collisionFilterMask) != 0;
        collides = collides && (body1.getBroadphaseHandle().m_collisionFilterGroup & 
                               body0.getBroadphaseHandle().m_collisionFilterMask) != 0;
        return collides;
    }
    
    @Override
    public boolean needsResponse(
            btCollisionObject body0,
            btCollisionObject body1) {
        return body0.hasAnisotropicFriction(ShapeType.ANISOTROPIC_FRICTION_ENABLED) &&
               body1.hasAnisotropicFriction(ShapeType.ANISOTROPIC_FRICTION_ENABLED);
    }
    
    @Override
    public void dispatchAllCollisionPairs(
            Object pairCache,
            btDispatcherInfo dispatchInfo,
            btDispatcher dispatcher) {
        // This should be implemented by iterating over pairs and calling near callback
    }
    
    public void setNearCallback(btNearCallback nearCallback) {
        m_nearCallback = nearCallback;
    }
    
    public btNearCallback getNearCallback() {
        return m_nearCallback;
    }
    
    public static void defaultNearCallback(
            btBroadphasePair collisionPair,
            btCollisionDispatcher dispatcher,
            btDispatcherInfo dispatchInfo) {
        // Default implementation - find collision algorithm and process
    }
    
    public int getDispatcherFlags() {
        return m_dispatcherFlags;
    }
    
    public void setDispatcherFlags(int flags) {
        m_dispatcherFlags = flags;
    }
    
    public btCollisionConfiguration getCollisionConfiguration() {
        return m_collisionConfiguration;
    }
    
    public void setCollisionConfiguration(btCollisionConfiguration config) {
        m_collisionConfiguration = config;
    }
    
    @Override
    public Object getInternalManifoldPool() {
        return m_persistentManifoldPoolAllocator;
    }
    
    @Override
    public void freeCollisionAlgorithm(Object ptr) {
        if (m_collisionAlgorithmPoolAllocator != null) {
            // m_collisionAlgorithmPoolAllocator.free(ptr);
        }
    }
}
