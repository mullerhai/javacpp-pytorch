/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btDefaultCollisionConfiguration}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import org.bytedeco.pytorch.rl.bullet3.collision.ShapeType;
import org.bytedeco.pytorch.rl.bullet3.collision.dispatch.btCollisionConfiguration;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.*;

/**
 * Pure-Java port of Bullet3's {@code btDefaultCollisionConfiguration}.
 * 
 * Default configuration for Bullet collision detection with full
 * collision algorithm registration.
 */
public class btDefaultCollisionConfiguration extends btCollisionConfiguration {
    
    public static final int DEFAULT_MAX_PERSISTENT_MANIFOLD_POOL_SIZE = 4096;
    public static final int DEFAULT_MAX_COLLISION_ALGORITHM_POOL_SIZE = 4096;
    
    protected int m_persistentManifoldPoolSize = DEFAULT_MAX_PERSISTENT_MANIFOLD_POOL_SIZE;
    protected btPoolAllocator m_persistentManifoldPool;
    protected boolean m_ownsPersistentManifoldPool = true;
    protected btPoolAllocator m_collisionAlgorithmPool;
    protected boolean m_ownsCollisionAlgorithmPool = true;
    
    // Collision algorithm creation functions
    protected btCollisionAlgorithmCreateFunc m_convexConvexCreateFunc;
    protected btCollisionAlgorithmCreateFunc m_convexConcaveCreateFunc;
    protected btCollisionAlgorithmCreateFunc m_swappedConvexConcaveCreateFunc;
    protected btCollisionAlgorithmCreateFunc m_compoundCreateFunc;
    protected btCollisionAlgorithmCreateFunc m_compoundCompoundCreateFunc;
    protected btCollisionAlgorithmCreateFunc m_swappedCompoundCreateFunc;
    protected btCollisionAlgorithmCreateFunc m_emptyCreateFunc;
    protected btCollisionAlgorithmCreateFunc m_sphereSphereCF;
    protected btCollisionAlgorithmCreateFunc m_sphereBoxCF;
    protected btCollisionAlgorithmCreateFunc m_boxSphereCF;
    protected btCollisionAlgorithmCreateFunc m_boxBoxCF;
    protected btCollisionAlgorithmCreateFunc m_sphereTriangleCF;
    protected btCollisionAlgorithmCreateFunc m_triangleSphereCF;
    protected btCollisionAlgorithmCreateFunc m_planeConvexCF;
    protected btCollisionAlgorithmCreateFunc m_convexPlaneCF;
    
    public btDefaultCollisionConfiguration() {
        this(DEFAULT_MAX_PERSISTENT_MANIFOLD_POOL_SIZE, 
             DEFAULT_MAX_COLLISION_ALGORITHM_POOL_SIZE);
    }
    
    public btDefaultCollisionConfiguration(
            int maxPersistentManifoldPoolSize,
            int maxCollisionAlgorithmPoolSize) {
        
        m_persistentManifoldPoolSize = maxPersistentManifoldPoolSize;
        
        // Create pool allocators
        int manifoldSize = 128; // sizeof(btPersistentManifold)
        m_persistentManifoldPool = new btPoolAllocator(manifoldSize);
        
        int algoSize = 64; // sizeof(btCollisionAlgorithm)
        m_collisionAlgorithmPool = new btPoolAllocator(algoSize);
        
        // Initialize collision algorithm creation functions
        initCollisionAlgorithms();
    }
    
    /**
     * Initialize all collision algorithm creation functions.
     */
    private void initCollisionAlgorithms() {
        // Empty shape collision
        m_emptyCreateFunc = new btEmptyAlgorithmCreateFunc();
        
        // Sphere-Sphere collision
        m_sphereSphereCF = new SphereSphereCreateFunc();
        
        // Sphere-Box collision
        m_sphereBoxCF = new SphereBoxCreateFunc(false);
        m_boxSphereCF = new SphereBoxCreateFunc(true);
        
        // Box-Box collision
        m_boxBoxCF = new BoxBoxCreateFunc();
        
        // Sphere-Triangle collision
        m_sphereTriangleCF = new SphereTriangleCreateFunc(false);
        m_triangleSphereCF = new SphereTriangleCreateFunc(true);
        
        // Plane-Convex collision
        m_planeConvexCF = new ConvexPlaneCreateFunc(false);
        m_convexPlaneCF = new ConvexPlaneCreateFunc(true);
        
        // Convex-Convex collision (GJK)
        m_convexConvexCreateFunc = new ConvexConvexCreateFunc();
        
        // Convex-Concave collision
        m_convexConcaveCreateFunc = new ConvexConcaveCreateFunc(false);
        m_swappedConvexConcaveCreateFunc = new ConvexConcaveCreateFunc(true);
        
        // Compound collision
        m_compoundCreateFunc = new CompoundCreateFunc(false);
        m_swappedCompoundCreateFunc = new CompoundCreateFunc(true);
        m_compoundCompoundCreateFunc = new CompoundCompoundCreateFunc();
    }
    
    @Override
    public btPoolAllocator getPersistentManifoldPool() {
        return m_persistentManifoldPool;
    }
    
    @Override
    public btPoolAllocator getCollisionAlgorithmPool() {
        return m_collisionAlgorithmPool;
    }
    
    @Override
    public btCollisionAlgorithmCreateFunc getCollisionAlgorithmCreateFunc(int proxyType0, int proxyType1) {
        // Handle empty shapes
        if (proxyType0 == ShapeType.EMPTY_SHAPE_PROXYTYPE || proxyType1 == ShapeType.EMPTY_SHAPE_PROXYTYPE) {
            return m_emptyCreateFunc;
        }
        
        // Sphere-Sphere
        if (proxyType0 == ShapeType.SPHERE_SHAPE_PROXYTYPE && proxyType1 == ShapeType.SPHERE_SHAPE_PROXYTYPE) {
            return m_sphereSphereCF;
        }
        
        // Sphere-Box
        if (proxyType0 == ShapeType.SPHERE_SHAPE_PROXYTYPE && proxyType1 == ShapeType.BOX_SHAPE_PROXYTYPE) {
            return m_sphereBoxCF;
        }
        if (proxyType0 == ShapeType.BOX_SHAPE_PROXYTYPE && proxyType1 == ShapeType.SPHERE_SHAPE_PROXYTYPE) {
            return m_boxSphereCF;
        }
        
        // Box-Box
        if (proxyType0 == ShapeType.BOX_SHAPE_PROXYTYPE && proxyType1 == ShapeType.BOX_SHAPE_PROXYTYPE) {
            return m_boxBoxCF;
        }
        
        // Sphere-Triangle
        if (proxyType0 == ShapeType.SPHERE_SHAPE_PROXYTYPE && proxyType1 == ShapeType.TRIANGLE_SHAPE_PROXYTYPE) {
            return m_sphereTriangleCF;
        }
        if (proxyType0 == ShapeType.TRIANGLE_SHAPE_PROXYTYPE && proxyType1 == ShapeType.SPHERE_SHAPE_PROXYTYPE) {
            return m_triangleSphereCF;
        }
        
        // Plane-Convex
        if (proxyType0 == ShapeType.STATIC_PLANE_PROXYTYPE && isConvex(proxyType1)) {
            return m_planeConvexCF;
        }
        if (proxyType1 == ShapeType.STATIC_PLANE_PROXYTYPE && isConvex(proxyType0)) {
            return m_convexPlaneCF;
        }
        
        // Compound shapes
        if (proxyType0 == ShapeType.COMPOUND_SHAPE_PROXYTYPE && proxyType1 == ShapeType.COMPOUND_SHAPE_PROXYTYPE) {
            return m_compoundCompoundCreateFunc;
        }
        if (proxyType0 == ShapeType.COMPOUND_SHAPE_PROXYTYPE) {
            return m_compoundCreateFunc;
        }
        if (proxyType1 == ShapeType.COMPOUND_SHAPE_PROXYTYPE) {
            return m_swappedCompoundCreateFunc;
        }
        
        // Convex-Concave (triangle mesh)
        if (isConcave(proxyType0) && isConvex(proxyType1)) {
            return m_convexConcaveCreateFunc;
        }
        if (isConvex(proxyType0) && isConcave(proxyType1)) {
            return m_swappedConvexConcaveCreateFunc;
        }
        
        // Default: Convex-Convex
        return m_convexConvexCreateFunc;
    }
    
    @Override
    public btCollisionAlgorithmCreateFunc getClosestPointsAlgorithmCreateFunc(int proxyType0, int proxyType1) {
        return getCollisionAlgorithmCreateFunc(proxyType0, proxyType1);
    }
    
    /**
     * Check if shape type is convex.
     */
    private boolean isConvex(int shapeType) {
        return shapeType == ShapeType.BOX_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.SPHERE_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.CAPSULE_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.CYLINDER_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.CONE_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.CONVEX_HULL_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.CONVEX_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.MULTI_SPHERE_SHAPE_PROXYTYPE;
    }
    
    /**
     * Check if shape type is concave.
     */
    private boolean isConcave(int shapeType) {
        return shapeType == ShapeType.TRIANGLE_MESH_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.BVH_TRIANGLE_MESH_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.HEIGHTFIELD_TERRAIN_SHAPE_PROXYTYPE ||
               shapeType == ShapeType.CONCAVE_SHAPE_PROXYTYPE;
    }
    
    // ==================== Algorithm Creation Functions ====================
    
    /**
     * Empty collision algorithm creation function.
     */
    private class btEmptyAlgorithmCreateFunc extends btCollisionAlgorithmCreateFunc {
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btCollisionAlgorithm(ci);
        }
    }
    
    /**
     * Sphere-Sphere collision algorithm creation function.
     */
    private class SphereSphereCreateFunc extends btCollisionAlgorithmCreateFunc {
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btSphereSphereCollisionAlgorithm(ci, body0Wrap, body1Wrap);
        }
    }
    
    /**
     * Sphere-Box collision algorithm creation function.
     */
    private class SphereBoxCreateFunc extends btCollisionAlgorithmCreateFunc {
        private final boolean m_swapped;
        
        SphereBoxCreateFunc(boolean swapped) {
            m_swapped = swapped;
        }
        
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btSphereBoxCollisionAlgorithm(ci, body0Wrap, body1Wrap, m_swapped);
        }
    }
    
    /**
     * Box-Box collision algorithm creation function.
     */
    private class BoxBoxCreateFunc extends btCollisionAlgorithmCreateFunc {
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btBoxBoxCollisionAlgorithm(ci, body0Wrap, body1Wrap);
        }
    }
    
    /**
     * Sphere-Triangle collision algorithm creation function.
     */
    private class SphereTriangleCreateFunc extends btCollisionAlgorithmCreateFunc {
        private final boolean m_swapped;
        
        SphereTriangleCreateFunc(boolean swapped) {
            m_swapped = swapped;
        }
        
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btSphereTriangleCollisionAlgorithm(ci, body0Wrap, body1Wrap, m_swapped);
        }
    }
    
    /**
     * Convex-Plane collision algorithm creation function.
     */
    private class ConvexPlaneCreateFunc extends btCollisionAlgorithmCreateFunc {
        private final boolean m_swapped;
        
        ConvexPlaneCreateFunc(boolean swapped) {
            m_swapped = swapped;
        }
        
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btConvexPlaneCollisionAlgorithm(ci, body0Wrap, body1Wrap, m_swapped);
        }
    }
    
    /**
     * Convex-Convex collision algorithm creation function.
     */
    private class ConvexConvexCreateFunc extends btCollisionAlgorithmCreateFunc {
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btConvexConvexAlgorithm(ci, body0Wrap, body1Wrap, null);
        }
    }
    
    /**
     * Convex-Concave collision algorithm creation function.
     */
    private class ConvexConcaveCreateFunc extends btCollisionAlgorithmCreateFunc {
        private final boolean m_swapped;
        
        ConvexConcaveCreateFunc(boolean swapped) {
            m_swapped = swapped;
        }
        
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btConvexConcaveCollisionAlgorithm(ci, body0Wrap, body1Wrap, m_swapped);
        }
    }
    
    /**
     * Compound collision algorithm creation function.
     */
    private class CompoundCreateFunc extends btCollisionAlgorithmCreateFunc {
        private final boolean m_swapped;
        
        CompoundCreateFunc(boolean swapped) {
            m_swapped = swapped;
        }
        
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btCompoundCollisionAlgorithm(ci, body0Wrap, body1Wrap, m_swapped);
        }
    }
    
    /**
     * Compound-Compound collision algorithm creation function.
     */
    private class CompoundCompoundCreateFunc extends btCollisionAlgorithmCreateFunc {
        @Override
        public btCollisionAlgorithm CreateCollisionAlgorithm(
                btCollisionAlgorithmConstructionInfo ci,
                btCollisionObjectWrapper body0Wrap,
                btCollisionObjectWrapper body1Wrap) {
            return new btCompoundCollisionAlgorithm(ci, body0Wrap, body1Wrap, false);
        }
    }
    
    /**
     * Set the number of perturbation iterations for convex-convex collision.
     */
    public void setConvexConvexMultipointIterations(int numPerturbationIterations, int minimumPointsPerturbationThreshold) {
        // Implementation for multipoint contacts
    }
    
    /**
     * Set the number of perturbation iterations for plane-convex collision.
     */
    public void setPlaneConvexMultipointIterations(int numPerturbationIterations, int minimumPointsPerturbationThreshold) {
        // Implementation for multipoint contacts
    }
}
