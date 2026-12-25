/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's {@code btSimulationIslandManager}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision.dispatch;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btPersistentManifold;

/**
 * Pure-Java port of Bullet3's {@code btSimulationIslandManager}.
 * 
 * Manages simulation islands for parallel processing. Uses Union-Find
 * algorithm to group collision objects and manifolds into independent
 * islands that can be solved in parallel.
 */
public class btSimulationIslandManager {
    
    // Union-Find data structure
    protected btUnionFind m_unionFind = new btUnionFind();
    
    // Island data
    protected final List<btPersistentManifold> m_islandManifolds = new ArrayList<>();
    protected final List<btCollisionObject> m_islandBodies = new ArrayList<>();
    
    // Island processing
    protected boolean m_splitIslands = true;
    protected int m_islandTag = 0;
    
    // Active collision objects
    protected List<btCollisionObject> m_activeCollisionObjects = new ArrayList<>();
    
    /**
     * Initialize union-find with N elements.
     */
    public void initUnionFind(int n) {
        m_unionFind.reset(n);
    }
    
    /**
     * Get union-find structure.
     */
    public btUnionFind getUnionFind() {
        return m_unionFind;
    }
    
    /**
     * Find unions between overlapping objects using manifolds.
     */
    public void findUnions(btDispatcher dispatcher) {
        int numManifolds = dispatcher.getNumManifolds();
        
        for (int i = 0; i < numManifolds; i++) {
            btPersistentManifold manifold = dispatcher.getManifoldByIndexInternal(i);
            if (manifold == null || manifold.getNumContacts() == 0) continue;
            
            Object body0 = manifold.m_body0;
            Object body1 = manifold.m_body1;
            
            if (!(body0 instanceof btCollisionObject) || !(body1 instanceof btCollisionObject)) {
                continue;
            }
            
            btCollisionObject col0 = (btCollisionObject) body0;
            btCollisionObject col1 = (btCollisionObject) body1;
            
            // Skip sleeping objects
            if (col0.getActivationState() == btCollisionObject.DISABLE_DEACTIVATION &&
                col1.getActivationState() == btCollisionObject.DISABLE_DEACTIVATION) {
                continue;
            }
            
            // Union the two bodies
            int id0 = col0.getIslandTag();
            int id1 = col1.getIslandTag();
            
            if (id0 >= 0 && id1 >= 0) {
                m_unionFind.unite(id0, id1);
            }
        }
    }
    
    /**
     * Build simulation islands from collision detection.
     */
    public void buildIslands(List<btCollisionObject> collisionObjects, btDispatcher dispatcher) {
        m_islandTag = 0;
        
        // Tag all active objects
        for (btCollisionObject colObj : collisionObjects) {
            if (colObj.isStaticOrKinematicObject()) {
                colObj.setIslandTag(-1); // Static/kinematic objects don't need solving
            } else {
                colObj.setIslandTag(m_islandTag++);
            }
        }
        
        // Initialize union-find
        initUnionFind(m_islandTag);
        
        // Find unions based on contact manifolds
        findUnions(dispatcher);
        
        // Find unions based on compound shapes
        for (btCollisionObject colObj : collisionObjects) {
            if (colObj.getActivationState() != btCollisionObject.ISLAND_SLEEPING) {
                // Additional union finding for compound shapes
            }
        }
    }
    
    /**
     * Build and process islands using callback.
     */
    public void buildAndProcessIslands(
            List<btCollisionObject> collisionObjects,
            btDispatcher dispatcher,
            IslandCallback callback) {
        
        // Build islands
        buildIslands(collisionObjects, dispatcher);
        
        // Group bodies and manifolds by island
        groupBodiesAndManifolds(collisionObjects, dispatcher);
        
        // Process each island
        processIslands(callback);
    }
    
    /**
     * Group bodies and manifolds by island.
     */
    protected void groupBodiesAndManifolds(List<btCollisionObject> collisionObjects, btDispatcher dispatcher) {
        m_islandManifolds.clear();
        m_islandBodies.clear();
        
        // Collect manifolds for each island
        int numManifolds = dispatcher.getNumManifolds();
        for (int i = 0; i < numManifolds; i++) {
            btPersistentManifold manifold = dispatcher.getManifoldByIndexInternal(i);
            if (manifold != null && manifold.getNumContacts() > 0) {
                m_islandManifolds.add(manifold);
            }
        }
        
        // Collect bodies for each island
        for (btCollisionObject colObj : collisionObjects) {
            if (colObj.getIslandTag() >= 0) {
                m_islandBodies.add(colObj);
            }
        }
    }
    
    /**
     * Process islands using callback.
     */
    protected void processIslands(IslandCallback callback) {
        if (callback == null) return;
        
        // Process each unique island
        List<btCollisionObject> islandBodies = new ArrayList<>();
        List<btPersistentManifold> islandManifolds = new ArrayList<>();
        
        int[] processedTags = new int[m_islandTag];
        for (int i = 0; i < processedTags.length; i++) {
            processedTags[i] = -1;
        }
        
        // Group by island ID
        for (int i = 0; i < m_islandBodies.size(); i++) {
            btCollisionObject body = m_islandBodies.get(i);
            int islandId = body.getIslandTag();
            
            if (islandId < 0 || islandId >= m_unionFind.getNumElements()) continue;
            
            int rootId = m_unionFind.find(islandId);
            
            if (processedTags[rootId] < 0) {
                processedTags[rootId] = islandBodies.size();
                islandBodies.add(body);
            }
        }
        
        // Group manifolds
        for (btPersistentManifold manifold : m_islandManifolds) {
            Object body0 = manifold.m_body0;
            Object body1 = manifold.m_body1;
            
            if (!(body0 instanceof btCollisionObject) || !(body1 instanceof btCollisionObject)) {
                continue;
            }
            
            btCollisionObject col0 = (btCollisionObject) body0;
            btCollisionObject col1 = (btCollisionObject) body1;
            
            int islandId0 = col0.getIslandTag();
            int islandId1 = col1.getIslandTag();
            
            if (islandId0 < 0 || islandId1 < 0) continue;
            
            int rootId = m_unionFind.find(islandId0);
            islandManifolds.add(manifold);
        }
        
        // Call callback for each island
        int islandId = 0;
        for (int i = 0; i < islandBodies.size(); i++) {
            callback.processIsland(
                islandBodies.toArray(new btCollisionObject[0]),
                islandBodies.size(),
                islandManifolds.toArray(new btPersistentManifold[0]),
                islandManifolds.size(),
                islandId++
            );
        }
    }
    
    /**
     * Set split islands mode.
     */
    public void setSplitIslands(boolean doSplitIslands) {
        m_splitIslands = doSplitIslands;
    }
    
    /**
     * Check if islands are split.
     */
    public boolean getSplitIslands() {
        return m_splitIslands;
    }
    
    /**
     * Wake up all bodies in an island.
     */
    public void wakeUpIsland(btCollisionObject[] bodies, int numBodies, boolean forceActivation) {
        for (int i = 0; i < numBodies; i++) {
            if (forceActivation) {
                bodies[i].activate();
            } else {
                bodies[i].wakeUp();
            }
        }
    }
    
    /**
     * Put bodies in an island to sleep.
     */
    public void putToSleepIsland(btCollisionObject[] bodies, int numBodies) {
        for (int i = 0; i < numBodies; i++) {
            bodies[i].setActivationState(btCollisionObject.ISLAND_SLEEPING);
        }
    }
    
    /**
     * Callback interface for island processing.
     */
    public interface IslandCallback {
        void processIsland(
            btCollisionObject[] bodies,
            int numBodies,
            btPersistentManifold[] manifolds,
            int numManifolds,
            int islandId);
    }
}
