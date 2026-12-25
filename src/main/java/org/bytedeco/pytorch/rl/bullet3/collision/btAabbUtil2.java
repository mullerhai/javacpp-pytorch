/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's AABB utility functions.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * AABB (Axis-Aligned Bounding Box) utility functions.
 * Pure-Java port of Bullet3's {@code btAabbUtil2}.
 */
public final class btAabbUtil2 {
    
    private btAabbUtil2() {} // Prevent instantiation
    
    /**
     * Test if triangle intersects AABB.
     * 
     * @param triangle Array of 3 vertices
     * @param aabbMin AABB minimum corner
     * @param aabbMax AABB maximum corner
     * @return true if triangle intersects AABB
     */
    public static boolean testTriangleAgainstAabb2(btVector3[] triangle, btVector3 aabbMin, btVector3 aabbMax) {
        // Check if any vertex is inside AABB
        for (int i = 0; i < 3; i++) {
            btVector3 v = triangle[i];
            if (v.x() >= aabbMin.x() && v.x() <= aabbMax.x() &&
                v.y() >= aabbMin.y() && v.y() <= aabbMax.y() &&
                v.z() >= aabbMin.z() && v.z() <= aabbMax.z()) {
                return true;
            }
        }
        
        // Check if AABB center is inside triangle (simplified)
        btVector3 center = new btVector3(
            (aabbMin.x() + aabbMax.x()) * 0.5,
            (aabbMin.y() + aabbMax.y()) * 0.5,
            (aabbMin.z() + aabbMax.z()) * 0.5
        );
        
        // Test AABB edges against triangle planes (simplified SAT test)
        // Check if triangle intersects AABB using separating axis theorem
        
        // Get triangle edges
        btVector3 edge0 = new btVector3(
            triangle[1].x() - triangle[0].x(),
            triangle[1].y() - triangle[0].y(),
            triangle[1].z() - triangle[0].z()
        );
        btVector3 edge1 = new btVector3(
            triangle[2].x() - triangle[1].x(),
            triangle[2].y() - triangle[1].y(),
            triangle[2].z() - triangle[1].z()
        );
        btVector3 edge2 = new btVector3(
            triangle[0].x() - triangle[2].x(),
            triangle[0].y() - triangle[2].y(),
            triangle[0].z() - triangle[2].z()
        );
        
        // Triangle normal
        btVector3 normal = new btVector3(
            edge0.y() * edge1.z() - edge0.z() * edge1.y(),
            edge0.z() * edge1.x() - edge0.x() * edge1.z(),
            edge0.x() * edge1.y() - edge0.y() * edge1.x()
        );
        
        // Test separating axes
        // 3 axes from triangle normal
        double d = normal.x() * triangle[0].x() + normal.y() * triangle[0].y() + normal.z() * triangle[0].z();
        double dMin = Math.min(
            Math.min(normal.x() * aabbMin.x(), normal.x() * aabbMax.x()) +
            Math.min(normal.y() * aabbMin.y(), normal.y() * aabbMax.y()) +
            Math.min(normal.z() * aabbMin.z(), normal.z() * aabbMax.z()),
            Math.min(normal.x() * aabbMin.x(), normal.x() * aabbMax.x()) +
            Math.min(normal.y() * aabbMin.y(), normal.y() * aabbMax.y()) +
            Math.min(normal.z() * aabbMin.z(), normal.z() * aabbMax.z())
        );
        double dMax = Math.max(
            Math.max(normal.x() * aabbMin.x(), normal.x() * aabbMax.x()) +
            Math.max(normal.y() * aabbMin.y(), normal.y() * aabbMax.y()) +
            Math.max(normal.z() * aabbMin.z(), normal.z() * aabbMax.z()),
            Math.max(normal.x() * aabbMin.x(), normal.x() * aabbMax.x()) +
            Math.max(normal.y() * aabbMin.y(), normal.y() * aabbMax.y()) +
            Math.max(normal.z() * aabbMin.z(), normal.z() * aabbMax.z())
        );
        
        if (dMax < d || dMin > d) {
            return false;
        }
        
        // 9 axes from AABB faces crossed with triangle edges
        btVector3[] aabbAxes = {
            new btVector3(1, 0, 0),
            new btVector3(0, 1, 0),
            new btVector3(0, 0, 1)
        };
        
        btVector3[] triEdges = {edge0, edge1, edge2};
        
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                // Cross product
                btVector3 axis = new btVector3(
                    aabbAxes[i].y() * triEdges[j].z() - aabbAxes[i].z() * triEdges[j].y(),
                    aabbAxes[i].z() * triEdges[j].x() - aabbAxes[i].x() * triEdges[j].z(),
                    aabbAxes[i].x() * triEdges[j].y() - aabbAxes[i].y() * triEdges[j].x()
                );
                
                double aabbProj = projectAabb(axis, aabbMin, aabbMax);
                double[] triProj = projectTriangle(axis, triangle);
                
                if (aabbProj < triProj[0] || aabbProj > triProj[1]) {
                    return false;
                }
            }
        }
        
        return true;
    }
    
    /**
     * Project AABB onto axis.
     */
    private static double projectAabb(btVector3 axis, btVector3 aabbMin, btVector3 aabbMax) {
        btVector3 center = new btVector3(
            (aabbMin.x() + aabbMax.x()) * 0.5,
            (aabbMin.y() + aabbMax.y()) * 0.5,
            (aabbMin.z() + aabbMax.z()) * 0.5
        );
        btVector3 extent = new btVector3(
            (aabbMax.x() - aabbMin.x()) * 0.5,
            (aabbMax.y() - aabbMin.y()) * 0.5,
            (aabbMax.z() - aabbMin.z()) * 0.5
        );
        
        return axis.x() * center.x() + axis.y() * center.y() + axis.z() * center.z() + 
               Math.abs(axis.x()) * extent.x() + Math.abs(axis.y()) * extent.y() + Math.abs(axis.z()) * extent.z();
    }
    
    /**
     * Project triangle onto axis. Returns [min, max].
     */
    private static double[] projectTriangle(btVector3 axis, btVector3[] triangle) {
        double min = axis.x() * triangle[0].x() + axis.y() * triangle[0].y() + axis.z() * triangle[0].z();
        double max = min;
        
        for (int i = 1; i < 3; i++) {
            double proj = axis.x() * triangle[i].x() + axis.y() * triangle[i].y() + axis.z() * triangle[i].z();
            min = Math.min(min, proj);
            max = Math.max(max, proj);
        }
        
        return new double[] {min, max};
    }
}
