/*
 * Copyright (C) 2024 torchMuller Project
 *
 * ShapeType enumerates the broad-category collision shape kinds in
 * Bullet3. Java port of {@code BroadphaseNativeTypes} /
 * {@code CollisionShape::ShapeType}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

/** All collision shape categories supported by the port. */
public enum ShapeType {
    BOX,
    SPHERE,
    CAPSULE,
    CYLINDER,
    CONE,
    CONVEX_HULL,
    COMPOUND,
    TRIANGLE_MESH,
    HEIGHTFIELD_TERRAIN,
    STATIC_PLANE,
    CONVEX_2D_SHAPE,
    MULTI_SPHERE,
    UNIFORM_SCALING_SHAPE,
    UNKNOWN;
    
    // Proxy types for collision dispatcher
    public static final int INVALID_SHAPE_PROXYTYPE = -1;
    public static final int BOX_SHAPE_PROXYTYPE = 0;
    public static final int SPHERE_SHAPE_PROXYTYPE = 1;
    public static final int CAPSULE_SHAPE_PROXYTYPE = 2;
    public static final int CYLINDER_SHAPE_PROXYTYPE = 3;
    public static final int CONE_SHAPE_PROXYTYPE = 4;
    public static final int CONVEX_HULL_SHAPE_PROXYTYPE = 5;
    public static final int COMPOUND_SHAPE_PROXYTYPE = 6;
    public static final int TRIANGLE_MESH_SHAPE_PROXYTYPE = 7;
    public static final int HEIGHTFIELD_TERRAIN_SHAPE_PROXYTYPE = 8;
    public static final int STATIC_PLANE_PROXYTYPE = 9;
    public static final int CONVEX_2D_SHAPE_PROXYTYPE = 10;
    public static final int CONVEX_TRIANGLEMESH_SHAPE_PROXYTYPE = 11;
    public static final int TETRAHEDRAL_SHAPE_PROXYTYPE = 12;
    public static final int CONVEX_POINT_CLOUD_SHAPE_PROXYTYPE = 13;
    public static final int CUSTOM_POLYHEDRAL_SHAPE_TYPE = 14;
    public static final int CUSTOM_CONVEX_SHAPE_TYPE = 15;
    public static final int CONCAVE_SHAPE_PROXYTYPE = 16;
    public static final int COMPOUND_SHAPE_PROXYTYPE_ALT = 17;
    public static final int SOFT_BODY_SHAPE_PROXYTYPE = 18;
    public static final int MULTI_SPHERE_SHAPE_PROXYTYPE = 19;
    public static final int EMPTY_SHAPE_PROXYTYPE = 20;
    public static final int STATIC_COMPOUND_SHAPE_PROXYTYPE = 21;
    public static final int BVH_TRIANGLE_MESH_SHAPE_PROXYTYPE = 22;
    public static final int STATIC_PLANE_SHAPE_PROXYTYPE = 23;
    public static final int CONVEX_SHAPE_PROXYTYPE = 24;
    public static final int TRIANGLE_SHAPE_PROXYTYPE = 25;
    public static final int TRIANGLE_INDEX_VERTEX_ARRAY_SHAPE_PROXYTYPE = 26;
    public static final int TRIANGLE_INDEX_VERTEX_MATERIAL_ARRAY_SHAPE_PROXYTYPE = 27;
    public static final int MULTIMATERIAL_TRIANGLE_MESH_SHAPE_PROXYTYPE = 28;
    public static final int LAST_SHAPE_TYPE = 29;
    
    // Anisotropic friction flags
    public static final int ANISOTROPIC_FRICTION_ENABLED = 1;
    public static final int ANISOTROPIC_FRICTION = 2;
    public static final int HAS_CONTACT_STIFFNESS_DAMPING = 4;
    public static final int HAS_ROLLING_FRICTION = 8;
    public static final int HAS_SPINNING_FRICTION = 16;
    public static final int HAS_FRICTION_ANCHOR = 32;
    public static final int HAS_COLLISION_STIFFNESS_DAMPING = 64;
    public static final int HAS_COLLISION_RESPONSE = 128;

    // Additional proxy types for margin calculation compatibility
}