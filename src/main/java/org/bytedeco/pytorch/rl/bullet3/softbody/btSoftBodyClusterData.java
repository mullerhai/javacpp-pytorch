/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java implementation of soft body cluster data structures.
 * Reference: bullet3-master/src/SoftBody/btSoftBodyInternals.h (Cluster definitions)
 */
package org.bytedeco.pytorch.rl.bullet3.softbody;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Data structures for soft body clustering and mass-aggregate simulation.
 *
 * <p>Clusters group nodes together for efficient rigid-soft body interactions.
 * Key features:</p>
 *
 * <ul>
 *   <li><b>Mass aggregates</b> - Groups of nodes treated as rigid bodies</li>
 *   <li><b>Impulse-based collision</b> - Efficient collision response</li>
 *   <li><b>Deformable-to-rigid transition</b> - Adaptive clustering</li>
 *   <li><b>Velocity field</b> - Per-cluster velocity storage</li>
 * </ul>
 *
 * <p>Clustering enables:</p>
 * <ul>
 *   <li>Faster collision detection with rigid bodies</li>
 *   <li>Stable simulation for high-speed impacts</li>
 *   <li>Hierarchical simulation (multi-scale)</li>
 *   <li>GPU-friendly data structures</li>
 * </ul>
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * btSoftBodyClusterData cluster = new btSoftBodyClusterData();
 * cluster.m_mass = totalMass;
 * cluster.m_com.setValue(centerOfMass);
 * cluster.m_invInertia.setInertiaTensor(inertia);
 * 
 * // Add nodes to cluster
 * for (Node node : selectedNodes) {
 *     cluster.addNode(node);
 * }
 * 
 * // Update velocities
 * cluster.updateVelocity(linearVelocity, angularVelocity);
 * }</pre>
 */
public class btSoftBodyClusterData implements Serializable {
    private static final long serialVersionUID = 1L;

    // ===== Cluster Index Constants =====

    /** Invalid cluster index */
    public static final int INVALID_CLUSTER = -1;

    // ===== Cluster Feature =====

    /**
     * Feature data for collision detection.
     * Represents a point on the cluster surface for collision purposes.
     */
    public static class Feature implements Serializable {
        private static final long serialVersionUID = 1L;

        /** Cluster index */
        public int m_cluster;

        /** Feature type (0=vertex, 1=edge, 2=face) */
        public int m_type;

        /** Index within the feature type */
        public int m_index;

        /** Barycentric coordinates for interpolation */
        public double m_barycentricA;
        public double m_barycentricB;
        public double m_barycentricC;

        public Feature() {
            m_cluster = INVALID_CLUSTER;
            m_type = 0;
            m_index = 0;
        }

        public Feature(int cluster, int type, int index) {
            m_cluster = cluster;
            m_type = type;
            m_index = index;
        }

        /**
         * Get the feature position from the soft body.
         */
        public btVector3 getPosition(btSoftBody body) {
            if (m_cluster < 0 || m_cluster >= body.m_clusters.size()) {
                return new btVector3();
            }

            btSoftBody.Cluster cluster = body.m_clusters.get(m_cluster);
            
            if (cluster.m_nodes.isEmpty()) {
                return new btVector3();
            }

            switch (m_type) {
                case 0: // Vertex
                    if (m_index < cluster.m_nodes.size()) {
                        return new btVector3(cluster.m_nodes.get(m_index).m_x);
                    }
                    break;
                case 1: // Edge
                    // Would need edge data
                    break;
                case 2: // Face
                    if (m_index < body.m_faces.size()) {
                        btSoftBody.Face face = body.m_faces.get(m_index);
                        btVector3 pos = new btVector3();
                        pos.setValue(
                            face.m_n0.m_x.x() * m_barycentricA +
                            face.m_n1.m_x.x() * m_barycentricB +
                            face.m_n2.m_x.x() * m_barycentricC,
                            face.m_n0.m_x.y() * m_barycentricA +
                            face.m_n1.m_x.y() * m_barycentricB +
                            face.m_n2.m_x.y() * m_barycentricC,
                            face.m_n0.m_x.z() * m_barycentricA +
                            face.m_n1.m_x.z() * m_barycentricB +
                            face.m_n2.m_x.z() * m_barycentricC
                        );
                        return pos;
                    }
                    break;
            }
            
            return new btVector3();
        }
    }

    // ===== Collision Shape Types =====

    /** Sphere collision shape */
    public static final int SPHERE = 0;

    /** Box collision shape */
    public static final int BOX = 1;

    /** Convex hull collision shape */
    public static final int CONVEX_HULL = 2;

    /** Capsule collision shape */
    public static final int CAPSULE = 3;

    // ===== Cluster Collision Shape =====

    /**
     * Collision shape for a cluster.
     */
    public static class CollisionShape implements Serializable {
        private static final long serialVersionUID = 1L;

        /** Shape type */
        public int m_type;

        /** Center of mass offset */
        public btVector3 m_center = new btVector3();

        /** Radius for sphere/capsule */
        public double m_radius;

        /** Half-extents for box */
        public btVector3 m_halfExtents = new btVector3();

        /** Capsule length */
        public double m_length;

        public CollisionShape() {
            m_type = SPHERE;
            m_radius = 0.5;
            m_halfExtents.setValue(0.5, 0.5, 0.5);
            m_length = 1.0;
        }

        public CollisionShape(int type) {
            this();
            m_type = type;
        }

        /**
         * Create a sphere collision shape.
         */
        public static CollisionShape createSphere(double radius) {
            CollisionShape shape = new CollisionShape(SPHERE);
            shape.m_radius = radius;
            return shape;
        }

        /**
         * Create a box collision shape.
         */
        public static CollisionShape createBox(btVector3 halfExtents) {
            CollisionShape shape = new CollisionShape(BOX);
            shape.m_halfExtents.setValue(halfExtents);
            return shape;
        }

        /**
         * Create a capsule collision shape.
         */
        public static CollisionShape createCapsule(double radius, double length) {
            CollisionShape shape = new CollisionShape(CAPSULE);
            shape.m_radius = radius;
            shape.m_length = length;
            return shape;
        }

        /**
         * Get the bounding sphere radius.
         */
        public double getBoundingRadius() {
            switch (m_type) {
                case SPHERE:
                    return m_radius;
                case BOX:
                    return m_halfExtents.length();
                case CAPSULE:
                    return m_radius + m_length * 0.5;
                case CONVEX_HULL:
                    return m_radius; // Computed externally
                default:
                    return m_radius;
            }
        }
    }

    // ===== Cluster Data =====

    /**
     * Cluster data structure for mass-aggregate simulation.
     */
    public static class ClusterData implements Serializable {
        private static final long serialVersionUID = 1L;

        /** Unique cluster identifier */
        public int m_id;

        /** Node indices belonging to this cluster */
        public List<Integer> m_nodeIndices = new ArrayList<>();

        /** Center of mass position */
        public btVector3 m_com = new btVector3();

        /** Previous center of mass (for Verlet) */
        public btVector3 m_com0 = new btVector3();

        /** Linear velocity */
        public btVector3 m_lv = new btVector3();

        /** Angular velocity */
        public btVector3 m_av = new btVector3();

        /** Total mass of the cluster */
        public double m_mass;

        /** Inverse mass */
        public double m_invMass;

        /** Inverse inertia tensor (diagonal) */
        public btVector3 m_invInertia = new btVector3();

        /** Collision shape */
        public CollisionShape m_shape;

        /** Bounding radius */
        public double m_radius;

        /** Adhoc values for collision */
        public double[] m_adh = new double[4];

        /** Collision margin */
        public double m_margin;

        /** Cluster contains named node */
        public int m_nearest;

        /** Feature for collision */
        public Feature m_feature = new Feature();

        /** Deltav impulse accumulator */
        public btVector3 m_dv = new btVector3();

        /** Impulse accumulator */
        public btVector3 m_impulse = new btVector3();

        /** Angular impulse */
        public btVector3 m_angularImpulse = new btVector3();

        /** Contains collision with rigid body */
        public boolean m_containsRigid;

        /** Contains collision with soft body */
        public boolean m_containsSoft;

        /** Contains collision with clustered */
        public boolean m_containsClustered;

        /** Self collision enabled */
        public boolean m_selfCollision;

        /** Collision detection is up to date */
        public boolean m_collisionFriction;

        /** Matching collision shape computed */
        public boolean m_match;

        public ClusterData() {
            m_id = INVALID_CLUSTER;
            m_mass = 1.0;
            m_invMass = 1.0;
            m_radius = 0.25;
            m_margin = 0.25;
            m_nearest = INVALID_CLUSTER;
            m_containsRigid = false;
            m_containsSoft = false;
            m_containsClustered = false;
            m_selfCollision = false;
            m_collisionFriction = false;
            m_match = false;
            m_invInertia.setValue(1, 1, 1);
            m_shape = new CollisionShape();
        }

        /**
         * Add a node to this cluster.
         */
        public void addNode(int nodeIndex, double mass) {
            m_nodeIndices.add(nodeIndex);
            m_mass += mass;
            m_invMass = 1.0 / m_mass;
        }

        /**
         * Compute center of mass from node positions.
         */
        public void computeCenterOfMass(List<btSoftBody.Node> nodes) {
            m_com.setZero();
            double totalMass = 0;
            
            for (int idx : m_nodeIndices) {
                if (idx >= 0 && idx < nodes.size()) {
                    btSoftBody.Node node = nodes.get(idx);
                    double mass = (node.m_im > 0) ? 1.0 / node.m_im : 0;
                    m_com.m_floats[0] += node.m_x.x() * mass;
                    m_com.m_floats[1] += node.m_x.y() * mass;
                    m_com.m_floats[2] += node.m_x.z() * mass;
                    totalMass += mass;
                }
            }
            
            if (totalMass > 0) {
                m_com.mul(1.0 / totalMass);
                m_mass = totalMass;
                m_invMass = 1.0 / totalMass;
            }
        }

        /**
         * Compute inverse inertia tensor.
         */
        public void computeInverseInertia(List<btSoftBody.Node> nodes) {
            // Simplified inertia computation
            // For proper inertia, would need to integrate mass distribution
            
            double r = m_radius;
            double i = 0.4 * m_mass * r * r;
            
            m_invInertia.setValue(
                1.0 / Math.max(i, 1e-10),
                1.0 / Math.max(i, 1e-10),
                1.0 / Math.max(i, 1e-10)
            );
        }

        /**
         * Apply linear impulse.
         */
        public void applyImpulse(btVector3 impulse) {
            m_impulse.add(impulse);
            m_dv.m_floats[0] += impulse.x() * m_invMass;
            m_dv.m_floats[1] += impulse.y() * m_invMass;
            m_dv.m_floats[2] += impulse.z() * m_invMass;
        }

        /**
         * Apply angular impulse.
         */
        public void applyAngularImpulse(btVector3 impulse) {
            m_angularImpulse.add(impulse);
        }

        /**
         * Update velocities from accumulated impulses.
         */
        public void updateVelocities() {
            m_lv.add(m_dv);
            m_av.m_floats[0] += m_angularImpulse.x() * m_invInertia.x();
            m_av.m_floats[1] += m_angularImpulse.y() * m_invInertia.y();
            m_av.m_floats[2] += m_angularImpulse.z() * m_invInertia.z();
            
            // Clear accumulators
            m_impulse.setZero();
            m_angularImpulse.setZero();
            m_dv.setZero();
        }

        /**
         * Integrate velocities.
         */
        public void integrate(double dt) {
            m_com0.setValue(m_com);
            m_com.m_floats[0] += m_lv.x() * dt;
            m_com.m_floats[1] += m_lv.y() * dt;
            m_com.m_floats[2] += m_lv.z() * dt;
        }

        /**
         * Check if point is inside cluster.
         */
        public boolean containsPoint(btVector3 point) {
            double dist = point.distance(m_com);
            return dist < m_radius + m_margin;
        }
    }

    // ===== Cluster Collision Pair =====

    /**
     * Collision pair between two clusters.
     */
    public static class ClusterPair implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First cluster index */
        public int m_cluster0;

        /** Second cluster index */
        public int m_cluster1;

        /** Minimum separation distance */
        public double m_minSeparation;

        /** Contact point */
        public btVector3 m_contactPoint = new btVector3();

        /** Contact normal */
        public btVector3 m_contactNormal = new btVector3();

        /** Contact force */
        public double m_contactForce;

        /** Friction coefficient */
        public double m_friction;

        /** Restitution coefficient */
        public double m_restitution;

        /** Index of nearest feature in cluster 0 */
        public Feature m_feature0 = new Feature();

        /** Index of nearest feature in cluster 1 */
        public Feature m_feature1 = new Feature();

        public ClusterPair() {
            m_minSeparation = 0;
            m_contactForce = 0;
            m_friction = 0.5;
            m_restitution = 0.3;
        }

        public ClusterPair(int c0, int c1) {
            this();
            m_cluster0 = c0;
            m_cluster1 = c1;
        }

        /**
         * Check if this pair matches given clusters.
         */
        public boolean matches(int c0, int c1) {
            return (m_cluster0 == c0 && m_cluster1 == c1) ||
                   (m_cluster0 == c1 && m_cluster1 == c0);
        }
    }

    // ===== Cluster Dynamics =====

    /**
     * Cluster dynamics utilities.
     */
    public static class ClusterDynamics {

        /**
         * Compute cluster velocities from node velocities.
         */
        public static void computeClusterVelocities(ClusterData cluster,
                                                   List<btSoftBody.Node> nodes) {
            if (cluster.m_nodeIndices.isEmpty()) return;

            btVector3 lv = new btVector3();
            btVector3 av = new btVector3();
            btVector3 com = new btVector3();
            
            double totalMass = 0;
            
            for (int idx : cluster.m_nodeIndices) {
                if (idx >= 0 && idx < nodes.size()) {
                    btSoftBody.Node node = nodes.get(idx);
                    double mass = (node.m_im > 0) ? 1.0 / node.m_im : 0;
                    
                    // Linear velocity is mass-weighted average
                    lv.m_floats[0] += node.m_v.x() * mass;
                    lv.m_floats[1] += node.m_v.y() * mass;
                    lv.m_floats[2] += node.m_v.z() * mass;
                    
                    // Position for angular velocity computation
                    btVector3 r = btVector3.sub(node.m_x, cluster.m_com);
                    btVector3 cross = btVector3.cross(r, node.m_v);
                    av.add(btVector3.mul(cross, mass));
                    
                    com.m_floats[0] += node.m_x.x() * mass;
                    com.m_floats[1] += node.m_x.y() * mass;
                    com.m_floats[2] += node.m_x.z() * mass;
                    
                    totalMass += mass;
                }
            }
            
            if (totalMass > 0) {
                lv.mul(1.0 / totalMass);
                av.mul(1.0 / totalMass);
                com.mul(1.0 / totalMass);
            }
            
            cluster.m_lv.setValue(lv);
            cluster.m_av.setValue(av);
            cluster.m_com.setValue(com);
        }

        /**
         * Propagate cluster velocities to nodes.
         */
        public static void propagateVelocities(ClusterData cluster,
                                              List<btSoftBody.Node> nodes) {
            for (int idx : cluster.m_nodeIndices) {
                if (idx >= 0 && idx < nodes.size()) {
                    btSoftBody.Node node = nodes.get(idx);
                    
                    // Linear velocity
                    node.m_v.setValue(cluster.m_lv);
                    
                    // Add angular velocity contribution
                    btVector3 r = btVector3.sub(node.m_x, cluster.m_com);
                    btVector3 angularVel = btVector3.cross(cluster.m_av, r);
                    node.m_v.add(angularVel);
                }
            }
        }

        /**
         * Compute collision impulse between two clusters.
         */
        public static btVector3 computeCollisionImpulse(ClusterData c0,
                                                        ClusterData c1,
                                                        ClusterPair pair,
                                                        double dt) {
            // Relative velocity at contact
            btVector3 relVel = btVector3.sub(c1.m_lv, c0.m_lv);
            double relVelNormal = relVel.dot(pair.m_contactNormal);
            
            if (relVelNormal >= 0) {
                return new btVector3(); // Separating - no impulse needed
            }
            
            // Coefficient of restitution
            double e = pair.m_restitution;
            
            // Effective mass
            double invMassSum = c0.m_invMass + c1.m_invMass;
            if (invMassSum <= 0) {
                return new btVector3();
            }
            
            // Normal impulse
            double j = -(1 + e) * relVelNormal / invMassSum;
            
            // Friction cone
            double frictionImpulse = j * pair.m_friction;
            
            // Return impulse vector
            btVector3 impulse = btVector3.mul(pair.m_contactNormal, j);
            return impulse;
        }

        /**
         * Update cluster positions from nodes.
         */
        public static void updateFromNodes(ClusterData cluster,
                                          List<btSoftBody.Node> nodes) {
            cluster.computeCenterOfMass(nodes);
            cluster.computeInverseInertia(nodes);
            computeClusterVelocities(cluster, nodes);
        }

        /**
         * Update nodes from cluster.
         */
        public static void updateNodesFromCluster(ClusterData cluster,
                                                 List<btSoftBody.Node> nodes) {
            propagateVelocities(cluster, nodes);
        }
    }

    // ===== Static Factory Methods =====

    /**
     * Create cluster from selected nodes.
     */
    public static ClusterData createCluster(List<btSoftBody.Node> nodes,
                                            List<Integer> nodeIndices,
                                            int clusterId) {
        ClusterData cluster = new ClusterData();
        cluster.m_id = clusterId;
        
        for (int idx : nodeIndices) {
            if (idx >= 0 && idx < nodes.size()) {
                cluster.addNode(idx, 1.0 / nodes.get(idx).m_im);
            }
        }
        
        cluster.computeCenterOfMass(nodes);
        cluster.computeInverseInertia(nodes);
        
        return cluster;
    }

    /**
     * Create default cluster shape.
     */
    public static CollisionShape createDefaultShape(ClusterData cluster) {
        double radius = cluster.m_radius;
        return CollisionShape.createSphere(radius);
    }

    // ===== Serialization =====

    /**
     * Get approximate memory size.
     */
    public static int estimateSize(ClusterData cluster) {
        return 200 + cluster.m_nodeIndices.size() * 4;
    }
}
