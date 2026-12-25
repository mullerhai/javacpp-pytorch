/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java implementation of soft body physics simulation.
 * Inspired by Bullet3's soft body dynamics (btSoftBody).
 * Reference: bullet3-master/src/SoftBody/btSoftBody.h
 */
package org.bytedeco.pytorch.rl.bullet3.softbody;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btScalar;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.narrowphase.btCollisionObject;

/**
 * Soft body physics simulation class implementing mass-spring systems
 * with nodes, links, faces, and volume constraints.
 *
 * <p>A soft body is represented as a deformable mesh composed of:</p>
 * <ul>
 *   <li><b>Nodes</b>: Point masses with position, velocity, and inverse mass</li>
 *   <li><b>Links</b>: Spring constraints connecting pairs of nodes</li>
 *   <li><b>Faces</b>: Triangular surface elements for collision and visualization</li>
 *   <li><b>Volumes</b>: Tetrahedral or pressure-based volume constraints</li>
 *   <li><b>Materials</b>: Physical properties (stiffness, damping, etc.)</li>
 * </ul>
 *
 * <p>Supported integration schemes:</p>
 * <ul>
 *   <li>Verlet integration: position-based with implicit velocity</li>
 *   <li>Implicit Euler: more stable for stiff systems</li>
 * </ul>
 *
 * <p>Typical usage:</p>
 * <pre>{@code
 * btSoftBody body = btSoftBodyHelpers.CreateRope(world, origin, ...
 * body.setMass(0, 0); // pin the first node
 * body.setPose();
 * // In simulation loop:
 * body.applyForce(totalForce, dt);
 * body.integrate(dt);
 * body.solveConstraints(iterations);
 * body.updateNormals();
 * }</pre>
 */
public class btSoftBody extends btCollisionObject implements Serializable {
    private static final long serialVersionUID = 1L;

    // ===== Inner Classes =====

    /**
     * A point mass in the soft body.
     * Contains position, previous position (for Verlet), velocity, and mass.
     */
    public static class Node implements Serializable {
        private static final long serialVersionUID = 1L;

        /** Current position in world space */
        public btVector3 m_x = new btVector3();

        /** Previous position (for Verlet integration) */
        public btVector3 m_q = new btVector3();

        /** Velocity (can be derived from positions) */
        public btVector3 m_v = new btVector3();

        /** Accumulated force */
        public btVector3 m_f = new btVector3();

        /** Inverse mass (0 for pinned/fixed nodes) */
        public double m_im;

        /** Physical (unscaled) inverse mass */
        public double m_im0;

        /** Local coordinate (for pose matching) */
        public btVector3 m_local = new btVector3();

        /** Area-weighted normal of adjacent faces */
        public btVector3 m_n = new btVector3();

        /** Index of containing cluster (-1 if none) */
        public int m_cluster;

        /** Mass of this node */
        public double m_mass;

        /** Reference to associated material */
        public Material m_mat;

        public Node() {
            this(0, 0, 0);
        }

        public Node(double x, double y, double z) {
            m_x.setValue(x, y, z);
            m_q.setValue(x, y, z);
            m_v.setZero();
            m_f.setZero();
            m_im = 1.0;
            m_im0 = 1.0;
            m_cluster = -1;
        }

        public Node(btVector3 pos) {
            this(pos.x(), pos.y(), pos.z());
        }

        /**
         * Get implied velocity from position difference (Verlet).
         */
        public btVector3 getVelocity() {
            return btVector3.sub(m_x, m_q);
        }

        /**
         * Set previous position, updating implied velocity.
         */
        public void setPosition(btVector3 newPos) {
            m_q.setValue(m_x);
            m_x.setValue(newPos);
        }

        /**
         * Check if this node is attached to the world (infinite mass).
         */
        public boolean isAttached() {
            return m_im == 0;
        }

        /**
         * Apply force to this node.
         */
        public void applyForce(btVector3 force) {
            m_f.add(force);
        }

        /**
         * Apply impulse (changes velocity directly).
         */
        public void applyImpulse(btVector3 impulse) {
            if (m_im > 0) {
                m_v.add(btVector3.mul(impulse, m_im));
            }
        }
    }

    /**
     * Spring constraint between two nodes.
     * Implements Hooke's law with optional damping.
     */
    public static class Link implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First node */
        public Node m_n0;

        /** Second node */
        public Node m_n1;

        /** Rest length (undeformed length) */
        public double m_rl;

        /** Stiffness coefficient (0-1, 1 = no stretch) */
        public double m_c1;

        /** Resistance to compression */
        public double m_c2;

        /** Material reference */
        public Material m_mat;

        public Link() {
            m_n0 = null;
            m_n1 = null;
            m_rl = 1.0;
            m_c1 = 1.0;
            m_c2 = 1.0;
        }

        public Link(Node n0, Node n1) {
            m_n0 = n0;
            m_n1 = n1;
            m_rl = n0.m_x.distance(n1.m_x);
            m_c1 = 1.0;
            m_c2 = 1.0;
        }

        public Link(Node n0, Node n1, double restLength) {
            m_n0 = n0;
            m_n1 = n1;
            m_rl = restLength;
            m_c1 = 1.0;
            m_c2 = 1.0;
        }

        /**
         * Compute current length.
         */
        public double getLength() {
            return m_n0.m_x.distance(m_n1.m_x);
        }

        /**
         * Compute stretch ratio (1 = rest length, >1 stretched, <1 compressed).
         */
        public double getStretch() {
            return getLength() / m_rl;
        }

        /**
         * Compute spring force magnitude.
         */
        public double getForce() {
            double stretch = getStretch();
            double k = (m_mat != null) ? m_mat.m_kLST : 1.0;
            return k * (stretch - 1.0) * m_rl;
        }
    }

    /**
     * Triangle face for surface representation.
     * Used for collision detection and visualization.
     */
    public static class Face implements Serializable {
        private static final long serialVersionUID = 1L;

        /** Node indices */
        public Node m_n0, m_n1, m_n2;

        /** Area-weighted normal */
        public btVector3 m_normal = new btVector3();

        /** Rest area */
        public double m_ra;

        /** Material reference */
        public Material m_mat;

        /** Signed distance for volume calculation */
        public double m_margin;

        public Face() {
            m_n0 = m_n1 = m_n2 = null;
            m_ra = 0;
            m_margin = 0;
        }

        public Face(Node n0, Node n1, Node n2) {
            m_n0 = n0;
            m_n1 = n1;
            m_n2 = n2;
            computeNormal();
            m_ra = computeArea();
        }

        /**
         * Compute and set the face normal.
         */
        public void computeNormal() {
            btVector3 e1 = btVector3.sub(m_n1.m_x, m_n0.m_x);
            btVector3 e2 = btVector3.sub(m_n2.m_x, m_n0.m_x);
            m_normal = btVector3.cross(e1, e2);
            double len = m_normal.length();
            if (len > btScalar.SIMD_EPSILON) {
                m_normal.mul(1.0 / len);
            }
        }

        /**
         * Compute face area.
         */
        public double computeArea() {
            btVector3 e1 = btVector3.sub(m_n1.m_x, m_n0.m_x);
            btVector3 e2 = btVector3.sub(m_n2.m_x, m_n0.m_x);
            btVector3 cross = btVector3.cross(e1, e2);
            return 0.5 * cross.length();
        }

        /**
         * Compute centroid position.
         */
        public btVector3 computeCentroid() {
            return new btVector3(
                (m_n0.m_x.x() + m_n1.m_x.x() + m_n2.m_x.x()) / 3.0,
                (m_n0.m_x.y() + m_n1.m_x.y() + m_n2.m_x.y()) / 3.0,
                (m_n0.m_x.z() + m_n1.m_x.z() + m_n2.m_x.z()) / 3.0
            );
        }
    }

    /**
     * Tetrahedral volume element.
     * Used for 3D soft body simulation with volume preservation.
     */
    public static class Tetra implements Serializable {
        private static final long serialVersionUID = 1L;

        public Node m_n0, m_n1, m_n2, m_n3;
        public double m_rv; // Rest volume
        public Material m_mat;

        public Tetra() {
            m_n0 = m_n1 = m_n2 = m_n3 = null;
            m_rv = 0;
        }

        public Tetra(Node n0, Node n1, Node n2, Node n3) {
            m_n0 = n0;
            m_n1 = n1;
            m_n2 = n2;
            m_n3 = n3;
            m_rv = computeVolume();
        }

        /**
         * Compute signed volume using determinant method.
         * Positive volume indicates correct orientation.
         */
        public double computeVolume() {
            btVector3 a = btVector3.sub(m_n1.m_x, m_n0.m_x);
            btVector3 b = btVector3.sub(m_n2.m_x, m_n0.m_x);
            btVector3 c = btVector3.sub(m_n3.m_x, m_n0.m_x);
            return btVector3.dot(a, btVector3.cross(b, c)) / 6.0;
        }
    }

    /**
     * Anchor connects a soft body node to a rigid body.
     */
    public static class Anchor implements Serializable {
        private static final long serialVersionUID = 1L;

        public Node m_node;
        public btCollisionObject m_body;
        public btVector3 m_local = new btVector3();
        public btVector3 m_local0 = new btVector3();
        public double m_influence;
        public boolean m_blending;

        public Anchor() {
            m_node = null;
            m_body = null;
            m_influence = 1.0;
            m_blending = false;
        }

        public Anchor(Node node, btCollisionObject body) {
            m_node = node;
            m_body = body;
            m_influence = 1.0;
            m_blending = false;
        }
    }

    /**
     * Joint connects two nodes or a node to a rigid body.
     */
    public static class Joint implements Serializable {
        private static final long serialVersionUID = 1L;

        public static final int NONE = 0;
        public static final int LINEAR = 1;
        public static final int ANGULAR = 2;
        public static final int CONE = 3;

        public int m_type;
        public Node m_node0;
        public Node m_node1;
        public btCollisionObject m_body0;
        public btCollisionObject m_body1;
        public double m_rl; // Rest length
        public btVector3 m_c0 = new btVector3(); // Linear constraint
        public btVector3 m_c1 = new btVector3(); // Angular constraint
        public double m_c2; // Cone angular limit
        public double m_c3; // Damping
        public double m_c4; // Split

        public Joint() {
            m_type = NONE;
            m_node0 = m_node1 = null;
            m_body0 = m_body1 = null;
            m_rl = 0;
            m_c2 = 0;
            m_c3 = 0.1;
            m_c4 = 1.0;
        }
    }

    /**
     * Cluster for rigid-soft body interactions.
     * Groups nodes for mass-aggregate simulation.
     */
    public static class Cluster implements Serializable {
        private static final long serialVersionUID = 1L;

        public List<Node> m_nodes = new ArrayList<>();
        public btVector3 m_com = new btVector3();
        public btVector3 m_iv = new btVector3(); // Inverse inertia tensor
        public btVector3 m_av = new btVector3(); // Angular velocity
        public double m_im; // Inverse mass
        public double m_margin;
        public double[] madh = new double[3]; // Adhoc values
        public List<btCollisionObject> m_collides = new ArrayList<>();
        public boolean m_atom;
        public int m_index;

        public Cluster() {
            m_im = 0;
            m_margin = 0.25;
            m_atom = false;
            m_index = -1;
            m_iv.setValue(1, 1, 1);
        }

        /**
         * Compute center of mass from node positions.
         */
        public void updateCenterOfMass() {
            m_com.setZero();
            double totalMass = 0;
            for (Node node : m_nodes) {
                double mass = 1.0 / node.m_im;
                m_com.m_floats[0] += node.m_x.x() * mass;
                m_com.m_floats[1] += node.m_x.y() * mass;
                m_com.m_floats[2] += node.m_x.z() * mass;
                totalMass += mass;
            }
            if (totalMass > 0) {
                m_com.mul(1.0 / totalMass);
            }
            m_im = (totalMass > 0) ? 1.0 / totalMass : 0;
        }
    }

    /**
     * Material properties for soft body elements.
     */
    public static class Material implements Serializable {
        private static final long serialVersionUID = 1L;

        /** Linear stiffness coefficient [0, 1] */
        public double m_kLST;

        /** Volume stiffness coefficient [0, 1] */
        public double m_kVST;

        /** Area stiffness coefficient [0, 1] */
        public double m_kAST;

        /** Linear damping */
        public double m_kDF;

        /** Angular (rotational) damping */
        public double m_kAD;

        /** Pressure coefficient */
        public double m_kPR;

        /** Volume preservation coefficient */
        public double m_kVC;

        /** Drag coefficient */
        public double m_kDR;

        /** Lift coefficient */
        public double m_kLF;

        /** Pose matching coefficient */
        public double m_kMT;

        /** Pose matching alternative scaling */
        public double m_kA;

        /** Rigid contact hardness */
        public double m_kCHR;

        /** Soft contact hardness */
        public double m_kKHR;

        /** Kinetic contact hardness */
        public double m_kSKHR;

        /** Volume scale */
        public double m_kVS;

        /** Name for debugging */
        public String m_name;

        public Material() {
            m_kLST = 0.5;
            m_kVST = 0.5;
            m_kAST = 0.5;
            m_kDF = 0.1;
            m_kAD = 0.1;
            m_kPR = 0.0;
            m_kVC = 0.0;
            m_kDR = 0.0;
            m_kLF = 0.0;
            m_kMT = 0.0;
            m_kA = 0.0;
            m_kCHR = 1.0;
            m_kKHR = 0.1;
            m_kSKHR = 1.0;
            m_kVS = 1.0;
            m_name = "default";
        }

        /**
         * Create a cloth-like material.
         */
        public static Material makeCloth() {
            Material mat = new Material();
            mat.m_kLST = 0.9;
            mat.m_kVST = 0.4;
            mat.m_kDF = 0.2;
            mat.m_kPR = 0.0;
            mat.m_name = "cloth";
            return mat;
        }

        /**
         * Create a rubber-like material.
         */
        public static Material makeRubber() {
            Material mat = new Material();
            mat.m_kLST = 1.0;
            mat.m_kVST = 0.9;
            mat.m_kDF = 0.1;
            mat.m_kPR = 0.0;
            mat.m_name = "rubber";
            return mat;
        }

        /**
         * Create a rope-like material.
         */
        public static Material makeRope() {
            Material mat = new Material();
            mat.m_kLST = 0.8;
            mat.m_kVST = 0.0;
            mat.m_kDF = 0.05;
            mat.m_kPR = 0.0;
            mat.m_name = "rope";
            return mat;
        }
    }

    // ===== Soft Body Members =====

    /** Soft body configuration parameters */
    public btSoftBodyConfigData m_cfg = new btSoftBodyConfigData();

    /** Collection of all nodes */
    public List<Node> m_nodes = new ArrayList<>();

    /** Collection of all links (springs) */
    public List<Link> m_links = new ArrayList<>();

    /** Collection of all faces (triangles) */
    public List<Face> m_faces = new ArrayList<>();

    /** Collection of all tetrahedra */
    public List<Tetra> m_tetras = new ArrayList<>();

    /** Collection of all clusters */
    public List<Cluster> m_clusters = new ArrayList<>();

    /** Collection of all materials */
    public List<Material> m_materials = new ArrayList<>();

    /** Collection of all joints */
    public List<Joint> m_joints = new ArrayList<>();

    /** Collection of all anchors */
    public List<Anchor> m_anchors = new ArrayList<>();

    /** Rest length pose (for pose matching) */
    public List<btVector3> m_pose = new ArrayList<>();

    /** Current volume */
    public double m_volume;

    /** Rest volume */
    public double m_restVolume;

    /** Total mass */
    public double m_mass;

    /** Total inverse mass */
    public double m_invMass;

    /** Reference to default material */
    public Material m_defaultMaterial;

    /** Soft body type flags */
    public int m_flags;

    /** Reference count for memory management */
    public int m_refCount;

    /** World pointer (for callbacks) */
    public Object m_world;

    /** Name for debugging */
    public String m_name;

    // Flags
    public static final int F_NONE = 0;
    public static final int F_SOLVABLE = 1;
    public static final int F_TERMINATED = 2;
    public static final int F_DETERMINISTIC = 4;
    public static final int F_SLEEPING = 8;
    public static final int F_CLUSTER = 16;
    public static final int F_ACTIVATION = 32;

    // ===== Constructors =====

    public btSoftBody() {
        super();
        m_cfg = new btSoftBodyConfigData();
        m_defaultMaterial = new Material();
        m_materials.add(m_defaultMaterial);
        m_flags = F_SOLVABLE | F_DETERMINISTIC;
        m_restVolume = 0;
        m_volume = 0;
        m_mass = 0;
        m_invMass = 0;
        m_name = "softbody";
        setCollisionShapeType();
    }

    public btSoftBody(String name) {
        this();
        m_name = name;
    }

    // ===== Node Operations =====

    /**
     * Add a new node at the specified position.
     */
    public Node appendNode(double x, double y, double z) {
        Node node = new Node(x, y, z);
        m_nodes.add(node);
        node.m_mat = m_defaultMaterial;
        return node;
    }

    /**
     * Add a new node at the specified position with mass.
     */
    public Node appendNode(btVector3 pos, double mass) {
        Node node = appendNode(pos.x(), pos.y(), pos.z());
        node.m_mass = mass;
        node.m_im = (mass > 0) ? 1.0 / mass : 0;
        node.m_im0 = node.m_im;
        updateMass();
        return node;
    }

    /**
     * Add a node with local coordinates (for pose matching).
     */
    public Node appendNode(btVector3 pos, btVector3 local, double mass) {
        Node node = appendNode(pos, mass);
        node.m_local.setValue(local);
        return node;
    }

    /**
     * Get node by index.
     */
    public Node getNode(int i) {
        if (i >= 0 && i < m_nodes.size()) {
            return m_nodes.get(i);
        }
        return null;
    }

    /**
     * Remove a node and all associated links and faces.
     */
    public void removeNode(Node node) {
        // Remove associated links
        for (int i = m_links.size() - 1; i >= 0; i--) {
            Link link = m_links.get(i);
            if (link.m_n0 == node || link.m_n1 == node) {
                m_links.remove(i);
            }
        }
        // Remove associated faces
        for (int i = m_faces.size() - 1; i >= 0; i--) {
            Face face = m_faces.get(i);
            if (face.m_n0 == node || face.m_n1 == node || face.m_n2 == node) {
                m_faces.remove(i);
            }
        }
        // Remove node
        m_nodes.remove(node);
        updateMass();
    }

    // ===== Link Operations =====

    /**
     * Append a link between two nodes.
     */
    public Link appendLink(Node n0, Node n1) {
        return appendLink(n0, n1, m_defaultMaterial);
    }

    /**
     * Append a link between two nodes with material.
     */
    public Link appendLink(Node n0, Node n1, Material mat) {
        Link link = new Link(n0, n1);
        link.m_mat = (mat != null) ? mat : m_defaultMaterial;
        link.m_c1 = link.m_mat.m_kLST;
        link.m_c2 = link.m_mat.m_kDF;
        m_links.add(link);
        return link;
    }

    /**
     * Append a link by node indices.
     */
    public Link appendLink(int i0, int i1) {
        return appendLink(getNode(i0), getNode(i1));
    }

    /**
     * Get link by index.
     */
    public Link getLink(int i) {
        if (i >= 0 && i < m_links.size()) {
            return m_links.get(i);
        }
        return null;
    }

    // ===== Face Operations =====

    /**
     * Append a triangular face.
     */
    public Face appendFace(Node n0, Node n1, Node n2) {
        return appendFace(n0, n1, n2, m_defaultMaterial);
    }

    /**
     * Append a triangular face with material.
     */
    public Face appendFace(Node n0, Node n1, Node n2, Material mat) {
        Face face = new Face(n0, n1, n2);
        face.m_mat = (mat != null) ? mat : m_defaultMaterial;
        m_faces.add(face);
        return face;
    }

    /**
     * Append a face by node indices.
     */
    public Face appendFace(int i0, int i1, int i2) {
        return appendFace(getNode(i0), getNode(i1), getNode(i2));
    }

    // ===== Tetra Operations =====

    /**
     * Append a tetrahedron.
     */
    public Tetra appendTetra(Node n0, Node n1, Node n2, Node n3) {
        return appendTetra(n0, n1, n2, n3, m_defaultMaterial);
    }

    /**
     * Append a tetrahedron with material.
     */
    public Tetra appendTetra(Node n0, Node n1, Node n2, Node n3, Material mat) {
        Tetra tetra = new Tetra(n0, n1, n2, n3);
        tetra.m_mat = (mat != null) ? mat : m_defaultMaterial;
        m_tetras.add(tetra);
        return tetra;
    }

    // ===== Material Operations =====

    /**
     * Append a new material.
     */
    public Material appendMaterial() {
        Material mat = new Material();
        m_materials.add(mat);
        return mat;
    }

    public Material appendMaterial(String name) {
        Material mat = appendMaterial();
        mat.m_name = name;
        return mat;
    }

    // ===== Anchor Operations =====

    /**
     * Append an anchor connecting a node to a rigid body.
     */
    public Anchor appendAnchor(Node node, btCollisionObject body) {
        return appendAnchor(node, body, 1.0, false);
    }

    /**
     * Append an anchor with parameters.
     */
    public Anchor appendAnchor(Node node, btCollisionObject body, 
                               double influence, boolean blending) {
        Anchor anchor = new Anchor(node, body);
        anchor.m_influence = influence;
        anchor.m_blending = blending;
        
        // Compute local position on rigid body
        if (body != null && body.getCollisionShape() != null) {
            btTransform inv = body.getWorldTransform().getInverse();
            anchor.m_local = inv.transform(node.m_x);
            anchor.m_local0.setValue(anchor.m_local);
        }
        
        m_anchors.add(anchor);
        return anchor;
    }

    // ===== Cluster Operations =====

    /**
     * Append a new cluster.
     */
    public Cluster appendCluster() {
        Cluster cluster = new Cluster();
        cluster.m_index = m_clusters.size();
        m_clusters.add(cluster);
        m_flags |= F_CLUSTER;
        return cluster;
    }

    /**
     * Add a node to a cluster.
     */
    public void addNodeToCluster(Cluster cluster, Node node) {
        if (!cluster.m_nodes.contains(node)) {
            cluster.m_nodes.add(node);
            node.m_cluster = cluster.m_index;
        }
    }

    // ===== Joint Operations =====

    /**
     * Append a linear joint between two nodes.
     */
    public Joint appendJoint(Node n0, Node n1, double stiffness) {
        Joint joint = new Joint();
        joint.m_type = Joint.LINEAR;
        joint.m_node0 = n0;
        joint.m_node1 = n1;
        joint.m_rl = n0.m_x.distance(n1.m_x);
        m_joints.add(joint);
        return joint;
    }

    // ===== Configuration =====

    /**
     * Set the mass of a node.
     */
    public void setMass(int nodeIndex, double mass) {
        Node node = getNode(nodeIndex);
        if (node != null) {
            node.m_mass = mass;
            node.m_im = (mass > 0) ? 1.0 / mass : 0;
            updateMass();
        }
    }

    /**
     * Set mass for all nodes.
     */
    public void setTotalMass(double mass) {
        if (m_nodes.isEmpty()) return;
        double massPerNode = mass / m_nodes.size();
        for (Node node : m_nodes) {
            node.m_mass = massPerNode;
            node.m_im = 1.0 / massPerNode;
        }
        updateMass();
    }

    /**
     * Update total mass and inverse mass.
     */
    public void updateMass() {
        m_mass = 0;
        for (Node node : m_nodes) {
            if (node.m_im > 0) {
                m_mass += 1.0 / node.m_im;
            }
        }
        m_invMass = (m_mass > 0) ? 1.0 / m_mass : 0;
    }

    /**
     * Set pose for all nodes (for pose matching).
     */
    public void setPose() {
        m_pose.clear();
        for (Node node : m_nodes) {
            m_pose.add(new btVector3(node.m_x));
            node.m_local.setValue(node.m_x);
        }
    }

    /**
     * Update total volume from faces.
     */
    public void updateVolume() {
        m_volume = 0;
        for (Face face : m_faces) {
            face.computeNormal();
            btVector3 centroid = face.computeCentroid();
            m_volume += btVector3.dot(face.m_normal, centroid) * face.m_ra;
        }
        m_volume = Math.abs(m_volume) / 3.0;
        if (m_restVolume == 0) {
            m_restVolume = m_volume;
        }
    }

    /**
     * Update volume from tetrahedra.
     */
    public void updateVolumeFromTetras() {
        m_volume = 0;
        for (Tetra tetra : m_tetras) {
            m_volume += Math.abs(tetra.computeVolume());
        }
        if (m_restVolume == 0) {
            m_restVolume = m_volume;
        }
    }

    // ===== Force Application =====

    /**
     * Apply force to all nodes.
     */
    public void applyForce(btVector3 force) {
        for (Node node : m_nodes) {
            node.applyForce(force);
        }
    }

    /**
     * Apply force at a specific position.
     */
    public void applyForce(btVector3 force, btVector3 position) {
        // Distribute force to nearby nodes based on distance
        for (Node node : m_nodes) {
            double dist = node.m_x.distance(position);
            if (dist < btScalar.SIMD_EPSILON) {
                node.applyForce(force);
            } else {
                // Falloff based on distance
                double influence = 1.0 / (1.0 + dist);
                node.applyForce(btVector3.mul(force, influence));
            }
        }
    }

    /**
     * Apply uniform gravity force.
     */
    public void applyGravity(btVector3 gravity) {
        for (Node node : m_nodes) {
            if (node.m_im > 0) {
                node.m_f.m_floats[0] += gravity.x() / node.m_im;
                node.m_f.m_floats[1] += gravity.y() / node.m_im;
                node.m_f.m_floats[2] += gravity.z() / node.m_im;
            }
        }
    }

    /**
     * Apply drag force (proportional to velocity and area).
     */
    public void applyDrag(btVector3 windVelocity, double dragCoeff) {
        for (Node node : m_nodes) {
            btVector3 relVel = btVector3.sub(node.m_v, windVelocity);
            double speed = relVel.length();
            if (speed > btScalar.SIMD_EPSILON) {
                double dragForce = dragCoeff * speed * speed;
                btVector3 dragDir = relVel.normalize();
                node.applyForce(btVector3.mul(dragDir, -dragForce));
            }
        }
    }

    // ===== Integration =====

    /**
     * Integrate positions using Verlet integration.
     * This is position-based and naturally handles constraints.
     *
     * @param dt Time step in seconds
     */
    public void integrate(double dt) {
        double dt2 = dt * dt;
        double halfDt = dt * 0.5;

        for (Node node : m_nodes) {
            if (node.m_im == 0) continue; // Pinned node

            // Compute implicit velocity from position difference
            btVector3 velocity = btVector3.sub(node.m_x, node.m_q);
            
            // Apply damping
            double damping = 1.0 - m_cfg.m_damping;
            velocity.mul(damping);

            // Update position: x_new = x + v*dt + a*dt^2
            // Using Verlet: x_new = 2*x - x_old + a*dt^2
            btVector3 newX = new btVector3();
            newX.setValue(
                2.0 * node.m_x.x() - node.m_q.x() + node.m_f.x() * node.m_im * dt2,
                2.0 * node.m_x.y() - node.m_q.y() + node.m_f.y() * node.m_im * dt2,
                2.0 * node.m_x.z() - node.m_q.z() + node.m_f.z() * node.m_im * dt2
            );

            // Store old position
            node.m_q.setValue(node.m_x);
            
            // Update position
            node.m_x.setValue(newX);
            
            // Update velocity
            node.m_v.setValue(velocity);
            node.m_v.mul(1.0 / dt);

            // Clear accumulated force
            node.m_f.setZero();
        }
    }

    /**
     * Integrate using implicit Euler (more stable for stiff systems).
     *
     * @param dt Time step in seconds
     */
    public void integrateImplicit(double dt) {
        double dt2 = dt * dt;

        for (Node node : m_nodes) {
            if (node.m_im == 0) continue;

            // Implicit Euler: v_new = v + a*dt, x_new = x + v_new*dt
            // For stability, we use: x_new = x + (v + a*dt)*dt
            // With implicit velocity: v_new = (x_new - x_old) / dt
            
            // First update velocity
            node.m_v.m_floats[0] += node.m_f.x() * node.m_im * dt;
            node.m_v.m_floats[1] += node.m_f.y() * node.m_im * dt;
            node.m_v.m_floats[2] += node.m_f.z() * node.m_im * dt;

            // Apply damping
            double damping = 1.0 - m_cfg.m_damping;
            node.m_v.mul(damping);

            // Update position
            node.m_q.setValue(node.m_x);
            node.m_x.m_floats[0] += node.m_v.x() * dt;
            node.m_x.m_floats[1] += node.m_v.y() * dt;
            node.m_x.m_floats[2] += node.m_v.z() * dt;

            // Clear force
            node.m_f.setZero();
        }
    }

    // ===== Constraint Solving =====

    /**
     * Solve spring constraints (links).
     *
     * @param iterations Number of solver iterations
     */
    public void solveConstraints(int iterations) {
        for (int iter = 0; iter < iterations; iter++) {
            // Solve links (springs)
            solveLinks(iterations);

            // Solve volumes (pressure constraints)
            if (m_cfg.m_kPR > 0) {
                solveVolumes();
            }

            // Solve pose matching
            if (m_cfg.m_kMT > 0) {
                solvePose();
            }

            // Solve joints
            solveJoints();
        }
    }

    /**
     * Solve link (spring) constraints.
     */
    protected void solveLinks(int iterations) {
        double k = 1.0 / iterations;

        for (Link link : m_links) {
            Node n0 = link.m_n0;
            Node n1 = link.m_n1;

            btVector3 delta = btVector3.sub(n1.m_x, n0.m_x);
            double len = delta.length();
            if (len < btScalar.SIMD_EPSILON) continue;

            double restLen = link.m_rl;
            double stretch = len - restLen;
            double stiffness = link.m_c1 * m_cfg.m_kST;

            // Compute correction
            double correction = stretch * k * stiffness;

            // Apply correction based on inverse masses
            double totalIm = n0.m_im + n1.m_im;
            if (totalIm > 0) {
                double scale0 = n1.m_im / totalIm;
                double scale1 = n0.m_im / totalIm;

                double factor = correction / len;
                
                if (n0.m_im > 0) {
                    n0.m_x.m_floats[0] += delta.x() * factor * scale0;
                    n0.m_x.m_floats[1] += delta.y() * factor * scale0;
                    n0.m_x.m_floats[2] += delta.z() * factor * scale0;
                }
                if (n1.m_im > 0) {
                    n1.m_x.m_floats[0] -= delta.x() * factor * scale1;
                    n1.m_x.m_floats[1] -= delta.y() * factor * scale1;
                    n1.m_x.m_floats[2] -= delta.z() * factor * scale1;
                }
            }
        }
    }

    /**
     * Solve volume/pressure constraints.
     */
    protected void solveVolumes() {
        if (m_faces.isEmpty()) return;

        double pressure = m_cfg.m_pressure;
        double kVC = m_cfg.m_kVC;
        if (kVC <= 0 && pressure <= 0) return;

        // Compute volume gradient for each face
        double volume = 0;
        for (Face face : m_faces) {
            face.computeNormal();
            btVector3 centroid = face.computeCentroid();
            volume += btVector3.dot(face.m_normal, centroid) * face.m_ra;
        }
        volume = Math.abs(volume) / 3.0;

        // Volume stiffness
        double volumeError = m_restVolume - volume;
        double volumeCorrection = kVC * volumeError / m_restVolume;

        // Pressure from gas equation
        double pressureForce = 0;
        if (pressure > 0) {
            double volumeRatio = volume / m_restVolume;
            pressureForce = pressure * (1.0 - 1.0 / volumeRatio);
        }

        // Apply correction to faces
        double totalArea = 0;
        for (Face face : m_faces) {
            totalArea += face.m_ra;
        }

        if (totalArea > 0) {
            for (Face face : m_faces) {
                double faceWeight = face.m_ra / totalArea;
                double correction = (volumeCorrection + pressureForce) * faceWeight;

                btVector3 force = btVector3.mul(face.m_normal, correction);

                if (face.m_n0.m_im > 0) face.m_n0.m_x.add(force);
                if (face.m_n1.m_im > 0) face.m_n1.m_x.add(force);
                if (face.m_n2.m_im > 0) face.m_n2.m_x.add(force);
            }
        }

        m_volume = volume;
    }

    /**
     * Solve pose matching constraints.
     */
    protected void solvePose() {
        if (m_pose.isEmpty() || m_pose.size() != m_nodes.size()) return;

        double kMT = m_cfg.m_kMT;
        if (kMT <= 0) return;

        for (int i = 0; i < m_nodes.size(); i++) {
            Node node = m_nodes.get(i);
            if (node.m_im == 0) continue;

            btVector3 target = m_pose.get(i);
            btVector3 error = btVector3.sub(target, node.m_x);
            error.mul(kMT * node.m_im);

            node.m_x.add(error);
        }
    }

    /**
     * Solve joint constraints.
     */
    protected void solveJoints() {
        for (Joint joint : m_joints) {
            if (joint.m_type == Joint.LINEAR) {
                solveLinearJoint(joint);
            }
        }
    }

    /**
     * Solve a linear joint.
     */
    protected void solveLinearJoint(Joint joint) {
        if (joint.m_node0 == null || joint.m_node1 == null) return;

        Node n0 = joint.m_node0;
        Node n1 = joint.m_node1;

        // Target positions based on rest length
        btVector3 delta = btVector3.sub(n1.m_x, n0.m_x);
        double len = delta.length();
        if (len < btScalar.SIMD_EPSILON) return;

        double correction = (len - joint.m_rl) * 0.5;

        double totalIm = n0.m_im + n1.m_im;
        if (totalIm > 0) {
            double factor = correction / len;

            if (n0.m_im > 0) {
                n0.m_x.m_floats[0] += delta.x() * factor * (n1.m_im / totalIm);
                n0.m_x.m_floats[1] += delta.y() * factor * (n1.m_im / totalIm);
                n0.m_x.m_floats[2] += delta.z() * factor * (n1.m_im / totalIm);
            }
            if (n1.m_im > 0) {
                n1.m_x.m_floats[0] -= delta.x() * factor * (n0.m_im / totalIm);
                n1.m_x.m_floats[1] -= delta.y() * factor * (n0.m_im / totalIm);
                n1.m_x.m_floats[2] -= delta.z() * factor * (n0.m_im / totalIm);
            }
        }
    }

    // ===== Normal Updates =====

    /**
     * Update face normals from current node positions.
     */
    public void updateNormals() {
        for (Face face : m_faces) {
            face.computeNormal();

            // Accumulate normals at nodes
            if (face.m_n0.m_im > 0) face.m_n0.m_n.add(face.m_normal);
            if (face.m_n1.m_im > 0) face.m_n1.m_n.add(face.m_normal);
            if (face.m_n2.m_im > 0) face.m_n2.m_n.add(face.m_normal);
        }

        // Normalize node normals
        for (Node node : m_nodes) {
            node.m_n.normalize();
        }
    }

    /**
     * Normalize all accumulated normals.
     */
    public void normalizeNormals() {
        for (Node node : m_nodes) {
            node.m_n.safeNormalize();
        }
    }

    // ===== Cluster Operations =====

    /**
     * Form clusters from nodes using k-means-like grouping.
     */
    public void formClusters(int numClusters) {
        if (m_nodes.isEmpty()) return;

        m_clusters.clear();

        // Initialize cluster centers
        List<btVector3> centers = new ArrayList<>();
        int nodesPerCluster = m_nodes.size() / numClusters;
        for (int c = 0; c < numClusters; c++) {
            int idx = c * nodesPerCluster;
            if (idx < m_nodes.size()) {
                centers.add(new btVector3(m_nodes.get(idx).m_x));
            }
        }

        // Simple clustering: assign each node to nearest center
        for (int iter = 0; iter < 10; iter++) {
            // Clear clusters
            for (Cluster cluster : m_clusters) {
                cluster.m_nodes.clear();
            }
            while (m_clusters.size() < numClusters) {
                m_clusters.add(appendCluster());
            }

            // Assign nodes to nearest cluster
            for (Node node : m_nodes) {
                int nearest = 0;
                double minDist = Double.MAX_VALUE;
                for (int c = 0; c < centers.size(); c++) {
                    double dist = node.m_x.distance(centers.get(c));
                    if (dist < minDist) {
                        minDist = dist;
                        nearest = c;
                    }
                }
                if (nearest < m_clusters.size()) {
                    addNodeToCluster(m_clusters.get(nearest), node);
                }
            }

            // Update cluster centers
            for (Cluster cluster : m_clusters) {
                if (!cluster.m_nodes.isEmpty()) {
                    cluster.updateCenterOfMass();
                    centers.set(cluster.m_index, new btVector3(cluster.m_com));
                }
            }
        }
    }

    /**
     * Update cluster properties.
     */
    public void updateClusters() {
        for (Cluster cluster : m_clusters) {
            cluster.updateCenterOfMass();
        }
    }

    // ===== Bounding Box =====

    /**
     * Get axis-aligned bounding box.
     */
    public void getAabb(btVector3 aabbMin, btVector3 aabbMax) {
        if (m_nodes.isEmpty()) {
            aabbMin.setValue(0, 0, 0);
            aabbMax.setValue(0, 0, 0);
            return;
        }

        aabbMin.setValue(m_nodes.get(0).m_x);
        aabbMax.setValue(m_nodes.get(0).m_x);

        for (Node node : m_nodes) {
            aabbMin.m_floats[0] = Math.min(aabbMin.x(), node.m_x.x());
            aabbMin.m_floats[1] = Math.min(aabbMin.y(), node.m_x.y());
            aabbMin.m_floats[2] = Math.min(aabbMin.z(), node.m_x.z());
            aabbMax.m_floats[0] = Math.max(aabbMax.x(), node.m_x.x());
            aabbMax.m_floats[1] = Math.max(aabbMax.y(), node.m_x.y());
            aabbMax.m_floats[2] = Math.max(aabbMax.z(), node.m_x.z());
        }
    }

    // ===== Transform Operations =====

    /**
     * Transform all nodes by the given transform.
     */
    public void transform(btTransform tr) {
        for (Node node : m_nodes) {
            btVector3 newPos = tr.transform(node.m_x);
            node.m_x.setValue(newPos);
            node.m_q.setValue(tr.transform(node.m_q));
        }
        for (Face face : m_faces) {
            face.computeNormal();
        }
    }

    /**
     * Translate all nodes by the given vector.
     */
    public void translate(btVector3 translation) {
        for (Node node : m_nodes) {
            node.m_x.add(translation);
            node.m_q.add(translation);
        }
    }

    /**
     * Scale the soft body (uniform scaling).
     */
    public void scale(double scaleFactor) {
        for (Node node : m_nodes) {
            node.m_x.mul(scaleFactor);
            node.m_q.mul(scaleFactor);
        }
        // Update rest lengths
        for (Link link : m_links) {
            link.m_rl *= scaleFactor;
        }
        m_restVolume *= scaleFactor * scaleFactor * scaleFactor;
    }

    // ===== Utility Methods =====

    /**
     * Clear all accumulated forces.
     */
    public void clearForces() {
        for (Node node : m_nodes) {
            node.m_f.setZero();
        }
    }

    /**
     * Print statistics for debugging.
     */
    public void printStatistics() {
        System.out.println("btSoftBody: " + m_name);
        System.out.println("  Nodes: " + m_nodes.size());
        System.out.println("  Links: " + m_links.size());
        System.out.println("  Faces: " + m_faces.size());
        System.out.println("  Tetrahedra: " + m_tetras.size());
        System.out.println("  Clusters: " + m_clusters.size());
        System.out.println("  Mass: " + m_mass);
        System.out.println("  Volume: " + m_volume);
    }

    @Override
    public String toString() {
        return "btSoftBody(name=" + m_name + 
               ", nodes=" + m_nodes.size() + 
               ", links=" + m_links.size() + 
               ", faces=" + m_faces.size() + ")";
    }

    // ===== Collision Shape Interface =====

    private void setCollisionShapeType() {
        // Soft body is not a standard collision shape
    }

    /**
     * Get axis-aligned bounding box.
     */
    public void getAabb(btTransform t, btVector3 aabbMin, btVector3 aabbMax) {
        getAabb(aabbMin, aabbMax);
        // Transform AABB by world transform
        aabbMin.add(t.getOrigin());
        aabbMax.add(t.getOrigin());
    }

    /**
     * Get bounding sphere radius.
     */
    public double boundingSphereRadius() {
        btVector3 min = new btVector3();
        btVector3 max = new btVector3();
        getAabb(min, max);
        return min.distance(max) * 0.5;
    }

    /**
     * Calculate local inertia tensor.
     */
    public btVector3 calculateLocalInertia(double mass, btVector3 inertia) {
        // Approximate as solid sphere
        double radius = boundingSphereRadius();
        double i = 0.4 * mass * radius * radius;
        inertia.setValue(i, i, i);
        return inertia;
    }

    /**
     * Get angular motion disc.
     */
    public double getAngularMotionDisc() {
        return boundingSphereRadius() * 2.0;
    }

    /**
     * Check if a point is inside the soft body.
     */
    public boolean pointInside(btVector3 point) {
        // Simple bounding box test first
        btVector3 min = new btVector3();
        btVector3 max = new btVector3();
        getAabb(min, max);
        
        if (point.x() < min.x() || point.x() > max.x() ||
            point.y() < min.y() || point.y() > max.y() ||
            point.z() < min.z() || point.z() > max.z()) {
            return false;
        }
        
        // For detailed check, would need to check against faces
        // Simplified: return true if inside bounding box
        return true;
    }
}
