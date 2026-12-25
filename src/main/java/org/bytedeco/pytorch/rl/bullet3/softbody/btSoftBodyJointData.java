/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java implementation of soft body joint data structures.
 * Reference: bullet3-master/src/SoftBody/btSoftBodyHelpers.h (Joint definitions)
 */
package org.bytedeco.pytorch.rl.bullet3.softbody;

import java.io.Serializable;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Data structures for soft body joints and connections.
 *
 * <p>Joints in soft body physics connect:</p>
 * <ul>
 *   <li>Nodes to nodes (internal joints)</li>
 *   <li>Nodes to rigid bodies (anchors)</li>
 *   <li>Clusters to clusters (cluster joints)</li>
 * </ul>
 *
 * <p>Joint types supported:</p>
 * <ul>
 *   <li><b>Linear</b> - Distance constraint between two points</li>
 *   <li><b>Angular</b> - Angular constraint between orientations</li>
 *   <li><b>Cone</b> - Cone-shaped allowed motion region</li>
 *   <li><b>Twist</b> - Twist constraint around an axis</li>
 *   <li><b>Rope</b> - Cable-like constraint with slack</li>
 * </ul>
 */
public class btSoftBodyJointData implements Serializable {
    private static final long serialVersionUID = 1L;

    // ===== Joint Type Constants =====

    /** No joint type / invalid */
    public static final int NONE = 0;

    /** Linear distance constraint */
    public static final int LINEAR = 1;

    /** Angular orientation constraint */
    public static final int ANGULAR = 2;

    /** Cone-shaped motion constraint */
    public static final int CONE = 3;

    /** Twist constraint around axis */
    public static final int TWIST = 4;

    /** Rope/cable with slack */
    public static final int ROPE = 5;

    /** Pin joint (fixed point) */
    public static final int PIN = 6;

    /** Universal joint (two axes) */
    public static final int UNIVERSAL = 7;

    /** Hinge joint */
    public static final int HINGE = 8;

    /** Slider (prismatic) joint */
    public static final int SLIDER = 9;

    // ===== LJoint Data =====

    /**
     * Linear joint data structure.
     *
     * <p>Constrains the distance between two anchor points while
     * allowing relative rotation. Used for connecting soft body
     * nodes to each other or to rigid bodies.</p>
     */
    public static class LJoint implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First body reference (can be soft body node or rigid body) */
        public Object m_body0;

        /** Second body reference (can be soft body node or rigid body) */
        public Object m_body1;

        /** Local position on first body */
        public btVector3 m_local0 = new btVector3();

        /** Local position on second body */
        public btVector3 m_local1 = new btVector3();

        /** Target distance between anchor points */
        public double m_rl;

        /** Joint parameters */
        public JointParameters m_jointParams = new JointParameters();

        public LJoint() {
        }

        public LJoint(Object body0, Object body1, double restLength) {
            m_body0 = body0;
            m_body1 = body1;
            m_rl = restLength;
        }

        /**
         * Create from two node references.
         */
        public static LJoint fromNodes(btSoftBody body, int node0, int node1) {
            LJoint joint = new LJoint();
            joint.m_body0 = body.m_nodes.get(node0);
            joint.m_body1 = body.m_nodes.get(node1);
            
            btSoftBody.Node n0 = body.m_nodes.get(node0);
            btSoftBody.Node n1 = body.m_nodes.get(node1);
            joint.m_rl = n0.m_x.distance(n1.m_x);
            
            joint.m_local0.setValue(n0.m_x);
            joint.m_local1.setValue(n1.m_x);
            
            return joint;
        }

        /**
         * Get current distance between anchor points.
         */
        public double getCurrentDistance() {
            if (m_body0 instanceof btSoftBody.Node && m_body1 instanceof btSoftBody.Node) {
                btSoftBody.Node n0 = (btSoftBody.Node) m_body0;
                btSoftBody.Node n1 = (btSoftBody.Node) m_body1;
                return n0.m_x.distance(n1.m_x);
            }
            return m_rl; // Fallback
        }

        /**
         * Check if joint is violated (distance exceeds tolerance).
         */
        public boolean isViolated(double tolerance) {
            return Math.abs(getCurrentDistance() - m_rl) > tolerance;
        }
    }

    // ===== AJoint Data =====

    /**
     * Angular joint data structure.
     *
     * <p>Constrains the relative orientation between two bodies.
     * Used for maintaining alignment or preventing rotation
     * in soft-rigid connections.</p>
     */
    public static class AJoint implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First body reference */
        public Object m_body0;

        /** Second body reference */
        public Object m_body1;

        /** Axis in first body's local frame */
        public btVector3 m_axis0 = new btVector3();

        /** Axis in second body's local frame */
        public btVector3 m_axis1 = new btVector3();

        /** Joint parameters */
        public JointParameters m_jointParams = new JointParameters();

        public AJoint() {
            m_axis0.setValue(0, 0, 1);
            m_axis1.setValue(0, 0, 1);
        }

        public AJoint(Object body0, Object body1) {
            this();
            m_body0 = body0;
            m_body1 = body1;
        }

        /**
         * Set constraint axis in world coordinates.
         */
        public void setAxis(btVector3 worldAxis) {
            m_axis0.setValue(worldAxis);
            m_axis1.setValue(worldAxis);
        }

        /**
         * Get current angle between axes.
         */
        public double getCurrentAngle() {
            double dot = m_axis0.dot(m_axis1);
            return Math.acos(Math.max(-1, Math.min(1, dot)));
        }
    }

    // ===== CJoint Data =====

    /**
     * Cone joint data structure.
     *
     * <p>Defines a cone-shaped allowed motion region. The joint
     * allows motion as long as the rotation stays within the cone.</p>
     */
    public static class CJoint implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First body reference */
        public Object m_body0;

        /** Second body reference */
        public Object m_body1;

        /** Cone apex position */
        public btVector3 m_apex = new btVector3();

        /** Cone axis direction */
        public btVector3 m_axis = new btVector3();

        /** Cone half-angle in radians */
        public double m_angle;

        /** Reference cone for relative motion */
        public btVector3 m_ref = new btVector3();

        public CJoint() {
            m_angle = Math.PI / 4; // Default 45 degrees
            m_axis.setValue(0, 0, 1);
        }

        public CJoint(Object body0, Object body1, double halfAngle) {
            this();
            m_body0 = body0;
            m_body1 = body1;
            m_angle = halfAngle;
        }

        /**
         * Create with specified cone parameters.
         */
        public static CJoint createCone(Object body0, Object body1,
                                        btVector3 apex, btVector3 axis,
                                        double halfAngle) {
            CJoint joint = new CJoint(body0, body1, halfAngle);
            joint.m_apex.setValue(apex);
            joint.m_axis.setValue(axis);
            joint.m_ref.setValue(axis);
            return joint;
        }
    }

    // ===== Joint Parameters =====

    /**
     * Common parameters for all joint types.
     */
    public static class JointParameters implements Serializable {
        private static final long serialVersionUID = 1L;

        /** Joint type */
        public int m_type;

        /** Constraint force mixing (CFM) - softness */
        public double m_cfm;

        /** Error reduction parameter (ERP) - correction speed */
        public double m_erp;

        /** Split impulse factor */
        public double m_split;

        /** Damping coefficient */
        public double m_damping;

        /** Maximum force before failure */
        public double m_maxForce;

        /** Minimum distance threshold */
        public double m_minDistance;

        public JointParameters() {
            m_type = LINEAR;
            m_cfm = 0.0;
            m_erp = 0.3;
            m_split = 1.0;
            m_damping = 0.1;
            m_maxForce = Double.MAX_VALUE;
            m_minDistance = 0.0;
        }

        public JointParameters(int type) {
            this();
            m_type = type;
        }

        /**
         * Set parameters for soft joint (more compliant).
         */
        public void setSoft() {
            m_cfm = 0.1;
            m_erp = 0.2;
            m_damping = 0.2;
        }

        /**
         * Set parameters for stiff joint.
         */
        public void setStiff() {
            m_cfm = 0.0;
            m_erp = 0.8;
            m_damping = 0.0;
        }
    }

    // ===== RJoint Data =====

    /**
     * Rope joint data structure.
     *
     * <p>A rope joint allows motion up to a maximum distance but
     * does not push. Similar to a cable or bungee cord.</p>
     */
    public static class RJoint implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First body reference */
        public Object m_body0;

        /** Second body reference */
        public Object m_body1;

        /** Local position on first body */
        public btVector3 m_local0 = new btVector3();

        /** Local position on second body */
        public btVector3 m_local1 = new btVector3();

        /** Maximum rope length */
        public double m_maxLength;

        /** Rope stiffness when stretched */
        public double m_stiffness;

        /** Rope damping */
        public double m_damping;

        public RJoint() {
            m_maxLength = 1.0;
            m_stiffness = 1.0;
            m_damping = 0.1;
        }

        public RJoint(Object body0, Object body1, double maxLength) {
            this();
            m_body0 = body0;
            m_body1 = body1;
            m_maxLength = maxLength;
        }

        /**
         * Calculate tension force.
         * Returns 0 if distance < maxLength.
         */
        public double getTension(double currentDistance) {
            if (currentDistance <= m_maxLength) {
                return 0;
            }
            double extension = currentDistance - m_maxLength;
            return m_stiffness * extension;
        }
    }

    // ===== PinJoint Data =====

    /**
     * Pin joint data structure.
     *
     * <p>A pin joint constrains two bodies to share a common
     * anchor point while allowing rotation around the pin.</p>
     */
    public static class PinJoint implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First body reference */
        public Object m_body0;

        /** Second body reference */
        public Object m_body1;

        /** Pin position in world coordinates */
        public btVector3 m_pivot = new btVector3();

        /** Pin axis in world coordinates */
        public btVector3 m_axis = new btVector3();

        public PinJoint() {
            m_axis.setValue(0, 0, 1);
        }

        public PinJoint(Object body0, Object body1, btVector3 pivot) {
            this();
            m_body0 = body0;
            m_body1 = body1;
            m_pivot.setValue(pivot);
        }

        public PinJoint(Object body0, Object body1, btVector3 pivot, btVector3 axis) {
            this(body0, body1, pivot);
            m_axis.setValue(axis);
        }
    }

    // ===== UniversalJoint Data =====

    /**
     * Universal joint data structure.
     *
     * <p>Allows rotation around two perpendicular axes. Used for
     * connecting soft bodies with rotational degrees of freedom.</p>
     */
    public static class UniversalJoint implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First body reference */
        public Object m_body0;

        /** Second body reference */
        public Object m_body1;

        /** Pivot point in first body's frame */
        public btVector3 m_pivotInA = new btVector3();

        /** Pivot point in second body's frame */
        public btVector3 m_pivotInB = new btVector3();

        /** First axis in first body's frame */
        public btVector3 m_axis1InA = new btVector3();

        /** First axis in second body's frame */
        public btVector3 m_axis1InB = new btVector3();

        /** Second axis in first body's frame */
        public btVector3 m_axis2InA = new btVector3();

        /** Second axis in second body's frame */
        public btVector3 m_axis2InB = new btVector3();

        /** Angular limits for first axis */
        public double m_limit1Min;
        public double m_limit1Max;

        /** Angular limits for second axis */
        public double m_limit2Min;
        public double m_limit2Max;

        public UniversalJoint() {
            m_axis1InA.setValue(1, 0, 0);
            m_axis1InB.setValue(1, 0, 0);
            m_axis2InA.setValue(0, 1, 0);
            m_axis2InB.setValue(0, 1, 0);
            m_limit1Min = -Math.PI;
            m_limit1Max = Math.PI;
            m_limit2Min = -Math.PI;
            m_limit2Max = Math.PI;
        }
    }

    // ===== HingeJoint Data =====

    /**
     * Hinge joint data structure.
     *
     * <p>Allows rotation around a single axis. The pivot point
     * is shared between the two bodies.</p>
     */
    public static class HingeJoint implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First body reference */
        public Object m_body0;

        /** Second body reference */
        public Object m_body1;

        /** Pivot point in first body's frame */
        public btVector3 m_pivotInA = new btVector3();

        /** Pivot point in second body's frame */
        public btVector3 m_pivotInB = new btVector3();

        /** Hinge axis in first body's frame */
        public btVector3 m_axisInA = new btVector3();

        /** Hinge axis in second body's frame */
        public btVector3 m_axisInB = new btVector3();

        /** Angular limit minimum (radians) */
        public double m_limitLow;

        /** Angular limit maximum (radians) */
        public double m_limitHigh;

        /** Angular limit softness */
        public double m_limitSoftness;

        /** Angular limit bias factor */
        public double m_limitBiasFactor;

        /** Angular limit relaxation factor */
        public double m_limitRelaxation;

        public HingeJoint() {
            m_axisInA.setValue(0, 0, 1);
            m_axisInB.setValue(0, 0, 1);
            m_limitLow = -Math.PI;
            m_limitHigh = Math.PI;
            m_limitSoftness = 0.9;
            m_limitBiasFactor = 0.3;
            m_limitRelaxation = 1.0;
        }
    }

    // ===== SliderJoint Data =====

    /**
     * Slider (prismatic) joint data structure.
     *
     * <p>Allows translation along a single axis while constraining
     * all other degrees of freedom.</p>
     */
    public static class SliderJoint implements Serializable {
        private static final long serialVersionUID = 1L;

        /** First body reference */
        public Object m_body0;

        /** Second body reference */
        public Object m_body1;

        /** Axis in first body's frame */
        public btVector3 m_axisInA = new btVector3();

        /** Axis in second body's frame */
        public btVector3 m_axisInB = new btVector3();

        /** Slider limits */
        public double m_lowerLimit;
        public double m_upperLimit;

        /** Softness of limits */
        public double m_softness;

        /** Bias factor for limit enforcement */
        public double m_biasFactor;

        public SliderJoint() {
            m_axisInA.setValue(1, 0, 0);
            m_axisInB.setValue(1, 0, 0);
            m_lowerLimit = -Double.MAX_VALUE;
            m_upperLimit = Double.MAX_VALUE;
            m_softness = 0.8;
            m_biasFactor = 0.3;
        }
    }

    // ===== Anchor Data =====

    /**
     * Anchor data for connecting soft body to rigid body.
     */
    public static class AnchorData implements Serializable {
        private static final long serialVersionUID = 1L;

        /** Soft body node */
        public btSoftBody.Node m_node;

        /** Rigid body reference */
        public Object m_rigidBody;

        /** Local position on soft body node */
        public btVector3 m_localSoft = new btVector3();

        /** Local position on rigid body */
        public btVector3 m_localRigid = new btVector3();

        /** Influence factor [0, 1] */
        public double m_influence;

        /** Enable position blending */
        public boolean m_blending;

        public AnchorData() {
            m_influence = 1.0;
            m_blending = false;
        }

        public AnchorData(btSoftBody.Node node, Object rigidBody) {
            this();
            m_node = node;
            m_rigidBody = rigidBody;
            m_localSoft.setValue(node.m_x);
        }
    }

    // ===== Static Factory Methods =====

    /**
     * Create a linear joint between two soft body nodes.
     */
    public static LJoint createLinearJoint(btSoftBody body, int node0, int node1) {
        return LJoint.fromNodes(body, node0, node1);
    }

    /**
     * Create a rope joint with maximum length.
     */
    public static RJoint createRopeJoint(btSoftBody body, int node0, int node1, double maxLength) {
        btSoftBody.Node n0 = body.m_nodes.get(node0);
        btSoftBody.Node n1 = body.m_nodes.get(node1);
        RJoint joint = new RJoint(n0, n1, maxLength);
        joint.m_local0.setValue(n0.m_x);
        joint.m_local1.setValue(n1.m_x);
        return joint;
    }

    /**
     * Create a pin joint at specified position.
     */
    public static PinJoint createPinJoint(btSoftBody body, int node, btVector3 worldPivot) {
        btSoftBody.Node n = body.m_nodes.get(node);
        return new PinJoint(n, null, worldPivot);
    }

    /**
     * Create an anchor connecting soft body to rigid body.
     */
    public static AnchorData createAnchor(btSoftBody.Node node, Object rigidBody, double influence) {
        AnchorData anchor = new AnchorData(node, rigidBody);
        anchor.m_influence = influence;
        
        // If rigid body is provided, compute local position
        if (rigidBody != null && rigidBody instanceof btCollisionObjectWrapper) {
            btCollisionObjectWrapper wrapper = (btCollisionObjectWrapper) rigidBody;
            // Local position would be computed from transform
            anchor.m_localRigid.setValue(0, 0, 0);
        }
        
        return anchor;
    }

    // ===== Collision Object Wrapper =====

    /**
     * Wrapper for rigid bodies to provide uniform interface.
     */
    public static class btCollisionObjectWrapper implements Serializable {
        private static final long serialVersionUID = 1L;

        public Object m_object;
        public btVector3 m_position = new btVector3();
        public double[] m_rotation = new double[4]; // Quaternion

        public btCollisionObjectWrapper(Object obj) {
            m_object = obj;
        }

        public btVector3 getPosition() {
            return new btVector3(m_position);
        }

        public double[] getRotation() {
            return m_rotation.clone();
        }
    }
}
