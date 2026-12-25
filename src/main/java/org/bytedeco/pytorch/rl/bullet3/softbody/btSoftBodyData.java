/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java implementation of soft body data structures for serialization.
 * Reference: bullet3-master/src/SoftBody/btSoftBodyData.h
 */
package org.bytedeco.pytorch.rl.bullet3.softbody;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

/**
 * Data structure for serializing soft body state.
 *
 * <p>This class provides a flat data representation suitable for:</p>
 * <ul>
 *   <li>Binary serialization to file or network</li>
 *   <li>GPU buffer generation for physics solvers</li>
 *   <li>Checkpointing and state restoration</li>
 *   <li>Cross-platform data exchange</li>
 * </ul>
 *
 * <p>The data structure mirrors Bullet3's btSoftBodyData and includes:</p>
 * <ul>
 *   <li>Node positions and velocities</li>
 *   <li>Link rest lengths and stiffness</li>
 *   <li>Face indices and normals</li>
 *   <li>Material properties</li>
 *   <li>Configuration parameters</li>
 * </ul>
 */
public class btSoftBodyData implements Serializable {
    private static final long serialVersionUID = 1L;

    // ===== Node Data =====

    /** Number of nodes in the soft body */
    public int numNodes;

    /** Node positions (x, y, z for each node) */
    public double[] nodePositions;

    /** Node velocities (vx, vy, vz for each node) */
    public double[] nodeVelocities;

    /** Node inverse masses (1/mass for each node, 0 = fixed) */
    public double[] nodeInverseMasses;

    /** Node normals (nx, ny, nz for each node) */
    public double[] nodeNormals;

    /** Node local positions (for pose matching) */
    public double[] nodeLocalPositions;

    /** Node cluster indices (-1 if not clustered) */
    public int[] nodeClusterIndices;

    // ===== Link Data =====

    /** Number of links (springs) */
    public int numLinks;

    /** Link node index pairs (2 indices per link) */
    public int[] linkNodeIndices;

    /** Link rest lengths */
    public double[] linkRestLengths;

    /** Link stiffness coefficients */
    public double[] linkStiffness;

    /** Link damping coefficients */
    public double[] linkDamping;

    // ===== Face Data =====

    /** Number of faces (triangles) */
    public int numFaces;

    /** Face node index triples (3 indices per face) */
    public int[] faceNodeIndices;

    /** Face normals */
    public double[] faceNormals;

    /** Face rest areas */
    public double[] faceRestAreas;

    // ===== Tetrahedron Data =====

    /** Number of tetrahedra */
    public int numTetras;

    /** Tetra node index quadruples (4 indices per tetra) */
    public int[] tetraNodeIndices;

    /** Tetra rest volumes */
    public double[] tetraRestVolumes;

    // ===== Material Data =====

    /** Number of materials */
    public int numMaterials;

    /** Linear stiffness coefficients */
    public double[] materialLinearStiffness;

    /** Volume stiffness coefficients */
    public double[] materialVolumeStiffness;

    /** Area stiffness coefficients */
    public double[] materialAreaStiffness;

    /** Damping coefficients */
    public double[] materialDamping;

    /** Angular damping coefficients */
    public double[] materialAngularDamping;

    /** Pressure coefficients */
    public double[] materialPressure;

    /** Material names */
    public String[] materialNames;

    // ===== Cluster Data =====

    /** Number of clusters */
    public int numClusters;

    /** Cluster center of mass positions */
    public double[] clusterComPositions;

    /** Cluster angular velocities */
    public double[] clusterAngularVelocities;

    /** Cluster inverse masses */
    public double[] clusterInverseMasses;

    /** Cluster node indices (variable length per cluster) */
    public List<int[]> clusterNodeIndices;

    // ===== Anchor Data =====

    /** Number of anchors */
    public int numAnchors;

    /** Anchor node indices */
    public int[] anchorNodeIndices;

    /** Anchor rigid body indices (-1 for world) */
    public int[] anchorBodyIndices;

    /** Anchor local positions */
    public double[] anchorLocalPositions;

    /** Anchor influence factors */
    public double[] anchorInfluences;

    // ===== Joint Data =====

    /** Number of joints */
    public int numJoints;

    /** Joint types */
    public int[] jointTypes;

    /** Joint node indices */
    public int[] jointNodeIndices;

    /** Joint body indices */
    public int[] jointBodyIndices;

    /** Joint rest lengths */
    public double[] jointRestLengths;

    // ===== Configuration Data =====

    /** Current configuration parameters */
    public double[] configKST;     // kST - stiffness
    public double[] configKDV;      // kDV - damping
    public double[] configKPR;     // kPR - pressure
    public double[] configKVC;     // kVC - volume stiffness
    public double[] configKDF;      // kDF - drag
    public double[] configKMT;      // kMT - pose matching
    public double[] configKLF;      // kLF - lift
    public double[] configKDR;      // kDR - drag coefficient
    public double[] configKAH;      // kAH - angular hardness
    public double[] configKSH;      // kSH - shape hardness
    public double[] configVHT;      // vHT - volume hardware threshold
    public double[] configAHT;       // aHT - area hardware threshold
    public double[] configMTT;      // mTT - time scale for pose
    public double[] configVST;      // vST - volume stiffness
    public double[] configIST;      // iST - imitation stiffness
    public double[] configCCT;      // cCT - contact cluster coefficient
    public double[] configCDT;       // cDT - contact distance threshold
    public double[] configURDML;     // urdML - max volume/area links
    public double[] configSLT;      // sLT - linear stiffness
    public double[] configIPT;      // iPT - impulse threshold
    public double[] configVML;       // vML - volume margin level
    public double[] configDA;       // dA - drag coefficient
    public double[] configDM;       // dM - drag margin
    public double[] configKPA;      // kPA - pressure coefficient
    public double[] configKVA;      // kVA - volume coefficient
    public double[] configKDA;      // kDA - drag coefficient
    public double[] configKFA;      // kFA - friction coefficient
    public double[] configKHA;      // kHA - hardness
    public double[] configKA;       // kA - area coefficient
    public double[] configKHC;      // kHC - contact hardness
    public double[] configKS;       // kS - scale
    public double[] configDF;       // dF - frame scaling
    public double[] configPF;       // pF - pressure frequency
    public double[] configSF;       // sF - shape frequency
    public double[] configCR;        // cR - contact restitution
    public double[] configCF;       // cF - contact friction
    public double[] configDST;      // dST - density threshold
    public double[] configDFST;     // dFST - density fold threshold
    public double[] configDP;       // dP - density scale
    public double[] configDMT;      // dMT - mass threshold
    public double[] configRHM;      // rHM - rigid hardness
    public double[] configSHM;      // sHM - soft hardness
    public double[] configSSHT;     // sSHT - split threshold
    public double[] configSSH;      // sSH - soft hardness
    public double[] configRSH;      // rSH - rigid softness
    public double[] configVHM;      // vHM - volume hardness
    public double[] configVSM;      // vSM - volume softness
    public double[] configAHM;      // aHM - area hardness
    public double[] configASM;      // aSM - area softness

    // ===== State Data =====

    /** Total mass of the soft body */
    public double totalMass;

    /** Current volume */
    public double volume;

    /** Rest volume */
    public double restVolume;

    /** Current pressure */
    public double pressure;

    /** Pose matching scale */
    public double poseMatchingScale;

    /** Velocity damping factor */
    public double velocityDamping;

    // ===== Transform Data =====

    /** World position of reference point */
    public double[] worldPosition;

    /** World rotation (quaternion x, y, z, w) */
    public double[] worldRotation;

    /** Scale factors */
    public double[] scale;

    // ===== Name and Metadata =====

    /** Name for identification */
    public String name;

    /** Flags (bitmask) */
    public int flags;

    /** Version for compatibility checking */
    public int version;

    // ===== Default Constructor =====

    public btSoftBodyData() {
        worldPosition = new double[3];
        worldRotation = new double[4];
        scale = new double[3];
        clusterNodeIndices = new ArrayList<>();
        version = 1;
        flags = 0;
    }

    // ===== Factory Methods =====

    /**
     * Create data structure from a btSoftBody.
     */
    public static btSoftBodyData fromSoftBody(btSoftBody body) {
        btSoftBodyData data = new btSoftBodyData();

        // Copy node data
        data.numNodes = body.m_nodes.size();
        data.nodePositions = new double[data.numNodes * 3];
        data.nodeVelocities = new double[data.numNodes * 3];
        data.nodeInverseMasses = new double[data.numNodes];
        data.nodeNormals = new double[data.numNodes * 3];
        data.nodeLocalPositions = new double[data.numNodes * 3];
        data.nodeClusterIndices = new int[data.numNodes];

        for (int i = 0; i < body.m_nodes.size(); i++) {
            btSoftBody.Node node = body.m_nodes.get(i);
            int base = i * 3;
            data.nodePositions[base] = node.m_x.x();
            data.nodePositions[base + 1] = node.m_x.y();
            data.nodePositions[base + 2] = node.m_x.z();
            data.nodeVelocities[base] = node.m_v.x();
            data.nodeVelocities[base + 1] = node.m_v.y();
            data.nodeVelocities[base + 2] = node.m_v.z();
            data.nodeInverseMasses[i] = node.m_im;
            data.nodeNormals[base] = node.m_n.x();
            data.nodeNormals[base + 1] = node.m_n.y();
            data.nodeNormals[base + 2] = node.m_n.z();
            data.nodeLocalPositions[base] = node.m_local.x();
            data.nodeLocalPositions[base + 1] = node.m_local.y();
            data.nodeLocalPositions[base + 2] = node.m_local.z();
            data.nodeClusterIndices[i] = node.m_cluster;
        }

        // Copy link data
        data.numLinks = body.m_links.size();
        data.linkNodeIndices = new int[data.numLinks * 2];
        data.linkRestLengths = new double[data.numLinks];
        data.linkStiffness = new double[data.numLinks];
        data.linkDamping = new double[data.numLinks];

        for (int i = 0; i < body.m_links.size(); i++) {
            btSoftBody.Link link = body.m_links.get(i);
            int node0Idx = body.m_nodes.indexOf(link.m_n0);
            int node1Idx = body.m_nodes.indexOf(link.m_n1);
            data.linkNodeIndices[i * 2] = node0Idx;
            data.linkNodeIndices[i * 2 + 1] = node1Idx;
            data.linkRestLengths[i] = link.m_rl;
            data.linkStiffness[i] = link.m_c1;
            data.linkDamping[i] = link.m_c2;
        }

        // Copy face data
        data.numFaces = body.m_faces.size();
        data.faceNodeIndices = new int[data.numFaces * 3];
        data.faceNormals = new double[data.numFaces * 3];
        data.faceRestAreas = new double[data.numFaces];

        for (int i = 0; i < body.m_faces.size(); i++) {
            btSoftBody.Face face = body.m_faces.get(i);
            data.faceNodeIndices[i * 3] = body.m_nodes.indexOf(face.m_n0);
            data.faceNodeIndices[i * 3 + 1] = body.m_nodes.indexOf(face.m_n1);
            data.faceNodeIndices[i * 3 + 2] = body.m_nodes.indexOf(face.m_n2);
            data.faceNormals[i * 3] = face.m_normal.x();
            data.faceNormals[i * 3 + 1] = face.m_normal.y();
            data.faceNormals[i * 3 + 2] = face.m_normal.z();
            data.faceRestAreas[i] = face.m_ra;
        }

        // Copy tetra data
        data.numTetras = body.m_tetras.size();
        data.tetraNodeIndices = new int[data.numTetras * 4];
        data.tetraRestVolumes = new double[data.numTetras];

        for (int i = 0; i < body.m_tetras.size(); i++) {
            btSoftBody.Tetra tetra = body.m_tetras.get(i);
            data.tetraNodeIndices[i * 4] = body.m_nodes.indexOf(tetra.m_n0);
            data.tetraNodeIndices[i * 4 + 1] = body.m_nodes.indexOf(tetra.m_n1);
            data.tetraNodeIndices[i * 4 + 2] = body.m_nodes.indexOf(tetra.m_n2);
            data.tetraNodeIndices[i * 4 + 3] = body.m_nodes.indexOf(tetra.m_n3);
            data.tetraRestVolumes[i] = tetra.m_rv;
        }

        // Copy material data
        data.numMaterials = body.m_materials.size();
        data.materialLinearStiffness = new double[data.numMaterials];
        data.materialVolumeStiffness = new double[data.numMaterials];
        data.materialAreaStiffness = new double[data.numMaterials];
        data.materialDamping = new double[data.numMaterials];
        data.materialAngularDamping = new double[data.numMaterials];
        data.materialPressure = new double[data.numMaterials];
        data.materialNames = new String[data.numMaterials];

        for (int i = 0; i < body.m_materials.size(); i++) {
            btSoftBody.Material mat = body.m_materials.get(i);
            data.materialLinearStiffness[i] = mat.m_kLST;
            data.materialVolumeStiffness[i] = mat.m_kVST;
            data.materialAreaStiffness[i] = mat.m_kAST;
            data.materialDamping[i] = mat.m_kDF;
            data.materialAngularDamping[i] = mat.m_kAD;
            data.materialPressure[i] = mat.m_kPR;
            data.materialNames[i] = mat.m_name;
        }

        // Copy cluster data
        data.numClusters = body.m_clusters.size();
        data.clusterComPositions = new double[data.numClusters * 3];
        data.clusterAngularVelocities = new double[data.numClusters * 3];
        data.clusterInverseMasses = new double[data.numClusters];

        for (int i = 0; i < body.m_clusters.size(); i++) {
            btSoftBody.Cluster cluster = body.m_clusters.get(i);
            int base = i * 3;
            data.clusterComPositions[base] = cluster.m_com.x();
            data.clusterComPositions[base + 1] = cluster.m_com.y();
            data.clusterComPositions[base + 2] = cluster.m_com.z();
            data.clusterAngularVelocities[base] = cluster.m_av.x();
            data.clusterAngularVelocities[base + 1] = cluster.m_av.y();
            data.clusterAngularVelocities[base + 2] = cluster.m_av.z();
            data.clusterInverseMasses[i] = cluster.m_im;

            // Copy cluster node indices
            int[] nodeIndices = new int[cluster.m_nodes.size()];
            for (int j = 0; j < cluster.m_nodes.size(); j++) {
                nodeIndices[j] = body.m_nodes.indexOf(cluster.m_nodes.get(j));
            }
            data.clusterNodeIndices.add(nodeIndices);
        }

        // Copy anchor data
        data.numAnchors = body.m_anchors.size();
        data.anchorNodeIndices = new int[data.numAnchors];
        data.anchorBodyIndices = new int[data.numAnchors];
        data.anchorLocalPositions = new double[data.numAnchors * 3];
        data.anchorInfluences = new double[data.numAnchors];

        for (int i = 0; i < body.m_anchors.size(); i++) {
            btSoftBody.Anchor anchor = body.m_anchors.get(i);
            data.anchorNodeIndices[i] = body.m_nodes.indexOf(anchor.m_node);
            // Body index would need to be looked up in the world
            data.anchorLocalPositions[i * 3] = anchor.m_local.x();
            data.anchorLocalPositions[i * 3 + 1] = anchor.m_local.y();
            data.anchorLocalPositions[i * 3 + 2] = anchor.m_local.z();
            data.anchorInfluences[i] = anchor.m_influence;
        }

        // Copy joint data
        data.numJoints = body.m_joints.size();
        data.jointTypes = new int[data.numJoints];
        data.jointNodeIndices = new int[data.numJoints * 2];
        data.jointBodyIndices = new int[data.numJoints * 2];
        data.jointRestLengths = new double[data.numJoints];

        for (int i = 0; i < body.m_joints.size(); i++) {
            btSoftBody.Joint joint = body.m_joints.get(i);
            data.jointTypes[i] = joint.m_type;
            data.jointNodeIndices[i * 2] = body.m_nodes.indexOf(joint.m_node0);
            data.jointNodeIndices[i * 2 + 1] = body.m_nodes.indexOf(joint.m_node1);
            data.jointRestLengths[i] = joint.m_rl;
        }

        // Copy configuration
        data.configKST = new double[] { body.m_cfg.m_kST };
        data.configKDV = new double[] { body.m_cfg.m_kDF };
        data.configKPR = new double[] { body.m_cfg.m_pressure };
        data.configKVC = new double[] { body.m_cfg.m_kVC };
        data.configKDF = new double[] { body.m_cfg.m_kDF };
        data.configKMT = new double[] { body.m_cfg.m_kMT };
        data.configKLF = new double[] { body.m_cfg.m_kLF };
        data.configKDR = new double[] { body.m_cfg.m_kDR };
        data.configDA = new double[] { body.m_cfg.m_damping };
        data.configKPA = new double[] { body.m_cfg.m_pressure };
        data.configKVA = new double[] { body.m_cfg.m_kVC };

        // Copy state
        data.totalMass = body.m_mass;
        data.volume = body.m_volume;
        data.restVolume = body.m_restVolume;
        data.pressure = body.m_cfg.m_pressure;
        data.poseMatchingScale = body.m_cfg.m_kMT;
        data.velocityDamping = body.m_cfg.m_damping;

        // Copy world transform
        data.worldPosition = new double[3];
        data.worldRotation = new double[4];
        if (body.getWorldTransform() != null) {
            data.worldPosition[0] = body.getWorldTransform().getOrigin().x();
            data.worldPosition[1] = body.getWorldTransform().getOrigin().y();
            data.worldPosition[2] = body.getWorldTransform().getOrigin().z();
        }

        // Copy metadata
        data.name = body.m_name;
        data.flags = body.m_flags;
        data.version = 1;

        return data;
    }

    /**
     * Reconstruct a btSoftBody from this data.
     */
    public btSoftBody toSoftBody() {
        btSoftBody body = new btSoftBody();
        body.m_name = name != null ? name : "loaded";

        // Reconstruct nodes
        for (int i = 0; i < numNodes; i++) {
            int base = i * 3;
            btSoftBody.Node node = body.appendNode(
                nodePositions[base],
                nodePositions[base + 1],
                nodePositions[base + 2]
            );
            node.m_v.setValue(
                nodeVelocities[base],
                nodeVelocities[base + 1],
                nodeVelocities[base + 2]
            );
            node.m_im = nodeInverseMasses[i];
            node.m_im0 = nodeInverseMasses[i];
            node.m_n.setValue(
                nodeNormals[base],
                nodeNormals[base + 1],
                nodeNormals[base + 2]
            );
            node.m_local.setValue(
                nodeLocalPositions[base],
                nodeLocalPositions[base + 1],
                nodeLocalPositions[base + 2]
            );
            node.m_cluster = nodeClusterIndices[i];
            if (node.m_im > 0) {
                node.m_mass = 1.0 / node.m_im;
            }
        }

        // Reconstruct links
        for (int i = 0; i < numLinks; i++) {
            int idx0 = linkNodeIndices[i * 2];
            int idx1 = linkNodeIndices[i * 2 + 1];
            if (idx0 >= 0 && idx0 < body.m_nodes.size() &&
                idx1 >= 0 && idx1 < body.m_nodes.size()) {
                btSoftBody.Link link = body.appendLink(
                    body.m_nodes.get(idx0),
                    body.m_nodes.get(idx1)
                );
                link.m_rl = linkRestLengths[i];
                link.m_c1 = linkStiffness[i];
                link.m_c2 = linkDamping[i];
            }
        }

        // Reconstruct faces
        for (int i = 0; i < numFaces; i++) {
            int idx0 = faceNodeIndices[i * 3];
            int idx1 = faceNodeIndices[i * 3 + 1];
            int idx2 = faceNodeIndices[i * 3 + 2];
            if (idx0 >= 0 && idx0 < body.m_nodes.size() &&
                idx1 >= 0 && idx1 < body.m_nodes.size() &&
                idx2 >= 0 && idx2 < body.m_nodes.size()) {
                btSoftBody.Face face = body.appendFace(
                    body.m_nodes.get(idx0),
                    body.m_nodes.get(idx1),
                    body.m_nodes.get(idx2)
                );
                face.m_normal.setValue(
                    faceNormals[i * 3],
                    faceNormals[i * 3 + 1],
                    faceNormals[i * 3 + 2]
                );
                face.m_ra = faceRestAreas[i];
            }
        }

        // Reconstruct tetras
        for (int i = 0; i < numTetras; i++) {
            int idx0 = tetraNodeIndices[i * 4];
            int idx1 = tetraNodeIndices[i * 4 + 1];
            int idx2 = tetraNodeIndices[i * 4 + 2];
            int idx3 = tetraNodeIndices[i * 4 + 3];
            if (idx0 >= 0 && idx0 < body.m_nodes.size() &&
                idx1 >= 0 && idx1 < body.m_nodes.size() &&
                idx2 >= 0 && idx2 < body.m_nodes.size() &&
                idx3 >= 0 && idx3 < body.m_nodes.size()) {
                btSoftBody.Tetra tetra = body.appendTetra(
                    body.m_nodes.get(idx0),
                    body.m_nodes.get(idx1),
                    body.m_nodes.get(idx2),
                    body.m_nodes.get(idx3)
                );
                tetra.m_rv = tetraRestVolumes[i];
            }
        }

        // Reconstruct materials
        for (int i = 0; i < numMaterials; i++) {
            btSoftBody.Material mat = body.appendMaterial(
                materialNames != null && i < materialNames.length ? 
                    materialNames[i] : "material_" + i
            );
            mat.m_kLST = materialLinearStiffness[i];
            mat.m_kVST = materialVolumeStiffness[i];
            mat.m_kAST = materialAreaStiffness[i];
            mat.m_kDF = materialDamping[i];
            mat.m_kAD = materialAngularDamping[i];
            mat.m_kPR = materialPressure[i];
        }

        // Reconstruct clusters
        for (int i = 0; i < numClusters; i++) {
            btSoftBody.Cluster cluster = body.appendCluster();
            cluster.m_com.setValue(
                clusterComPositions[i * 3],
                clusterComPositions[i * 3 + 1],
                clusterComPositions[i * 3 + 2]
            );
            cluster.m_av.setValue(
                clusterAngularVelocities[i * 3],
                clusterAngularVelocities[i * 3 + 1],
                clusterAngularVelocities[i * 3 + 2]
            );
            cluster.m_im = clusterInverseMasses[i];

            if (i < clusterNodeIndices.size()) {
                for (int nodeIdx : clusterNodeIndices.get(i)) {
                    if (nodeIdx >= 0 && nodeIdx < body.m_nodes.size()) {
                        body.addNodeToCluster(cluster, body.m_nodes.get(nodeIdx));
                    }
                }
            }
        }

        // Reconstruct anchors
        for (int i = 0; i < numAnchors; i++) {
            int nodeIdx = anchorNodeIndices[i];
            if (nodeIdx >= 0 && nodeIdx < body.m_nodes.size()) {
                btSoftBody.Anchor anchor = body.appendAnchor(
                    body.m_nodes.get(nodeIdx),
                    null, // Body needs to be set externally
                    anchorInfluences[i],
                    false
                );
                anchor.m_local.setValue(
                    anchorLocalPositions[i * 3],
                    anchorLocalPositions[i * 3 + 1],
                    anchorLocalPositions[i * 3 + 2]
                );
            }
        }

        // Reconstruct joints
        for (int i = 0; i < numJoints; i++) {
            int idx0 = jointNodeIndices[i * 2];
            int idx1 = jointNodeIndices[i * 2 + 1];
            if (idx0 >= 0 && idx0 < body.m_nodes.size() &&
                idx1 >= 0 && idx1 < body.m_nodes.size()) {
                btSoftBody.Joint joint = body.appendJoint(
                    body.m_nodes.get(idx0),
                    body.m_nodes.get(idx1),
                    1.0
                );
                joint.m_type = jointTypes[i];
                joint.m_rl = jointRestLengths[i];
            }
        }

        // Apply configuration
        if (configKST != null && configKST.length > 0) body.m_cfg.m_kST = configKST[0];
        if (configKDV != null && configKDV.length > 0) body.m_cfg.m_kDF = configKDV[0];
        if (configKPR != null && configKPR.length > 0) body.m_cfg.m_pressure = configKPR[0];
        if (configKVC != null && configKVC.length > 0) body.m_cfg.m_kVC = configKVC[0];
        if (configKMT != null && configKMT.length > 0) body.m_cfg.m_kMT = configKMT[0];
        if (configDA != null && configDA.length > 0) body.m_cfg.m_damping = configDA[0];

        // Apply state
        body.m_mass = totalMass;
        body.m_volume = volume;
        body.m_restVolume = restVolume;
        body.updateMass();

        return body;
    }

    // ===== Serialization Helpers =====

    /**
     * Get the total size in bytes for binary serialization.
     */
    public int getSerializedSize() {
        int size = 0;
        size += 4; // numNodes
        size += numNodes * 3 * 8; // nodePositions
        size += numNodes * 3 * 8; // nodeVelocities
        size += numNodes * 8; // nodeInverseMasses
        size += numNodes * 3 * 8; // nodeNormals
        size += numNodes * 3 * 8; // nodeLocalPositions
        size += numNodes * 4; // nodeClusterIndices
        
        size += 4; // numLinks
        size += numLinks * 2 * 4; // linkNodeIndices
        size += numLinks * 8; // linkRestLengths
        size += numLinks * 8; // linkStiffness
        size += numLinks * 8; // linkDamping
        
        size += 4; // numFaces
        size += numFaces * 3 * 4; // faceNodeIndices
        size += numFaces * 3 * 8; // faceNormals
        size += numFaces * 8; // faceRestAreas
        
        size += 4; // numTetras
        size += numTetras * 4 * 4; // tetraNodeIndices
        size += numTetras * 8; // tetraRestVolumes
        
        size += 4; // numClusters
        size += numClusters * 3 * 8; // clusterComPositions
        size += numClusters * 3 * 8; // clusterAngularVelocities
        size += numClusters * 8; // clusterInverseMasses
        
        size += 4; // numAnchors
        size += numAnchors * 4; // anchorNodeIndices
        size += numAnchors * 3 * 8; // anchorLocalPositions
        size += numAnchors * 8; // anchorInfluences
        
        size += 4; // numJoints
        size += numJoints * 4; // jointTypes
        size += numJoints * 2 * 4; // jointNodeIndices
        size += numJoints * 8; // jointRestLengths
        
        size += 8 * 4; // state variables
        size += 3 * 8; // worldPosition
        size += 4 * 8; // worldRotation
        size += 3 * 8; // scale
        
        return size;
    }

    /**
     * Validate the data structure.
     */
    public boolean isValid() {
        if (numNodes <= 0) return false;
        if (nodePositions == null || nodePositions.length != numNodes * 3) return false;
        if (nodeVelocities == null || nodeVelocities.length != numNodes * 3) return false;
        if (nodeInverseMasses == null || nodeInverseMasses.length != numNodes) return false;
        if (numLinks < 0 || (linkNodeIndices != null && linkNodeIndices.length != numLinks * 2)) return false;
        if (numFaces < 0 || (faceNodeIndices != null && faceNodeIndices.length != numFaces * 3)) return false;
        if (numTetras < 0 || (tetraNodeIndices != null && tetraNodeIndices.length != numTetras * 4)) return false;
        
        // Check index validity
        for (int i = 0; linkNodeIndices != null && i < linkNodeIndices.length; i++) {
            if (linkNodeIndices[i] < 0 || linkNodeIndices[i] >= numNodes) return false;
        }
        
        return true;
    }

    @Override
    public String toString() {
        return "btSoftBodyData(" +
               "nodes=" + numNodes +
               ", links=" + numLinks +
               ", faces=" + numFaces +
               ", tetras=" + numTetras +
               ", clusters=" + numClusters +
               ", name=" + name + ")";
    }
}
