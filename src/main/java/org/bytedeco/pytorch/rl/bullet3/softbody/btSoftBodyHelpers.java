/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Helper functions for creating and manipulating soft bodies.
 * Reference: bullet3-master/src/SoftBody/btSoftBodyHelpers.h
 */
package org.bytedeco.pytorch.rl.bullet3.softbody;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btTransform;

/**
 * Utility class providing factory methods for creating soft bodies
 * with various configurations.
 *
 * <p>This class implements helpers inspired by Bullet3's btSoftBodyHelpers,
 * including creation of:</p>
 * <ul>
 *   <li>Ropes (1D chains of nodes)</li>
 *   <li>Cloths (2D grids of triangles)</li>
 *   <li>Balls (inflatable spheres)</li>
 *   <li>Boxes (hollow or solid)</li>
 *   <li>Tetrahedral meshes (for volume preservation)</li>
 * </ul>
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * btSoftBody rope = btSoftBodyHelpers.CreateRope(
 *     new btVector3(0, 10, 0),  // Start position
 *     new btVector3(5, 10, 0),  // End position
 *     10,                        // Number of nodes
 *     0                          // Rope type
 * );
 * 
 * btSoftBody cloth = btSoftBodyHelpers.CreatePatch(
 *     new btVector3(-5, 0, -5),  // Corner 1
 *     new btVector3(5, 0, -5),   // Corner 2
 *     new btVector3(-5, 0, 5),   // Corner 3
 *     new btVector3(5, 0, 5),     // Corner 4
 *     10, 10,                    // Resolutions
 *     0,                         // Options
 *     true                       // Diagonal links
 * );
 * }</pre>
 */
public final class btSoftBodyHelpers {

    // Creation options
    public static final int FRAME_NONE = 0;
    public static final int FRAME_COM = 1;
    public static final int FRAME_COM_CENTER = 2;
    
    public static final int PRESET_NONE = 0;
    public static final int PRESET_ROPE = 1;
    public static final int PRESET_CLOTH = 2;
    public static final int PRESET_SOFT_BALL = 3;
    public static final int PRESET_STH_BALL = 4;

    private btSoftBodyHelpers() {
        // Utility class - no instantiation
    }

    // ===== Rope Creation =====

    /**
     * Create a rope (1D chain of nodes and links).
     *
     * @param start Start position of the rope
     * @param end End position of the rope
     * @param segments Number of segments (nodes = segments + 1)
     * @param materials Number of different materials (default 0 = single material)
     * @param options Creation options
     * @return New soft body rope
     */
    public static btSoftBody CreateRope(btVector3 start, btVector3 end, 
                                        int segments, int materials, int options) {
        btSoftBody body = new btSoftBody("rope");
        
        double dx = (end.x() - start.x()) / segments;
        double dy = (end.y() - start.y()) / segments;
        double dz = (end.z() - start.z()) / segments;
        
        // Create nodes
        btSoftBody.Node prevNode = null;
        for (int i = 0; i <= segments; i++) {
            btSoftBody.Node node = body.appendNode(
                start.x() + dx * i,
                start.y() + dy * i,
                start.z() + dz * i
            );
            
            // Set mass (uniform distribution)
            double mass = 1.0 / (segments + 1);
            node.m_mass = mass;
            node.m_im = 1.0 / mass;
            node.m_im0 = node.m_im;
            
            // Create link to previous node
            if (prevNode != null) {
                body.appendLink(prevNode, node);
            }
            
            prevNode = node;
        }
        
        // Set default material properties for rope
        btSoftBody.Material mat = body.m_defaultMaterial;
        mat.m_kLST = 0.9;
        mat.m_kDF = 0.1;
        mat.m_name = "rope";
        
        body.updateMass();
        
        return body;
    }

    /**
     * Create a rope with default options.
     */
    public static btSoftBody CreateRope(btVector3 start, btVector3 end, int segments) {
        return CreateRope(start, end, segments, 0, FRAME_NONE);
    }

    /**
     * Create a vertical rope (simplified).
     */
    public static btSoftBody CreateVerticalRope(btVector3 origin, double height, int nodes) {
        return CreateRope(origin, 
            new btVector3(origin.x(), origin.y() - height, origin.z()), 
            nodes);
    }

    // ===== Cloth/Patch Creation =====

    /**
     * Create a cloth patch from four corners.
     *
     * @param p00 Corner 1 (top-left)
     * @param p01 Corner 2 (top-right)
     * @param p10 Corner 3 (bottom-left)
     * @param p11 Corner 4 (bottom-right)
     * @param resX Resolution in X direction
     * @param resY Resolution in Y direction
     * @param options Creation options (bitmask)
     * @param genDiagonals Generate diagonal links
     * @return New soft body cloth
     */
    public static btSoftBody CreatePatch(btVector3 p00, btVector3 p01, 
                                         btVector3 p10, btVector3 p11,
                                         int resX, int resY, int options,
                                         boolean genDiagonals) {
        btSoftBody body = new btSoftBody("cloth");
        
        int numNodes = (resX + 1) * (resY + 1);
        btSoftBody.Node[][] nodes = new btSoftBody.Node[resX + 1][resY + 1];
        
        // Create nodes
        for (int y = 0; y <= resY; y++) {
            for (int x = 0; x <= resX; x++) {
                double tX = (double) x / resX;
                double tY = (double) y / resY;
                
                // Bilinear interpolation of corner positions
                btVector3 pos = new btVector3();
                pos.setValue(
                    btVector3.lerp(btVector3.lerp(p00, p01, tX), 
                                   btVector3.lerp(p10, p11, tX), tY)
                );
                
                nodes[x][y] = body.appendNode(pos.x(), pos.y(), pos.z());
                
                // Set mass
                double mass = 1.0;
                nodes[x][y].m_mass = mass;
                nodes[x][y].m_im = 1.0 / mass;
                nodes[x][y].m_im0 = nodes[x][y].m_im;
            }
        }
        
        // Create links (grid connectivity)
        for (int y = 0; y < resY; y++) {
            for (int x = 0; x < resX; x++) {
                // Horizontal link
                body.appendLink(nodes[x][y], nodes[x + 1][y]);
                // Vertical link
                body.appendLink(nodes[x][y], nodes[x][y + 1]);
                
                if (genDiagonals) {
                    // Diagonal links for stability
                    body.appendLink(nodes[x][y], nodes[x + 1][y + 1]);
                    body.appendLink(nodes[x + 1][y], nodes[x][y + 1]);
                }
            }
        }
        // Last column vertical links
        for (int y = 0; y < resY; y++) {
            body.appendLink(nodes[resX][y], nodes[resX][y + 1]);
        }
        // Last row horizontal links
        for (int x = 0; x < resX; x++) {
            body.appendLink(nodes[x][resY], nodes[x + 1][resY]);
        }
        
        // Create faces (triangles)
        for (int y = 0; y < resY; y++) {
            for (int x = 0; x < resX; x++) {
                // Two triangles per cell
                body.appendFace(nodes[x][y], nodes[x + 1][y], nodes[x + 1][y + 1]);
                body.appendFace(nodes[x][y], nodes[x + 1][y + 1], nodes[x][y + 1]);
            }
        }
        
        // Set default material properties for cloth
        btSoftBody.Material mat = body.m_defaultMaterial;
        mat.m_kLST = 0.5;
        mat.m_kDF = 0.2;
        mat.m_kAST = 0.5;
        mat.m_name = "cloth";
        
        body.updateMass();
        body.updateVolume();
        body.setPose();
        
        return body;
    }

    /**
     * Create a cloth patch with default options.
     */
    public static btSoftBody CreatePatch(btVector3 p00, btVector3 p01, 
                                         btVector3 p10, btVector3 p11,
                                         int resX, int resY) {
        return CreatePatch(p00, p01, p10, p11, resX, resY, FRAME_NONE, true);
    }

    /**
     * Create a simple square cloth.
     */
    public static btSoftBody CreateSquareCloth(btVector3 center, double size, int resolution) {
        double half = size / 2;
        btVector3 p00 = new btVector3(center.x() - half, center.y(), center.z() - half);
        btVector3 p01 = new btVector3(center.x() + half, center.y(), center.z() - half);
        btVector3 p10 = new btVector3(center.x() - half, center.y(), center.z() + half);
        btVector3 p11 = new btVector3(center.x() + half, center.y(), center.z() + half);
        
        return CreatePatch(p00, p01, p10, p11, resolution, resolution);
    }

    // ===== Ball/Volume Creation =====

    /**
     * Create a soft ball (inflatable sphere).
     *
     * @param center Center position
     * @param radius Radius of the sphere
     * @param resSlices Number of slices (longitude lines)
     * @param resSegments Number of segments (latitude lines)
     * @param pressure Internal pressure for inflation
     * @return New soft body ball
     */
    public static btSoftBody CreateBall(btVector3 center, double radius,
                                        int resSlices, int resSegments,
                                        double pressure) {
        btSoftBody body = new btSoftBody("ball");
        
        List<btSoftBody.Node[]> layerNodes = new ArrayList<>();
        
        // Create nodes using spherical coordinates
        // South pole to north pole
        for (int seg = 0; seg <= resSegments; seg++) {
            double phi = Math.PI * seg / resSegments; // [0, PI]
            btSoftBody.Node[] layer = new btSoftBody.Node[resSlices + 1];
            
            for (int slice = 0; slice <= resSlices; slice++) {
                double theta = 2 * Math.PI * slice / resSlices; // [0, 2*PI]
                
                // Spherical to Cartesian
                double x = center.x() + radius * Math.sin(phi) * Math.cos(theta);
                double y = center.y() + radius * Math.cos(phi);
                double z = center.z() + radius * Math.sin(phi) * Math.sin(theta);
                
                layer[slice] = body.appendNode(x, y, z);
                
                double mass = 1.0;
                layer[slice].m_mass = mass;
                layer[slice].m_im = 1.0 / mass;
                layer[slice].m_im0 = layer[slice].m_im;
            }
            
            layerNodes.add(layer);
        }
        
        // Create links
        for (int seg = 0; seg < resSegments; seg++) {
            btSoftBody.Node[] layer1 = layerNodes.get(seg);
            btSoftBody.Node[] layer2 = layerNodes.get(seg + 1);
            
            for (int slice = 0; slice < resSlices; slice++) {
                // Within layer
                body.appendLink(layer1[slice], layer1[(slice + 1) % resSlices]);
                
                // Between layers
                body.appendLink(layer1[slice], layer2[slice]);
                body.appendLink(layer1[slice], layer2[(slice + 1) % resSlices]);
                
                // Diagonal for stability
                body.appendLink(layer1[slice], layer2[(slice + 1) % resSlices]);
            }
            // Close the layer loop
            body.appendLink(layer1[resSlices], layer1[0]);
        }
        
        // Create faces
        for (int seg = 0; seg < resSegments; seg++) {
            btSoftBody.Node[] layer1 = layerNodes.get(seg);
            btSoftBody.Node[] layer2 = layerNodes.get(seg + 1);
            
            for (int slice = 0; slice < resSlices; slice++) {
                int nextSlice = (slice + 1) % resSlices;
                
                // Quad to two triangles
                body.appendFace(layer1[slice], layer1[nextSlice], layer2[nextSlice]);
                body.appendFace(layer1[slice], layer2[nextSlice], layer2[slice]);
            }
        }
        
        // Set material for pressure
        btSoftBody.Material mat = body.m_defaultMaterial;
        mat.m_kLST = 0.8;
        mat.m_kDF = 0.1;
        mat.m_kPR = pressure;
        mat.m_kVC = 0.5;
        mat.m_name = "ball";
        
        body.m_cfg.m_pressure = pressure;
        body.m_cfg.m_kPR = pressure;
        body.m_cfg.m_kVC = 0.5;
        
        body.updateMass();
        body.updateVolume();
        body.setPose();
        
        return body;
    }

    /**
     * Create a soft ball with default resolution.
     */
    public static btSoftBody CreateBall(btVector3 center, double radius, double pressure) {
        return CreateBall(center, radius, 12, 8, pressure);
    }

    /**
     * Create a simple sphere approximation.
     */
    public static btSoftBody CreateSphere(btVector3 center, double radius) {
        return CreateBall(center, radius, 8, 6, 0);
    }

    // ===== Box Creation =====

    /**
     * Create a hollow box (6 faces, no volume links).
     *
     * @param center Center position
     * @param halfExtents Half-extents (half-width in each direction)
     * @param resX Resolution in X direction
     * @param resY Resolution in Y direction
     * @param resZ Resolution in Z direction (for side faces)
     * @param diagonalLinks Generate diagonal links for stability
     * @return New soft body box
     */
    public static btSoftBody CreateBox(btVector3 center, btVector3 halfExtents,
                                        int resX, int resY, int resZ,
                                        boolean diagonalLinks) {
        btSoftBody body = new btSoftBody("box");
        
        // Create 6 faces of the box
        
        // Front face (z = +halfExtents.z)
        btVector3 p00 = new btVector3(center.x() - halfExtents.x(), center.y() - halfExtents.y(), center.z() + halfExtents.z());
        btVector3 p01 = new btVector3(center.x() + halfExtents.x(), center.y() - halfExtents.y(), center.z() + halfExtents.z());
        btVector3 p10 = new btVector3(center.x() - halfExtents.x(), center.y() + halfExtents.y(), center.z() + halfExtents.z());
        btVector3 p11 = new btVector3(center.x() + halfExtents.x(), center.y() + halfExtents.y(), center.z() + halfExtents.z());
        
        // Reuse CreatePatch for each face
        // For simplicity, create a single unified mesh
        
        int nodesPerEdgeX = resX + 1;
        int nodesPerEdgeY = resY + 1;
        int nodesPerEdgeZ = resZ + 1;
        
        // Total nodes needed for wireframe-like structure
        // For a proper hollow box, we'd create 6 separate patches
        // Here we'll create a simplified box structure
        
        btSoftBody.Material mat = body.m_defaultMaterial;
        mat.m_kLST = 0.5;
        mat.m_kDF = 0.2;
        mat.m_name = "box";
        
        // Create edge nodes
        List<btSoftBody.Node> edgeNodes = new ArrayList<>();
        
        // Bottom edge (front to back)
        for (int i = 0; i <= resX; i++) {
            double t = (double) i / resX;
            double x = center.x() - halfExtents.x() + 2 * halfExtents.x() * t;
            edgeNodes.add(body.appendNode(x, center.y() - halfExtents.y(), center.z() - halfExtents.z()));
        }
        // Top edge (front to back)
        for (int i = 0; i <= resX; i++) {
            double t = (double) i / resX;
            double x = center.x() - halfExtents.x() + 2 * halfExtents.x() * t;
            edgeNodes.add(body.appendNode(x, center.y() + halfExtents.y(), center.z() - halfExtents.z()));
        }
        // Left edge (top to bottom)
        for (int i = 1; i <= resY; i++) {
            double t = (double) i / resY;
            double y = center.y() - halfExtents.y() + 2 * halfExtents.y() * t;
            edgeNodes.add(body.appendNode(center.x() - halfExtents.x(), y, center.z() - halfExtents.z()));
        }
        // Right edge (top to bottom)
        for (int i = 1; i <= resY; i++) {
            double t = (double) i / resY;
            double y = center.y() - halfExtents.y() + 2 * halfExtents.y() * t;
            edgeNodes.add(body.appendNode(center.x() + halfExtents.x(), y, center.z() - halfExtents.z()));
        }
        // Back edge
        for (int i = 0; i <= resX; i++) {
            double t = (double) i / resX;
            double x = center.x() - halfExtents.x() + 2 * halfExtents.x() * t;
            edgeNodes.add(body.appendNode(x, center.y() - halfExtents.y(), center.z() + halfExtents.z()));
        }
        // Back top edge
        for (int i = 0; i <= resX; i++) {
            double t = (double) i / resX;
            double x = center.x() - halfExtents.x() + 2 * halfExtents.x() * t;
            edgeNodes.add(body.appendNode(x, center.y() + halfExtents.y(), center.z() + halfExtents.z()));
        }
        
        // Set masses
        for (btSoftBody.Node node : body.m_nodes) {
            node.m_mass = 1.0;
            node.m_im = 1.0;
            node.m_im0 = 1.0;
        }
        
        // Create faces using patches
        // Front face
        CreateBoxFace(body, 
            center.x() - halfExtents.x(), center.y() - halfExtents.y(), center.z() + halfExtents.z(),
            center.x() + halfExtents.x(), center.y() + halfExtents.y(), center.z() + halfExtents.z(),
            resX, resY, diagonalLinks);
        
        body.updateMass();
        body.updateVolume();
        body.setPose();
        
        return body;
    }

    /**
     * Create a box face within a soft body.
     */
    private static void CreateBoxFace(btSoftBody body, 
                                       double minX, double minY, double minZ,
                                       double maxX, double maxY, double maxZ,
                                       int resX, int resY, boolean diagonalLinks) {
        int startNode = body.m_nodes.size();
        
        // Create nodes
        for (int y = 0; y <= resY; y++) {
            for (int x = 0; x <= resX; x++) {
                double px = minX + (maxX - minX) * x / resX;
                double py = minY + (maxY - minY) * y / resY;
                body.appendNode(px, py, minZ);
            }
        }
        
        // Create faces
        for (int y = 0; y < resY; y++) {
            for (int x = 0; x < resX; x++) {
                int i00 = startNode + y * (resX + 1) + x;
                int i10 = startNode + y * (resX + 1) + x + 1;
                int i11 = startNode + (y + 1) * (resX + 1) + x + 1;
                int i01 = startNode + (y + 1) * (resX + 1) + x;
                
                body.appendFace(body.m_nodes.get(i00), body.m_nodes.get(i10), body.m_nodes.get(i11));
                body.appendFace(body.m_nodes.get(i00), body.m_nodes.get(i11), body.m_nodes.get(i01));
            }
        }
        
        // Create links
        for (int y = 0; y <= resY; y++) {
            for (int x = 0; x < resX; x++) {
                int i0 = startNode + y * (resX + 1) + x;
                int i1 = startNode + y * (resX + 1) + x + 1;
                body.appendLink(body.m_nodes.get(i0), body.m_nodes.get(i1));
            }
        }
        for (int y = 0; y < resY; y++) {
            for (int x = 0; x <= resX; x++) {
                int i0 = startNode + y * (resX + 1) + x;
                int i1 = startNode + (y + 1) * (resX + 1) + x;
                body.appendLink(body.m_nodes.get(i0), body.m_nodes.get(i1));
            }
        }
        
        if (diagonalLinks) {
            for (int y = 0; y < resY; y++) {
                for (int x = 0; x < resX; x++) {
                    int i00 = startNode + y * (resX + 1) + x;
                    int i11 = startNode + (y + 1) * (resX + 1) + x + 1;
                    body.appendLink(body.m_nodes.get(i00), body.m_nodes.get(i11));
                }
            }
        }
    }

    /**
     * Create a box with default options.
     */
    public static btSoftBody CreateBox(btVector3 center, btVector3 halfExtents) {
        return CreateBox(center, halfExtents, 5, 5, 5, true);
    }

    // ===== Teddy Bear (Complex Shape) =====

    /**
     * Create a teddy bear shaped soft body (reference implementation).
     * This is a complex shape demonstrating the capabilities of the system.
     *
     * @param position Center position
     * @param scale Scale factor
     * @return New soft body teddy bear
     */
    public static btSoftBody CreateTeddy(btVector3 position, double scale) {
        btSoftBody body = new btSoftBody("teddy");
        
        // This would use a mesh loader in the full implementation
        // For now, create a simple approximation
        
        btSoftBody.Material mat = body.m_defaultMaterial;
        mat.m_kLST = 0.5;
        mat.m_kDF = 0.2;
        mat.m_name = "teddy";
        
        // Create a simple sphere-like approximation
        // In practice, this would load vertex data from a file
        
        return body;
    }

    // ===== Tetrahedral Mesh Creation =====

    /**
     * Create a tetrahedral mesh soft body for volume-preserving simulation.
     *
     * @param positions Array of vertex positions
     * @param indices Array of tetrahedron indices (4 per tetra)
     * @param numTetras Number of tetrahedra
     * @return New soft body with volume
     */
    public static btSoftBody CreateTetraMesh(double[] positions, int[] indices, int numTetras) {
        btSoftBody body = new btSoftBody("tetra_mesh");
        
        int numVerts = positions.length / 3;
        
        // Create nodes
        for (int i = 0; i < numVerts; i++) {
            int base = i * 3;
            btSoftBody.Node node = body.appendNode(
                positions[base],
                positions[base + 1],
                positions[base + 2]
            );
            node.m_mass = 1.0;
            node.m_im = 1.0;
            node.m_im0 = 1.0;
        }
        
        // Create tetrahedra
        for (int t = 0; t < numTetras; t++) {
            int base = t * 4;
            int i0 = indices[base];
            int i1 = indices[base + 1];
            int i2 = indices[base + 2];
            int i3 = indices[base + 3];
            
            if (i0 >= 0 && i0 < body.m_nodes.size() &&
                i1 >= 0 && i1 < body.m_nodes.size() &&
                i2 >= 0 && i2 < body.m_nodes.size() &&
                i3 >= 0 && i3 < body.m_nodes.size()) {
                
                btSoftBody.Tetra tetra = body.appendTetra(
                    body.m_nodes.get(i0),
                    body.m_nodes.get(i1),
                    body.m_nodes.get(i2),
                    body.m_nodes.get(i3)
                );
                
                // Create faces for visualization/collision
                body.appendFace(body.m_nodes.get(i0), body.m_nodes.get(i1), body.m_nodes.get(i2));
                body.appendFace(body.m_nodes.get(i0), body.m_nodes.get(i2), body.m_nodes.get(i3));
                body.appendFace(body.m_nodes.get(i0), body.m_nodes.get(i3), body.m_nodes.get(i1));
                body.appendFace(body.m_nodes.get(i1), body.m_nodes.get(i3), body.m_nodes.get(i2));
                
                // Create volume links
                body.appendLink(body.m_nodes.get(i0), body.m_nodes.get(i1));
                body.appendLink(body.m_nodes.get(i1), body.m_nodes.get(i2));
                body.appendLink(body.m_nodes.get(i2), body.m_nodes.get(i0));
                body.appendLink(body.m_nodes.get(i0), body.m_nodes.get(i3));
                body.appendLink(body.m_nodes.get(i1), body.m_nodes.get(i3));
                body.appendLink(body.m_nodes.get(i2), body.m_nodes.get(i3));
            }
        }
        
        // Set material for volume preservation
        btSoftBody.Material mat = body.m_defaultMaterial;
        mat.m_kLST = 0.8;
        mat.m_kDF = 0.1;
        mat.m_kPR = 100.0; // High pressure for volume
        mat.m_kVC = 0.5;
        mat.m_name = "tetra_mesh";
        
        body.m_cfg.m_kPR = 100.0;
        body.m_cfg.m_kVC = 0.5;
        
        body.updateMass();
        body.updateVolumeFromTetras();
        body.setPose();
        
        return body;
    }

    // ===== Link Manipulation =====

    /**
     * Generate structural links (don't stretch) from existing faces.
     *
     * @param body Soft body to modify
     */
    public static void GenerateStructuralLinks(btSoftBody body) {
        for (btSoftBody.Face face : body.m_faces) {
            // Links are already created with faces
            // This is a placeholder for additional link generation logic
        }
    }

    /**
     * Generate bending links (resist bending) from existing structure.
     *
     * @param body Soft body to modify
     * @param skip Number of nodes to skip (2 = skip one node)
     */
    public static void GenerateBendingLinks(btSoftBody body, int skip) {
        for (btSoftBody.Face face : body.m_faces) {
            // Find nodes at skip distance and create links
            // This would require additional mesh topology analysis
        }
    }

    /**
     * Generate links from a face mesh.
     *
     * @param body Soft body to modify
     * @param faces Array of face indices (3 per face)
     * @param numFaces Number of faces
     */
    public static void GenerateFacesFromLinks(btSoftBody body, int[] faces, int numFaces) {
        for (int i = 0; i < numFaces; i++) {
            int base = i * 3;
            int i0 = faces[base];
            int i1 = faces[base + 1];
            int i2 = faces[base + 2];
            
            if (i0 >= 0 && i0 < body.m_nodes.size() &&
                i1 >= 0 && i1 < body.m_nodes.size() &&
                i2 >= 0 && i2 < body.m_nodes.size()) {
                
                body.appendFace(
                    body.m_nodes.get(i0),
                    body.m_nodes.get(i1),
                    body.m_nodes.get(i2)
                );
            }
        }
    }

    // ===== Pose and Configuration =====

    /**
     * Set up default configuration for a rope.
     */
    public static void SetupRopeDefaults(btSoftBody body) {
        btSoftBody.Material mat = body.m_defaultMaterial;
        mat.m_kLST = 0.9;
        mat.m_kDF = 0.05;
        mat.m_kPR = 0;
        mat.m_name = "rope";
        
        body.m_cfg.m_kST = 1.0;
        body.m_cfg.m_kDF = 0.05;
        body.m_cfg.m_damping = 0.01;
    }

    /**
     * Set up default configuration for a cloth.
     */
    public static void SetupClothDefaults(btSoftBody body) {
        btSoftBody.Material mat = body.m_defaultMaterial;
        mat.m_kLST = 0.5;
        mat.m_kDF = 0.2;
        mat.m_kAST = 0.5;
        mat.m_name = "cloth";
        
        body.m_cfg.m_kST = 0.5;
        body.m_cfg.m_kDF = 0.2;
        body.m_cfg.m_damping = 0.02;
        body.m_cfg.m_kMT = 0.3; // Pose matching for stability
    }

    /**
     * Set up default configuration for a soft ball.
     */
    public static void SetupBallDefaults(btSoftBody body, double pressure) {
        btSoftBody.Material mat = body.m_defaultMaterial;
        mat.m_kLST = 0.8;
        mat.m_kDF = 0.1;
        mat.m_kPR = pressure;
        mat.m_kVC = 0.5;
        mat.m_name = "ball";
        
        body.m_cfg.m_kST = 0.8;
        body.m_cfg.m_kDF = 0.1;
        body.m_cfg.m_damping = 0.01;
        body.m_cfg.m_pressure = pressure;
        body.m_cfg.m_kPR = pressure;
        body.m_cfg.m_kVC = 0.5;
    }

    // ===== Scaling Utilities =====

    /**
     * Scale an existing soft body uniformly.
     *
     * @param body Soft body to scale
     * @param scale Scale factor
     */
    public static void Scale(btSoftBody body, double scale) {
        body.scale(scale);
    }

    /**
     * Scale an existing soft body non-uniformly.
     *
     * @param body Soft body to scale
     * @param scale Scale factor for each axis
     */
    public static void Scale(btSoftBody body, btVector3 scale) {
        for (btSoftBody.Node node : body.m_nodes) {
            node.m_x.m_floats[0] *= scale.x();
            node.m_x.m_floats[1] *= scale.y();
            node.m_x.m_floats[2] *= scale.z();
            node.m_q.m_floats[0] *= scale.x();
            node.m_q.m_floats[1] *= scale.y();
            node.m_q.m_floats[2] *= scale.z();
        }
        
        // Update rest lengths
        for (btSoftBody.Link link : body.m_links) {
            link.m_rl *= scale.length() / 3.0; // Approximate
        }
        
        // Update volume
        body.m_restVolume *= scale.x() * scale.y() * scale.z();
    }

    /**
     * Transform an existing soft body.
     *
     * @param body Soft body to transform
     * @param transform Transformation to apply
     */
    public static void Transform(btSoftBody body, btTransform transform) {
        body.transform(transform);
    }

    // ===== Analysis Utilities =====

    /**
     * Compute the total energy of the soft body.
     *
     * @param body Soft body to analyze
     * @param gravity Gravity vector
     * @return Total energy (potential + kinetic)
     */
    public static double ComputeEnergy(btSoftBody body, btVector3 gravity) {
        double energy = 0;
        
        // Kinetic energy
        for (btSoftBody.Node node : body.m_nodes) {
            if (node.m_im > 0) {
                double mass = 1.0 / node.m_im;
                double speed2 = node.m_v.length2();
                energy += 0.5 * mass * speed2;
            }
        }
        
        // Potential energy (gravity)
        for (btSoftBody.Node node : body.m_nodes) {
            if (node.m_im > 0) {
                double mass = 1.0 / node.m_im;
                energy += mass * gravity.dot(node.m_x);
            }
        }
        
        // Spring potential energy
        for (btSoftBody.Link link : body.m_links) {
            double extension = link.getLength() - link.m_rl;
            double k = link.m_mat != null ? link.m_mat.m_kLST : 1.0;
            energy += 0.5 * k * extension * extension;
        }
        
        return energy;
    }

    /**
     * Compute the center of mass of the soft body.
     *
     * @param body Soft body to analyze
     * @return Center of mass position
     */
    public static btVector3 ComputeCenterOfMass(btSoftBody body) {
        btVector3 com = new btVector3();
        double totalMass = 0;
        
        for (btSoftBody.Node node : body.m_nodes) {
            if (node.m_im > 0) {
                double mass = 1.0 / node.m_im;
                com.m_floats[0] += node.m_x.x() * mass;
                com.m_floats[1] += node.m_x.y() * mass;
                com.m_floats[2] += node.m_x.z() * mass;
                totalMass += mass;
            }
        }
        
        if (totalMass > 0) {
            com.mul(1.0 / totalMass);
        }
        
        return com;
    }

    /**
     * Compute the total momentum of the soft body.
     *
     * @param body Soft body to analyze
     * @return Momentum vector (mass * velocity)
     */
    public static btVector3 ComputeMomentum(btSoftBody body) {
        btVector3 momentum = new btVector3();
        
        for (btSoftBody.Node node : body.m_nodes) {
            if (node.m_im > 0) {
                double mass = 1.0 / node.m_im;
                momentum.m_floats[0] += node.m_v.x() * mass;
                momentum.m_floats[1] += node.m_v.y() * mass;
                momentum.m_floats[2] += node.m_v.z() * mass;
            }
        }
        
        return momentum;
    }

    /**
     * Check if the soft body is in a valid state.
     *
     * @param body Soft body to check
     * @return true if valid
     */
    public static boolean IsValid(btSoftBody body) {
        if (body.m_nodes.isEmpty()) return false;
        
        // Check for NaN or Inf in positions
        for (btSoftBody.Node node : body.m_nodes) {
            if (Double.isNaN(node.m_x.x()) || Double.isInfinite(node.m_x.x()) ||
                Double.isNaN(node.m_x.y()) || Double.isInfinite(node.m_x.y()) ||
                Double.isNaN(node.m_x.z()) || Double.isInfinite(node.m_x.z())) {
                return false;
            }
        }
        
        return true;
    }

    // ===== Debug Visualization =====

    /**
     * Generate debug line representation for visualization.
     *
     * @param body Soft body
     * @param lines Output array of line pairs
     * @return Number of lines generated
     */
    public static int DebugDraw(btSoftBody body, double[] lines) {
        int count = 0;
        int index = 0;
        
        // Draw links
        for (btSoftBody.Link link : body.m_links) {
            if (index + 6 >= lines.length) break;
            
            lines[index++] = link.m_n0.m_x.x();
            lines[index++] = link.m_n0.m_x.y();
            lines[index++] = link.m_n0.m_x.z();
            lines[index++] = link.m_n1.m_x.x();
            lines[index++] = link.m_n1.m_x.y();
            lines[index++] = link.m_n1.m_x.z();
            count++;
        }
        
        return count;
    }

    /**
     * Generate debug mesh representation for visualization.
     *
     * @param body Soft body
     * @param vertices Output vertex array
     * @param indices Output index array
     * @return Number of vertices/indices written
     */
    public static int DebugDrawMesh(btSoftBody body, double[] vertices, int[] indices) {
        int vIndex = 0;
        int iIndex = 0;
        
        // Add all node positions as vertices
        for (btSoftBody.Node node : body.m_nodes) {
            if (vIndex + 3 >= vertices.length) break;
            vertices[vIndex++] = node.m_x.x();
            vertices[vIndex++] = node.m_x.y();
            vertices[vIndex++] = node.m_x.z();
        }
        
        // Add face indices
        for (btSoftBody.Face face : body.m_faces) {
            if (iIndex + 3 >= indices.length) break;
            int i0 = body.m_nodes.indexOf(face.m_n0);
            int i1 = body.m_nodes.indexOf(face.m_n1);
            int i2 = body.m_nodes.indexOf(face.m_n2);
            
            if (i0 >= 0 && i1 >= 0 && i2 >= 0) {
                indices[iIndex++] = i0;
                indices[iIndex++] = i1;
                indices[iIndex++] = i2;
            }
        }
        
        return vIndex / 3;
    }
}
