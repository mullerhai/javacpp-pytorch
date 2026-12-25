/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.gymnasium.spaces;

import java.util.*;
import org.bytedeco.pytorch.data.numpy.NPRandomGen;

/**
 * A space representing graphs with node and edge features.
 *
 * <p>
 * The Graph space represents structured data in the form of a graph, where:
 * <ul>
 *   <li>Nodes have features from a specified space</li>
 *   <li>Edges have features from a specified space (optional)</li>
 *   <li>The graph structure is defined by edge indices</li>
 * </ul>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Graph with 2D node features and no edge features
 * Graph graphSpace = new Graph(new Box(-1.0f, 1.0f, new long[]{2}));
 *
 * // Graph with node and edge features
 * Graph graphSpace2 = new Graph(
 *     new Box(-1.0f, 1.0f, new long[]{10}),  // Node features
 *     new Box(0.0f, 1.0f, new long[]{3})     // Edge features
 * );
 *
 * // Sample a random graph
 * GraphSample sample = graphSpace.sample();
 * float[][] nodes = sample.getNodeFeatures();
 * int[][] edges = sample.getEdgeIndices();
 * }</pre>
 *
 * @see <a href="https://gymnasium.farama.org/api/spaces/graph/">Gymnasium Graph Space</a>
 */
public class Graph extends Space<Graph.GraphSample> {

    /** Space for node features */
    private final Space<?> nodeSpace;

    /** Space for edge features (null if no edges) */
    private final Space<?> edgeSpace;

    /** Minimum number of nodes */
    private final int minNumNodes;

    /** Maximum number of nodes */
    private final int maxNumNodes;

    /** Minimum number of edges */
    private final int minNumEdges;

    /** Maximum number of edges */
    private final int maxNumEdges;

    /**
     * Create a Graph space with only node features.
     *
     * @param nodeSpace Space for node features
     */
    public Graph(Space<?> nodeSpace) {
        this(nodeSpace, null, 10, 1, Integer.MAX_VALUE, 0);
    }

    /**
     * Create a Graph space with node and edge features.
     *
     * @param nodeSpace Space for node features
     * @param edgeSpace Space for edge features
     */
    public Graph(Space<?> nodeSpace, Space<?> edgeSpace) {
        this(nodeSpace, edgeSpace, 10, 1, Integer.MAX_VALUE, 0);
    }

    /**
     * Create a Graph space with full configuration.
     *
     * @param nodeSpace Space for node features
     * @param edgeSpace Space for edge features (may be null)
     * @param maxNumNodes Maximum number of nodes
     * @param minNumNodes Minimum number of nodes
     * @param maxNumEdges Maximum number of edges
     * @param minNumEdges Minimum number of edges
     */
    public Graph(Space<?> nodeSpace, Space<?> edgeSpace, 
                 int maxNumNodes, int minNumNodes,
                 int maxNumEdges, int minNumEdges) {
        super(null);
        validate(nodeSpace, minNumNodes, maxNumNodes, minNumEdges, maxNumEdges);
        
        this.nodeSpace = nodeSpace;
        this.edgeSpace = edgeSpace;
        this.minNumNodes = minNumNodes;
        this.maxNumNodes = maxNumNodes;
        this.minNumEdges = minNumEdges;
        this.maxNumEdges = maxNumEdges;
    }

    /**
     * Validate constructor parameters.
     */
    private void validate(Space<?> nodeSpace, 
                          int minNumNodes, int maxNumNodes,
                          int minNumEdges, int maxNumEdges) {
        if (nodeSpace == null) {
            throw new IllegalArgumentException("nodeSpace cannot be null");
        }
        if (minNumNodes < 0) {
            throw new IllegalArgumentException("minNumNodes must be non-negative");
        }
        if (minNumNodes > maxNumNodes) {
            throw new IllegalArgumentException("minNumNodes cannot exceed maxNumNodes");
        }
        if (minNumEdges < 0) {
            throw new IllegalArgumentException("minNumEdges must be non-negative");
        }
        if (minNumEdges > maxNumEdges) {
            throw new IllegalArgumentException("minNumEdges cannot exceed maxNumEdges");
        }
    }

    /**
     * Sample a random graph from the space.
     *
     * @return A randomly sampled graph
     */
    @Override
    public GraphSample sample() {
        // Sample number of nodes
        int numNodes = npRandom.nextInt(minNumNodes, maxNumNodes + 1);
        
        // Sample node features
        float[][] nodeFeatures = new float[numNodes][];
        for (int i = 0; i < numNodes; i++) {
            Object sample = nodeSpace.sample();
            if (sample instanceof float[]) {
                nodeFeatures[i] = (float[]) sample;
            } else if (sample instanceof Number) {
                nodeFeatures[i] = new float[]{((Number) sample).floatValue()};
            } else {
                nodeFeatures[i] = new float[0];
            }
        }
        
        // Sample edge features and indices
        float[][] edgeFeatures = null;
        int[][] edgeIndices = null;
        
        if (edgeSpace != null) {
            // Calculate max possible edges (complete graph)
            int maxPossibleEdges = numNodes * (numNodes - 1);
            if (maxPossibleEdges > 0) {
                int numEdges = npRandom.nextInt(minNumEdges, Math.min(maxNumEdges, maxPossibleEdges) + 1);
                
                edgeFeatures = new float[numEdges][];
                edgeIndices = new int[numEdges][2];
                
                // Generate random edges without replacement
                List<int[]> allEdges = new ArrayList<>();
                for (int i = 0; i < numNodes; i++) {
                    for (int j = 0; j < numNodes; j++) {
                        if (i != j) { // No self-loops
                            allEdges.add(new int[]{i, j});
                        }
                    }
                }
                // Shuffle using NPGenerator for reproducibility
                shuffleWithNP(allEdges, npRandom);
                
                for (int i = 0; i < numEdges; i++) {
                    edgeIndices[i] = allEdges.get(i);
                    Object edgeSample = edgeSpace.sample();
                    if (edgeSample instanceof float[]) {
                        edgeFeatures[i] = (float[]) edgeSample;
                    } else if (edgeSample instanceof Number) {
                        edgeFeatures[i] = new float[]{((Number) edgeSample).floatValue()};
                    } else {
                        edgeFeatures[i] = new float[0];
                    }
                }
            }
        }
        
        return new GraphSample(nodeFeatures, edgeFeatures, edgeIndices);
    }

    /**
     * Check if a graph sample is a valid member of this space.
     *
     * @param x The graph sample to check
     * @return true if x is a valid member
     */
    @Override
    public boolean contains(GraphSample x) {
        if (x == null) {
            return false;
        }
        
        float[][] nodeFeatures = x.getNodeFeatures();
        int numNodes = nodeFeatures.length;
        
        // Check number of nodes
        if (numNodes < minNumNodes || numNodes > maxNumNodes) {
            return false;
        }
        
        // Check node features
        for (float[] node : nodeFeatures) {
            if (!((Space)nodeSpace).contains(node)) {
                return false;
            }
        }
        
        // Check edges if edge space is defined
        if (edgeSpace != null) {
            float[][] edgeFeatures = x.getEdgeFeatures();
            int[][] edgeIndices = x.getEdgeIndices();
            
            if (edgeFeatures == null || edgeIndices == null) {
                return false;
            }
            
            int numEdges = edgeFeatures.length;
            
            // Check number of edges
            if (numEdges < minNumEdges || numEdges > maxNumEdges) {
                return false;
            }
            
            // Check edge indices are valid
            for (int[] edge : edgeIndices) {
                if (edge.length != 2) {
                    return false;
                }
                if (edge[0] < 0 || edge[0] >= numNodes || edge[1] < 0 || edge[1] >= numNodes) {
                    return false;
                }
            }
            
            // Check edge features
            for (float[] edge : edgeFeatures) {
                if (!((Space)edgeSpace).contains(edge)) {
                    return false;
                }
            }
        }
        
        return true;
    }

    /**
     * Get the node space.
     *
     * @return The node feature space
     */
    public Space<?> getNodeSpace() {
        return nodeSpace;
    }

    /**
     * Get the edge space.
     *
     * @return The edge feature space, or null if no edges
     */
    public Space<?> getEdgeSpace() {
        return edgeSpace;
    }

    /**
     * Check if this graph has edge features.
     *
     * @return true if edges are defined
     */
    public boolean hasEdges() {
        return edgeSpace != null;
    }

    /**
     * Get the minimum number of nodes.
     *
     * @return Minimum node count
     */
    public int getMinNumNodes() {
        return minNumNodes;
    }

    /**
     * Get the maximum number of nodes.
     *
     * @return Maximum node count
     */
    public int getMaxNumNodes() {
        return maxNumNodes;
    }

    /**
     * Get the minimum number of edges.
     *
     * @return Minimum edge count
     */
    public int getMinNumEdges() {
        return minNumEdges;
    }

    /**
     * Get the maximum number of edges.
     *
     * @return Maximum edge count
     */
    public int getMaxNumEdges() {
        return maxNumEdges;
    }

    /**
     * Get the flattened dimension.
     *
     * @return Maximum flattened dimension
     */
    @Override
    public int getDim() {
        int nodeDim = maxNumNodes * nodeSpace.getDim();
        int edgeDim = edgeSpace != null ? maxNumEdges * edgeSpace.getDim() : 0;
        return nodeDim + edgeDim;
    }

    @Override
    public String getDtype() {
        return "graph";
    }

    @Override
    public String toString() {
        if (edgeSpace == null) {
            return String.format("Graph(%s, num_nodes=[%d, %d])", 
                nodeSpace.toString(), minNumNodes, maxNumNodes);
        }
        return String.format("Graph(%s, %s, num_nodes=[%d, %d], num_edges=[%d, %d])", 
            nodeSpace.toString(), edgeSpace.toString(), 
            minNumNodes, maxNumNodes, minNumEdges, maxNumEdges);
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Graph)) return false;
        Graph other = (Graph) obj;
        return minNumNodes == other.minNumNodes &&
               maxNumNodes == other.maxNumNodes &&
               minNumEdges == other.minNumEdges &&
               maxNumEdges == other.maxNumEdges &&
               nodeSpace.equals(other.nodeSpace) &&
               Objects.equals(edgeSpace, other.edgeSpace);
    }

    @Override
    public int hashCode() {
        int result = 31 + minNumNodes;
        result = 31 * result + maxNumNodes;
        result = 31 * result + minNumEdges;
        result = 31 * result + maxNumEdges;
        result = 31 * result + nodeSpace.hashCode();
        result = 31 * result + (edgeSpace != null ? edgeSpace.hashCode() : 0);
        return result;
    }

    /**
     * Shuffle a list using the NPGenerator for reproducibility.
     * This avoids the type incompatibility between SplittableRandom and Random.
     *
     * @param list The list to shuffle
     * @param rng The random generator to use
     */
    private static <T> void shuffleWithNP(List<T> list, NPRandomGen.Generator rng) {
        for (int i = list.size() - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            Collections.swap(list, i, j);
        }
    }

    /**
     * Represents a graph sample with node features, edge features, and edge indices.
     */
    public static class GraphSample {
        private final float[][] nodeFeatures;
        private final float[][] edgeFeatures;
        private final int[][] edgeIndices;

        public GraphSample(float[][] nodeFeatures, float[][] edgeFeatures, int[][] edgeIndices) {
            this.nodeFeatures = nodeFeatures != null ? nodeFeatures : new float[0][];
            this.edgeFeatures = edgeFeatures;
            this.edgeIndices = edgeIndices;
        }

        /**
         * Get node features.
         *
         * @return 2D array of shape [num_nodes, node_feature_dim]
         */
        public float[][] getNodeFeatures() {
            return nodeFeatures;
        }

        /**
         * Get edge features.
         *
         * @return 2D array of shape [num_edges, edge_feature_dim], or null if no edges
         */
        public float[][] getEdgeFeatures() {
            return edgeFeatures;
        }

        /**
         * Get edge indices.
         *
         * @return 2D array of shape [num_edges, 2] with source and target node indices
         */
        public int[][] getEdgeIndices() {
            return edgeIndices;
        }

        /**
         * Get number of nodes.
         *
         * @return Number of nodes
         */
        public int getNumNodes() {
            return nodeFeatures.length;
        }

        /**
         * Get number of edges.
         *
         * @return Number of edges, or 0 if no edges
         */
        public int getNumEdges() {
            return edgeIndices != null ? edgeIndices.length : 0;
        }

        @Override
        public String toString() {
            return String.format("GraphSample(nodes=%d, edges=%d)", getNumNodes(), getNumEdges());
        }
    }
    /**
     * Whether this space can be flattened to a {@link Box}.
     *
     * <p>★ Python parity ★ — always {@code false}: a graph carries a nested
     * node/edge structure that cannot be represented as a flat array.</p>
     *
     * @return {@code false}
     */
    @Override
    public boolean isNpFlattenable() {
        return false;
    }

}
