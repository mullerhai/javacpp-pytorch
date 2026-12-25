/*
 * Copyright (C) 2024-2025 torchMuller Project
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

import java.util.Arrays;

/**
 * An instance of a {@link Graph} space.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/spaces/graph.py}
 * {@code class GraphInstance}:</p>
 *
 * <pre>{@code
 * class GraphInstance(NamedTuple):
 *     """A Graph space instance.
 *
 *     * nodes (Iterable): an (n x ...) sized array representing the features for n nodes.
 *     * edges (Optional[Iterable]): an (m x ...) sized array representing the features for m edges.
 *     * edge_links (Optional[np.ndarray]): an (m x 2) sized array of ints representing the indices
 *       of the two nodes that each edge connects.
 *     """
 *
 *     nodes: Iterable[Any]
 *     edges: Iterable[Any] | None
 *     edge_links: NDArray[Any] | None
 * }</pre>
 *
 * <p>Python's {@code NamedTuple} is immutable and supports both attribute
 * access ({@code instance.nodes}) and tuple unpacking
 * ({@code nodes, edges, edge_links = instance}).  The Java port keeps the
 * immutable semantics and provides the three accessors {@link #getNodes()},
 * {@link #getEdges()} and {@link #getEdgeLinks()}.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * GraphInstance instance = new GraphInstance(nodes, edges, edgeLinks);
 * double[][] nodeFeatures = instance.getNodes();
 * double[][] edgeFeatures = instance.getEdges();
 * int[][] links = instance.getEdgeLinks();
 * }</pre>
 *
 * @see <a href="https://gymnasium.farama.org/api/spaces/graph/">Gymnasium Graph Space</a>
 */
public class GraphInstance {

    /** The node features, one row per node. */
    private final Object[] nodes;

    /** The edge features, one row per edge (may be null). */
    private final Object[] edges;

    /**
     * The edge links, an {@code (m x 2)} array of node-index pairs
     * (may be null).
     */
    private final int[][] edgeLinks;

    /**
     * Create a graph instance.
     *
     * @param nodes     the node features
     * @param edges     the edge features (may be null)
     * @param edgeLinks the edge links (may be null)
     */
    public GraphInstance(Object[] nodes, Object[] edges, int[][] edgeLinks) {
        this.nodes = nodes != null ? nodes : new Object[0];
        this.edges = edges;
        this.edgeLinks = edgeLinks;
    }

    /**
     * The node features.
     *
     * @return the node features, one row per node
     */
    public Object[] getNodes() {
        return nodes;
    }

    /**
     * The edge features.
     *
     * @return the edge features, one row per edge, or {@code null}
     */
    public Object[] getEdges() {
        return edges;
    }

    /**
     * The edge links.
     *
     * <p>Each entry is a pair of node indices — the two nodes that the
     * corresponding edge connects.</p>
     *
     * @return the edge links, or {@code null}
     */
    public int[][] getEdgeLinks() {
        return edgeLinks;
    }

    /**
     * The number of nodes.
     *
     * @return the node count
     */
    public int getNumNodes() {
        return nodes.length;
    }

    /**
     * The number of edges.
     *
     * @return the edge count, or {@code 0} when there are no edges
     */
    public int getNumEdges() {
        return edgeLinks != null ? edgeLinks.length : 0;
    }

    /**
     * Whether this instance carries edge features.
     *
     * @return {@code true} when edges are present
     */
    public boolean hasEdges() {
        return edges != null;
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) {
            return true;
        }
        if (!(obj instanceof GraphInstance)) {
            return false;
        }
        GraphInstance other = (GraphInstance) obj;
        return Arrays.equals(nodes, other.nodes)
                && Arrays.equals(edges, other.edges)
                && Arrays.deepEquals(edgeLinks, other.edgeLinks);
    }

    @Override
    public int hashCode() {
        int result = Arrays.hashCode(nodes);
        result = 31 * result + Arrays.hashCode(edges);
        result = 31 * result + Arrays.deepHashCode(edgeLinks);
        return result;
    }

    @Override
    public String toString() {
        return "GraphInstance(nodes=" + getNumNodes()
                + ", edges=" + getNumEdges() + ")";
    }
}
