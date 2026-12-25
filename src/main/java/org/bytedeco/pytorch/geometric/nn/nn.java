/*
 * JavaPP-mini: PyTorch Geometric-style nn module factory API
 *
 * Provides a Python-like API for creating and registering geometric GNN layers,
 * mirroring {@link org.bytedeco.pytorch.nn.nn}.
 *
 * Example:
 *
 *   // Traditional:
 *   public class MyGCN extends Module {
 *       private GCNConv conv1;
 *       public MyGCN(long in, long hidden) {
 *           super("MyGCN");
 *           conv1 = register_module("conv1", new GCNConv(in, hidden));
 *       }
 *   }
 *
 *   // Factory (named registration inside withParent):
 *   public class MyGCN extends Module {
 *       private GCNConv conv1;
 *       public MyGCN(long in, long hidden) {
 *           super("MyGCN");
 *           nn.withParent(this, () -> {
 *               conv1 = nn.gcn_conv("conv1", in, hidden);
 *               // or PyG-style: nn.GCNConv("conv1", in, hidden)
 *               // or nn.GNN.GCNConv("conv1", in, hidden)
 *           });
 *       }
 *   }
 *
 *   // Unnamed creation (Sequential / local):
 *   GCNConv conv = nn.GCNConv(16, 32);
 */
package org.bytedeco.pytorch.geometric.nn;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.geometric.nn.conv.*;
import org.bytedeco.pytorch.geometric.nn.kge.*;
import org.bytedeco.pytorch.geometric.nn.model.*;
import org.bytedeco.pytorch.geometric.nn.norm.*;
import org.bytedeco.pytorch.geometric.nn.pooling.*;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;

import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * PyTorch Geometric-style nn factory for GNN layers.
 *
 * <p>Named methods register the module on the current parent (see {@link #withParent}).
 * Unnamed methods only construct the layer. PascalCase aliases match PyG class names
 * ({@code nn.GCNConv(...)}, {@code nn.GNN.GCNConv(...)}).
 *
 * <p>Parent context is shared with {@link org.bytedeco.pytorch.nn.nn} so mixed
 * {@code nn.linear} + {@code geometric.nn.gcn_conv} registration works.
 */
public class nn {

    private nn() {}

    /** ThreadLocal parent used when {@link org.bytedeco.pytorch.nn.nn} is not in scope. */
    private static final ThreadLocal<Module> PARENT_CONTEXT = new ThreadLocal<>();

    /**
     * Current parent module, falling back to {@link org.bytedeco.pytorch.nn.nn#getParent()}.
     */
    public static Module getParent() {
        Module p = PARENT_CONTEXT.get();
        if (p != null) {
            return p;
        }
        return org.bytedeco.pytorch.nn.nn.getParent();
    }

    static Module setParent(Module parent) {
        Module prev = PARENT_CONTEXT.get();
        PARENT_CONTEXT.set(parent);
        return prev;
    }

    static void clearParent() {
        PARENT_CONTEXT.remove();
    }

    /**
     * Run {@code run} with {@code parent} as the registration target.
     * Also installs the same parent on {@link org.bytedeco.pytorch.nn.nn}.
     */
    public static Module withParent(Module parent, Runnable run) {
        Module prev = setParent(parent);
        try {
            org.bytedeco.pytorch.nn.nn.withParent(parent, run);
        } finally {
            setParent(prev);
        }
        return parent;
    }

    private static <M extends Module> M register(String name, M module) {
        Module parent = getParent();
        if (parent != null) {
            parent.register_module(name, module);
        }
        return module;
    }

    private static <M extends Module> M create(M module) {
        return module;
    }

    // ========================================================================
    // CONV
    // ========================================================================

    // ---- AGNNConv ----

    public static AGNNConv agnn_conv(String name) {
        return register(name, new AGNNConv());
    }

    public static AGNNConv AGNNConv(String name) {
        return agnn_conv(name);
    }

    public static AGNNConv agnn_conv() {
        return create(new AGNNConv());
    }

    public static AGNNConv AGNNConv() {
        return agnn_conv();
    }

    public static AGNNConv agnn_conv(String name, boolean requiresGrad) {
        return register(name, new AGNNConv(requiresGrad));
    }

    public static AGNNConv AGNNConv(String name, boolean requiresGrad) {
        return agnn_conv(name, requiresGrad);
    }

    public static AGNNConv agnn_conv(boolean requiresGrad) {
        return create(new AGNNConv(requiresGrad));
    }

    public static AGNNConv AGNNConv(boolean requiresGrad) {
        return agnn_conv(requiresGrad);
    }

    // ---- APPNP ----

    public static APPNP appnp(String name, int K, double alpha) {
        return register(name, new APPNP(K, alpha));
    }

    public static APPNP APPNP(String name, int K, double alpha) {
        return appnp(name, K, alpha);
    }

    public static APPNP appnp(int K, double alpha) {
        return create(new APPNP(K, alpha));
    }

    public static APPNP APPNP(int K, double alpha) {
        return appnp(K, alpha);
    }

    public static APPNP appnp(String name, int K, double alpha, double dropout, boolean addSelfLoops, boolean normalize) {
        return register(name, new APPNP(K, alpha, dropout, addSelfLoops, normalize));
    }

    public static APPNP APPNP(String name, int K, double alpha, double dropout, boolean addSelfLoops, boolean normalize) {
        return appnp(name, K, alpha, dropout, addSelfLoops, normalize);
    }

    public static APPNP appnp(int K, double alpha, double dropout, boolean addSelfLoops, boolean normalize) {
        return create(new APPNP(K, alpha, dropout, addSelfLoops, normalize));
    }

    public static APPNP APPNP(int K, double alpha, double dropout, boolean addSelfLoops, boolean normalize) {
        return appnp(K, alpha, dropout, addSelfLoops, normalize);
    }

    // ---- ARMAConv ----

    public static ARMAConv arma_conv(String name, long inChannels, long outChannels, int numStacks, int numLayers) {
        return register(name, new ARMAConv(inChannels, outChannels, numStacks, numLayers));
    }

    public static ARMAConv ARMAConv(String name, long inChannels, long outChannels, int numStacks, int numLayers) {
        return arma_conv(name, inChannels, outChannels, numStacks, numLayers);
    }

    public static ARMAConv arma_conv(long inChannels, long outChannels, int numStacks, int numLayers) {
        return create(new ARMAConv(inChannels, outChannels, numStacks, numLayers));
    }

    public static ARMAConv ARMAConv(long inChannels, long outChannels, int numStacks, int numLayers) {
        return arma_conv(inChannels, outChannels, numStacks, numLayers);
    }

    public static ARMAConv arma_conv(String name, long inChannels, long outChannels, int numStacks, int numLayers, boolean normalize, boolean addSelfLoops, double dropout) {
        return register(name, new ARMAConv(inChannels, outChannels, numStacks, numLayers, normalize, addSelfLoops, dropout));
    }

    public static ARMAConv ARMAConv(String name, long inChannels, long outChannels, int numStacks, int numLayers, boolean normalize, boolean addSelfLoops, double dropout) {
        return arma_conv(name, inChannels, outChannels, numStacks, numLayers, normalize, addSelfLoops, dropout);
    }

    public static ARMAConv arma_conv(long inChannels, long outChannels, int numStacks, int numLayers, boolean normalize, boolean addSelfLoops, double dropout) {
        return create(new ARMAConv(inChannels, outChannels, numStacks, numLayers, normalize, addSelfLoops, dropout));
    }

    public static ARMAConv ARMAConv(long inChannels, long outChannels, int numStacks, int numLayers, boolean normalize, boolean addSelfLoops, double dropout) {
        return arma_conv(inChannels, outChannels, numStacks, numLayers, normalize, addSelfLoops, dropout);
    }

    // ---- AntiSymmetricConv ----

    public static AntiSymmetricConv anti_symmetric_conv(String name, int inChannels, MessagePassing phi, int numIters, float epsilon, float gamma, boolean hasBias) {
        return register(name, new AntiSymmetricConv(inChannels, phi, numIters, epsilon, gamma, hasBias));
    }

    public static AntiSymmetricConv AntiSymmetricConv(String name, int inChannels, MessagePassing phi, int numIters, float epsilon, float gamma, boolean hasBias) {
        return anti_symmetric_conv(name, inChannels, phi, numIters, epsilon, gamma, hasBias);
    }

    public static AntiSymmetricConv anti_symmetric_conv(int inChannels, MessagePassing phi, int numIters, float epsilon, float gamma, boolean hasBias) {
        return create(new AntiSymmetricConv(inChannels, phi, numIters, epsilon, gamma, hasBias));
    }

    public static AntiSymmetricConv AntiSymmetricConv(int inChannels, MessagePassing phi, int numIters, float epsilon, float gamma, boolean hasBias) {
        return anti_symmetric_conv(inChannels, phi, numIters, epsilon, gamma, hasBias);
    }

    // ---- CGConv ----

    public static CGConv cg_conv(String name, long channels) {
        return register(name, new CGConv(channels));
    }

    public static CGConv CGConv(String name, long channels) {
        return cg_conv(name, channels);
    }

    public static CGConv cg_conv(long channels) {
        return create(new CGConv(channels));
    }

    public static CGConv CGConv(long channels) {
        return cg_conv(channels);
    }

    public static CGConv cg_conv(String name, long channels, int edgeDim, String aggr, boolean batchNorm, boolean hasBias) {
        return register(name, new CGConv(channels, edgeDim, aggr, batchNorm, hasBias));
    }

    public static CGConv CGConv(String name, long channels, int edgeDim, String aggr, boolean batchNorm, boolean hasBias) {
        return cg_conv(name, channels, edgeDim, aggr, batchNorm, hasBias);
    }

    public static CGConv cg_conv(long channels, int edgeDim, String aggr, boolean batchNorm, boolean hasBias) {
        return create(new CGConv(channels, edgeDim, aggr, batchNorm, hasBias));
    }

    public static CGConv CGConv(long channels, int edgeDim, String aggr, boolean batchNorm, boolean hasBias) {
        return cg_conv(channels, edgeDim, aggr, batchNorm, hasBias);
    }

    // ---- ChebConv ----

    public static ChebConv cheb_conv(String name, long inChannels, long outChannels, int K, String normalization, boolean hasBias) {
        return register(name, new ChebConv(inChannels, outChannels, K, normalization, hasBias));
    }

    public static ChebConv ChebConv(String name, long inChannels, long outChannels, int K, String normalization, boolean hasBias) {
        return cheb_conv(name, inChannels, outChannels, K, normalization, hasBias);
    }

    public static ChebConv cheb_conv(long inChannels, long outChannels, int K, String normalization, boolean hasBias) {
        return create(new ChebConv(inChannels, outChannels, K, normalization, hasBias));
    }

    public static ChebConv ChebConv(long inChannels, long outChannels, int K, String normalization, boolean hasBias) {
        return cheb_conv(inChannels, outChannels, K, normalization, hasBias);
    }

    // ---- ClusterGCNConv ----

    public static ClusterGCNConv cluster_gcn_conv(String name, long inChannels, long outChannels) {
        return register(name, new ClusterGCNConv(inChannels, outChannels));
    }

    public static ClusterGCNConv ClusterGCNConv(String name, long inChannels, long outChannels) {
        return cluster_gcn_conv(name, inChannels, outChannels);
    }

    public static ClusterGCNConv cluster_gcn_conv(long inChannels, long outChannels) {
        return create(new ClusterGCNConv(inChannels, outChannels));
    }

    public static ClusterGCNConv ClusterGCNConv(long inChannels, long outChannels) {
        return cluster_gcn_conv(inChannels, outChannels);
    }

    public static ClusterGCNConv cluster_gcn_conv(String name, long inChannels, long outChannels, float diagLambda, boolean addSelfLoops, boolean hasBias) {
        return register(name, new ClusterGCNConv(inChannels, outChannels, diagLambda, addSelfLoops, hasBias));
    }

    public static ClusterGCNConv ClusterGCNConv(String name, long inChannels, long outChannels, float diagLambda, boolean addSelfLoops, boolean hasBias) {
        return cluster_gcn_conv(name, inChannels, outChannels, diagLambda, addSelfLoops, hasBias);
    }

    public static ClusterGCNConv cluster_gcn_conv(long inChannels, long outChannels, float diagLambda, boolean addSelfLoops, boolean hasBias) {
        return create(new ClusterGCNConv(inChannels, outChannels, diagLambda, addSelfLoops, hasBias));
    }

    public static ClusterGCNConv ClusterGCNConv(long inChannels, long outChannels, float diagLambda, boolean addSelfLoops, boolean hasBias) {
        return cluster_gcn_conv(inChannels, outChannels, diagLambda, addSelfLoops, hasBias);
    }

    // ---- CuGraphGATConv ----

    public static CuGraphGATConv cugraph_gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean hasBias) {
        return register(name, new CuGraphGATConv(inChannels, outChannels, heads, concat, negativeSlope, hasBias));
    }

    public static CuGraphGATConv CuGraphGATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean hasBias) {
        return cugraph_gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope, hasBias);
    }

    public static CuGraphGATConv cugraph_gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean hasBias) {
        return create(new CuGraphGATConv(inChannels, outChannels, heads, concat, negativeSlope, hasBias));
    }

    public static CuGraphGATConv CuGraphGATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean hasBias) {
        return cugraph_gat_conv(inChannels, outChannels, heads, concat, negativeSlope, hasBias);
    }

    // ---- CuGraphRGCNConv ----

    public static CuGraphRGCNConv cugraph_rgcn_conv(String name, long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias, String aggr) {
        return register(name, new CuGraphRGCNConv(inChannels, outChannels, numRelations, rootWeight, hasBias, aggr));
    }

    public static CuGraphRGCNConv CuGraphRGCNConv(String name, long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias, String aggr) {
        return cugraph_rgcn_conv(name, inChannels, outChannels, numRelations, rootWeight, hasBias, aggr);
    }

    public static CuGraphRGCNConv cugraph_rgcn_conv(long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias, String aggr) {
        return create(new CuGraphRGCNConv(inChannels, outChannels, numRelations, rootWeight, hasBias, aggr));
    }

    public static CuGraphRGCNConv CuGraphRGCNConv(long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias, String aggr) {
        return cugraph_rgcn_conv(inChannels, outChannels, numRelations, rootWeight, hasBias, aggr);
    }

    // ---- CuGraphSAGEConv ----

    public static CuGraphSAGEConv cugraph_sage_conv(String name, long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean hasBias) {
        return register(name, new CuGraphSAGEConv(inChannels, outChannels, aggr, normalize, rootWeight, hasBias));
    }

    public static CuGraphSAGEConv CuGraphSAGEConv(String name, long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean hasBias) {
        return cugraph_sage_conv(name, inChannels, outChannels, aggr, normalize, rootWeight, hasBias);
    }

    public static CuGraphSAGEConv cugraph_sage_conv(long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean hasBias) {
        return create(new CuGraphSAGEConv(inChannels, outChannels, aggr, normalize, rootWeight, hasBias));
    }

    public static CuGraphSAGEConv CuGraphSAGEConv(long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean hasBias) {
        return cugraph_sage_conv(inChannels, outChannels, aggr, normalize, rootWeight, hasBias);
    }

    // ---- DNAConv ----

    public static DNAConv dna_conv(String name, long channels, int heads, int groups, boolean hasBias) {
        return register(name, new DNAConv(channels, heads, groups, hasBias));
    }

    public static DNAConv DNAConv(String name, long channels, int heads, int groups, boolean hasBias) {
        return dna_conv(name, channels, heads, groups, hasBias);
    }

    public static DNAConv dna_conv(long channels, int heads, int groups, boolean hasBias) {
        return create(new DNAConv(channels, heads, groups, hasBias));
    }

    public static DNAConv DNAConv(long channels, int heads, int groups, boolean hasBias) {
        return dna_conv(channels, heads, groups, hasBias);
    }

    // ---- DenseGATConv ----

    public static DenseGATConv dense_gat_conv(String name, long inChannels, long outChannels, long heads) {
        return register(name, new DenseGATConv(inChannels, outChannels, heads));
    }

    public static DenseGATConv DenseGATConv(String name, long inChannels, long outChannels, long heads) {
        return dense_gat_conv(name, inChannels, outChannels, heads);
    }

    public static DenseGATConv dense_gat_conv(long inChannels, long outChannels, long heads) {
        return create(new DenseGATConv(inChannels, outChannels, heads));
    }

    public static DenseGATConv DenseGATConv(long inChannels, long outChannels, long heads) {
        return dense_gat_conv(inChannels, outChannels, heads);
    }

    public static DenseGATConv dense_gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return register(name, new DenseGATConv(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static DenseGATConv DenseGATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return dense_gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope);
    }

    public static DenseGATConv dense_gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return create(new DenseGATConv(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static DenseGATConv DenseGATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return dense_gat_conv(inChannels, outChannels, heads, concat, negativeSlope);
    }

    // ---- DenseGCNConv ----

    public static DenseGCNConv dense_gcn_conv(String name, long inChannels, long outChannels) {
        return register(name, new DenseGCNConv(inChannels, outChannels));
    }

    public static DenseGCNConv DenseGCNConv(String name, long inChannels, long outChannels) {
        return dense_gcn_conv(name, inChannels, outChannels);
    }

    public static DenseGCNConv dense_gcn_conv(long inChannels, long outChannels) {
        return create(new DenseGCNConv(inChannels, outChannels));
    }

    public static DenseGCNConv DenseGCNConv(long inChannels, long outChannels) {
        return dense_gcn_conv(inChannels, outChannels);
    }

    public static DenseGCNConv dense_gcn_conv(String name, long inChannels, long outChannels, boolean improved) {
        return register(name, new DenseGCNConv(inChannels, outChannels, improved));
    }

    public static DenseGCNConv DenseGCNConv(String name, long inChannels, long outChannels, boolean improved) {
        return dense_gcn_conv(name, inChannels, outChannels, improved);
    }

    public static DenseGCNConv dense_gcn_conv(long inChannels, long outChannels, boolean improved) {
        return create(new DenseGCNConv(inChannels, outChannels, improved));
    }

    public static DenseGCNConv DenseGCNConv(long inChannels, long outChannels, boolean improved) {
        return dense_gcn_conv(inChannels, outChannels, improved);
    }

    // ---- DenseGINConv ----

    public static DenseGINConv dense_gin_conv(String name, Module mlp) {
        return register(name, new DenseGINConv(mlp));
    }

    public static DenseGINConv DenseGINConv(String name, Module mlp) {
        return dense_gin_conv(name, mlp);
    }

    public static DenseGINConv dense_gin_conv(Module mlp) {
        return create(new DenseGINConv(mlp));
    }

    public static DenseGINConv DenseGINConv(Module mlp) {
        return dense_gin_conv(mlp);
    }

    public static DenseGINConv dense_gin_conv(String name, Module mlp, boolean trainEps) {
        return register(name, new DenseGINConv(mlp, trainEps));
    }

    public static DenseGINConv DenseGINConv(String name, Module mlp, boolean trainEps) {
        return dense_gin_conv(name, mlp, trainEps);
    }

    public static DenseGINConv dense_gin_conv(Module mlp, boolean trainEps) {
        return create(new DenseGINConv(mlp, trainEps));
    }

    public static DenseGINConv DenseGINConv(Module mlp, boolean trainEps) {
        return dense_gin_conv(mlp, trainEps);
    }

    public static DenseGINConv dense_gin_conv(String name, Module mlp, double eps, boolean trainEps) {
        return register(name, new DenseGINConv(mlp, eps, trainEps));
    }

    public static DenseGINConv DenseGINConv(String name, Module mlp, double eps, boolean trainEps) {
        return dense_gin_conv(name, mlp, eps, trainEps);
    }

    public static DenseGINConv dense_gin_conv(Module mlp, double eps, boolean trainEps) {
        return create(new DenseGINConv(mlp, eps, trainEps));
    }

    public static DenseGINConv DenseGINConv(Module mlp, double eps, boolean trainEps) {
        return dense_gin_conv(mlp, eps, trainEps);
    }

    public static DenseGINConv dense_gin_conv(String name, SequentialImpl mlp, boolean trainEps) {
        return register(name, new DenseGINConv(mlp, trainEps));
    }

    public static DenseGINConv DenseGINConv(String name, SequentialImpl mlp, boolean trainEps) {
        return dense_gin_conv(name, mlp, trainEps);
    }

    public static DenseGINConv dense_gin_conv(SequentialImpl mlp, boolean trainEps) {
        return create(new DenseGINConv(mlp, trainEps));
    }

    public static DenseGINConv DenseGINConv(SequentialImpl mlp, boolean trainEps) {
        return dense_gin_conv(mlp, trainEps);
    }

    public static DenseGINConv dense_gin_conv(String name, SequentialImpl mlp, double eps, boolean trainEps) {
        return register(name, new DenseGINConv(mlp, eps, trainEps));
    }

    public static DenseGINConv DenseGINConv(String name, SequentialImpl mlp, double eps, boolean trainEps) {
        return dense_gin_conv(name, mlp, eps, trainEps);
    }

    public static DenseGINConv dense_gin_conv(SequentialImpl mlp, double eps, boolean trainEps) {
        return create(new DenseGINConv(mlp, eps, trainEps));
    }

    public static DenseGINConv DenseGINConv(SequentialImpl mlp, double eps, boolean trainEps) {
        return dense_gin_conv(mlp, eps, trainEps);
    }

    // ---- DenseGraphConv ----

    public static DenseGraphConv dense_graph_conv(String name, long inChannels, long outChannels) {
        return register(name, new DenseGraphConv(inChannels, outChannels));
    }

    public static DenseGraphConv DenseGraphConv(String name, long inChannels, long outChannels) {
        return dense_graph_conv(name, inChannels, outChannels);
    }

    public static DenseGraphConv dense_graph_conv(long inChannels, long outChannels) {
        return create(new DenseGraphConv(inChannels, outChannels));
    }

    public static DenseGraphConv DenseGraphConv(long inChannels, long outChannels) {
        return dense_graph_conv(inChannels, outChannels);
    }

    // ---- DenseSAGEConv ----

    public static DenseSAGEConv dense_sage_conv(String name, long inChannels, long outChannels) {
        return register(name, new DenseSAGEConv(inChannels, outChannels));
    }

    public static DenseSAGEConv DenseSAGEConv(String name, long inChannels, long outChannels) {
        return dense_sage_conv(name, inChannels, outChannels);
    }

    public static DenseSAGEConv dense_sage_conv(long inChannels, long outChannels) {
        return create(new DenseSAGEConv(inChannels, outChannels));
    }

    public static DenseSAGEConv DenseSAGEConv(long inChannels, long outChannels) {
        return dense_sage_conv(inChannels, outChannels);
    }

    public static DenseSAGEConv dense_sage_conv(String name, long inChannels, long outChannels, boolean normalize) {
        return register(name, new DenseSAGEConv(inChannels, outChannels, normalize));
    }

    public static DenseSAGEConv DenseSAGEConv(String name, long inChannels, long outChannels, boolean normalize) {
        return dense_sage_conv(name, inChannels, outChannels, normalize);
    }

    public static DenseSAGEConv dense_sage_conv(long inChannels, long outChannels, boolean normalize) {
        return create(new DenseSAGEConv(inChannels, outChannels, normalize));
    }

    public static DenseSAGEConv DenseSAGEConv(long inChannels, long outChannels, boolean normalize) {
        return dense_sage_conv(inChannels, outChannels, normalize);
    }

    // ---- DirGNNConv ----

    public static DirGNNConv dir_gnn_conv(String name, MessagePassing conv, float alpha, boolean rootWeight, long inChannels, long outChannels) {
        return register(name, new DirGNNConv(conv, alpha, rootWeight, inChannels, outChannels));
    }

    public static DirGNNConv DirGNNConv(String name, MessagePassing conv, float alpha, boolean rootWeight, long inChannels, long outChannels) {
        return dir_gnn_conv(name, conv, alpha, rootWeight, inChannels, outChannels);
    }

    public static DirGNNConv dir_gnn_conv(MessagePassing conv, float alpha, boolean rootWeight, long inChannels, long outChannels) {
        return create(new DirGNNConv(conv, alpha, rootWeight, inChannels, outChannels));
    }

    public static DirGNNConv DirGNNConv(MessagePassing conv, float alpha, boolean rootWeight, long inChannels, long outChannels) {
        return dir_gnn_conv(conv, alpha, rootWeight, inChannels, outChannels);
    }

    // ---- DynamicEdgeConv ----

    public static DynamicEdgeConv dynamic_edge_conv(String name, Module nn, int k, String aggr) {
        return register(name, new DynamicEdgeConv(nn, k, aggr));
    }

    public static DynamicEdgeConv DynamicEdgeConv(String name, Module nn, int k, String aggr) {
        return dynamic_edge_conv(name, nn, k, aggr);
    }

    public static DynamicEdgeConv dynamic_edge_conv(Module nn, int k, String aggr) {
        return create(new DynamicEdgeConv(nn, k, aggr));
    }

    public static DynamicEdgeConv DynamicEdgeConv(Module nn, int k, String aggr) {
        return dynamic_edge_conv(nn, k, aggr);
    }

    // ---- EGConv ----

    public static EGConv eg_conv(String name, long inChannels, long outChannels, List<String> aggregators, int numHeads, int numBases, boolean hasBias) {
        return register(name, new EGConv(inChannels, outChannels, aggregators, numHeads, numBases, hasBias));
    }

    public static EGConv EGConv(String name, long inChannels, long outChannels, List<String> aggregators, int numHeads, int numBases, boolean hasBias) {
        return eg_conv(name, inChannels, outChannels, aggregators, numHeads, numBases, hasBias);
    }

    public static EGConv eg_conv(long inChannels, long outChannels, List<String> aggregators, int numHeads, int numBases, boolean hasBias) {
        return create(new EGConv(inChannels, outChannels, aggregators, numHeads, numBases, hasBias));
    }

    public static EGConv EGConv(long inChannels, long outChannels, List<String> aggregators, int numHeads, int numBases, boolean hasBias) {
        return eg_conv(inChannels, outChannels, aggregators, numHeads, numBases, hasBias);
    }

    // ---- EdgeConv ----

    public static EdgeConv edge_conv(String name, long inChannels, long outChannels) {
        return register(name, new EdgeConv(inChannels, outChannels));
    }

    public static EdgeConv EdgeConv(String name, long inChannels, long outChannels) {
        return edge_conv(name, inChannels, outChannels);
    }

    public static EdgeConv edge_conv(long inChannels, long outChannels) {
        return create(new EdgeConv(inChannels, outChannels));
    }

    public static EdgeConv EdgeConv(long inChannels, long outChannels) {
        return edge_conv(inChannels, outChannels);
    }

    public static EdgeConv edge_conv(String name, long inChannels, long outChannels, String aggr) {
        return register(name, new EdgeConv(inChannels, outChannels, aggr));
    }

    public static EdgeConv EdgeConv(String name, long inChannels, long outChannels, String aggr) {
        return edge_conv(name, inChannels, outChannels, aggr);
    }

    public static EdgeConv edge_conv(long inChannels, long outChannels, String aggr) {
        return create(new EdgeConv(inChannels, outChannels, aggr));
    }

    public static EdgeConv EdgeConv(long inChannels, long outChannels, String aggr) {
        return edge_conv(inChannels, outChannels, aggr);
    }

    public static EdgeConv edge_conv(String name, long inChannels, long outChannels, Module nn, String aggr) {
        return register(name, new EdgeConv(inChannels, outChannels, nn, aggr));
    }

    public static EdgeConv EdgeConv(String name, long inChannels, long outChannels, Module nn, String aggr) {
        return edge_conv(name, inChannels, outChannels, nn, aggr);
    }

    public static EdgeConv edge_conv(long inChannels, long outChannels, Module nn, String aggr) {
        return create(new EdgeConv(inChannels, outChannels, nn, aggr));
    }

    public static EdgeConv EdgeConv(long inChannels, long outChannels, Module nn, String aggr) {
        return edge_conv(inChannels, outChannels, nn, aggr);
    }

    // ---- FAConv ----

    public static FAConv fa_conv(String name, long channels, float eps, float dropout, boolean normalize) {
        return register(name, new FAConv(channels, eps, dropout, normalize));
    }

    public static FAConv FAConv(String name, long channels, float eps, float dropout, boolean normalize) {
        return fa_conv(name, channels, eps, dropout, normalize);
    }

    public static FAConv fa_conv(long channels, float eps, float dropout, boolean normalize) {
        return create(new FAConv(channels, eps, dropout, normalize));
    }

    public static FAConv FAConv(long channels, float eps, float dropout, boolean normalize) {
        return fa_conv(channels, eps, dropout, normalize);
    }

    // ---- FastRGCNConv ----

    public static FastRGCNConv fast_rgcn_conv(String name, long inChannels, long outChannels, long numRelations, boolean rootWeight, boolean hasBias) {
        return register(name, new FastRGCNConv(inChannels, outChannels, numRelations, rootWeight, hasBias));
    }

    public static FastRGCNConv FastRGCNConv(String name, long inChannels, long outChannels, long numRelations, boolean rootWeight, boolean hasBias) {
        return fast_rgcn_conv(name, inChannels, outChannels, numRelations, rootWeight, hasBias);
    }

    public static FastRGCNConv fast_rgcn_conv(long inChannels, long outChannels, long numRelations, boolean rootWeight, boolean hasBias) {
        return create(new FastRGCNConv(inChannels, outChannels, numRelations, rootWeight, hasBias));
    }

    public static FastRGCNConv FastRGCNConv(long inChannels, long outChannels, long numRelations, boolean rootWeight, boolean hasBias) {
        return fast_rgcn_conv(inChannels, outChannels, numRelations, rootWeight, hasBias);
    }

    // ---- FeaStConv ----

    public static FeaStConv fea_st_conv(String name, long inChannels, long outChannels, int heads) {
        return register(name, new FeaStConv(inChannels, outChannels, heads));
    }

    public static FeaStConv FeaStConv(String name, long inChannels, long outChannels, int heads) {
        return fea_st_conv(name, inChannels, outChannels, heads);
    }

    public static FeaStConv fea_st_conv(long inChannels, long outChannels, int heads) {
        return create(new FeaStConv(inChannels, outChannels, heads));
    }

    public static FeaStConv FeaStConv(long inChannels, long outChannels, int heads) {
        return fea_st_conv(inChannels, outChannels, heads);
    }

    public static FeaStConv fea_st_conv(String name, long inChannels, long outChannels, int heads, boolean hasBias) {
        return register(name, new FeaStConv(inChannels, outChannels, heads, hasBias));
    }

    public static FeaStConv FeaStConv(String name, long inChannels, long outChannels, int heads, boolean hasBias) {
        return fea_st_conv(name, inChannels, outChannels, heads, hasBias);
    }

    public static FeaStConv fea_st_conv(long inChannels, long outChannels, int heads, boolean hasBias) {
        return create(new FeaStConv(inChannels, outChannels, heads, hasBias));
    }

    public static FeaStConv FeaStConv(long inChannels, long outChannels, int heads, boolean hasBias) {
        return fea_st_conv(inChannels, outChannels, heads, hasBias);
    }

    // ---- FiLMConv ----

    public static FiLMConv film_conv(String name, long inChannels, long outChannels, int numRelations) {
        return register(name, new FiLMConv(inChannels, outChannels, numRelations));
    }

    public static FiLMConv FiLMConv(String name, long inChannels, long outChannels, int numRelations) {
        return film_conv(name, inChannels, outChannels, numRelations);
    }

    public static FiLMConv film_conv(long inChannels, long outChannels, int numRelations) {
        return create(new FiLMConv(inChannels, outChannels, numRelations));
    }

    public static FiLMConv FiLMConv(long inChannels, long outChannels, int numRelations) {
        return film_conv(inChannels, outChannels, numRelations);
    }

    public static FiLMConv film_conv(String name, long inChannels, long outChannels, int numRelations, boolean useRelu) {
        return register(name, new FiLMConv(inChannels, outChannels, numRelations, useRelu));
    }

    public static FiLMConv FiLMConv(String name, long inChannels, long outChannels, int numRelations, boolean useRelu) {
        return film_conv(name, inChannels, outChannels, numRelations, useRelu);
    }

    public static FiLMConv film_conv(long inChannels, long outChannels, int numRelations, boolean useRelu) {
        return create(new FiLMConv(inChannels, outChannels, numRelations, useRelu));
    }

    public static FiLMConv FiLMConv(long inChannels, long outChannels, int numRelations, boolean useRelu) {
        return film_conv(inChannels, outChannels, numRelations, useRelu);
    }

    public static FiLMConv film_conv(String name, long inChannels, long outChannels, int numRelations, Module act) {
        return register(name, new FiLMConv(inChannels, outChannels, numRelations, act));
    }

    public static FiLMConv FiLMConv(String name, long inChannels, long outChannels, int numRelations, Module act) {
        return film_conv(name, inChannels, outChannels, numRelations, act);
    }

    public static FiLMConv film_conv(long inChannels, long outChannels, int numRelations, Module act) {
        return create(new FiLMConv(inChannels, outChannels, numRelations, act));
    }

    public static FiLMConv FiLMConv(long inChannels, long outChannels, int numRelations, Module act) {
        return film_conv(inChannels, outChannels, numRelations, act);
    }

    // ---- FusedGATConv ----

    public static FusedGATConv fused_gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return register(name, new FusedGATConv(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static FusedGATConv FusedGATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return fused_gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope);
    }

    public static FusedGATConv fused_gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return create(new FusedGATConv(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static FusedGATConv FusedGATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return fused_gat_conv(inChannels, outChannels, heads, concat, negativeSlope);
    }

    // ---- GATConv ----

    public static GATConv gat_conv(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
        return register(name, new GATConv(inChannels, outChannels, heads, negativeSlope));
    }

    public static GATConv GATConv(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
        return gat_conv(name, inChannels, outChannels, heads, negativeSlope);
    }

    public static GATConv gat_conv(long inChannels, long outChannels, long heads, double negativeSlope) {
        return create(new GATConv(inChannels, outChannels, heads, negativeSlope));
    }

    public static GATConv GATConv(long inChannels, long outChannels, long heads, double negativeSlope) {
        return gat_conv(inChannels, outChannels, heads, negativeSlope);
    }

    public static GATConv gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return register(name, new GATConv(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static GATConv GATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope);
    }

    public static GATConv gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return create(new GATConv(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static GATConv GATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return gat_conv(inChannels, outChannels, heads, concat, negativeSlope);
    }

    public static GATConv gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean addSelfLoops) {
        return register(name, new GATConv(inChannels, outChannels, heads, concat, negativeSlope, addSelfLoops));
    }

    public static GATConv GATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean addSelfLoops) {
        return gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope, addSelfLoops);
    }

    public static GATConv gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean addSelfLoops) {
        return create(new GATConv(inChannels, outChannels, heads, concat, negativeSlope, addSelfLoops));
    }

    public static GATConv GATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean addSelfLoops) {
        return gat_conv(inChannels, outChannels, heads, concat, negativeSlope, addSelfLoops);
    }

    // ---- GATConvFinal ----

    public static GATConvFinal gat_conv_final(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
        return register(name, new GATConvFinal(inChannels, outChannels, heads, negativeSlope));
    }

    public static GATConvFinal GATConvFinal(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
        return gat_conv_final(name, inChannels, outChannels, heads, negativeSlope);
    }

    public static GATConvFinal gat_conv_final(long inChannels, long outChannels, long heads, double negativeSlope) {
        return create(new GATConvFinal(inChannels, outChannels, heads, negativeSlope));
    }

    public static GATConvFinal GATConvFinal(long inChannels, long outChannels, long heads, double negativeSlope) {
        return gat_conv_final(inChannels, outChannels, heads, negativeSlope);
    }

    public static GATConvFinal gat_conv_final(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return register(name, new GATConvFinal(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static GATConvFinal GATConvFinal(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return gat_conv_final(name, inChannels, outChannels, heads, concat, negativeSlope);
    }

    public static GATConvFinal gat_conv_final(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return create(new GATConvFinal(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static GATConvFinal GATConvFinal(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return gat_conv_final(inChannels, outChannels, heads, concat, negativeSlope);
    }

    // ---- GATConvV2 ----

    public static GATConvV2 gat_conv_v2(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
        return register(name, new GATConvV2(inChannels, outChannels, heads, negativeSlope));
    }

    public static GATConvV2 GATConvV2(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
        return gat_conv_v2(name, inChannels, outChannels, heads, negativeSlope);
    }

    public static GATConvV2 gat_conv_v2(long inChannels, long outChannels, long heads, double negativeSlope) {
        return create(new GATConvV2(inChannels, outChannels, heads, negativeSlope));
    }

    public static GATConvV2 GATConvV2(long inChannels, long outChannels, long heads, double negativeSlope) {
        return gat_conv_v2(inChannels, outChannels, heads, negativeSlope);
    }

    public static GATConvV2 gat_conv_v2(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return register(name, new GATConvV2(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static GATConvV2 GATConvV2(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return gat_conv_v2(name, inChannels, outChannels, heads, concat, negativeSlope);
    }

    public static GATConvV2 gat_conv_v2(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return create(new GATConvV2(inChannels, outChannels, heads, concat, negativeSlope));
    }

    public static GATConvV2 GATConvV2(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
        return gat_conv_v2(inChannels, outChannels, heads, concat, negativeSlope);
    }

    // ---- GATv2Conv ----

    public static GATv2Conv gatv2_conv(String name, long inChannels, long outChannels, long heads) {
        return register(name, new GATv2Conv(inChannels, outChannels, heads));
    }

    public static GATv2Conv GATv2Conv(String name, long inChannels, long outChannels, long heads) {
        return gatv2_conv(name, inChannels, outChannels, heads);
    }

    public static GATv2Conv gatv2_conv(long inChannels, long outChannels, long heads) {
        return create(new GATv2Conv(inChannels, outChannels, heads));
    }

    public static GATv2Conv GATv2Conv(long inChannels, long outChannels, long heads) {
        return gatv2_conv(inChannels, outChannels, heads);
    }

    public static GATv2Conv gatv2_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias) {
        return register(name, new GATv2Conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias));
    }

    public static GATv2Conv GATv2Conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias) {
        return gatv2_conv(name, inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias);
    }

    public static GATv2Conv gatv2_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias) {
        return create(new GATv2Conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias));
    }

    public static GATv2Conv GATv2Conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias) {
        return gatv2_conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias);
    }

    public static GATv2Conv gatv2_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias, boolean addSelfLoops) {
        return register(name, new GATv2Conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias, addSelfLoops));
    }

    public static GATv2Conv GATv2Conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias, boolean addSelfLoops) {
        return gatv2_conv(name, inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias, addSelfLoops);
    }

    public static GATv2Conv gatv2_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias, boolean addSelfLoops) {
        return create(new GATv2Conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias, addSelfLoops));
    }

    public static GATv2Conv GATv2Conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias, boolean addSelfLoops) {
        return gatv2_conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias, addSelfLoops);
    }

    // ---- GCN2Conv ----

    public static GCN2Conv gcn2_conv(String name, long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize) {
        return register(name, new GCN2Conv(channels, alpha, theta, layer, sharedWeights, normalize));
    }

    public static GCN2Conv GCN2Conv(String name, long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize) {
        return gcn2_conv(name, channels, alpha, theta, layer, sharedWeights, normalize);
    }

    public static GCN2Conv gcn2_conv(long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize) {
        return create(new GCN2Conv(channels, alpha, theta, layer, sharedWeights, normalize));
    }

    public static GCN2Conv GCN2Conv(long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize) {
        return gcn2_conv(channels, alpha, theta, layer, sharedWeights, normalize);
    }

    public static GCN2Conv gcn2_conv(String name, long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize, boolean addSelfLoops) {
        return register(name, new GCN2Conv(channels, alpha, theta, layer, sharedWeights, normalize, addSelfLoops));
    }

    public static GCN2Conv GCN2Conv(String name, long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize, boolean addSelfLoops) {
        return gcn2_conv(name, channels, alpha, theta, layer, sharedWeights, normalize, addSelfLoops);
    }

    public static GCN2Conv gcn2_conv(long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize, boolean addSelfLoops) {
        return create(new GCN2Conv(channels, alpha, theta, layer, sharedWeights, normalize, addSelfLoops));
    }

    public static GCN2Conv GCN2Conv(long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize, boolean addSelfLoops) {
        return gcn2_conv(channels, alpha, theta, layer, sharedWeights, normalize, addSelfLoops);
    }

    // ---- GCNConv ----

    public static GCNConv gcn_conv(String name, long inChannels, long outChannels) {
        return register(name, new GCNConv(inChannels, outChannels));
    }

    public static GCNConv GCNConv(String name, long inChannels, long outChannels) {
        return gcn_conv(name, inChannels, outChannels);
    }

    public static GCNConv gcn_conv(long inChannels, long outChannels) {
        return create(new GCNConv(inChannels, outChannels));
    }

    public static GCNConv GCNConv(long inChannels, long outChannels) {
        return gcn_conv(inChannels, outChannels);
    }

    public static GCNConv gcn_conv(String name, long inChannels, long outChannels, boolean addSelfLoops, boolean normalize) {
        return register(name, new GCNConv(inChannels, outChannels, addSelfLoops, normalize));
    }

    public static GCNConv GCNConv(String name, long inChannels, long outChannels, boolean addSelfLoops, boolean normalize) {
        return gcn_conv(name, inChannels, outChannels, addSelfLoops, normalize);
    }

    public static GCNConv gcn_conv(long inChannels, long outChannels, boolean addSelfLoops, boolean normalize) {
        return create(new GCNConv(inChannels, outChannels, addSelfLoops, normalize));
    }

    public static GCNConv GCNConv(long inChannels, long outChannels, boolean addSelfLoops, boolean normalize) {
        return gcn_conv(inChannels, outChannels, addSelfLoops, normalize);
    }

    // ---- GCNConvV2 ----

    public static GCNConvV2 gcn_conv_v2(String name, long inChannels, long outChannels) {
        return register(name, new GCNConvV2(inChannels, outChannels));
    }

    public static GCNConvV2 GCNConvV2(String name, long inChannels, long outChannels) {
        return gcn_conv_v2(name, inChannels, outChannels);
    }

    public static GCNConvV2 gcn_conv_v2(long inChannels, long outChannels) {
        return create(new GCNConvV2(inChannels, outChannels));
    }

    public static GCNConvV2 GCNConvV2(long inChannels, long outChannels) {
        return gcn_conv_v2(inChannels, outChannels);
    }

    // ---- GCNConvV3 ----

    public static GCNConvV3 gcn_conv_v3(String name, long inChannels, long outChannels) {
        return register(name, new GCNConvV3(inChannels, outChannels));
    }

    public static GCNConvV3 GCNConvV3(String name, long inChannels, long outChannels) {
        return gcn_conv_v3(name, inChannels, outChannels);
    }

    public static GCNConvV3 gcn_conv_v3(long inChannels, long outChannels) {
        return create(new GCNConvV3(inChannels, outChannels));
    }

    public static GCNConvV3 GCNConvV3(long inChannels, long outChannels) {
        return gcn_conv_v3(inChannels, outChannels);
    }

    // ---- GENConv ----

    public static GENConv gen_conv(String name, long inChannels, long outChannels) {
        return register(name, new GENConv(inChannels, outChannels));
    }

    public static GENConv GENConv(String name, long inChannels, long outChannels) {
        return gen_conv(name, inChannels, outChannels);
    }

    public static GENConv gen_conv(long inChannels, long outChannels) {
        return create(new GENConv(inChannels, outChannels));
    }

    public static GENConv GENConv(long inChannels, long outChannels) {
        return gen_conv(inChannels, outChannels);
    }

    public static GENConv gen_conv(String name, long inChannels, long outChannels, String aggr, float tVal, boolean learnT, float pVal, boolean learnP, Integer edgeDim, float eps, boolean hasBias) {
        return register(name, new GENConv(inChannels, outChannels, aggr, tVal, learnT, pVal, learnP, edgeDim, eps, hasBias));
    }

    public static GENConv GENConv(String name, long inChannels, long outChannels, String aggr, float tVal, boolean learnT, float pVal, boolean learnP, Integer edgeDim, float eps, boolean hasBias) {
        return gen_conv(name, inChannels, outChannels, aggr, tVal, learnT, pVal, learnP, edgeDim, eps, hasBias);
    }

    public static GENConv gen_conv(long inChannels, long outChannels, String aggr, float tVal, boolean learnT, float pVal, boolean learnP, Integer edgeDim, float eps, boolean hasBias) {
        return create(new GENConv(inChannels, outChannels, aggr, tVal, learnT, pVal, learnP, edgeDim, eps, hasBias));
    }

    public static GENConv GENConv(long inChannels, long outChannels, String aggr, float tVal, boolean learnT, float pVal, boolean learnP, Integer edgeDim, float eps, boolean hasBias) {
        return gen_conv(inChannels, outChannels, aggr, tVal, learnT, pVal, learnP, edgeDim, eps, hasBias);
    }

    // ---- GINConv ----

    public static GINConv gin_conv(String name, Module mlp) {
        return register(name, new GINConv(mlp));
    }

    public static GINConv GINConv(String name, Module mlp) {
        return gin_conv(name, mlp);
    }

    public static GINConv gin_conv(Module mlp) {
        return create(new GINConv(mlp));
    }

    public static GINConv GINConv(Module mlp) {
        return gin_conv(mlp);
    }

    public static GINConv gin_conv(String name, Module mlp, boolean trainEps) {
        return register(name, new GINConv(mlp, trainEps));
    }

    public static GINConv GINConv(String name, Module mlp, boolean trainEps) {
        return gin_conv(name, mlp, trainEps);
    }

    public static GINConv gin_conv(Module mlp, boolean trainEps) {
        return create(new GINConv(mlp, trainEps));
    }

    public static GINConv GINConv(Module mlp, boolean trainEps) {
        return gin_conv(mlp, trainEps);
    }

    // ---- GINEConv ----

    public static GINEConv gine_conv(String name, SequentialImpl nn, double epsValue, boolean trainEps, Integer edgeDim, Integer nodeDim) {
        return register(name, new GINEConv(nn, epsValue, trainEps, edgeDim, nodeDim));
    }

    public static GINEConv GINEConv(String name, SequentialImpl nn, double epsValue, boolean trainEps, Integer edgeDim, Integer nodeDim) {
        return gine_conv(name, nn, epsValue, trainEps, edgeDim, nodeDim);
    }

    public static GINEConv gine_conv(SequentialImpl nn, double epsValue, boolean trainEps, Integer edgeDim, Integer nodeDim) {
        return create(new GINEConv(nn, epsValue, trainEps, edgeDim, nodeDim));
    }

    public static GINEConv GINEConv(SequentialImpl nn, double epsValue, boolean trainEps, Integer edgeDim, Integer nodeDim) {
        return gine_conv(nn, epsValue, trainEps, edgeDim, nodeDim);
    }

    // ---- GMMConv ----

    public static GMMConv gmm_conv(String name, long inChannels, long outChannels, int dim, int kernelSize) {
        return register(name, new GMMConv(inChannels, outChannels, dim, kernelSize));
    }

    public static GMMConv GMMConv(String name, long inChannels, long outChannels, int dim, int kernelSize) {
        return gmm_conv(name, inChannels, outChannels, dim, kernelSize);
    }

    public static GMMConv gmm_conv(long inChannels, long outChannels, int dim, int kernelSize) {
        return create(new GMMConv(inChannels, outChannels, dim, kernelSize));
    }

    public static GMMConv GMMConv(long inChannels, long outChannels, int dim, int kernelSize) {
        return gmm_conv(inChannels, outChannels, dim, kernelSize);
    }

    public static GMMConv gmm_conv(String name, long inChannels, long outChannels, int dim, int kernelSize, boolean rootWeight, boolean hasBias) {
        return register(name, new GMMConv(inChannels, outChannels, dim, kernelSize, rootWeight, hasBias));
    }

    public static GMMConv GMMConv(String name, long inChannels, long outChannels, int dim, int kernelSize, boolean rootWeight, boolean hasBias) {
        return gmm_conv(name, inChannels, outChannels, dim, kernelSize, rootWeight, hasBias);
    }

    public static GMMConv gmm_conv(long inChannels, long outChannels, int dim, int kernelSize, boolean rootWeight, boolean hasBias) {
        return create(new GMMConv(inChannels, outChannels, dim, kernelSize, rootWeight, hasBias));
    }

    public static GMMConv GMMConv(long inChannels, long outChannels, int dim, int kernelSize, boolean rootWeight, boolean hasBias) {
        return gmm_conv(inChannels, outChannels, dim, kernelSize, rootWeight, hasBias);
    }

    // ---- GPSConv ----

    public static GPSConv gps_conv(String name, int channels, MessagePassing localConv, int heads, float dropout) {
        return register(name, new GPSConv(channels, localConv, heads, dropout));
    }

    public static GPSConv GPSConv(String name, int channels, MessagePassing localConv, int heads, float dropout) {
        return gps_conv(name, channels, localConv, heads, dropout);
    }

    public static GPSConv gps_conv(int channels, MessagePassing localConv, int heads, float dropout) {
        return create(new GPSConv(channels, localConv, heads, dropout));
    }

    public static GPSConv GPSConv(int channels, MessagePassing localConv, int heads, float dropout) {
        return gps_conv(channels, localConv, heads, dropout);
    }

    // ---- GatedGraphConv ----

    public static GatedGraphConv gated_graph_conv(String name, long outChannels, int numLayers) {
        return register(name, new GatedGraphConv(outChannels, numLayers));
    }

    public static GatedGraphConv GatedGraphConv(String name, long outChannels, int numLayers) {
        return gated_graph_conv(name, outChannels, numLayers);
    }

    public static GatedGraphConv gated_graph_conv(long outChannels, int numLayers) {
        return create(new GatedGraphConv(outChannels, numLayers));
    }

    public static GatedGraphConv GatedGraphConv(long outChannels, int numLayers) {
        return gated_graph_conv(outChannels, numLayers);
    }

    // ---- GeneralConv ----

    public static GeneralConv general_conv(String name, long inChannels, long outChannels, Integer inEdgeChannels, int heads, boolean attention, String attentionType, boolean skipLinear, boolean l2Normalize, boolean hasBias) {
        return register(name, new GeneralConv(inChannels, outChannels, inEdgeChannels, heads, attention, attentionType, skipLinear, l2Normalize, hasBias));
    }

    public static GeneralConv GeneralConv(String name, long inChannels, long outChannels, Integer inEdgeChannels, int heads, boolean attention, String attentionType, boolean skipLinear, boolean l2Normalize, boolean hasBias) {
        return general_conv(name, inChannels, outChannels, inEdgeChannels, heads, attention, attentionType, skipLinear, l2Normalize, hasBias);
    }

    public static GeneralConv general_conv(long inChannels, long outChannels, Integer inEdgeChannels, int heads, boolean attention, String attentionType, boolean skipLinear, boolean l2Normalize, boolean hasBias) {
        return create(new GeneralConv(inChannels, outChannels, inEdgeChannels, heads, attention, attentionType, skipLinear, l2Normalize, hasBias));
    }

    public static GeneralConv GeneralConv(long inChannels, long outChannels, Integer inEdgeChannels, int heads, boolean attention, String attentionType, boolean skipLinear, boolean l2Normalize, boolean hasBias) {
        return general_conv(inChannels, outChannels, inEdgeChannels, heads, attention, attentionType, skipLinear, l2Normalize, hasBias);
    }

    // ---- GraphConv ----

    public static GraphConv graph_conv(String name, long inChannels, long outChannels) {
        return register(name, new GraphConv(inChannels, outChannels));
    }

    public static GraphConv GraphConv(String name, long inChannels, long outChannels) {
        return graph_conv(name, inChannels, outChannels);
    }

    public static GraphConv graph_conv(long inChannels, long outChannels) {
        return create(new GraphConv(inChannels, outChannels));
    }

    public static GraphConv GraphConv(long inChannels, long outChannels) {
        return graph_conv(inChannels, outChannels);
    }

    public static GraphConv graph_conv(String name, long inDimSrc, long inDimDst, long outDim) {
        return register(name, new GraphConv(inDimSrc, inDimDst, outDim));
    }

    public static GraphConv GraphConv(String name, long inDimSrc, long inDimDst, long outDim) {
        return graph_conv(name, inDimSrc, inDimDst, outDim);
    }

    public static GraphConv graph_conv(long inDimSrc, long inDimDst, long outDim) {
        return create(new GraphConv(inDimSrc, inDimDst, outDim));
    }

    public static GraphConv GraphConv(long inDimSrc, long inDimDst, long outDim) {
        return graph_conv(inDimSrc, inDimDst, outDim);
    }

    // ---- GravNetConv ----

    public static GravNetConv grav_net_conv(String name, long inChannels, long outChannels, int spaceDimensions, int propagateDimensions, int k) {
        return register(name, new GravNetConv(inChannels, outChannels, spaceDimensions, propagateDimensions, k));
    }

    public static GravNetConv GravNetConv(String name, long inChannels, long outChannels, int spaceDimensions, int propagateDimensions, int k) {
        return grav_net_conv(name, inChannels, outChannels, spaceDimensions, propagateDimensions, k);
    }

    public static GravNetConv grav_net_conv(long inChannels, long outChannels, int spaceDimensions, int propagateDimensions, int k) {
        return create(new GravNetConv(inChannels, outChannels, spaceDimensions, propagateDimensions, k));
    }

    public static GravNetConv GravNetConv(long inChannels, long outChannels, int spaceDimensions, int propagateDimensions, int k) {
        return grav_net_conv(inChannels, outChannels, spaceDimensions, propagateDimensions, k);
    }

    // ---- HANConv ----

    public static HANConv han_conv(String name, Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
        return register(name, new HANConv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads));
    }

    public static HANConv HANConv(String name, Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
        return han_conv(name, inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
    }

    public static HANConv han_conv(Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
        return create(new HANConv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads));
    }

    public static HANConv HANConv(Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
        return han_conv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
    }

    // ---- HEATConv ----

    public static HEATConv heat_conv(String name, long inChannels, long outChannels, int numNodeTypes, int numEdgeTypes, int edgeTypeEmbDim, int edgeDim, int edgeAttrEmbDim, int heads, boolean concat) {
        return register(name, new HEATConv(inChannels, outChannels, numNodeTypes, numEdgeTypes, edgeTypeEmbDim, edgeDim, edgeAttrEmbDim, heads, concat));
    }

    public static HEATConv HEATConv(String name, long inChannels, long outChannels, int numNodeTypes, int numEdgeTypes, int edgeTypeEmbDim, int edgeDim, int edgeAttrEmbDim, int heads, boolean concat) {
        return heat_conv(name, inChannels, outChannels, numNodeTypes, numEdgeTypes, edgeTypeEmbDim, edgeDim, edgeAttrEmbDim, heads, concat);
    }

    public static HEATConv heat_conv(long inChannels, long outChannels, int numNodeTypes, int numEdgeTypes, int edgeTypeEmbDim, int edgeDim, int edgeAttrEmbDim, int heads, boolean concat) {
        return create(new HEATConv(inChannels, outChannels, numNodeTypes, numEdgeTypes, edgeTypeEmbDim, edgeDim, edgeAttrEmbDim, heads, concat));
    }

    public static HEATConv HEATConv(long inChannels, long outChannels, int numNodeTypes, int numEdgeTypes, int edgeTypeEmbDim, int edgeDim, int edgeAttrEmbDim, int heads, boolean concat) {
        return heat_conv(inChannels, outChannels, numNodeTypes, numEdgeTypes, edgeTypeEmbDim, edgeDim, edgeAttrEmbDim, heads, concat);
    }

    // ---- HGTConv ----

    public static HGTConv hgt_conv(String name, Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
        return register(name, new HGTConv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads));
    }

    public static HGTConv HGTConv(String name, Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
        return hgt_conv(name, inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
    }

    public static HGTConv hgt_conv(Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
        return create(new HGTConv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads));
    }

    public static HGTConv HGTConv(Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
        return hgt_conv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
    }

    // ---- HeteroConv ----

    public static HeteroConv hetero_conv(String name, Map<String, MessagePassing> convsMap, String aggr) {
        return register(name, new HeteroConv(convsMap, aggr));
    }

    public static HeteroConv HeteroConv(String name, Map<String, MessagePassing> convsMap, String aggr) {
        return hetero_conv(name, convsMap, aggr);
    }

    public static HeteroConv hetero_conv(Map<String, MessagePassing> convsMap, String aggr) {
        return create(new HeteroConv(convsMap, aggr));
    }

    public static HeteroConv HeteroConv(Map<String, MessagePassing> convsMap, String aggr) {
        return hetero_conv(convsMap, aggr);
    }

    // ---- HypergraphConv ----

    public static HypergraphConv hypergraph_conv(String name, long inChannels, long outChannels, boolean useAttention, int heads, boolean concat) {
        return register(name, new HypergraphConv(inChannels, outChannels, useAttention, heads, concat));
    }

    public static HypergraphConv HypergraphConv(String name, long inChannels, long outChannels, boolean useAttention, int heads, boolean concat) {
        return hypergraph_conv(name, inChannels, outChannels, useAttention, heads, concat);
    }

    public static HypergraphConv hypergraph_conv(long inChannels, long outChannels, boolean useAttention, int heads, boolean concat) {
        return create(new HypergraphConv(inChannels, outChannels, useAttention, heads, concat));
    }

    public static HypergraphConv HypergraphConv(long inChannels, long outChannels, boolean useAttention, int heads, boolean concat) {
        return hypergraph_conv(inChannels, outChannels, useAttention, heads, concat);
    }

    // ---- LEConv ----

    public static LEConv le_conv(String name, long inChannels, long outChannels) {
        return register(name, new LEConv(inChannels, outChannels));
    }

    public static LEConv LEConv(String name, long inChannels, long outChannels) {
        return le_conv(name, inChannels, outChannels);
    }

    public static LEConv le_conv(long inChannels, long outChannels) {
        return create(new LEConv(inChannels, outChannels));
    }

    public static LEConv LEConv(long inChannels, long outChannels) {
        return le_conv(inChannels, outChannels);
    }

    public static LEConv le_conv(String name, long inChannels, long outChannels, boolean hasBias) {
        return register(name, new LEConv(inChannels, outChannels, hasBias));
    }

    public static LEConv LEConv(String name, long inChannels, long outChannels, boolean hasBias) {
        return le_conv(name, inChannels, outChannels, hasBias);
    }

    public static LEConv le_conv(long inChannels, long outChannels, boolean hasBias) {
        return create(new LEConv(inChannels, outChannels, hasBias));
    }

    public static LEConv LEConv(long inChannels, long outChannels, boolean hasBias) {
        return le_conv(inChannels, outChannels, hasBias);
    }

    // ---- LGConv ----

    public static LGConv lg_conv(String name) {
        return register(name, new LGConv());
    }

    public static LGConv LGConv(String name) {
        return lg_conv(name);
    }

    public static LGConv lg_conv() {
        return create(new LGConv());
    }

    public static LGConv LGConv() {
        return lg_conv();
    }

    public static LGConv lg_conv(String name, boolean normalize) {
        return register(name, new LGConv(normalize));
    }

    public static LGConv LGConv(String name, boolean normalize) {
        return lg_conv(name, normalize);
    }

    public static LGConv lg_conv(boolean normalize) {
        return create(new LGConv(normalize));
    }

    public static LGConv LGConv(boolean normalize) {
        return lg_conv(normalize);
    }

    public static LGConv lg_conv(String name, boolean normalize, boolean addSelfLoops) {
        return register(name, new LGConv(normalize, addSelfLoops));
    }

    public static LGConv LGConv(String name, boolean normalize, boolean addSelfLoops) {
        return lg_conv(name, normalize, addSelfLoops);
    }

    public static LGConv lg_conv(boolean normalize, boolean addSelfLoops) {
        return create(new LGConv(normalize, addSelfLoops));
    }

    public static LGConv LGConv(boolean normalize, boolean addSelfLoops) {
        return lg_conv(normalize, addSelfLoops);
    }

    // ---- MFConv ----

    public static MFConv mf_conv(String name, long inChannels, long outChannels, int maxDegree, boolean hasBias) {
        return register(name, new MFConv(inChannels, outChannels, maxDegree, hasBias));
    }

    public static MFConv MFConv(String name, long inChannels, long outChannels, int maxDegree, boolean hasBias) {
        return mf_conv(name, inChannels, outChannels, maxDegree, hasBias);
    }

    public static MFConv mf_conv(long inChannels, long outChannels, int maxDegree, boolean hasBias) {
        return create(new MFConv(inChannels, outChannels, maxDegree, hasBias));
    }

    public static MFConv MFConv(long inChannels, long outChannels, int maxDegree, boolean hasBias) {
        return mf_conv(inChannels, outChannels, maxDegree, hasBias);
    }

    // ---- MixHopConv ----

    public static MixHopConv mix_hop_conv(String name, long inChannels, long outChannels, List<Integer> powers, boolean normalize) {
        return register(name, new MixHopConv(inChannels, outChannels, powers, normalize));
    }

    public static MixHopConv MixHopConv(String name, long inChannels, long outChannels, List<Integer> powers, boolean normalize) {
        return mix_hop_conv(name, inChannels, outChannels, powers, normalize);
    }

    public static MixHopConv mix_hop_conv(long inChannels, long outChannels, List<Integer> powers, boolean normalize) {
        return create(new MixHopConv(inChannels, outChannels, powers, normalize));
    }

    public static MixHopConv MixHopConv(long inChannels, long outChannels, List<Integer> powers, boolean normalize) {
        return mix_hop_conv(inChannels, outChannels, powers, normalize);
    }

    // ---- NNConv ----

    public static NNConv nn_conv(String name, long inChannels, long outChannels, Module nn) {
        return register(name, new NNConv(inChannels, outChannels, nn));
    }

    public static NNConv NNConv(String name, long inChannels, long outChannels, Module nn) {
        return nn_conv(name, inChannels, outChannels, nn);
    }

    public static NNConv nn_conv(long inChannels, long outChannels, Module nn) {
        return create(new NNConv(inChannels, outChannels, nn));
    }

    public static NNConv NNConv(long inChannels, long outChannels, Module nn) {
        return nn_conv(inChannels, outChannels, nn);
    }

    public static NNConv nn_conv(String name, long inChannels, long outChannels, Module nn, String aggr, boolean rootWeight, boolean hasBias) {
        return register(name, new NNConv(inChannels, outChannels, nn, aggr, rootWeight, hasBias));
    }

    public static NNConv NNConv(String name, long inChannels, long outChannels, Module nn, String aggr, boolean rootWeight, boolean hasBias) {
        return nn_conv(name, inChannels, outChannels, nn, aggr, rootWeight, hasBias);
    }

    public static NNConv nn_conv(long inChannels, long outChannels, Module nn, String aggr, boolean rootWeight, boolean hasBias) {
        return create(new NNConv(inChannels, outChannels, nn, aggr, rootWeight, hasBias));
    }

    public static NNConv NNConv(long inChannels, long outChannels, Module nn, String aggr, boolean rootWeight, boolean hasBias) {
        return nn_conv(inChannels, outChannels, nn, aggr, rootWeight, hasBias);
    }

    // ---- PANConv ----

    public static PANConv pan_conv(String name, long inChannels, long outChannels, int filterSize) {
        return register(name, new PANConv(inChannels, outChannels, filterSize));
    }

    public static PANConv PANConv(String name, long inChannels, long outChannels, int filterSize) {
        return pan_conv(name, inChannels, outChannels, filterSize);
    }

    public static PANConv pan_conv(long inChannels, long outChannels, int filterSize) {
        return create(new PANConv(inChannels, outChannels, filterSize));
    }

    public static PANConv PANConv(long inChannels, long outChannels, int filterSize) {
        return pan_conv(inChannels, outChannels, filterSize);
    }

    // ---- PDNConv ----

    public static PDNConv pdn_conv(String name, long inChannels, long outChannels, int edgeDim, int hiddenChannels, boolean normalize, boolean hasBias) {
        return register(name, new PDNConv(inChannels, outChannels, edgeDim, hiddenChannels, normalize, hasBias));
    }

    public static PDNConv PDNConv(String name, long inChannels, long outChannels, int edgeDim, int hiddenChannels, boolean normalize, boolean hasBias) {
        return pdn_conv(name, inChannels, outChannels, edgeDim, hiddenChannels, normalize, hasBias);
    }

    public static PDNConv pdn_conv(long inChannels, long outChannels, int edgeDim, int hiddenChannels, boolean normalize, boolean hasBias) {
        return create(new PDNConv(inChannels, outChannels, edgeDim, hiddenChannels, normalize, hasBias));
    }

    public static PDNConv PDNConv(long inChannels, long outChannels, int edgeDim, int hiddenChannels, boolean normalize, boolean hasBias) {
        return pdn_conv(inChannels, outChannels, edgeDim, hiddenChannels, normalize, hasBias);
    }

    // ---- PNAConv ----

    public static PNAConv pna_conv(String name, long inChannels, long outChannels, String[] aggregators, String[] scalers, double avgDegree) {
        return register(name, new PNAConv(inChannels, outChannels, aggregators, scalers, avgDegree));
    }

    public static PNAConv PNAConv(String name, long inChannels, long outChannels, String[] aggregators, String[] scalers, double avgDegree) {
        return pna_conv(name, inChannels, outChannels, aggregators, scalers, avgDegree);
    }

    public static PNAConv pna_conv(long inChannels, long outChannels, String[] aggregators, String[] scalers, double avgDegree) {
        return create(new PNAConv(inChannels, outChannels, aggregators, scalers, avgDegree));
    }

    public static PNAConv PNAConv(long inChannels, long outChannels, String[] aggregators, String[] scalers, double avgDegree) {
        return pna_conv(inChannels, outChannels, aggregators, scalers, avgDegree);
    }

    // ---- PPFConv ----

    public static PPFConv ppf_conv(String name, Module localNN, Module globalNN, boolean addSelfLoops) {
        return register(name, new PPFConv(localNN, globalNN, addSelfLoops));
    }

    public static PPFConv PPFConv(String name, Module localNN, Module globalNN, boolean addSelfLoops) {
        return ppf_conv(name, localNN, globalNN, addSelfLoops);
    }

    public static PPFConv ppf_conv(Module localNN, Module globalNN, boolean addSelfLoops) {
        return create(new PPFConv(localNN, globalNN, addSelfLoops));
    }

    public static PPFConv PPFConv(Module localNN, Module globalNN, boolean addSelfLoops) {
        return ppf_conv(localNN, globalNN, addSelfLoops);
    }

    // ---- PointGNNConv ----

    public static PointGNNConv point_gnn_conv(String name, Module mlpH, Module mlpF, Module mlpG) {
        return register(name, new PointGNNConv(mlpH, mlpF, mlpG));
    }

    public static PointGNNConv PointGNNConv(String name, Module mlpH, Module mlpF, Module mlpG) {
        return point_gnn_conv(name, mlpH, mlpF, mlpG);
    }

    public static PointGNNConv point_gnn_conv(Module mlpH, Module mlpF, Module mlpG) {
        return create(new PointGNNConv(mlpH, mlpF, mlpG));
    }

    public static PointGNNConv PointGNNConv(Module mlpH, Module mlpF, Module mlpG) {
        return point_gnn_conv(mlpH, mlpF, mlpG);
    }

    public static PointGNNConv point_gnn_conv(String name, Module mlpH, Module mlpF, Module mlpG, String aggr) {
        return register(name, new PointGNNConv(mlpH, mlpF, mlpG, aggr));
    }

    public static PointGNNConv PointGNNConv(String name, Module mlpH, Module mlpF, Module mlpG, String aggr) {
        return point_gnn_conv(name, mlpH, mlpF, mlpG, aggr);
    }

    public static PointGNNConv point_gnn_conv(Module mlpH, Module mlpF, Module mlpG, String aggr) {
        return create(new PointGNNConv(mlpH, mlpF, mlpG, aggr));
    }

    public static PointGNNConv PointGNNConv(Module mlpH, Module mlpF, Module mlpG, String aggr) {
        return point_gnn_conv(mlpH, mlpF, mlpG, aggr);
    }

    public static PointGNNConv point_gnn_conv(String name, SequentialImpl mlpH, SequentialImpl mlpF, SequentialImpl mlpG) {
        return register(name, new PointGNNConv(mlpH, mlpF, mlpG));
    }

    public static PointGNNConv PointGNNConv(String name, SequentialImpl mlpH, SequentialImpl mlpF, SequentialImpl mlpG) {
        return point_gnn_conv(name, mlpH, mlpF, mlpG);
    }

    public static PointGNNConv point_gnn_conv(SequentialImpl mlpH, SequentialImpl mlpF, SequentialImpl mlpG) {
        return create(new PointGNNConv(mlpH, mlpF, mlpG));
    }

    public static PointGNNConv PointGNNConv(SequentialImpl mlpH, SequentialImpl mlpF, SequentialImpl mlpG) {
        return point_gnn_conv(mlpH, mlpF, mlpG);
    }

    // ---- PointNetConv ----

    public static PointNetConv point_net_conv(String name, SequentialImpl localNN, SequentialImpl globalNN, boolean addSelfLoops) {
        return register(name, new PointNetConv(localNN, globalNN, addSelfLoops));
    }

    public static PointNetConv PointNetConv(String name, SequentialImpl localNN, SequentialImpl globalNN, boolean addSelfLoops) {
        return point_net_conv(name, localNN, globalNN, addSelfLoops);
    }

    public static PointNetConv point_net_conv(SequentialImpl localNN, SequentialImpl globalNN, boolean addSelfLoops) {
        return create(new PointNetConv(localNN, globalNN, addSelfLoops));
    }

    public static PointNetConv PointNetConv(SequentialImpl localNN, SequentialImpl globalNN, boolean addSelfLoops) {
        return point_net_conv(localNN, globalNN, addSelfLoops);
    }

    // ---- PointTransformerConv ----

    public static PointTransformerConv point_transformer_conv(String name, long inChannels, long outChannels, Module posNN, Module attnNN) {
        return register(name, new PointTransformerConv(inChannels, outChannels, posNN, attnNN));
    }

    public static PointTransformerConv PointTransformerConv(String name, long inChannels, long outChannels, Module posNN, Module attnNN) {
        return point_transformer_conv(name, inChannels, outChannels, posNN, attnNN);
    }

    public static PointTransformerConv point_transformer_conv(long inChannels, long outChannels, Module posNN, Module attnNN) {
        return create(new PointTransformerConv(inChannels, outChannels, posNN, attnNN));
    }

    public static PointTransformerConv PointTransformerConv(long inChannels, long outChannels, Module posNN, Module attnNN) {
        return point_transformer_conv(inChannels, outChannels, posNN, attnNN);
    }

    public static PointTransformerConv point_transformer_conv(String name, long inChannels, long outChannels, long posDim, Module posNN, Module attnNN) {
        return register(name, new PointTransformerConv(inChannels, outChannels, posDim, posNN, attnNN));
    }

    public static PointTransformerConv PointTransformerConv(String name, long inChannels, long outChannels, long posDim, Module posNN, Module attnNN) {
        return point_transformer_conv(name, inChannels, outChannels, posDim, posNN, attnNN);
    }

    public static PointTransformerConv point_transformer_conv(long inChannels, long outChannels, long posDim, Module posNN, Module attnNN) {
        return create(new PointTransformerConv(inChannels, outChannels, posDim, posNN, attnNN));
    }

    public static PointTransformerConv PointTransformerConv(long inChannels, long outChannels, long posDim, Module posNN, Module attnNN) {
        return point_transformer_conv(inChannels, outChannels, posDim, posNN, attnNN);
    }

    // ---- RGATConv ----

    public static RGATConv rgat_conv(String name, long inChannels, long outChannels, int numRelations, int heads, boolean concat) {
        return register(name, new RGATConv(inChannels, outChannels, numRelations, heads, concat));
    }

    public static RGATConv RGATConv(String name, long inChannels, long outChannels, int numRelations, int heads, boolean concat) {
        return rgat_conv(name, inChannels, outChannels, numRelations, heads, concat);
    }

    public static RGATConv rgat_conv(long inChannels, long outChannels, int numRelations, int heads, boolean concat) {
        return create(new RGATConv(inChannels, outChannels, numRelations, heads, concat));
    }

    public static RGATConv RGATConv(long inChannels, long outChannels, int numRelations, int heads, boolean concat) {
        return rgat_conv(inChannels, outChannels, numRelations, heads, concat);
    }

    // ---- RGCNConv ----

    public static RGCNConv rgcn_conv(String name, long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias) {
        return register(name, new RGCNConv(inChannels, outChannels, numRelations, rootWeight, hasBias));
    }

    public static RGCNConv RGCNConv(String name, long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias) {
        return rgcn_conv(name, inChannels, outChannels, numRelations, rootWeight, hasBias);
    }

    public static RGCNConv rgcn_conv(long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias) {
        return create(new RGCNConv(inChannels, outChannels, numRelations, rootWeight, hasBias));
    }

    public static RGCNConv RGCNConv(long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias) {
        return rgcn_conv(inChannels, outChannels, numRelations, rootWeight, hasBias);
    }

    // ---- ResGatedGraphConv ----

    public static ResGatedGraphConv res_gated_graph_conv(String name, long inChannels, long outChannels) {
        return register(name, new ResGatedGraphConv(inChannels, outChannels));
    }

    public static ResGatedGraphConv ResGatedGraphConv(String name, long inChannels, long outChannels) {
        return res_gated_graph_conv(name, inChannels, outChannels);
    }

    public static ResGatedGraphConv res_gated_graph_conv(long inChannels, long outChannels) {
        return create(new ResGatedGraphConv(inChannels, outChannels));
    }

    public static ResGatedGraphConv ResGatedGraphConv(long inChannels, long outChannels) {
        return res_gated_graph_conv(inChannels, outChannels);
    }

    public static ResGatedGraphConv res_gated_graph_conv(String name, long inChannels, long outChannels, Integer edgeDim, boolean rootWeight, boolean hasBias) {
        return register(name, new ResGatedGraphConv(inChannels, outChannels, edgeDim, rootWeight, hasBias));
    }

    public static ResGatedGraphConv ResGatedGraphConv(String name, long inChannels, long outChannels, Integer edgeDim, boolean rootWeight, boolean hasBias) {
        return res_gated_graph_conv(name, inChannels, outChannels, edgeDim, rootWeight, hasBias);
    }

    public static ResGatedGraphConv res_gated_graph_conv(long inChannels, long outChannels, Integer edgeDim, boolean rootWeight, boolean hasBias) {
        return create(new ResGatedGraphConv(inChannels, outChannels, edgeDim, rootWeight, hasBias));
    }

    public static ResGatedGraphConv ResGatedGraphConv(long inChannels, long outChannels, Integer edgeDim, boolean rootWeight, boolean hasBias) {
        return res_gated_graph_conv(inChannels, outChannels, edgeDim, rootWeight, hasBias);
    }

    // ---- SAGEConv ----

    public static SAGEConv sage_conv(String name, long inDim, long outDim) {
        return register(name, new SAGEConv(inDim, outDim));
    }

    public static SAGEConv SAGEConv(String name, long inDim, long outDim) {
        return sage_conv(name, inDim, outDim);
    }

    public static SAGEConv sage_conv(long inDim, long outDim) {
        return create(new SAGEConv(inDim, outDim));
    }

    public static SAGEConv SAGEConv(long inDim, long outDim) {
        return sage_conv(inDim, outDim);
    }

    public static SAGEConv sage_conv(String name, long inDim, long outDim, boolean normalize, boolean bias) {
        return register(name, new SAGEConv(inDim, outDim, normalize, bias));
    }

    public static SAGEConv SAGEConv(String name, long inDim, long outDim, boolean normalize, boolean bias) {
        return sage_conv(name, inDim, outDim, normalize, bias);
    }

    public static SAGEConv sage_conv(long inDim, long outDim, boolean normalize, boolean bias) {
        return create(new SAGEConv(inDim, outDim, normalize, bias));
    }

    public static SAGEConv SAGEConv(long inDim, long outDim, boolean normalize, boolean bias) {
        return sage_conv(inDim, outDim, normalize, bias);
    }

    public static SAGEConv sage_conv(String name, long inDim, long outDim, boolean normalize, boolean bias, boolean rootWeight, boolean applyRelu) {
        return register(name, new SAGEConv(inDim, outDim, normalize, bias, rootWeight, applyRelu));
    }

    public static SAGEConv SAGEConv(String name, long inDim, long outDim, boolean normalize, boolean bias, boolean rootWeight, boolean applyRelu) {
        return sage_conv(name, inDim, outDim, normalize, bias, rootWeight, applyRelu);
    }

    public static SAGEConv sage_conv(long inDim, long outDim, boolean normalize, boolean bias, boolean rootWeight, boolean applyRelu) {
        return create(new SAGEConv(inDim, outDim, normalize, bias, rootWeight, applyRelu));
    }

    public static SAGEConv SAGEConv(long inDim, long outDim, boolean normalize, boolean bias, boolean rootWeight, boolean applyRelu) {
        return sage_conv(inDim, outDim, normalize, bias, rootWeight, applyRelu);
    }

    // ---- SAGEConvV2 ----

    public static SAGEConvV2 sage_conv_v2(String name, long inDimSrc, long outDim) {
        return register(name, new SAGEConvV2(inDimSrc, outDim));
    }

    public static SAGEConvV2 SAGEConvV2(String name, long inDimSrc, long outDim) {
        return sage_conv_v2(name, inDimSrc, outDim);
    }

    public static SAGEConvV2 sage_conv_v2(long inDimSrc, long outDim) {
        return create(new SAGEConvV2(inDimSrc, outDim));
    }

    public static SAGEConvV2 SAGEConvV2(long inDimSrc, long outDim) {
        return sage_conv_v2(inDimSrc, outDim);
    }

    public static SAGEConvV2 sage_conv_v2(String name, long inDimSrc, long inDimDst, long outDim) {
        return register(name, new SAGEConvV2(inDimSrc, inDimDst, outDim));
    }

    public static SAGEConvV2 SAGEConvV2(String name, long inDimSrc, long inDimDst, long outDim) {
        return sage_conv_v2(name, inDimSrc, inDimDst, outDim);
    }

    public static SAGEConvV2 sage_conv_v2(long inDimSrc, long inDimDst, long outDim) {
        return create(new SAGEConvV2(inDimSrc, inDimDst, outDim));
    }

    public static SAGEConvV2 SAGEConvV2(long inDimSrc, long inDimDst, long outDim) {
        return sage_conv_v2(inDimSrc, inDimDst, outDim);
    }

    public static SAGEConvV2 sage_conv_v2(String name, long inDimSrc, long inDimDst, long outDim, boolean normalize, boolean bias) {
        return register(name, new SAGEConvV2(inDimSrc, inDimDst, outDim, normalize, bias));
    }

    public static SAGEConvV2 SAGEConvV2(String name, long inDimSrc, long inDimDst, long outDim, boolean normalize, boolean bias) {
        return sage_conv_v2(name, inDimSrc, inDimDst, outDim, normalize, bias);
    }

    public static SAGEConvV2 sage_conv_v2(long inDimSrc, long inDimDst, long outDim, boolean normalize, boolean bias) {
        return create(new SAGEConvV2(inDimSrc, inDimDst, outDim, normalize, bias));
    }

    public static SAGEConvV2 SAGEConvV2(long inDimSrc, long inDimDst, long outDim, boolean normalize, boolean bias) {
        return sage_conv_v2(inDimSrc, inDimDst, outDim, normalize, bias);
    }

    // ---- SAGEConvV3 ----

    public static SAGEConvV3 sage_conv_v3(String name, long inChannels, long outChannels) {
        return register(name, new SAGEConvV3(inChannels, outChannels));
    }

    public static SAGEConvV3 SAGEConvV3(String name, long inChannels, long outChannels) {
        return sage_conv_v3(name, inChannels, outChannels);
    }

    public static SAGEConvV3 sage_conv_v3(long inChannels, long outChannels) {
        return create(new SAGEConvV3(inChannels, outChannels));
    }

    public static SAGEConvV3 SAGEConvV3(long inChannels, long outChannels) {
        return sage_conv_v3(inChannels, outChannels);
    }

    public static SAGEConvV3 sage_conv_v3(String name, long[] inChannels, long outChannels) {
        return register(name, new SAGEConvV3(inChannels, outChannels));
    }

    public static SAGEConvV3 SAGEConvV3(String name, long[] inChannels, long outChannels) {
        return sage_conv_v3(name, inChannels, outChannels);
    }

    public static SAGEConvV3 sage_conv_v3(long[] inChannels, long outChannels) {
        return create(new SAGEConvV3(inChannels, outChannels));
    }

    public static SAGEConvV3 SAGEConvV3(long[] inChannels, long outChannels) {
        return sage_conv_v3(inChannels, outChannels);
    }

    public static SAGEConvV3 sage_conv_v3(String name, long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
        return register(name, new SAGEConvV3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias));
    }

    public static SAGEConvV3 SAGEConvV3(String name, long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
        return sage_conv_v3(name, inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
    }

    public static SAGEConvV3 sage_conv_v3(long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
        return create(new SAGEConvV3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias));
    }

    public static SAGEConvV3 SAGEConvV3(long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
        return sage_conv_v3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
    }

    public static SAGEConvV3 sage_conv_v3(String name, long[] inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
        return register(name, new SAGEConvV3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias));
    }

    public static SAGEConvV3 SAGEConvV3(String name, long[] inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
        return sage_conv_v3(name, inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
    }

    public static SAGEConvV3 sage_conv_v3(long[] inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
        return create(new SAGEConvV3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias));
    }

    public static SAGEConvV3 SAGEConvV3(long[] inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
        return sage_conv_v3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
    }

    // ---- SGConv ----

    public static SGConv sg_conv(String name, long inChannels, long outChannels, int K) {
        return register(name, new SGConv(inChannels, outChannels, K));
    }

    public static SGConv SGConv(String name, long inChannels, long outChannels, int K) {
        return sg_conv(name, inChannels, outChannels, K);
    }

    public static SGConv sg_conv(long inChannels, long outChannels, int K) {
        return create(new SGConv(inChannels, outChannels, K));
    }

    public static SGConv SGConv(long inChannels, long outChannels, int K) {
        return sg_conv(inChannels, outChannels, K);
    }

    public static SGConv sg_conv(String name, long inChannels, long outChannels, int K, boolean addSelfLoops, boolean cached) {
        return register(name, new SGConv(inChannels, outChannels, K, addSelfLoops, cached));
    }

    public static SGConv SGConv(String name, long inChannels, long outChannels, int K, boolean addSelfLoops, boolean cached) {
        return sg_conv(name, inChannels, outChannels, K, addSelfLoops, cached);
    }

    public static SGConv sg_conv(long inChannels, long outChannels, int K, boolean addSelfLoops, boolean cached) {
        return create(new SGConv(inChannels, outChannels, K, addSelfLoops, cached));
    }

    public static SGConv SGConv(long inChannels, long outChannels, int K, boolean addSelfLoops, boolean cached) {
        return sg_conv(inChannels, outChannels, K, addSelfLoops, cached);
    }

    // ---- SSGConv ----

    public static SSGConv ssg_conv(String name, long inChannels, long outChannels, double alpha, int K) {
        return register(name, new SSGConv(inChannels, outChannels, alpha, K));
    }

    public static SSGConv SSGConv(String name, long inChannels, long outChannels, double alpha, int K) {
        return ssg_conv(name, inChannels, outChannels, alpha, K);
    }

    public static SSGConv ssg_conv(long inChannels, long outChannels, double alpha, int K) {
        return create(new SSGConv(inChannels, outChannels, alpha, K));
    }

    public static SSGConv SSGConv(long inChannels, long outChannels, double alpha, int K) {
        return ssg_conv(inChannels, outChannels, alpha, K);
    }

    public static SSGConv ssg_conv(String name, long inChannels, long outChannels, double alpha, int K, boolean hasBias) {
        return register(name, new SSGConv(inChannels, outChannels, alpha, K, hasBias));
    }

    public static SSGConv SSGConv(String name, long inChannels, long outChannels, double alpha, int K, boolean hasBias) {
        return ssg_conv(name, inChannels, outChannels, alpha, K, hasBias);
    }

    public static SSGConv ssg_conv(long inChannels, long outChannels, double alpha, int K, boolean hasBias) {
        return create(new SSGConv(inChannels, outChannels, alpha, K, hasBias));
    }

    public static SSGConv SSGConv(long inChannels, long outChannels, double alpha, int K, boolean hasBias) {
        return ssg_conv(inChannels, outChannels, alpha, K, hasBias);
    }

    public static SSGConv ssg_conv(String name, long inChannels, long outChannels, double alpha, int K, boolean hasBias, boolean addSelfLoops) {
        return register(name, new SSGConv(inChannels, outChannels, alpha, K, hasBias, addSelfLoops));
    }

    public static SSGConv SSGConv(String name, long inChannels, long outChannels, double alpha, int K, boolean hasBias, boolean addSelfLoops) {
        return ssg_conv(name, inChannels, outChannels, alpha, K, hasBias, addSelfLoops);
    }

    public static SSGConv ssg_conv(long inChannels, long outChannels, double alpha, int K, boolean hasBias, boolean addSelfLoops) {
        return create(new SSGConv(inChannels, outChannels, alpha, K, hasBias, addSelfLoops));
    }

    public static SSGConv SSGConv(long inChannels, long outChannels, double alpha, int K, boolean hasBias, boolean addSelfLoops) {
        return ssg_conv(inChannels, outChannels, alpha, K, hasBias, addSelfLoops);
    }

    // ---- SignedConv ----

    public static SignedConv signed_conv(String name, long inChannels, long outChannels, boolean firstAggr, boolean hasBias) {
        return register(name, new SignedConv(inChannels, outChannels, firstAggr, hasBias));
    }

    public static SignedConv SignedConv(String name, long inChannels, long outChannels, boolean firstAggr, boolean hasBias) {
        return signed_conv(name, inChannels, outChannels, firstAggr, hasBias);
    }

    public static SignedConv signed_conv(long inChannels, long outChannels, boolean firstAggr, boolean hasBias) {
        return create(new SignedConv(inChannels, outChannels, firstAggr, hasBias));
    }

    public static SignedConv SignedConv(long inChannels, long outChannels, boolean firstAggr, boolean hasBias) {
        return signed_conv(inChannels, outChannels, firstAggr, hasBias);
    }

    // ---- SimpleConv ----

    public static SimpleConv simple_conv(String name) {
        return register(name, new SimpleConv());
    }

    public static SimpleConv SimpleConv(String name) {
        return simple_conv(name);
    }

    public static SimpleConv simple_conv() {
        return create(new SimpleConv());
    }

    public static SimpleConv SimpleConv() {
        return simple_conv();
    }

    public static SimpleConv simple_conv(String name, String aggr) {
        return register(name, new SimpleConv(aggr));
    }

    public static SimpleConv SimpleConv(String name, String aggr) {
        return simple_conv(name, aggr);
    }

    // unnamed simple_conv(String) omitted: clashes with named no-arg overload

    public static SimpleConv simple_conv(String name, String aggr, String combineRoot) {
        return register(name, new SimpleConv(aggr, combineRoot));
    }

    public static SimpleConv SimpleConv(String name, String aggr, String combineRoot) {
        return simple_conv(name, aggr, combineRoot);
    }

    // unnamed simple_conv(String, String) omitted: clashes with named (name, aggr)

    // ---- SplineConv ----

    public static SplineConv spline_conv(String name, long inChannels, long outChannels, int dim, int kernelSize) {
        return register(name, new SplineConv(inChannels, outChannels, dim, kernelSize));
    }

    public static SplineConv SplineConv(String name, long inChannels, long outChannels, int dim, int kernelSize) {
        return spline_conv(name, inChannels, outChannels, dim, kernelSize);
    }

    public static SplineConv spline_conv(long inChannels, long outChannels, int dim, int kernelSize) {
        return create(new SplineConv(inChannels, outChannels, dim, kernelSize));
    }

    public static SplineConv SplineConv(long inChannels, long outChannels, int dim, int kernelSize) {
        return spline_conv(inChannels, outChannels, dim, kernelSize);
    }

    public static SplineConv spline_conv(String name, long inChannels, long outChannels, int dim, int kernelSize, int degree, boolean rootWeight, boolean hasBias) {
        return register(name, new SplineConv(inChannels, outChannels, dim, kernelSize, degree, rootWeight, hasBias));
    }

    public static SplineConv SplineConv(String name, long inChannels, long outChannels, int dim, int kernelSize, int degree, boolean rootWeight, boolean hasBias) {
        return spline_conv(name, inChannels, outChannels, dim, kernelSize, degree, rootWeight, hasBias);
    }

    public static SplineConv spline_conv(long inChannels, long outChannels, int dim, int kernelSize, int degree, boolean rootWeight, boolean hasBias) {
        return create(new SplineConv(inChannels, outChannels, dim, kernelSize, degree, rootWeight, hasBias));
    }

    public static SplineConv SplineConv(long inChannels, long outChannels, int dim, int kernelSize, int degree, boolean rootWeight, boolean hasBias) {
        return spline_conv(inChannels, outChannels, dim, kernelSize, degree, rootWeight, hasBias);
    }

    // ---- SuperGATConv ----

    public static SuperGATConv super_gat_conv(String name, long inChannels, long outChannels, int heads, boolean concat, String attentionType) {
        return register(name, new SuperGATConv(inChannels, outChannels, heads, concat, attentionType));
    }

    public static SuperGATConv SuperGATConv(String name, long inChannels, long outChannels, int heads, boolean concat, String attentionType) {
        return super_gat_conv(name, inChannels, outChannels, heads, concat, attentionType);
    }

    public static SuperGATConv super_gat_conv(long inChannels, long outChannels, int heads, boolean concat, String attentionType) {
        return create(new SuperGATConv(inChannels, outChannels, heads, concat, attentionType));
    }

    public static SuperGATConv SuperGATConv(long inChannels, long outChannels, int heads, boolean concat, String attentionType) {
        return super_gat_conv(inChannels, outChannels, heads, concat, attentionType);
    }

    // ---- TAGConv ----

    public static TAGConv tag_conv(String name, long inChannels, long outChannels, int K) {
        return register(name, new TAGConv(inChannels, outChannels, K));
    }

    public static TAGConv TAGConv(String name, long inChannels, long outChannels, int K) {
        return tag_conv(name, inChannels, outChannels, K);
    }

    public static TAGConv tag_conv(long inChannels, long outChannels, int K) {
        return create(new TAGConv(inChannels, outChannels, K));
    }

    public static TAGConv TAGConv(long inChannels, long outChannels, int K) {
        return tag_conv(inChannels, outChannels, K);
    }

    public static TAGConv tag_conv(String name, long inChannels, long outChannels, int K, boolean normalize, boolean addSelfLoops) {
        return register(name, new TAGConv(inChannels, outChannels, K, normalize, addSelfLoops));
    }

    public static TAGConv TAGConv(String name, long inChannels, long outChannels, int K, boolean normalize, boolean addSelfLoops) {
        return tag_conv(name, inChannels, outChannels, K, normalize, addSelfLoops);
    }

    public static TAGConv tag_conv(long inChannels, long outChannels, int K, boolean normalize, boolean addSelfLoops) {
        return create(new TAGConv(inChannels, outChannels, K, normalize, addSelfLoops));
    }

    public static TAGConv TAGConv(long inChannels, long outChannels, int K, boolean normalize, boolean addSelfLoops) {
        return tag_conv(inChannels, outChannels, K, normalize, addSelfLoops);
    }

    // ---- TransformerConv ----

    public static TransformerConv transformer_conv(String name, long inChannels, long outChannels, long heads) {
        return register(name, new TransformerConv(inChannels, outChannels, heads));
    }

    public static TransformerConv TransformerConv(String name, long inChannels, long outChannels, long heads) {
        return transformer_conv(name, inChannels, outChannels, heads);
    }

    public static TransformerConv transformer_conv(long inChannels, long outChannels, long heads) {
        return create(new TransformerConv(inChannels, outChannels, heads));
    }

    public static TransformerConv TransformerConv(long inChannels, long outChannels, long heads) {
        return transformer_conv(inChannels, outChannels, heads);
    }

    public static TransformerConv transformer_conv(String name, long inChannels, long outChannels, long heads, boolean concat, boolean rootWeight, double beta) {
        return register(name, new TransformerConv(inChannels, outChannels, heads, concat, rootWeight, beta));
    }

    public static TransformerConv TransformerConv(String name, long inChannels, long outChannels, long heads, boolean concat, boolean rootWeight, double beta) {
        return transformer_conv(name, inChannels, outChannels, heads, concat, rootWeight, beta);
    }

    public static TransformerConv transformer_conv(long inChannels, long outChannels, long heads, boolean concat, boolean rootWeight, double beta) {
        return create(new TransformerConv(inChannels, outChannels, heads, concat, rootWeight, beta));
    }

    public static TransformerConv TransformerConv(long inChannels, long outChannels, long heads, boolean concat, boolean rootWeight, double beta) {
        return transformer_conv(inChannels, outChannels, heads, concat, rootWeight, beta);
    }

    // ---- TransformerConvV2 ----

    public static TransformerConvV2 transformer_conv_v2(String name, long inChannels, long outChannels, long heads) {
        return register(name, new TransformerConvV2(inChannels, outChannels, heads));
    }

    public static TransformerConvV2 TransformerConvV2(String name, long inChannels, long outChannels, long heads) {
        return transformer_conv_v2(name, inChannels, outChannels, heads);
    }

    public static TransformerConvV2 transformer_conv_v2(long inChannels, long outChannels, long heads) {
        return create(new TransformerConvV2(inChannels, outChannels, heads));
    }

    public static TransformerConvV2 TransformerConvV2(long inChannels, long outChannels, long heads) {
        return transformer_conv_v2(inChannels, outChannels, heads);
    }

    // ---- WLConv ----

    public static WLConv wl_conv(String name) {
        return register(name, new WLConv());
    }

    public static WLConv WLConv(String name) {
        return wl_conv(name);
    }

    public static WLConv wl_conv() {
        return create(new WLConv());
    }

    public static WLConv WLConv() {
        return wl_conv();
    }

    // ---- WLConvContinuous ----

    public static WLConvContinuous wl_conv_continuous(String name) {
        return register(name, new WLConvContinuous());
    }

    public static WLConvContinuous WLConvContinuous(String name) {
        return wl_conv_continuous(name);
    }

    public static WLConvContinuous wl_conv_continuous() {
        return create(new WLConvContinuous());
    }

    public static WLConvContinuous WLConvContinuous() {
        return wl_conv_continuous();
    }

    // ---- XConv ----

    public static XConv x_conv(String name, long inChannels, long outChannels, int dim, int kernelSize, Integer hiddenChannels, int dilation, boolean hasBias) {
        return register(name, new XConv(inChannels, outChannels, dim, kernelSize, hiddenChannels, dilation, hasBias));
    }

    public static XConv XConv(String name, long inChannels, long outChannels, int dim, int kernelSize, Integer hiddenChannels, int dilation, boolean hasBias) {
        return x_conv(name, inChannels, outChannels, dim, kernelSize, hiddenChannels, dilation, hasBias);
    }

    public static XConv x_conv(long inChannels, long outChannels, int dim, int kernelSize, Integer hiddenChannels, int dilation, boolean hasBias) {
        return create(new XConv(inChannels, outChannels, dim, kernelSize, hiddenChannels, dilation, hasBias));
    }

    public static XConv XConv(long inChannels, long outChannels, int dim, int kernelSize, Integer hiddenChannels, int dilation, boolean hasBias) {
        return x_conv(inChannels, outChannels, dim, kernelSize, hiddenChannels, dilation, hasBias);
    }

    // ========================================================================
    // KGE
    // ========================================================================

    // ---- TransE ----

    public static TransE trans_e(String name, long numNodes, long numRels, long hiddenChannels) {
        return register(name, new TransE(numNodes, numRels, hiddenChannels));
    }

    public static TransE TransE(String name, long numNodes, long numRels, long hiddenChannels) {
        return trans_e(name, numNodes, numRels, hiddenChannels);
    }

    public static TransE trans_e(long numNodes, long numRels, long hiddenChannels) {
        return create(new TransE(numNodes, numRels, hiddenChannels));
    }

    public static TransE TransE(long numNodes, long numRels, long hiddenChannels) {
        return trans_e(numNodes, numRels, hiddenChannels);
    }

    public static TransE trans_e(String name, long numNodes, long numRels, long hiddenChannels, long p) {
        return register(name, new TransE(numNodes, numRels, hiddenChannels, p));
    }

    public static TransE TransE(String name, long numNodes, long numRels, long hiddenChannels, long p) {
        return trans_e(name, numNodes, numRels, hiddenChannels, p);
    }

    public static TransE trans_e(long numNodes, long numRels, long hiddenChannels, long p) {
        return create(new TransE(numNodes, numRels, hiddenChannels, p));
    }

    public static TransE TransE(long numNodes, long numRels, long hiddenChannels, long p) {
        return trans_e(numNodes, numRels, hiddenChannels, p);
    }

    // ---- DistMult ----

    public static DistMult dist_mult(String name, long numNodes, long numRels, long hiddenChannels) {
        return register(name, new DistMult(numNodes, numRels, hiddenChannels));
    }

    public static DistMult DistMult(String name, long numNodes, long numRels, long hiddenChannels) {
        return dist_mult(name, numNodes, numRels, hiddenChannels);
    }

    public static DistMult dist_mult(long numNodes, long numRels, long hiddenChannels) {
        return create(new DistMult(numNodes, numRels, hiddenChannels));
    }

    public static DistMult DistMult(long numNodes, long numRels, long hiddenChannels) {
        return dist_mult(numNodes, numRels, hiddenChannels);
    }

    // ---- ComplEx ----

    public static ComplEx complex(String name, long numNodes, long numRels, long hiddenChannels) {
        return register(name, new ComplEx(numNodes, numRels, hiddenChannels));
    }

    public static ComplEx ComplEx(String name, long numNodes, long numRels, long hiddenChannels) {
        return complex(name, numNodes, numRels, hiddenChannels);
    }

    public static ComplEx complex(long numNodes, long numRels, long hiddenChannels) {
        return create(new ComplEx(numNodes, numRels, hiddenChannels));
    }

    public static ComplEx ComplEx(long numNodes, long numRels, long hiddenChannels) {
        return complex(numNodes, numRels, hiddenChannels);
    }

    // ---- RotatE ----

    public static RotatE rotate(String name, long numNodes, long numRels, long hiddenChannels) {
        return register(name, new RotatE(numNodes, numRels, hiddenChannels));
    }

    public static RotatE RotatE(String name, long numNodes, long numRels, long hiddenChannels) {
        return rotate(name, numNodes, numRels, hiddenChannels);
    }

    public static RotatE rotate(long numNodes, long numRels, long hiddenChannels) {
        return create(new RotatE(numNodes, numRels, hiddenChannels));
    }

    public static RotatE RotatE(long numNodes, long numRels, long hiddenChannels) {
        return rotate(numNodes, numRels, hiddenChannels);
    }

    public static RotatE rotate(String name, long numNodes, long numRels, long hiddenChannels, double phaseInit) {
        return register(name, new RotatE(numNodes, numRels, hiddenChannels, phaseInit));
    }

    public static RotatE RotatE(String name, long numNodes, long numRels, long hiddenChannels, double phaseInit) {
        return rotate(name, numNodes, numRels, hiddenChannels, phaseInit);
    }

    public static RotatE rotate(long numNodes, long numRels, long hiddenChannels, double phaseInit) {
        return create(new RotatE(numNodes, numRels, hiddenChannels, phaseInit));
    }

    public static RotatE RotatE(long numNodes, long numRels, long hiddenChannels, double phaseInit) {
        return rotate(numNodes, numRels, hiddenChannels, phaseInit);
    }

    // ========================================================================
    // MODEL
    // ========================================================================

    // ---- ARGA ----

    public static ARGA arga(String name, GenericModule encoder, GenericModule discriminator) {
        return register(name, new ARGA(encoder, discriminator));
    }

    public static ARGA ARGA(String name, GenericModule encoder, GenericModule discriminator) {
        return arga(name, encoder, discriminator);
    }

    public static ARGA arga(GenericModule encoder, GenericModule discriminator) {
        return create(new ARGA(encoder, discriminator));
    }

    public static ARGA ARGA(GenericModule encoder, GenericModule discriminator) {
        return arga(encoder, discriminator);
    }

    // ---- ARLinkPredictor ----

    public static ARLinkPredictor ar_link_predictor(String name, long numNodes, long dim, double margin) {
        return register(name, new ARLinkPredictor(numNodes, dim, margin));
    }

    public static ARLinkPredictor ARLinkPredictor(String name, long numNodes, long dim, double margin) {
        return ar_link_predictor(name, numNodes, dim, margin);
    }

    public static ARLinkPredictor ar_link_predictor(long numNodes, long dim, double margin) {
        return create(new ARLinkPredictor(numNodes, dim, margin));
    }

    public static ARLinkPredictor ARLinkPredictor(long numNodes, long dim, double margin) {
        return ar_link_predictor(numNodes, dim, margin);
    }

    // ---- DeepGCNLayer ----

    public static DeepGCNLayer deep_gcn_layer(String name, Module conv, Module norm, Module act, double dropout) {
        return register(name, new DeepGCNLayer(conv, norm, act, dropout));
    }

    public static DeepGCNLayer DeepGCNLayer(String name, Module conv, Module norm, Module act, double dropout) {
        return deep_gcn_layer(name, conv, norm, act, dropout);
    }

    public static DeepGCNLayer deep_gcn_layer(Module conv, Module norm, Module act, double dropout) {
        return create(new DeepGCNLayer(conv, norm, act, dropout));
    }

    public static DeepGCNLayer DeepGCNLayer(Module conv, Module norm, Module act, double dropout) {
        return deep_gcn_layer(conv, norm, act, dropout);
    }

    // ---- DeepGraphInfomax ----

    public static DeepGraphInfomax deep_graph_infomax(String name, Module encoder, long hiddenDim) {
        return register(name, new DeepGraphInfomax(encoder, hiddenDim));
    }

    public static DeepGraphInfomax DeepGraphInfomax(String name, Module encoder, long hiddenDim) {
        return deep_graph_infomax(name, encoder, hiddenDim);
    }

    public static DeepGraphInfomax deep_graph_infomax(Module encoder, long hiddenDim) {
        return create(new DeepGraphInfomax(encoder, hiddenDim));
    }

    public static DeepGraphInfomax DeepGraphInfomax(Module encoder, long hiddenDim) {
        return deep_graph_infomax(encoder, hiddenDim);
    }

    // ---- EdgeCNN ----

    public static EdgeCNN edge_cnn(String name, long inChannels, long outChannels, int k) {
        return register(name, new EdgeCNN(inChannels, outChannels, k));
    }

    public static EdgeCNN EdgeCNN(String name, long inChannels, long outChannels, int k) {
        return edge_cnn(name, inChannels, outChannels, k);
    }

    public static EdgeCNN edge_cnn(long inChannels, long outChannels, int k) {
        return create(new EdgeCNN(inChannels, outChannels, k));
    }

    public static EdgeCNN EdgeCNN(long inChannels, long outChannels, int k) {
        return edge_cnn(inChannels, outChannels, k);
    }

    // ---- GAE ----

    public static GAE gae(String name, Module encoder) {
        return register(name, new GAE(encoder));
    }

    public static GAE GAE(String name, Module encoder) {
        return gae(name, encoder);
    }

    public static GAE gae(Module encoder) {
        return create(new GAE(encoder));
    }

    public static GAE GAE(Module encoder) {
        return gae(encoder);
    }

    public static GAE gae(String name, Module encoder, InnerProductDecoder decoder) {
        return register(name, new GAE(encoder, decoder));
    }

    public static GAE GAE(String name, Module encoder, InnerProductDecoder decoder) {
        return gae(name, encoder, decoder);
    }

    public static GAE gae(Module encoder, InnerProductDecoder decoder) {
        return create(new GAE(encoder, decoder));
    }

    public static GAE GAE(Module encoder, InnerProductDecoder decoder) {
        return gae(encoder, decoder);
    }

    // ---- GAT ----

    public static GAT gat(String name, long inChannels, long hiddenChannels, long outChannels, long heads, long outHeads, double dropout) {
        return register(name, new GAT(inChannels, hiddenChannels, outChannels, heads, outHeads, dropout));
    }

    public static GAT GAT(String name, long inChannels, long hiddenChannels, long outChannels, long heads, long outHeads, double dropout) {
        return gat(name, inChannels, hiddenChannels, outChannels, heads, outHeads, dropout);
    }

    public static GAT gat(long inChannels, long hiddenChannels, long outChannels, long heads, long outHeads, double dropout) {
        return create(new GAT(inChannels, hiddenChannels, outChannels, heads, outHeads, dropout));
    }

    public static GAT GAT(long inChannels, long hiddenChannels, long outChannels, long heads, long outHeads, double dropout) {
        return gat(inChannels, hiddenChannels, outChannels, heads, outHeads, dropout);
    }

    // ---- GCNEncoder ----

    public static GCNEncoder gcn_encoder(String name, long in, long out) {
        return register(name, new GCNEncoder(in, out));
    }

    public static GCNEncoder GCNEncoder(String name, long in, long out) {
        return gcn_encoder(name, in, out);
    }

    public static GCNEncoder gcn_encoder(long in, long out) {
        return create(new GCNEncoder(in, out));
    }

    public static GCNEncoder GCNEncoder(long in, long out) {
        return gcn_encoder(in, out);
    }

    // ---- GIN ----

    public static GIN gin(String name, long inChannels, long hiddenChannels, long outChannels, int numLayers, double dropout) {
        return register(name, new GIN(inChannels, hiddenChannels, outChannels, numLayers, dropout));
    }

    public static GIN GIN(String name, long inChannels, long hiddenChannels, long outChannels, int numLayers, double dropout) {
        return gin(name, inChannels, hiddenChannels, outChannels, numLayers, dropout);
    }

    public static GIN gin(long inChannels, long hiddenChannels, long outChannels, int numLayers, double dropout) {
        return create(new GIN(inChannels, hiddenChannels, outChannels, numLayers, dropout));
    }

    public static GIN GIN(long inChannels, long hiddenChannels, long outChannels, int numLayers, double dropout) {
        return gin(inChannels, hiddenChannels, outChannels, numLayers, dropout);
    }

    // ---- GraphUNet ----

    public static GraphUNet graph_u_net(String name, long inChan, long hiddenChan, long outChan, double poolRatio) {
        return register(name, new GraphUNet(inChan, hiddenChan, outChan, poolRatio));
    }

    public static GraphUNet GraphUNet(String name, long inChan, long hiddenChan, long outChan, double poolRatio) {
        return graph_u_net(name, inChan, hiddenChan, outChan, poolRatio);
    }

    public static GraphUNet graph_u_net(long inChan, long hiddenChan, long outChan, double poolRatio) {
        return create(new GraphUNet(inChan, hiddenChan, outChan, poolRatio));
    }

    public static GraphUNet GraphUNet(long inChan, long hiddenChan, long outChan, double poolRatio) {
        return graph_u_net(inChan, hiddenChan, outChan, poolRatio);
    }

    // ---- GroupAddRev ----

    public static GroupAddRev group_add_rev(String name, Module F, Module G, double dropout) {
        return register(name, new GroupAddRev(F, G, dropout));
    }

    public static GroupAddRev GroupAddRev(String name, Module F, Module G, double dropout) {
        return group_add_rev(name, F, G, dropout);
    }

    public static GroupAddRev group_add_rev(Module F, Module G, double dropout) {
        return create(new GroupAddRev(F, G, dropout));
    }

    public static GroupAddRev GroupAddRev(Module F, Module G, double dropout) {
        return group_add_rev(F, G, dropout);
    }

    // ---- HeteroJumpingKnowledge ----

    public static HeteroJumpingKnowledge hetero_jumping_knowledge(String name, Set<String> nodeTypes, String mode, long channels, int numLayers) {
        return register(name, new HeteroJumpingKnowledge(nodeTypes, mode, channels, numLayers));
    }

    public static HeteroJumpingKnowledge HeteroJumpingKnowledge(String name, Set<String> nodeTypes, String mode, long channels, int numLayers) {
        return hetero_jumping_knowledge(name, nodeTypes, mode, channels, numLayers);
    }

    public static HeteroJumpingKnowledge hetero_jumping_knowledge(Set<String> nodeTypes, String mode, long channels, int numLayers) {
        return create(new HeteroJumpingKnowledge(nodeTypes, mode, channels, numLayers));
    }

    public static HeteroJumpingKnowledge HeteroJumpingKnowledge(Set<String> nodeTypes, String mode, long channels, int numLayers) {
        return hetero_jumping_knowledge(nodeTypes, mode, channels, numLayers);
    }

    // ---- InnerProductDecoder ----

    public static InnerProductDecoder inner_product_decoder(String name) {
        return register(name, new InnerProductDecoder());
    }

    public static InnerProductDecoder InnerProductDecoder(String name) {
        return inner_product_decoder(name);
    }

    public static InnerProductDecoder inner_product_decoder() {
        return create(new InnerProductDecoder());
    }

    public static InnerProductDecoder InnerProductDecoder() {
        return inner_product_decoder();
    }

    // ---- JumpingKnowledge ----

    public static JumpingKnowledge jumping_knowledge(String name, String mode, long channels, int numLayers) {
        return register(name, new JumpingKnowledge(mode, channels, numLayers));
    }

    public static JumpingKnowledge JumpingKnowledge(String name, String mode, long channels, int numLayers) {
        return jumping_knowledge(name, mode, channels, numLayers);
    }

    public static JumpingKnowledge jumping_knowledge(String mode, long channels, int numLayers) {
        return create(new JumpingKnowledge(mode, channels, numLayers));
    }

    public static JumpingKnowledge JumpingKnowledge(String mode, long channels, int numLayers) {
        return jumping_knowledge(mode, channels, numLayers);
    }

    // ---- LPFormer ----

    public static LPFormer lp_former(String name, long dim) {
        return register(name, new LPFormer(dim));
    }

    public static LPFormer LPFormer(String name, long dim) {
        return lp_former(name, dim);
    }

    public static LPFormer lp_former(long dim) {
        return create(new LPFormer(dim));
    }

    public static LPFormer LPFormer(long dim) {
        return lp_former(dim);
    }

    // ---- LightGCN ----

    public static LightGCN light_gcn(String name, long numNodes, long embeddingDim, int numLayers) {
        return register(name, new LightGCN(numNodes, embeddingDim, numLayers));
    }

    public static LightGCN LightGCN(String name, long numNodes, long embeddingDim, int numLayers) {
        return light_gcn(name, numNodes, embeddingDim, numLayers);
    }

    public static LightGCN light_gcn(long numNodes, long embeddingDim, int numLayers) {
        return create(new LightGCN(numNodes, embeddingDim, numLayers));
    }

    public static LightGCN LightGCN(long numNodes, long embeddingDim, int numLayers) {
        return light_gcn(numNodes, embeddingDim, numLayers);
    }

    // ---- MaskLabel ----

    public static MaskLabel mask_label(String name, long numClasses, long outChannels, int method) {
        return register(name, new MaskLabel(numClasses, outChannels, method));
    }

    public static MaskLabel MaskLabel(String name, long numClasses, long outChannels, int method) {
        return mask_label(name, numClasses, outChannels, method);
    }

    public static MaskLabel mask_label(long numClasses, long outChannels, int method) {
        return create(new MaskLabel(numClasses, outChannels, method));
    }

    public static MaskLabel MaskLabel(long numClasses, long outChannels, int method) {
        return mask_label(numClasses, outChannels, method);
    }

    // ---- MetaLayer ----

    public static MetaLayer meta_layer(String name, Module edgeModel, Module nodeModel, Module globalModel) {
        return register(name, new MetaLayer(edgeModel, nodeModel, globalModel));
    }

    public static MetaLayer MetaLayer(String name, Module edgeModel, Module nodeModel, Module globalModel) {
        return meta_layer(name, edgeModel, nodeModel, globalModel);
    }

    public static MetaLayer meta_layer(Module edgeModel, Module nodeModel, Module globalModel) {
        return create(new MetaLayer(edgeModel, nodeModel, globalModel));
    }

    public static MetaLayer MetaLayer(Module edgeModel, Module nodeModel, Module globalModel) {
        return meta_layer(edgeModel, nodeModel, globalModel);
    }

    // ---- MetaPath2Vec ----

    public static MetaPath2Vec meta_path2_vec(String name, long numNodes, long embeddingDim) {
        return register(name, new MetaPath2Vec(numNodes, embeddingDim));
    }

    public static MetaPath2Vec MetaPath2Vec(String name, long numNodes, long embeddingDim) {
        return meta_path2_vec(name, numNodes, embeddingDim);
    }

    public static MetaPath2Vec meta_path2_vec(long numNodes, long embeddingDim) {
        return create(new MetaPath2Vec(numNodes, embeddingDim));
    }

    public static MetaPath2Vec MetaPath2Vec(long numNodes, long embeddingDim) {
        return meta_path2_vec(numNodes, embeddingDim);
    }

    // ---- NeuralFingerprint ----

    public static NeuralFingerprint neural_fingerprint(String name, long inChannels, long hiddenChannels, long out_channels, int numLayers) {
        return register(name, new NeuralFingerprint(inChannels, hiddenChannels, out_channels, numLayers));
    }

    public static NeuralFingerprint NeuralFingerprint(String name, long inChannels, long hiddenChannels, long out_channels, int numLayers) {
        return neural_fingerprint(name, inChannels, hiddenChannels, out_channels, numLayers);
    }

    public static NeuralFingerprint neural_fingerprint(long inChannels, long hiddenChannels, long out_channels, int numLayers) {
        return create(new NeuralFingerprint(inChannels, hiddenChannels, out_channels, numLayers));
    }

    public static NeuralFingerprint NeuralFingerprint(long inChannels, long hiddenChannels, long out_channels, int numLayers) {
        return neural_fingerprint(inChannels, hiddenChannels, out_channels, numLayers);
    }

    // ---- Node2Vec ----

    public static Node2Vec node2_vec(String name, long numNodes, long embeddingDim) {
        return register(name, new Node2Vec(numNodes, embeddingDim));
    }

    public static Node2Vec Node2Vec(String name, long numNodes, long embeddingDim) {
        return node2_vec(name, numNodes, embeddingDim);
    }

    public static Node2Vec node2_vec(long numNodes, long embeddingDim) {
        return create(new Node2Vec(numNodes, embeddingDim));
    }

    public static Node2Vec Node2Vec(long numNodes, long embeddingDim) {
        return node2_vec(numNodes, embeddingDim);
    }

    // ---- PMLP ----

    public static PMLP pmlp(String name, long inChannels, long hiddenChannels, long outChannels, int K, int numLayers) {
        return register(name, new PMLP(inChannels, hiddenChannels, outChannels, K, numLayers));
    }

    public static PMLP PMLP(String name, long inChannels, long hiddenChannels, long outChannels, int K, int numLayers) {
        return pmlp(name, inChannels, hiddenChannels, outChannels, K, numLayers);
    }

    public static PMLP pmlp(long inChannels, long hiddenChannels, long outChannels, int K, int numLayers) {
        return create(new PMLP(inChannels, hiddenChannels, outChannels, K, numLayers));
    }

    public static PMLP PMLP(long inChannels, long hiddenChannels, long outChannels, int K, int numLayers) {
        return pmlp(inChannels, hiddenChannels, outChannels, K, numLayers);
    }

    // ---- PNA ----

    public static PNA pna(String name, long inChannels, long hiddenChannels, long outChannels, int numLayers, String[] aggregators, String[] scalers, double avgDegree) {
        return register(name, new PNA(inChannels, hiddenChannels, outChannels, numLayers, aggregators, scalers, avgDegree));
    }

    public static PNA PNA(String name, long inChannels, long hiddenChannels, long outChannels, int numLayers, String[] aggregators, String[] scalers, double avgDegree) {
        return pna(name, inChannels, hiddenChannels, outChannels, numLayers, aggregators, scalers, avgDegree);
    }

    public static PNA pna(long inChannels, long hiddenChannels, long outChannels, int numLayers, String[] aggregators, String[] scalers, double avgDegree) {
        return create(new PNA(inChannels, hiddenChannels, outChannels, numLayers, aggregators, scalers, avgDegree));
    }

    public static PNA PNA(long inChannels, long hiddenChannels, long outChannels, int numLayers, String[] aggregators, String[] scalers, double avgDegree) {
        return pna(inChannels, hiddenChannels, outChannels, numLayers, aggregators, scalers, avgDegree);
    }

    // ---- PNAEncoder ----

    public static PNAEncoder pna_encoder(String name, long in, long out, double avgDegree) {
        return register(name, new PNAEncoder(in, out, avgDegree));
    }

    public static PNAEncoder PNAEncoder(String name, long in, long out, double avgDegree) {
        return pna_encoder(name, in, out, avgDegree);
    }

    public static PNAEncoder pna_encoder(long in, long out, double avgDegree) {
        return create(new PNAEncoder(in, out, avgDegree));
    }

    public static PNAEncoder PNAEncoder(long in, long out, double avgDegree) {
        return pna_encoder(in, out, avgDegree);
    }

    // ---- SGFormer ----

    public static SGFormer sg_former(String name, long inChannels, long hiddenChannels, long outChannels) {
        return register(name, new SGFormer(inChannels, hiddenChannels, outChannels));
    }

    public static SGFormer SGFormer(String name, long inChannels, long hiddenChannels, long outChannels) {
        return sg_former(name, inChannels, hiddenChannels, outChannels);
    }

    public static SGFormer sg_former(long inChannels, long hiddenChannels, long outChannels) {
        return create(new SGFormer(inChannels, hiddenChannels, outChannels));
    }

    public static SGFormer SGFormer(long inChannels, long hiddenChannels, long outChannels) {
        return sg_former(inChannels, hiddenChannels, outChannels);
    }

    // ---- SchNet ----

    public static SchNet schnet(String name, long hiddenChannels, long numFilters, int numInteractions, int numGaussians, double cutoff) {
        return register(name, new SchNet(hiddenChannels, numFilters, numInteractions, numGaussians, cutoff));
    }

    public static SchNet SchNet(String name, long hiddenChannels, long numFilters, int numInteractions, int numGaussians, double cutoff) {
        return schnet(name, hiddenChannels, numFilters, numInteractions, numGaussians, cutoff);
    }

    public static SchNet schnet(long hiddenChannels, long numFilters, int numInteractions, int numGaussians, double cutoff) {
        return create(new SchNet(hiddenChannels, numFilters, numInteractions, numGaussians, cutoff));
    }

    public static SchNet SchNet(long hiddenChannels, long numFilters, int numInteractions, int numGaussians, double cutoff) {
        return schnet(hiddenChannels, numFilters, numInteractions, numGaussians, cutoff);
    }

    // ---- SchNetInteraction ----

    public static SchNetInteraction schnet_interaction(String name, long hiddenChannels, long numFilters, int numGaussians, double cutoff) {
        return register(name, new SchNetInteraction(hiddenChannels, numFilters, numGaussians, cutoff));
    }

    public static SchNetInteraction SchNetInteraction(String name, long hiddenChannels, long numFilters, int numGaussians, double cutoff) {
        return schnet_interaction(name, hiddenChannels, numFilters, numGaussians, cutoff);
    }

    public static SchNetInteraction schnet_interaction(long hiddenChannels, long numFilters, int numGaussians, double cutoff) {
        return create(new SchNetInteraction(hiddenChannels, numFilters, numGaussians, cutoff));
    }

    public static SchNetInteraction SchNetInteraction(long hiddenChannels, long numFilters, int numGaussians, double cutoff) {
        return schnet_interaction(hiddenChannels, numFilters, numGaussians, cutoff);
    }

    public static SchNetInteraction schnet_interaction(String name, Module m) {
        return register(name, new SchNetInteraction(m));
    }

    public static SchNetInteraction SchNetInteraction(String name, Module m) {
        return schnet_interaction(name, m);
    }

    public static SchNetInteraction schnet_interaction(Module m) {
        return create(new SchNetInteraction(m));
    }

    public static SchNetInteraction SchNetInteraction(Module m) {
        return schnet_interaction(m);
    }

    // ---- VGAE ----

    public static VGAE vgae(String name, Module encoder) {
        return register(name, new VGAE(encoder));
    }

    public static VGAE VGAE(String name, Module encoder) {
        return vgae(name, encoder);
    }

    public static VGAE vgae(Module encoder) {
        return create(new VGAE(encoder));
    }

    public static VGAE VGAE(Module encoder) {
        return vgae(encoder);
    }

    // ---- ViSNet ----

    public static ViSNet vis_net(String name, long hiddenDim) {
        return register(name, new ViSNet(hiddenDim));
    }

    public static ViSNet ViSNet(String name, long hiddenDim) {
        return vis_net(name, hiddenDim);
    }

    public static ViSNet vis_net(long hiddenDim) {
        return create(new ViSNet(hiddenDim));
    }

    public static ViSNet ViSNet(long hiddenDim) {
        return vis_net(hiddenDim);
    }

    // ========================================================================
    // NORM
    // ========================================================================

    // ---- BatchNorm ----

    public static BatchNorm batch_norm(String name, long inChannels) {
        return register(name, new BatchNorm(inChannels));
    }

    public static BatchNorm BatchNorm(String name, long inChannels) {
        return batch_norm(name, inChannels);
    }

    public static BatchNorm batch_norm(long inChannels) {
        return create(new BatchNorm(inChannels));
    }

    public static BatchNorm BatchNorm(long inChannels) {
        return batch_norm(inChannels);
    }

    public static BatchNorm batch_norm(String name, long inChannels, boolean allowSingleElement) {
        return register(name, new BatchNorm(inChannels, allowSingleElement));
    }

    public static BatchNorm BatchNorm(String name, long inChannels, boolean allowSingleElement) {
        return batch_norm(name, inChannels, allowSingleElement);
    }

    public static BatchNorm batch_norm(long inChannels, boolean allowSingleElement) {
        return create(new BatchNorm(inChannels, allowSingleElement));
    }

    public static BatchNorm BatchNorm(long inChannels, boolean allowSingleElement) {
        return batch_norm(inChannels, allowSingleElement);
    }

    public static BatchNorm batch_norm(String name, long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats, boolean allowSingleElement) {
        return register(name, new BatchNorm(inChannels, eps, momentum, affine, trackRunningStats, allowSingleElement));
    }

    public static BatchNorm BatchNorm(String name, long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats, boolean allowSingleElement) {
        return batch_norm(name, inChannels, eps, momentum, affine, trackRunningStats, allowSingleElement);
    }

    public static BatchNorm batch_norm(long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats, boolean allowSingleElement) {
        return create(new BatchNorm(inChannels, eps, momentum, affine, trackRunningStats, allowSingleElement));
    }

    public static BatchNorm BatchNorm(long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats, boolean allowSingleElement) {
        return batch_norm(inChannels, eps, momentum, affine, trackRunningStats, allowSingleElement);
    }

    // ---- DiffGroupNorm ----

    public static DiffGroupNorm diff_group_norm(String name, long inChannels, int groups, double eps) {
        return register(name, new DiffGroupNorm(inChannels, groups, eps));
    }

    public static DiffGroupNorm DiffGroupNorm(String name, long inChannels, int groups, double eps) {
        return diff_group_norm(name, inChannels, groups, eps);
    }

    public static DiffGroupNorm diff_group_norm(long inChannels, int groups, double eps) {
        return create(new DiffGroupNorm(inChannels, groups, eps));
    }

    public static DiffGroupNorm DiffGroupNorm(long inChannels, int groups, double eps) {
        return diff_group_norm(inChannels, groups, eps);
    }

    // ---- GraphNorm ----

    public static GraphNorm graph_norm(String name, long inChannels) {
        return register(name, new GraphNorm(inChannels));
    }

    public static GraphNorm GraphNorm(String name, long inChannels) {
        return graph_norm(name, inChannels);
    }

    public static GraphNorm graph_norm(long inChannels) {
        return create(new GraphNorm(inChannels));
    }

    public static GraphNorm GraphNorm(long inChannels) {
        return graph_norm(inChannels);
    }

    public static GraphNorm graph_norm(String name, long inChannels, double eps) {
        return register(name, new GraphNorm(inChannels, eps));
    }

    public static GraphNorm GraphNorm(String name, long inChannels, double eps) {
        return graph_norm(name, inChannels, eps);
    }

    public static GraphNorm graph_norm(long inChannels, double eps) {
        return create(new GraphNorm(inChannels, eps));
    }

    public static GraphNorm GraphNorm(long inChannels, double eps) {
        return graph_norm(inChannels, eps);
    }

    // ---- GraphSizeNorm ----

    public static GraphSizeNorm graph_size_norm(String name) {
        return register(name, new GraphSizeNorm());
    }

    public static GraphSizeNorm GraphSizeNorm(String name) {
        return graph_size_norm(name);
    }

    public static GraphSizeNorm graph_size_norm() {
        return create(new GraphSizeNorm());
    }

    public static GraphSizeNorm GraphSizeNorm() {
        return graph_size_norm();
    }

    // ---- HeteroBatchNorm ----

    public static HeteroBatchNorm hetero_batch_norm(String name, long inChannels, int numTypes, double eps, double momentum, boolean affine, boolean trackRunningStats) {
        return register(name, new HeteroBatchNorm(inChannels, numTypes, eps, momentum, affine, trackRunningStats));
    }

    public static HeteroBatchNorm HeteroBatchNorm(String name, long inChannels, int numTypes, double eps, double momentum, boolean affine, boolean trackRunningStats) {
        return hetero_batch_norm(name, inChannels, numTypes, eps, momentum, affine, trackRunningStats);
    }

    public static HeteroBatchNorm hetero_batch_norm(long inChannels, int numTypes, double eps, double momentum, boolean affine, boolean trackRunningStats) {
        return create(new HeteroBatchNorm(inChannels, numTypes, eps, momentum, affine, trackRunningStats));
    }

    public static HeteroBatchNorm HeteroBatchNorm(long inChannels, int numTypes, double eps, double momentum, boolean affine, boolean trackRunningStats) {
        return hetero_batch_norm(inChannels, numTypes, eps, momentum, affine, trackRunningStats);
    }

    // ---- HeteroLayerNorm ----

    public static HeteroLayerNorm hetero_layer_norm(String name, long inChannels, String[] nodeTypes) {
        return register(name, new HeteroLayerNorm(inChannels, nodeTypes));
    }

    public static HeteroLayerNorm HeteroLayerNorm(String name, long inChannels, String[] nodeTypes) {
        return hetero_layer_norm(name, inChannels, nodeTypes);
    }

    public static HeteroLayerNorm hetero_layer_norm(long inChannels, String[] nodeTypes) {
        return create(new HeteroLayerNorm(inChannels, nodeTypes));
    }

    public static HeteroLayerNorm HeteroLayerNorm(long inChannels, String[] nodeTypes) {
        return hetero_layer_norm(inChannels, nodeTypes);
    }

    public static HeteroLayerNorm hetero_layer_norm(String name, long inChannels, String[] nodeTypes, double eps, boolean affine, String mode) {
        return register(name, new HeteroLayerNorm(inChannels, nodeTypes, eps, affine, mode));
    }

    public static HeteroLayerNorm HeteroLayerNorm(String name, long inChannels, String[] nodeTypes, double eps, boolean affine, String mode) {
        return hetero_layer_norm(name, inChannels, nodeTypes, eps, affine, mode);
    }

    public static HeteroLayerNorm hetero_layer_norm(long inChannels, String[] nodeTypes, double eps, boolean affine, String mode) {
        return create(new HeteroLayerNorm(inChannels, nodeTypes, eps, affine, mode));
    }

    public static HeteroLayerNorm HeteroLayerNorm(long inChannels, String[] nodeTypes, double eps, boolean affine, String mode) {
        return hetero_layer_norm(inChannels, nodeTypes, eps, affine, mode);
    }

    // ---- InstanceNorm ----

    public static InstanceNorm instance_norm(String name, long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats) {
        return register(name, new InstanceNorm(inChannels, eps, momentum, affine, trackRunningStats));
    }

    public static InstanceNorm InstanceNorm(String name, long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats) {
        return instance_norm(name, inChannels, eps, momentum, affine, trackRunningStats);
    }

    public static InstanceNorm instance_norm(long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats) {
        return create(new InstanceNorm(inChannels, eps, momentum, affine, trackRunningStats));
    }

    public static InstanceNorm InstanceNorm(long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats) {
        return instance_norm(inChannels, eps, momentum, affine, trackRunningStats);
    }

    // ---- LayerNorm ----

    public static LayerNorm layer_norm(String name, long inChannels) {
        return register(name, new LayerNorm(inChannels));
    }

    public static LayerNorm LayerNorm(String name, long inChannels) {
        return layer_norm(name, inChannels);
    }

    public static LayerNorm layer_norm(long inChannels) {
        return create(new LayerNorm(inChannels));
    }

    public static LayerNorm LayerNorm(long inChannels) {
        return layer_norm(inChannels);
    }

    public static LayerNorm layer_norm(String name, long inChannels, double eps, boolean affine) {
        return register(name, new LayerNorm(inChannels, eps, affine));
    }

    public static LayerNorm LayerNorm(String name, long inChannels, double eps, boolean affine) {
        return layer_norm(name, inChannels, eps, affine);
    }

    public static LayerNorm layer_norm(long inChannels, double eps, boolean affine) {
        return create(new LayerNorm(inChannels, eps, affine));
    }

    public static LayerNorm LayerNorm(long inChannels, double eps, boolean affine) {
        return layer_norm(inChannels, eps, affine);
    }

    // ---- MeanSubtractionNorm ----

    public static MeanSubtractionNorm mean_subtraction_norm(String name) {
        return register(name, new MeanSubtractionNorm());
    }

    public static MeanSubtractionNorm MeanSubtractionNorm(String name) {
        return mean_subtraction_norm(name);
    }

    public static MeanSubtractionNorm mean_subtraction_norm() {
        return create(new MeanSubtractionNorm());
    }

    public static MeanSubtractionNorm MeanSubtractionNorm() {
        return mean_subtraction_norm();
    }

    // ---- MessageNorm ----

    public static MessageNorm message_norm(String name) {
        return register(name, new MessageNorm());
    }

    public static MessageNorm MessageNorm(String name) {
        return message_norm(name);
    }

    public static MessageNorm message_norm() {
        return create(new MessageNorm());
    }

    public static MessageNorm MessageNorm() {
        return message_norm();
    }

    public static MessageNorm message_norm(String name, double initScale) {
        return register(name, new MessageNorm(initScale));
    }

    public static MessageNorm MessageNorm(String name, double initScale) {
        return message_norm(name, initScale);
    }

    public static MessageNorm message_norm(double initScale) {
        return create(new MessageNorm(initScale));
    }

    public static MessageNorm MessageNorm(double initScale) {
        return message_norm(initScale);
    }

    public static MessageNorm message_norm(String name, double initScale, double eps) {
        return register(name, new MessageNorm(initScale, eps));
    }

    public static MessageNorm MessageNorm(String name, double initScale, double eps) {
        return message_norm(name, initScale, eps);
    }

    public static MessageNorm message_norm(double initScale, double eps) {
        return create(new MessageNorm(initScale, eps));
    }

    public static MessageNorm MessageNorm(double initScale, double eps) {
        return message_norm(initScale, eps);
    }

    // ---- PairNorm ----

    public static PairNorm pair_norm(String name) {
        return register(name, new PairNorm());
    }

    public static PairNorm PairNorm(String name) {
        return pair_norm(name);
    }

    public static PairNorm pair_norm() {
        return create(new PairNorm());
    }

    public static PairNorm PairNorm() {
        return pair_norm();
    }

    public static PairNorm pair_norm(String name, double scale, boolean scaleIndividually) {
        return register(name, new PairNorm(scale, scaleIndividually));
    }

    public static PairNorm PairNorm(String name, double scale, boolean scaleIndividually) {
        return pair_norm(name, scale, scaleIndividually);
    }

    public static PairNorm pair_norm(double scale, boolean scaleIndividually) {
        return create(new PairNorm(scale, scaleIndividually));
    }

    public static PairNorm PairNorm(double scale, boolean scaleIndividually) {
        return pair_norm(scale, scaleIndividually);
    }

    public static PairNorm pair_norm(String name, double scale, boolean scaleIndividually, double eps) {
        return register(name, new PairNorm(scale, scaleIndividually, eps));
    }

    public static PairNorm PairNorm(String name, double scale, boolean scaleIndividually, double eps) {
        return pair_norm(name, scale, scaleIndividually, eps);
    }

    public static PairNorm pair_norm(double scale, boolean scaleIndividually, double eps) {
        return create(new PairNorm(scale, scaleIndividually, eps));
    }

    public static PairNorm PairNorm(double scale, boolean scaleIndividually, double eps) {
        return pair_norm(scale, scaleIndividually, eps);
    }

    // ========================================================================
    // POOLING
    // ========================================================================

    // ---- ASAPooling ----

    public static ASAPooling asa_pooling(String name, long inChannels, double ratio) {
        return register(name, new ASAPooling(inChannels, ratio));
    }

    public static ASAPooling ASAPooling(String name, long inChannels, double ratio) {
        return asa_pooling(name, inChannels, ratio);
    }

    public static ASAPooling asa_pooling(long inChannels, double ratio) {
        return create(new ASAPooling(inChannels, ratio));
    }

    public static ASAPooling ASAPooling(long inChannels, double ratio) {
        return asa_pooling(inChannels, ratio);
    }

    // ---- DMoNPooling ----

    public static DMoNPooling dmon_pooling(String name, long inChannels, long numClusters) {
        return register(name, new DMoNPooling(inChannels, numClusters));
    }

    public static DMoNPooling DMoNPooling(String name, long inChannels, long numClusters) {
        return dmon_pooling(name, inChannels, numClusters);
    }

    public static DMoNPooling dmon_pooling(long inChannels, long numClusters) {
        return create(new DMoNPooling(inChannels, numClusters));
    }

    public static DMoNPooling DMoNPooling(long inChannels, long numClusters) {
        return dmon_pooling(inChannels, numClusters);
    }

    // ---- DenseMinCutPool ----

    public static DenseMinCutPool dense_min_cut_pool(String name, long inChannels, long numClusters) {
        return register(name, new DenseMinCutPool(inChannels, numClusters));
    }

    public static DenseMinCutPool DenseMinCutPool(String name, long inChannels, long numClusters) {
        return dense_min_cut_pool(name, inChannels, numClusters);
    }

    public static DenseMinCutPool dense_min_cut_pool(long inChannels, long numClusters) {
        return create(new DenseMinCutPool(inChannels, numClusters));
    }

    public static DenseMinCutPool DenseMinCutPool(long inChannels, long numClusters) {
        return dense_min_cut_pool(inChannels, numClusters);
    }

    // ---- EdgePooling ----

    public static EdgePooling edge_pooling(String name, long inChannels) {
        return register(name, new EdgePooling(inChannels));
    }

    public static EdgePooling EdgePooling(String name, long inChannels) {
        return edge_pooling(name, inChannels);
    }

    public static EdgePooling edge_pooling(long inChannels) {
        return create(new EdgePooling(inChannels));
    }

    public static EdgePooling EdgePooling(long inChannels) {
        return edge_pooling(inChannels);
    }

    public static EdgePooling edge_pooling(String name, long inChannels, boolean addToEdgeScore) {
        return register(name, new EdgePooling(inChannels, addToEdgeScore));
    }

    public static EdgePooling EdgePooling(String name, long inChannels, boolean addToEdgeScore) {
        return edge_pooling(name, inChannels, addToEdgeScore);
    }

    public static EdgePooling edge_pooling(long inChannels, boolean addToEdgeScore) {
        return create(new EdgePooling(inChannels, addToEdgeScore));
    }

    public static EdgePooling EdgePooling(long inChannels, boolean addToEdgeScore) {
        return edge_pooling(inChannels, addToEdgeScore);
    }

    public static EdgePooling edge_pooling(String name, long inChannels, boolean addToEdgeScore, double dropout, EdgePooling.ScoreFunction scoreFunction, boolean coalesceCoarseEdges) {
        return register(name, new EdgePooling(inChannels, addToEdgeScore, dropout, scoreFunction, coalesceCoarseEdges));
    }

    public static EdgePooling EdgePooling(String name, long inChannels, boolean addToEdgeScore, double dropout, EdgePooling.ScoreFunction scoreFunction, boolean coalesceCoarseEdges) {
        return edge_pooling(name, inChannels, addToEdgeScore, dropout, scoreFunction, coalesceCoarseEdges);
    }

    public static EdgePooling edge_pooling(long inChannels, boolean addToEdgeScore, double dropout, EdgePooling.ScoreFunction scoreFunction, boolean coalesceCoarseEdges) {
        return create(new EdgePooling(inChannels, addToEdgeScore, dropout, scoreFunction, coalesceCoarseEdges));
    }

    public static EdgePooling EdgePooling(long inChannels, boolean addToEdgeScore, double dropout, EdgePooling.ScoreFunction scoreFunction, boolean coalesceCoarseEdges) {
        return edge_pooling(inChannels, addToEdgeScore, dropout, scoreFunction, coalesceCoarseEdges);
    }

    // ---- MemPooling ----

    public static MemPooling mem_pooling(String name, long inDim, long numClusters) {
        return register(name, new MemPooling(inDim, numClusters));
    }

    public static MemPooling MemPooling(String name, long inDim, long numClusters) {
        return mem_pooling(name, inDim, numClusters);
    }

    public static MemPooling mem_pooling(long inDim, long numClusters) {
        return create(new MemPooling(inDim, numClusters));
    }

    public static MemPooling MemPooling(long inDim, long numClusters) {
        return mem_pooling(inDim, numClusters);
    }

    // ---- PANPooling ----

    public static PANPooling pan_pooling(String name, long inDim, double ratio) {
        return register(name, new PANPooling(inDim, ratio));
    }

    public static PANPooling PANPooling(String name, long inDim, double ratio) {
        return pan_pooling(name, inDim, ratio);
    }

    public static PANPooling pan_pooling(long inDim, double ratio) {
        return create(new PANPooling(inDim, ratio));
    }

    public static PANPooling PANPooling(long inDim, double ratio) {
        return pan_pooling(inDim, ratio);
    }

    // ---- SAGPooling ----

    public static SAGPooling sag_pooling(String name, long inChannels, double ratio) {
        return register(name, new SAGPooling(inChannels, ratio));
    }

    public static SAGPooling SAGPooling(String name, long inChannels, double ratio) {
        return sag_pooling(name, inChannels, ratio);
    }

    public static SAGPooling sag_pooling(long inChannels, double ratio) {
        return create(new SAGPooling(inChannels, ratio));
    }

    public static SAGPooling SAGPooling(long inChannels, double ratio) {
        return sag_pooling(inChannels, ratio);
    }

    // ---- TopKPooling ----

    public static TopKPooling top_k_pooling(String name, long inChannels, double ratio) {
        return register(name, new TopKPooling(inChannels, ratio));
    }

    public static TopKPooling TopKPooling(String name, long inChannels, double ratio) {
        return top_k_pooling(name, inChannels, ratio);
    }

    public static TopKPooling top_k_pooling(long inChannels, double ratio) {
        return create(new TopKPooling(inChannels, ratio));
    }

    public static TopKPooling TopKPooling(long inChannels, double ratio) {
        return top_k_pooling(inChannels, ratio);
    }

    // ========================================================================
    // CONVENIENCE OVERLOADS
    // ========================================================================

    public static GATConv gat_conv(String name, long inChannels, long outChannels, long heads) {
        return register(name, new GATConv(inChannels, outChannels, heads, 0.2));
    }

    public static GATConv GATConv(String name, long inChannels, long outChannels, long heads) {
        return gat_conv(name, inChannels, outChannels, heads);
    }

    public static GATConv gat_conv(long inChannels, long outChannels, long heads) {
        return create(new GATConv(inChannels, outChannels, heads, 0.2));
    }

    public static GATConv GATConv(long inChannels, long outChannels, long heads) {
        return gat_conv(inChannels, outChannels, heads);
    }

    public static GATConvV2 gat_conv_v2(String name, long inChannels, long outChannels, long heads) {
        return register(name, new GATConvV2(inChannels, outChannels, heads, 0.2));
    }

    public static GATConvV2 GATConvV2(String name, long inChannels, long outChannels, long heads) {
        return gat_conv_v2(name, inChannels, outChannels, heads);
    }

    public static GATConvV2 gat_conv_v2(long inChannels, long outChannels, long heads) {
        return create(new GATConvV2(inChannels, outChannels, heads, 0.2));
    }

    public static GATConvV2 GATConvV2(long inChannels, long outChannels, long heads) {
        return gat_conv_v2(inChannels, outChannels, heads);
    }

    public static GATConvFinal gat_conv_final(String name, long inChannels, long outChannels, long heads) {
        return register(name, new GATConvFinal(inChannels, outChannels, heads, 0.2));
    }

    public static GATConvFinal GATConvFinal(String name, long inChannels, long outChannels, long heads) {
        return gat_conv_final(name, inChannels, outChannels, heads);
    }

    public static GATConvFinal gat_conv_final(long inChannels, long outChannels, long heads) {
        return create(new GATConvFinal(inChannels, outChannels, heads, 0.2));
    }

    public static GATConvFinal GATConvFinal(long inChannels, long outChannels, long heads) {
        return gat_conv_final(inChannels, outChannels, heads);
    }

    // ========================================================================
    // GLOBAL POOLING (static helpers, not Module)
    // ========================================================================

    public static Tensor global_add_pool(Tensor x, Tensor batch) {
        return GlobalPooling.global_add_pool(x, batch);
    }

    public static Tensor global_mean_pool(Tensor x, Tensor batch) {
        return GlobalPooling.global_mean_pool(x, batch);
    }

    public static Tensor global_max_pool(Tensor x, Tensor batch) {
        return GlobalPooling.global_max_pool(x, batch);
    }

    public static Tensor global_pool(Tensor x, Tensor batch, String type) {
        return GlobalPooling.pool(x, batch, type);
    }

    /**
     * Nested alias so callers can write {@code nn.GNN.GCNConv(...)} / {@code nn.GNN.gcn_conv(...)}.
     * Delegates to the enclosing {@link nn} factory.
     */
    public static final class GNN {
        private GNN() {}

        public static AGNNConv agnn_conv(String name) {
            return nn.agnn_conv(name);
        }

        public static AGNNConv AGNNConv(String name) {
            return nn.AGNNConv(name);
        }

        public static AGNNConv agnn_conv() {
            return nn.agnn_conv();
        }

        public static AGNNConv AGNNConv() {
            return nn.AGNNConv();
        }

        public static AGNNConv agnn_conv(String name, boolean requiresGrad) {
            return nn.agnn_conv(name, requiresGrad);
        }

        public static AGNNConv AGNNConv(String name, boolean requiresGrad) {
            return nn.AGNNConv(name, requiresGrad);
        }

        public static AGNNConv agnn_conv(boolean requiresGrad) {
            return nn.agnn_conv(requiresGrad);
        }

        public static AGNNConv AGNNConv(boolean requiresGrad) {
            return nn.AGNNConv(requiresGrad);
        }

        public static APPNP appnp(String name, int K, double alpha) {
            return nn.appnp(name, K, alpha);
        }

        public static APPNP APPNP(String name, int K, double alpha) {
            return nn.APPNP(name, K, alpha);
        }

        public static APPNP appnp(int K, double alpha) {
            return nn.appnp(K, alpha);
        }

        public static APPNP APPNP(int K, double alpha) {
            return nn.APPNP(K, alpha);
        }

        public static APPNP appnp(String name, int K, double alpha, double dropout, boolean addSelfLoops, boolean normalize) {
            return nn.appnp(name, K, alpha, dropout, addSelfLoops, normalize);
        }

        public static APPNP APPNP(String name, int K, double alpha, double dropout, boolean addSelfLoops, boolean normalize) {
            return nn.APPNP(name, K, alpha, dropout, addSelfLoops, normalize);
        }

        public static APPNP appnp(int K, double alpha, double dropout, boolean addSelfLoops, boolean normalize) {
            return nn.appnp(K, alpha, dropout, addSelfLoops, normalize);
        }

        public static APPNP APPNP(int K, double alpha, double dropout, boolean addSelfLoops, boolean normalize) {
            return nn.APPNP(K, alpha, dropout, addSelfLoops, normalize);
        }

        public static ARMAConv arma_conv(String name, long inChannels, long outChannels, int numStacks, int numLayers) {
            return nn.arma_conv(name, inChannels, outChannels, numStacks, numLayers);
        }

        public static ARMAConv ARMAConv(String name, long inChannels, long outChannels, int numStacks, int numLayers) {
            return nn.ARMAConv(name, inChannels, outChannels, numStacks, numLayers);
        }

        public static ARMAConv arma_conv(long inChannels, long outChannels, int numStacks, int numLayers) {
            return nn.arma_conv(inChannels, outChannels, numStacks, numLayers);
        }

        public static ARMAConv ARMAConv(long inChannels, long outChannels, int numStacks, int numLayers) {
            return nn.ARMAConv(inChannels, outChannels, numStacks, numLayers);
        }

        public static ARMAConv arma_conv(String name, long inChannels, long outChannels, int numStacks, int numLayers, boolean normalize, boolean addSelfLoops, double dropout) {
            return nn.arma_conv(name, inChannels, outChannels, numStacks, numLayers, normalize, addSelfLoops, dropout);
        }

        public static ARMAConv ARMAConv(String name, long inChannels, long outChannels, int numStacks, int numLayers, boolean normalize, boolean addSelfLoops, double dropout) {
            return nn.ARMAConv(name, inChannels, outChannels, numStacks, numLayers, normalize, addSelfLoops, dropout);
        }

        public static ARMAConv arma_conv(long inChannels, long outChannels, int numStacks, int numLayers, boolean normalize, boolean addSelfLoops, double dropout) {
            return nn.arma_conv(inChannels, outChannels, numStacks, numLayers, normalize, addSelfLoops, dropout);
        }

        public static ARMAConv ARMAConv(long inChannels, long outChannels, int numStacks, int numLayers, boolean normalize, boolean addSelfLoops, double dropout) {
            return nn.ARMAConv(inChannels, outChannels, numStacks, numLayers, normalize, addSelfLoops, dropout);
        }

        public static AntiSymmetricConv anti_symmetric_conv(String name, int inChannels, MessagePassing phi, int numIters, float epsilon, float gamma, boolean hasBias) {
            return nn.anti_symmetric_conv(name, inChannels, phi, numIters, epsilon, gamma, hasBias);
        }

        public static AntiSymmetricConv AntiSymmetricConv(String name, int inChannels, MessagePassing phi, int numIters, float epsilon, float gamma, boolean hasBias) {
            return nn.AntiSymmetricConv(name, inChannels, phi, numIters, epsilon, gamma, hasBias);
        }

        public static AntiSymmetricConv anti_symmetric_conv(int inChannels, MessagePassing phi, int numIters, float epsilon, float gamma, boolean hasBias) {
            return nn.anti_symmetric_conv(inChannels, phi, numIters, epsilon, gamma, hasBias);
        }

        public static AntiSymmetricConv AntiSymmetricConv(int inChannels, MessagePassing phi, int numIters, float epsilon, float gamma, boolean hasBias) {
            return nn.AntiSymmetricConv(inChannels, phi, numIters, epsilon, gamma, hasBias);
        }

        public static CGConv cg_conv(String name, long channels) {
            return nn.cg_conv(name, channels);
        }

        public static CGConv CGConv(String name, long channels) {
            return nn.CGConv(name, channels);
        }

        public static CGConv cg_conv(long channels) {
            return nn.cg_conv(channels);
        }

        public static CGConv CGConv(long channels) {
            return nn.CGConv(channels);
        }

        public static CGConv cg_conv(String name, long channels, int edgeDim, String aggr, boolean batchNorm, boolean hasBias) {
            return nn.cg_conv(name, channels, edgeDim, aggr, batchNorm, hasBias);
        }

        public static CGConv CGConv(String name, long channels, int edgeDim, String aggr, boolean batchNorm, boolean hasBias) {
            return nn.CGConv(name, channels, edgeDim, aggr, batchNorm, hasBias);
        }

        public static CGConv cg_conv(long channels, int edgeDim, String aggr, boolean batchNorm, boolean hasBias) {
            return nn.cg_conv(channels, edgeDim, aggr, batchNorm, hasBias);
        }

        public static CGConv CGConv(long channels, int edgeDim, String aggr, boolean batchNorm, boolean hasBias) {
            return nn.CGConv(channels, edgeDim, aggr, batchNorm, hasBias);
        }

        public static ChebConv cheb_conv(String name, long inChannels, long outChannels, int K, String normalization, boolean hasBias) {
            return nn.cheb_conv(name, inChannels, outChannels, K, normalization, hasBias);
        }

        public static ChebConv ChebConv(String name, long inChannels, long outChannels, int K, String normalization, boolean hasBias) {
            return nn.ChebConv(name, inChannels, outChannels, K, normalization, hasBias);
        }

        public static ChebConv cheb_conv(long inChannels, long outChannels, int K, String normalization, boolean hasBias) {
            return nn.cheb_conv(inChannels, outChannels, K, normalization, hasBias);
        }

        public static ChebConv ChebConv(long inChannels, long outChannels, int K, String normalization, boolean hasBias) {
            return nn.ChebConv(inChannels, outChannels, K, normalization, hasBias);
        }

        public static ClusterGCNConv cluster_gcn_conv(String name, long inChannels, long outChannels) {
            return nn.cluster_gcn_conv(name, inChannels, outChannels);
        }

        public static ClusterGCNConv ClusterGCNConv(String name, long inChannels, long outChannels) {
            return nn.ClusterGCNConv(name, inChannels, outChannels);
        }

        public static ClusterGCNConv cluster_gcn_conv(long inChannels, long outChannels) {
            return nn.cluster_gcn_conv(inChannels, outChannels);
        }

        public static ClusterGCNConv ClusterGCNConv(long inChannels, long outChannels) {
            return nn.ClusterGCNConv(inChannels, outChannels);
        }

        public static ClusterGCNConv cluster_gcn_conv(String name, long inChannels, long outChannels, float diagLambda, boolean addSelfLoops, boolean hasBias) {
            return nn.cluster_gcn_conv(name, inChannels, outChannels, diagLambda, addSelfLoops, hasBias);
        }

        public static ClusterGCNConv ClusterGCNConv(String name, long inChannels, long outChannels, float diagLambda, boolean addSelfLoops, boolean hasBias) {
            return nn.ClusterGCNConv(name, inChannels, outChannels, diagLambda, addSelfLoops, hasBias);
        }

        public static ClusterGCNConv cluster_gcn_conv(long inChannels, long outChannels, float diagLambda, boolean addSelfLoops, boolean hasBias) {
            return nn.cluster_gcn_conv(inChannels, outChannels, diagLambda, addSelfLoops, hasBias);
        }

        public static ClusterGCNConv ClusterGCNConv(long inChannels, long outChannels, float diagLambda, boolean addSelfLoops, boolean hasBias) {
            return nn.ClusterGCNConv(inChannels, outChannels, diagLambda, addSelfLoops, hasBias);
        }

        public static CuGraphGATConv cugraph_gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean hasBias) {
            return nn.cugraph_gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope, hasBias);
        }

        public static CuGraphGATConv CuGraphGATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean hasBias) {
            return nn.CuGraphGATConv(name, inChannels, outChannels, heads, concat, negativeSlope, hasBias);
        }

        public static CuGraphGATConv cugraph_gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean hasBias) {
            return nn.cugraph_gat_conv(inChannels, outChannels, heads, concat, negativeSlope, hasBias);
        }

        public static CuGraphGATConv CuGraphGATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean hasBias) {
            return nn.CuGraphGATConv(inChannels, outChannels, heads, concat, negativeSlope, hasBias);
        }

        public static CuGraphRGCNConv cugraph_rgcn_conv(String name, long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias, String aggr) {
            return nn.cugraph_rgcn_conv(name, inChannels, outChannels, numRelations, rootWeight, hasBias, aggr);
        }

        public static CuGraphRGCNConv CuGraphRGCNConv(String name, long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias, String aggr) {
            return nn.CuGraphRGCNConv(name, inChannels, outChannels, numRelations, rootWeight, hasBias, aggr);
        }

        public static CuGraphRGCNConv cugraph_rgcn_conv(long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias, String aggr) {
            return nn.cugraph_rgcn_conv(inChannels, outChannels, numRelations, rootWeight, hasBias, aggr);
        }

        public static CuGraphRGCNConv CuGraphRGCNConv(long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias, String aggr) {
            return nn.CuGraphRGCNConv(inChannels, outChannels, numRelations, rootWeight, hasBias, aggr);
        }

        public static CuGraphSAGEConv cugraph_sage_conv(String name, long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean hasBias) {
            return nn.cugraph_sage_conv(name, inChannels, outChannels, aggr, normalize, rootWeight, hasBias);
        }

        public static CuGraphSAGEConv CuGraphSAGEConv(String name, long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean hasBias) {
            return nn.CuGraphSAGEConv(name, inChannels, outChannels, aggr, normalize, rootWeight, hasBias);
        }

        public static CuGraphSAGEConv cugraph_sage_conv(long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean hasBias) {
            return nn.cugraph_sage_conv(inChannels, outChannels, aggr, normalize, rootWeight, hasBias);
        }

        public static CuGraphSAGEConv CuGraphSAGEConv(long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean hasBias) {
            return nn.CuGraphSAGEConv(inChannels, outChannels, aggr, normalize, rootWeight, hasBias);
        }

        public static DNAConv dna_conv(String name, long channels, int heads, int groups, boolean hasBias) {
            return nn.dna_conv(name, channels, heads, groups, hasBias);
        }

        public static DNAConv DNAConv(String name, long channels, int heads, int groups, boolean hasBias) {
            return nn.DNAConv(name, channels, heads, groups, hasBias);
        }

        public static DNAConv dna_conv(long channels, int heads, int groups, boolean hasBias) {
            return nn.dna_conv(channels, heads, groups, hasBias);
        }

        public static DNAConv DNAConv(long channels, int heads, int groups, boolean hasBias) {
            return nn.DNAConv(channels, heads, groups, hasBias);
        }

        public static DenseGATConv dense_gat_conv(String name, long inChannels, long outChannels, long heads) {
            return nn.dense_gat_conv(name, inChannels, outChannels, heads);
        }

        public static DenseGATConv DenseGATConv(String name, long inChannels, long outChannels, long heads) {
            return nn.DenseGATConv(name, inChannels, outChannels, heads);
        }

        public static DenseGATConv dense_gat_conv(long inChannels, long outChannels, long heads) {
            return nn.dense_gat_conv(inChannels, outChannels, heads);
        }

        public static DenseGATConv DenseGATConv(long inChannels, long outChannels, long heads) {
            return nn.DenseGATConv(inChannels, outChannels, heads);
        }

        public static DenseGATConv dense_gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.dense_gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static DenseGATConv DenseGATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.DenseGATConv(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static DenseGATConv dense_gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.dense_gat_conv(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static DenseGATConv DenseGATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.DenseGATConv(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static DenseGCNConv dense_gcn_conv(String name, long inChannels, long outChannels) {
            return nn.dense_gcn_conv(name, inChannels, outChannels);
        }

        public static DenseGCNConv DenseGCNConv(String name, long inChannels, long outChannels) {
            return nn.DenseGCNConv(name, inChannels, outChannels);
        }

        public static DenseGCNConv dense_gcn_conv(long inChannels, long outChannels) {
            return nn.dense_gcn_conv(inChannels, outChannels);
        }

        public static DenseGCNConv DenseGCNConv(long inChannels, long outChannels) {
            return nn.DenseGCNConv(inChannels, outChannels);
        }

        public static DenseGCNConv dense_gcn_conv(String name, long inChannels, long outChannels, boolean improved) {
            return nn.dense_gcn_conv(name, inChannels, outChannels, improved);
        }

        public static DenseGCNConv DenseGCNConv(String name, long inChannels, long outChannels, boolean improved) {
            return nn.DenseGCNConv(name, inChannels, outChannels, improved);
        }

        public static DenseGCNConv dense_gcn_conv(long inChannels, long outChannels, boolean improved) {
            return nn.dense_gcn_conv(inChannels, outChannels, improved);
        }

        public static DenseGCNConv DenseGCNConv(long inChannels, long outChannels, boolean improved) {
            return nn.DenseGCNConv(inChannels, outChannels, improved);
        }

        public static DenseGINConv dense_gin_conv(String name, Module mlp) {
            return nn.dense_gin_conv(name, mlp);
        }

        public static DenseGINConv DenseGINConv(String name, Module mlp) {
            return nn.DenseGINConv(name, mlp);
        }

        public static DenseGINConv dense_gin_conv(Module mlp) {
            return nn.dense_gin_conv(mlp);
        }

        public static DenseGINConv DenseGINConv(Module mlp) {
            return nn.DenseGINConv(mlp);
        }

        public static DenseGINConv dense_gin_conv(String name, Module mlp, boolean trainEps) {
            return nn.dense_gin_conv(name, mlp, trainEps);
        }

        public static DenseGINConv DenseGINConv(String name, Module mlp, boolean trainEps) {
            return nn.DenseGINConv(name, mlp, trainEps);
        }

        public static DenseGINConv dense_gin_conv(Module mlp, boolean trainEps) {
            return nn.dense_gin_conv(mlp, trainEps);
        }

        public static DenseGINConv DenseGINConv(Module mlp, boolean trainEps) {
            return nn.DenseGINConv(mlp, trainEps);
        }

        public static DenseGINConv dense_gin_conv(String name, Module mlp, double eps, boolean trainEps) {
            return nn.dense_gin_conv(name, mlp, eps, trainEps);
        }

        public static DenseGINConv DenseGINConv(String name, Module mlp, double eps, boolean trainEps) {
            return nn.DenseGINConv(name, mlp, eps, trainEps);
        }

        public static DenseGINConv dense_gin_conv(Module mlp, double eps, boolean trainEps) {
            return nn.dense_gin_conv(mlp, eps, trainEps);
        }

        public static DenseGINConv DenseGINConv(Module mlp, double eps, boolean trainEps) {
            return nn.DenseGINConv(mlp, eps, trainEps);
        }

        public static DenseGINConv dense_gin_conv(String name, SequentialImpl mlp, boolean trainEps) {
            return nn.dense_gin_conv(name, mlp, trainEps);
        }

        public static DenseGINConv DenseGINConv(String name, SequentialImpl mlp, boolean trainEps) {
            return nn.DenseGINConv(name, mlp, trainEps);
        }

        public static DenseGINConv dense_gin_conv(SequentialImpl mlp, boolean trainEps) {
            return nn.dense_gin_conv(mlp, trainEps);
        }

        public static DenseGINConv DenseGINConv(SequentialImpl mlp, boolean trainEps) {
            return nn.DenseGINConv(mlp, trainEps);
        }

        public static DenseGINConv dense_gin_conv(String name, SequentialImpl mlp, double eps, boolean trainEps) {
            return nn.dense_gin_conv(name, mlp, eps, trainEps);
        }

        public static DenseGINConv DenseGINConv(String name, SequentialImpl mlp, double eps, boolean trainEps) {
            return nn.DenseGINConv(name, mlp, eps, trainEps);
        }

        public static DenseGINConv dense_gin_conv(SequentialImpl mlp, double eps, boolean trainEps) {
            return nn.dense_gin_conv(mlp, eps, trainEps);
        }

        public static DenseGINConv DenseGINConv(SequentialImpl mlp, double eps, boolean trainEps) {
            return nn.DenseGINConv(mlp, eps, trainEps);
        }

        public static DenseGraphConv dense_graph_conv(String name, long inChannels, long outChannels) {
            return nn.dense_graph_conv(name, inChannels, outChannels);
        }

        public static DenseGraphConv DenseGraphConv(String name, long inChannels, long outChannels) {
            return nn.DenseGraphConv(name, inChannels, outChannels);
        }

        public static DenseGraphConv dense_graph_conv(long inChannels, long outChannels) {
            return nn.dense_graph_conv(inChannels, outChannels);
        }

        public static DenseGraphConv DenseGraphConv(long inChannels, long outChannels) {
            return nn.DenseGraphConv(inChannels, outChannels);
        }

        public static DenseSAGEConv dense_sage_conv(String name, long inChannels, long outChannels) {
            return nn.dense_sage_conv(name, inChannels, outChannels);
        }

        public static DenseSAGEConv DenseSAGEConv(String name, long inChannels, long outChannels) {
            return nn.DenseSAGEConv(name, inChannels, outChannels);
        }

        public static DenseSAGEConv dense_sage_conv(long inChannels, long outChannels) {
            return nn.dense_sage_conv(inChannels, outChannels);
        }

        public static DenseSAGEConv DenseSAGEConv(long inChannels, long outChannels) {
            return nn.DenseSAGEConv(inChannels, outChannels);
        }

        public static DenseSAGEConv dense_sage_conv(String name, long inChannels, long outChannels, boolean normalize) {
            return nn.dense_sage_conv(name, inChannels, outChannels, normalize);
        }

        public static DenseSAGEConv DenseSAGEConv(String name, long inChannels, long outChannels, boolean normalize) {
            return nn.DenseSAGEConv(name, inChannels, outChannels, normalize);
        }

        public static DenseSAGEConv dense_sage_conv(long inChannels, long outChannels, boolean normalize) {
            return nn.dense_sage_conv(inChannels, outChannels, normalize);
        }

        public static DenseSAGEConv DenseSAGEConv(long inChannels, long outChannels, boolean normalize) {
            return nn.DenseSAGEConv(inChannels, outChannels, normalize);
        }

        public static DirGNNConv dir_gnn_conv(String name, MessagePassing conv, float alpha, boolean rootWeight, long inChannels, long outChannels) {
            return nn.dir_gnn_conv(name, conv, alpha, rootWeight, inChannels, outChannels);
        }

        public static DirGNNConv DirGNNConv(String name, MessagePassing conv, float alpha, boolean rootWeight, long inChannels, long outChannels) {
            return nn.DirGNNConv(name, conv, alpha, rootWeight, inChannels, outChannels);
        }

        public static DirGNNConv dir_gnn_conv(MessagePassing conv, float alpha, boolean rootWeight, long inChannels, long outChannels) {
            return nn.dir_gnn_conv(conv, alpha, rootWeight, inChannels, outChannels);
        }

        public static DirGNNConv DirGNNConv(MessagePassing conv, float alpha, boolean rootWeight, long inChannels, long outChannels) {
            return nn.DirGNNConv(conv, alpha, rootWeight, inChannels, outChannels);
        }

        public static DynamicEdgeConv dynamic_edge_conv(String name, Module mlp, int k, String aggr) {
            return nn.dynamic_edge_conv(name, mlp, k, aggr);
        }

        public static DynamicEdgeConv DynamicEdgeConv(String name, Module mlp, int k, String aggr) {
            return nn.DynamicEdgeConv(name, mlp, k, aggr);
        }

        public static DynamicEdgeConv dynamic_edge_conv(Module mlp, int k, String aggr) {
            return nn.dynamic_edge_conv(mlp, k, aggr);
        }

        public static DynamicEdgeConv DynamicEdgeConv(Module mlp, int k, String aggr) {
            return nn.DynamicEdgeConv(mlp, k, aggr);
        }

        public static EGConv eg_conv(String name, long inChannels, long outChannels, List<String> aggregators, int numHeads, int numBases, boolean hasBias) {
            return nn.eg_conv(name, inChannels, outChannels, aggregators, numHeads, numBases, hasBias);
        }

        public static EGConv EGConv(String name, long inChannels, long outChannels, List<String> aggregators, int numHeads, int numBases, boolean hasBias) {
            return nn.EGConv(name, inChannels, outChannels, aggregators, numHeads, numBases, hasBias);
        }

        public static EGConv eg_conv(long inChannels, long outChannels, List<String> aggregators, int numHeads, int numBases, boolean hasBias) {
            return nn.eg_conv(inChannels, outChannels, aggregators, numHeads, numBases, hasBias);
        }

        public static EGConv EGConv(long inChannels, long outChannels, List<String> aggregators, int numHeads, int numBases, boolean hasBias) {
            return nn.EGConv(inChannels, outChannels, aggregators, numHeads, numBases, hasBias);
        }

        public static EdgeConv edge_conv(String name, long inChannels, long outChannels) {
            return nn.edge_conv(name, inChannels, outChannels);
        }

        public static EdgeConv EdgeConv(String name, long inChannels, long outChannels) {
            return nn.EdgeConv(name, inChannels, outChannels);
        }

        public static EdgeConv edge_conv(long inChannels, long outChannels) {
            return nn.edge_conv(inChannels, outChannels);
        }

        public static EdgeConv EdgeConv(long inChannels, long outChannels) {
            return nn.EdgeConv(inChannels, outChannels);
        }

        public static EdgeConv edge_conv(String name, long inChannels, long outChannels, String aggr) {
            return nn.edge_conv(name, inChannels, outChannels, aggr);
        }

        public static EdgeConv EdgeConv(String name, long inChannels, long outChannels, String aggr) {
            return nn.EdgeConv(name, inChannels, outChannels, aggr);
        }

        public static EdgeConv edge_conv(long inChannels, long outChannels, String aggr) {
            return nn.edge_conv(inChannels, outChannels, aggr);
        }

        public static EdgeConv EdgeConv(long inChannels, long outChannels, String aggr) {
            return nn.EdgeConv(inChannels, outChannels, aggr);
        }

        public static EdgeConv edge_conv(String name, long inChannels, long outChannels, Module mlp, String aggr) {
            return nn.edge_conv(name, inChannels, outChannels, mlp, aggr);
        }

        public static EdgeConv EdgeConv(String name, long inChannels, long outChannels, Module mlp, String aggr) {
            return nn.EdgeConv(name, inChannels, outChannels, mlp, aggr);
        }

        public static EdgeConv edge_conv(long inChannels, long outChannels, Module mlp, String aggr) {
            return nn.edge_conv(inChannels, outChannels, mlp, aggr);
        }

        public static EdgeConv EdgeConv(long inChannels, long outChannels, Module mlp, String aggr) {
            return nn.EdgeConv(inChannels, outChannels, mlp, aggr);
        }

        public static FAConv fa_conv(String name, long channels, float eps, float dropout, boolean normalize) {
            return nn.fa_conv(name, channels, eps, dropout, normalize);
        }

        public static FAConv FAConv(String name, long channels, float eps, float dropout, boolean normalize) {
            return nn.FAConv(name, channels, eps, dropout, normalize);
        }

        public static FAConv fa_conv(long channels, float eps, float dropout, boolean normalize) {
            return nn.fa_conv(channels, eps, dropout, normalize);
        }

        public static FAConv FAConv(long channels, float eps, float dropout, boolean normalize) {
            return nn.FAConv(channels, eps, dropout, normalize);
        }

        public static FastRGCNConv fast_rgcn_conv(String name, long inChannels, long outChannels, long numRelations, boolean rootWeight, boolean hasBias) {
            return nn.fast_rgcn_conv(name, inChannels, outChannels, numRelations, rootWeight, hasBias);
        }

        public static FastRGCNConv FastRGCNConv(String name, long inChannels, long outChannels, long numRelations, boolean rootWeight, boolean hasBias) {
            return nn.FastRGCNConv(name, inChannels, outChannels, numRelations, rootWeight, hasBias);
        }

        public static FastRGCNConv fast_rgcn_conv(long inChannels, long outChannels, long numRelations, boolean rootWeight, boolean hasBias) {
            return nn.fast_rgcn_conv(inChannels, outChannels, numRelations, rootWeight, hasBias);
        }

        public static FastRGCNConv FastRGCNConv(long inChannels, long outChannels, long numRelations, boolean rootWeight, boolean hasBias) {
            return nn.FastRGCNConv(inChannels, outChannels, numRelations, rootWeight, hasBias);
        }

        public static FeaStConv fea_st_conv(String name, long inChannels, long outChannels, int heads) {
            return nn.fea_st_conv(name, inChannels, outChannels, heads);
        }

        public static FeaStConv FeaStConv(String name, long inChannels, long outChannels, int heads) {
            return nn.FeaStConv(name, inChannels, outChannels, heads);
        }

        public static FeaStConv fea_st_conv(long inChannels, long outChannels, int heads) {
            return nn.fea_st_conv(inChannels, outChannels, heads);
        }

        public static FeaStConv FeaStConv(long inChannels, long outChannels, int heads) {
            return nn.FeaStConv(inChannels, outChannels, heads);
        }

        public static FeaStConv fea_st_conv(String name, long inChannels, long outChannels, int heads, boolean hasBias) {
            return nn.fea_st_conv(name, inChannels, outChannels, heads, hasBias);
        }

        public static FeaStConv FeaStConv(String name, long inChannels, long outChannels, int heads, boolean hasBias) {
            return nn.FeaStConv(name, inChannels, outChannels, heads, hasBias);
        }

        public static FeaStConv fea_st_conv(long inChannels, long outChannels, int heads, boolean hasBias) {
            return nn.fea_st_conv(inChannels, outChannels, heads, hasBias);
        }

        public static FeaStConv FeaStConv(long inChannels, long outChannels, int heads, boolean hasBias) {
            return nn.FeaStConv(inChannels, outChannels, heads, hasBias);
        }

        public static FiLMConv film_conv(String name, long inChannels, long outChannels, int numRelations) {
            return nn.film_conv(name, inChannels, outChannels, numRelations);
        }

        public static FiLMConv FiLMConv(String name, long inChannels, long outChannels, int numRelations) {
            return nn.FiLMConv(name, inChannels, outChannels, numRelations);
        }

        public static FiLMConv film_conv(long inChannels, long outChannels, int numRelations) {
            return nn.film_conv(inChannels, outChannels, numRelations);
        }

        public static FiLMConv FiLMConv(long inChannels, long outChannels, int numRelations) {
            return nn.FiLMConv(inChannels, outChannels, numRelations);
        }

        public static FiLMConv film_conv(String name, long inChannels, long outChannels, int numRelations, boolean useRelu) {
            return nn.film_conv(name, inChannels, outChannels, numRelations, useRelu);
        }

        public static FiLMConv FiLMConv(String name, long inChannels, long outChannels, int numRelations, boolean useRelu) {
            return nn.FiLMConv(name, inChannels, outChannels, numRelations, useRelu);
        }

        public static FiLMConv film_conv(long inChannels, long outChannels, int numRelations, boolean useRelu) {
            return nn.film_conv(inChannels, outChannels, numRelations, useRelu);
        }

        public static FiLMConv FiLMConv(long inChannels, long outChannels, int numRelations, boolean useRelu) {
            return nn.FiLMConv(inChannels, outChannels, numRelations, useRelu);
        }

        public static FiLMConv film_conv(String name, long inChannels, long outChannels, int numRelations, Module act) {
            return nn.film_conv(name, inChannels, outChannels, numRelations, act);
        }

        public static FiLMConv FiLMConv(String name, long inChannels, long outChannels, int numRelations, Module act) {
            return nn.FiLMConv(name, inChannels, outChannels, numRelations, act);
        }

        public static FiLMConv film_conv(long inChannels, long outChannels, int numRelations, Module act) {
            return nn.film_conv(inChannels, outChannels, numRelations, act);
        }

        public static FiLMConv FiLMConv(long inChannels, long outChannels, int numRelations, Module act) {
            return nn.FiLMConv(inChannels, outChannels, numRelations, act);
        }

        public static FusedGATConv fused_gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.fused_gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static FusedGATConv FusedGATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.FusedGATConv(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static FusedGATConv fused_gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.fused_gat_conv(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static FusedGATConv FusedGATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.FusedGATConv(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConv gat_conv(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.gat_conv(name, inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConv GATConv(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.GATConv(name, inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConv gat_conv(long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.gat_conv(inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConv GATConv(long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.GATConv(inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConv gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConv GATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.GATConv(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConv gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.gat_conv(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConv GATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.GATConv(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConv gat_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean addSelfLoops) {
            return nn.gat_conv(name, inChannels, outChannels, heads, concat, negativeSlope, addSelfLoops);
        }

        public static GATConv GATConv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean addSelfLoops) {
            return nn.GATConv(name, inChannels, outChannels, heads, concat, negativeSlope, addSelfLoops);
        }

        public static GATConv gat_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean addSelfLoops) {
            return nn.gat_conv(inChannels, outChannels, heads, concat, negativeSlope, addSelfLoops);
        }

        public static GATConv GATConv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, boolean addSelfLoops) {
            return nn.GATConv(inChannels, outChannels, heads, concat, negativeSlope, addSelfLoops);
        }

        public static GATConvFinal gat_conv_final(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.gat_conv_final(name, inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConvFinal GATConvFinal(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.GATConvFinal(name, inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConvFinal gat_conv_final(long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.gat_conv_final(inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConvFinal GATConvFinal(long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.GATConvFinal(inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConvFinal gat_conv_final(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.gat_conv_final(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConvFinal GATConvFinal(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.GATConvFinal(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConvFinal gat_conv_final(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.gat_conv_final(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConvFinal GATConvFinal(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.GATConvFinal(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConvV2 gat_conv_v2(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.gat_conv_v2(name, inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConvV2 GATConvV2(String name, long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.GATConvV2(name, inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConvV2 gat_conv_v2(long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.gat_conv_v2(inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConvV2 GATConvV2(long inChannels, long outChannels, long heads, double negativeSlope) {
            return nn.GATConvV2(inChannels, outChannels, heads, negativeSlope);
        }

        public static GATConvV2 gat_conv_v2(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.gat_conv_v2(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConvV2 GATConvV2(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.GATConvV2(name, inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConvV2 gat_conv_v2(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.gat_conv_v2(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATConvV2 GATConvV2(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope) {
            return nn.GATConvV2(inChannels, outChannels, heads, concat, negativeSlope);
        }

        public static GATv2Conv gatv2_conv(String name, long inChannels, long outChannels, long heads) {
            return nn.gatv2_conv(name, inChannels, outChannels, heads);
        }

        public static GATv2Conv GATv2Conv(String name, long inChannels, long outChannels, long heads) {
            return nn.GATv2Conv(name, inChannels, outChannels, heads);
        }

        public static GATv2Conv gatv2_conv(long inChannels, long outChannels, long heads) {
            return nn.gatv2_conv(inChannels, outChannels, heads);
        }

        public static GATv2Conv GATv2Conv(long inChannels, long outChannels, long heads) {
            return nn.GATv2Conv(inChannels, outChannels, heads);
        }

        public static GATv2Conv gatv2_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias) {
            return nn.gatv2_conv(name, inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias);
        }

        public static GATv2Conv GATv2Conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias) {
            return nn.GATv2Conv(name, inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias);
        }

        public static GATv2Conv gatv2_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias) {
            return nn.gatv2_conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias);
        }

        public static GATv2Conv GATv2Conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias) {
            return nn.GATv2Conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias);
        }

        public static GATv2Conv gatv2_conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias, boolean addSelfLoops) {
            return nn.gatv2_conv(name, inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias, addSelfLoops);
        }

        public static GATv2Conv GATv2Conv(String name, long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias, boolean addSelfLoops) {
            return nn.GATv2Conv(name, inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias, addSelfLoops);
        }

        public static GATv2Conv gatv2_conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias, boolean addSelfLoops) {
            return nn.gatv2_conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias, addSelfLoops);
        }

        public static GATv2Conv GATv2Conv(long inChannels, long outChannels, long heads, boolean concat, double negativeSlope, Integer edgeDim, boolean hasBias, boolean addSelfLoops) {
            return nn.GATv2Conv(inChannels, outChannels, heads, concat, negativeSlope, edgeDim, hasBias, addSelfLoops);
        }

        public static GCN2Conv gcn2_conv(String name, long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize) {
            return nn.gcn2_conv(name, channels, alpha, theta, layer, sharedWeights, normalize);
        }

        public static GCN2Conv GCN2Conv(String name, long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize) {
            return nn.GCN2Conv(name, channels, alpha, theta, layer, sharedWeights, normalize);
        }

        public static GCN2Conv gcn2_conv(long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize) {
            return nn.gcn2_conv(channels, alpha, theta, layer, sharedWeights, normalize);
        }

        public static GCN2Conv GCN2Conv(long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize) {
            return nn.GCN2Conv(channels, alpha, theta, layer, sharedWeights, normalize);
        }

        public static GCN2Conv gcn2_conv(String name, long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize, boolean addSelfLoops) {
            return nn.gcn2_conv(name, channels, alpha, theta, layer, sharedWeights, normalize, addSelfLoops);
        }

        public static GCN2Conv GCN2Conv(String name, long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize, boolean addSelfLoops) {
            return nn.GCN2Conv(name, channels, alpha, theta, layer, sharedWeights, normalize, addSelfLoops);
        }

        public static GCN2Conv gcn2_conv(long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize, boolean addSelfLoops) {
            return nn.gcn2_conv(channels, alpha, theta, layer, sharedWeights, normalize, addSelfLoops);
        }

        public static GCN2Conv GCN2Conv(long channels, float alpha, Float theta, Integer layer, boolean sharedWeights, boolean normalize, boolean addSelfLoops) {
            return nn.GCN2Conv(channels, alpha, theta, layer, sharedWeights, normalize, addSelfLoops);
        }

        public static GCNConv gcn_conv(String name, long inChannels, long outChannels) {
            return nn.gcn_conv(name, inChannels, outChannels);
        }

        public static GCNConv GCNConv(String name, long inChannels, long outChannels) {
            return nn.GCNConv(name, inChannels, outChannels);
        }

        public static GCNConv gcn_conv(long inChannels, long outChannels) {
            return nn.gcn_conv(inChannels, outChannels);
        }

        public static GCNConv GCNConv(long inChannels, long outChannels) {
            return nn.GCNConv(inChannels, outChannels);
        }

        public static GCNConv gcn_conv(String name, long inChannels, long outChannels, boolean addSelfLoops, boolean normalize) {
            return nn.gcn_conv(name, inChannels, outChannels, addSelfLoops, normalize);
        }

        public static GCNConv GCNConv(String name, long inChannels, long outChannels, boolean addSelfLoops, boolean normalize) {
            return nn.GCNConv(name, inChannels, outChannels, addSelfLoops, normalize);
        }

        public static GCNConv gcn_conv(long inChannels, long outChannels, boolean addSelfLoops, boolean normalize) {
            return nn.gcn_conv(inChannels, outChannels, addSelfLoops, normalize);
        }

        public static GCNConv GCNConv(long inChannels, long outChannels, boolean addSelfLoops, boolean normalize) {
            return nn.GCNConv(inChannels, outChannels, addSelfLoops, normalize);
        }

        public static GCNConvV2 gcn_conv_v2(String name, long inChannels, long outChannels) {
            return nn.gcn_conv_v2(name, inChannels, outChannels);
        }

        public static GCNConvV2 GCNConvV2(String name, long inChannels, long outChannels) {
            return nn.GCNConvV2(name, inChannels, outChannels);
        }

        public static GCNConvV2 gcn_conv_v2(long inChannels, long outChannels) {
            return nn.gcn_conv_v2(inChannels, outChannels);
        }

        public static GCNConvV2 GCNConvV2(long inChannels, long outChannels) {
            return nn.GCNConvV2(inChannels, outChannels);
        }

        public static GCNConvV3 gcn_conv_v3(String name, long inChannels, long outChannels) {
            return nn.gcn_conv_v3(name, inChannels, outChannels);
        }

        public static GCNConvV3 GCNConvV3(String name, long inChannels, long outChannels) {
            return nn.GCNConvV3(name, inChannels, outChannels);
        }

        public static GCNConvV3 gcn_conv_v3(long inChannels, long outChannels) {
            return nn.gcn_conv_v3(inChannels, outChannels);
        }

        public static GCNConvV3 GCNConvV3(long inChannels, long outChannels) {
            return nn.GCNConvV3(inChannels, outChannels);
        }

        public static GENConv gen_conv(String name, long inChannels, long outChannels) {
            return nn.gen_conv(name, inChannels, outChannels);
        }

        public static GENConv GENConv(String name, long inChannels, long outChannels) {
            return nn.GENConv(name, inChannels, outChannels);
        }

        public static GENConv gen_conv(long inChannels, long outChannels) {
            return nn.gen_conv(inChannels, outChannels);
        }

        public static GENConv GENConv(long inChannels, long outChannels) {
            return nn.GENConv(inChannels, outChannels);
        }

        public static GENConv gen_conv(String name, long inChannels, long outChannels, String aggr, float tVal, boolean learnT, float pVal, boolean learnP, Integer edgeDim, float eps, boolean hasBias) {
            return nn.gen_conv(name, inChannels, outChannels, aggr, tVal, learnT, pVal, learnP, edgeDim, eps, hasBias);
        }

        public static GENConv GENConv(String name, long inChannels, long outChannels, String aggr, float tVal, boolean learnT, float pVal, boolean learnP, Integer edgeDim, float eps, boolean hasBias) {
            return nn.GENConv(name, inChannels, outChannels, aggr, tVal, learnT, pVal, learnP, edgeDim, eps, hasBias);
        }

        public static GENConv gen_conv(long inChannels, long outChannels, String aggr, float tVal, boolean learnT, float pVal, boolean learnP, Integer edgeDim, float eps, boolean hasBias) {
            return nn.gen_conv(inChannels, outChannels, aggr, tVal, learnT, pVal, learnP, edgeDim, eps, hasBias);
        }

        public static GENConv GENConv(long inChannels, long outChannels, String aggr, float tVal, boolean learnT, float pVal, boolean learnP, Integer edgeDim, float eps, boolean hasBias) {
            return nn.GENConv(inChannels, outChannels, aggr, tVal, learnT, pVal, learnP, edgeDim, eps, hasBias);
        }

        public static GINConv gin_conv(String name, Module mlp) {
            return nn.gin_conv(name, mlp);
        }

        public static GINConv GINConv(String name, Module mlp) {
            return nn.GINConv(name, mlp);
        }

        public static GINConv gin_conv(Module mlp) {
            return nn.gin_conv(mlp);
        }

        public static GINConv GINConv(Module mlp) {
            return nn.GINConv(mlp);
        }

        public static GINConv gin_conv(String name, Module mlp, boolean trainEps) {
            return nn.gin_conv(name, mlp, trainEps);
        }

        public static GINConv GINConv(String name, Module mlp, boolean trainEps) {
            return nn.GINConv(name, mlp, trainEps);
        }

        public static GINConv gin_conv(Module mlp, boolean trainEps) {
            return nn.gin_conv(mlp, trainEps);
        }

        public static GINConv GINConv(Module mlp, boolean trainEps) {
            return nn.GINConv(mlp, trainEps);
        }

        public static GINEConv gine_conv(String name, SequentialImpl mlp, double epsValue, boolean trainEps, Integer edgeDim, Integer nodeDim) {
            return nn.gine_conv(name, mlp, epsValue, trainEps, edgeDim, nodeDim);
        }

        public static GINEConv GINEConv(String name, SequentialImpl mlp, double epsValue, boolean trainEps, Integer edgeDim, Integer nodeDim) {
            return nn.GINEConv(name, mlp, epsValue, trainEps, edgeDim, nodeDim);
        }

        public static GINEConv gine_conv(SequentialImpl mlp, double epsValue, boolean trainEps, Integer edgeDim, Integer nodeDim) {
            return nn.gine_conv(mlp, epsValue, trainEps, edgeDim, nodeDim);
        }

        public static GINEConv GINEConv(SequentialImpl mlp, double epsValue, boolean trainEps, Integer edgeDim, Integer nodeDim) {
            return nn.GINEConv(mlp, epsValue, trainEps, edgeDim, nodeDim);
        }

        public static GMMConv gmm_conv(String name, long inChannels, long outChannels, int dim, int kernelSize) {
            return nn.gmm_conv(name, inChannels, outChannels, dim, kernelSize);
        }

        public static GMMConv GMMConv(String name, long inChannels, long outChannels, int dim, int kernelSize) {
            return nn.GMMConv(name, inChannels, outChannels, dim, kernelSize);
        }

        public static GMMConv gmm_conv(long inChannels, long outChannels, int dim, int kernelSize) {
            return nn.gmm_conv(inChannels, outChannels, dim, kernelSize);
        }

        public static GMMConv GMMConv(long inChannels, long outChannels, int dim, int kernelSize) {
            return nn.GMMConv(inChannels, outChannels, dim, kernelSize);
        }

        public static GMMConv gmm_conv(String name, long inChannels, long outChannels, int dim, int kernelSize, boolean rootWeight, boolean hasBias) {
            return nn.gmm_conv(name, inChannels, outChannels, dim, kernelSize, rootWeight, hasBias);
        }

        public static GMMConv GMMConv(String name, long inChannels, long outChannels, int dim, int kernelSize, boolean rootWeight, boolean hasBias) {
            return nn.GMMConv(name, inChannels, outChannels, dim, kernelSize, rootWeight, hasBias);
        }

        public static GMMConv gmm_conv(long inChannels, long outChannels, int dim, int kernelSize, boolean rootWeight, boolean hasBias) {
            return nn.gmm_conv(inChannels, outChannels, dim, kernelSize, rootWeight, hasBias);
        }

        public static GMMConv GMMConv(long inChannels, long outChannels, int dim, int kernelSize, boolean rootWeight, boolean hasBias) {
            return nn.GMMConv(inChannels, outChannels, dim, kernelSize, rootWeight, hasBias);
        }

        public static GPSConv gps_conv(String name, int channels, MessagePassing localConv, int heads, float dropout) {
            return nn.gps_conv(name, channels, localConv, heads, dropout);
        }

        public static GPSConv GPSConv(String name, int channels, MessagePassing localConv, int heads, float dropout) {
            return nn.GPSConv(name, channels, localConv, heads, dropout);
        }

        public static GPSConv gps_conv(int channels, MessagePassing localConv, int heads, float dropout) {
            return nn.gps_conv(channels, localConv, heads, dropout);
        }

        public static GPSConv GPSConv(int channels, MessagePassing localConv, int heads, float dropout) {
            return nn.GPSConv(channels, localConv, heads, dropout);
        }

        public static GatedGraphConv gated_graph_conv(String name, long outChannels, int numLayers) {
            return nn.gated_graph_conv(name, outChannels, numLayers);
        }

        public static GatedGraphConv GatedGraphConv(String name, long outChannels, int numLayers) {
            return nn.GatedGraphConv(name, outChannels, numLayers);
        }

        public static GatedGraphConv gated_graph_conv(long outChannels, int numLayers) {
            return nn.gated_graph_conv(outChannels, numLayers);
        }

        public static GatedGraphConv GatedGraphConv(long outChannels, int numLayers) {
            return nn.GatedGraphConv(outChannels, numLayers);
        }

        public static GeneralConv general_conv(String name, long inChannels, long outChannels, Integer inEdgeChannels, int heads, boolean attention, String attentionType, boolean skipLinear, boolean l2Normalize, boolean hasBias) {
            return nn.general_conv(name, inChannels, outChannels, inEdgeChannels, heads, attention, attentionType, skipLinear, l2Normalize, hasBias);
        }

        public static GeneralConv GeneralConv(String name, long inChannels, long outChannels, Integer inEdgeChannels, int heads, boolean attention, String attentionType, boolean skipLinear, boolean l2Normalize, boolean hasBias) {
            return nn.GeneralConv(name, inChannels, outChannels, inEdgeChannels, heads, attention, attentionType, skipLinear, l2Normalize, hasBias);
        }

        public static GeneralConv general_conv(long inChannels, long outChannels, Integer inEdgeChannels, int heads, boolean attention, String attentionType, boolean skipLinear, boolean l2Normalize, boolean hasBias) {
            return nn.general_conv(inChannels, outChannels, inEdgeChannels, heads, attention, attentionType, skipLinear, l2Normalize, hasBias);
        }

        public static GeneralConv GeneralConv(long inChannels, long outChannels, Integer inEdgeChannels, int heads, boolean attention, String attentionType, boolean skipLinear, boolean l2Normalize, boolean hasBias) {
            return nn.GeneralConv(inChannels, outChannels, inEdgeChannels, heads, attention, attentionType, skipLinear, l2Normalize, hasBias);
        }

        public static GraphConv graph_conv(String name, long inChannels, long outChannels) {
            return nn.graph_conv(name, inChannels, outChannels);
        }

        public static GraphConv GraphConv(String name, long inChannels, long outChannels) {
            return nn.GraphConv(name, inChannels, outChannels);
        }

        public static GraphConv graph_conv(long inChannels, long outChannels) {
            return nn.graph_conv(inChannels, outChannels);
        }

        public static GraphConv GraphConv(long inChannels, long outChannels) {
            return nn.GraphConv(inChannels, outChannels);
        }

        public static GraphConv graph_conv(String name, long inDimSrc, long inDimDst, long outDim) {
            return nn.graph_conv(name, inDimSrc, inDimDst, outDim);
        }

        public static GraphConv GraphConv(String name, long inDimSrc, long inDimDst, long outDim) {
            return nn.GraphConv(name, inDimSrc, inDimDst, outDim);
        }

        public static GraphConv graph_conv(long inDimSrc, long inDimDst, long outDim) {
            return nn.graph_conv(inDimSrc, inDimDst, outDim);
        }

        public static GraphConv GraphConv(long inDimSrc, long inDimDst, long outDim) {
            return nn.GraphConv(inDimSrc, inDimDst, outDim);
        }

        public static GravNetConv grav_net_conv(String name, long inChannels, long outChannels, int spaceDimensions, int propagateDimensions, int k) {
            return nn.grav_net_conv(name, inChannels, outChannels, spaceDimensions, propagateDimensions, k);
        }

        public static GravNetConv GravNetConv(String name, long inChannels, long outChannels, int spaceDimensions, int propagateDimensions, int k) {
            return nn.GravNetConv(name, inChannels, outChannels, spaceDimensions, propagateDimensions, k);
        }

        public static GravNetConv grav_net_conv(long inChannels, long outChannels, int spaceDimensions, int propagateDimensions, int k) {
            return nn.grav_net_conv(inChannels, outChannels, spaceDimensions, propagateDimensions, k);
        }

        public static GravNetConv GravNetConv(long inChannels, long outChannels, int spaceDimensions, int propagateDimensions, int k) {
            return nn.GravNetConv(inChannels, outChannels, spaceDimensions, propagateDimensions, k);
        }

        public static HANConv han_conv(String name, Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
            return nn.han_conv(name, inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
        }

        public static HANConv HANConv(String name, Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
            return nn.HANConv(name, inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
        }

        public static HANConv han_conv(Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
            return nn.han_conv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
        }

        public static HANConv HANConv(Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
            return nn.HANConv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
        }

        public static HEATConv heat_conv(String name, long inChannels, long outChannels, int numNodeTypes, int numEdgeTypes, int edgeTypeEmbDim, int edgeDim, int edgeAttrEmbDim, int heads, boolean concat) {
            return nn.heat_conv(name, inChannels, outChannels, numNodeTypes, numEdgeTypes, edgeTypeEmbDim, edgeDim, edgeAttrEmbDim, heads, concat);
        }

        public static HEATConv HEATConv(String name, long inChannels, long outChannels, int numNodeTypes, int numEdgeTypes, int edgeTypeEmbDim, int edgeDim, int edgeAttrEmbDim, int heads, boolean concat) {
            return nn.HEATConv(name, inChannels, outChannels, numNodeTypes, numEdgeTypes, edgeTypeEmbDim, edgeDim, edgeAttrEmbDim, heads, concat);
        }

        public static HEATConv heat_conv(long inChannels, long outChannels, int numNodeTypes, int numEdgeTypes, int edgeTypeEmbDim, int edgeDim, int edgeAttrEmbDim, int heads, boolean concat) {
            return nn.heat_conv(inChannels, outChannels, numNodeTypes, numEdgeTypes, edgeTypeEmbDim, edgeDim, edgeAttrEmbDim, heads, concat);
        }

        public static HEATConv HEATConv(long inChannels, long outChannels, int numNodeTypes, int numEdgeTypes, int edgeTypeEmbDim, int edgeDim, int edgeAttrEmbDim, int heads, boolean concat) {
            return nn.HEATConv(inChannels, outChannels, numNodeTypes, numEdgeTypes, edgeTypeEmbDim, edgeDim, edgeAttrEmbDim, heads, concat);
        }

        public static HGTConv hgt_conv(String name, Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
            return nn.hgt_conv(name, inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
        }

        public static HGTConv HGTConv(String name, Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
            return nn.HGTConv(name, inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
        }

        public static HGTConv hgt_conv(Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
            return nn.hgt_conv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
        }

        public static HGTConv HGTConv(Map<String, Integer> inChannelsDict, int outChannels, List<String> nodeTypes, List<String[]> edgeTypes, int heads) {
            return nn.HGTConv(inChannelsDict, outChannels, nodeTypes, edgeTypes, heads);
        }

        public static HeteroConv hetero_conv(String name, Map<String, MessagePassing> convsMap, String aggr) {
            return nn.hetero_conv(name, convsMap, aggr);
        }

        public static HeteroConv HeteroConv(String name, Map<String, MessagePassing> convsMap, String aggr) {
            return nn.HeteroConv(name, convsMap, aggr);
        }

        public static HeteroConv hetero_conv(Map<String, MessagePassing> convsMap, String aggr) {
            return nn.hetero_conv(convsMap, aggr);
        }

        public static HeteroConv HeteroConv(Map<String, MessagePassing> convsMap, String aggr) {
            return nn.HeteroConv(convsMap, aggr);
        }

        public static HypergraphConv hypergraph_conv(String name, long inChannels, long outChannels, boolean useAttention, int heads, boolean concat) {
            return nn.hypergraph_conv(name, inChannels, outChannels, useAttention, heads, concat);
        }

        public static HypergraphConv HypergraphConv(String name, long inChannels, long outChannels, boolean useAttention, int heads, boolean concat) {
            return nn.HypergraphConv(name, inChannels, outChannels, useAttention, heads, concat);
        }

        public static HypergraphConv hypergraph_conv(long inChannels, long outChannels, boolean useAttention, int heads, boolean concat) {
            return nn.hypergraph_conv(inChannels, outChannels, useAttention, heads, concat);
        }

        public static HypergraphConv HypergraphConv(long inChannels, long outChannels, boolean useAttention, int heads, boolean concat) {
            return nn.HypergraphConv(inChannels, outChannels, useAttention, heads, concat);
        }

        public static LEConv le_conv(String name, long inChannels, long outChannels) {
            return nn.le_conv(name, inChannels, outChannels);
        }

        public static LEConv LEConv(String name, long inChannels, long outChannels) {
            return nn.LEConv(name, inChannels, outChannels);
        }

        public static LEConv le_conv(long inChannels, long outChannels) {
            return nn.le_conv(inChannels, outChannels);
        }

        public static LEConv LEConv(long inChannels, long outChannels) {
            return nn.LEConv(inChannels, outChannels);
        }

        public static LEConv le_conv(String name, long inChannels, long outChannels, boolean hasBias) {
            return nn.le_conv(name, inChannels, outChannels, hasBias);
        }

        public static LEConv LEConv(String name, long inChannels, long outChannels, boolean hasBias) {
            return nn.LEConv(name, inChannels, outChannels, hasBias);
        }

        public static LEConv le_conv(long inChannels, long outChannels, boolean hasBias) {
            return nn.le_conv(inChannels, outChannels, hasBias);
        }

        public static LEConv LEConv(long inChannels, long outChannels, boolean hasBias) {
            return nn.LEConv(inChannels, outChannels, hasBias);
        }

        public static LGConv lg_conv(String name) {
            return nn.lg_conv(name);
        }

        public static LGConv LGConv(String name) {
            return nn.LGConv(name);
        }

        public static LGConv lg_conv() {
            return nn.lg_conv();
        }

        public static LGConv LGConv() {
            return nn.LGConv();
        }

        public static LGConv lg_conv(String name, boolean normalize) {
            return nn.lg_conv(name, normalize);
        }

        public static LGConv LGConv(String name, boolean normalize) {
            return nn.LGConv(name, normalize);
        }

        public static LGConv lg_conv(boolean normalize) {
            return nn.lg_conv(normalize);
        }

        public static LGConv LGConv(boolean normalize) {
            return nn.LGConv(normalize);
        }

        public static LGConv lg_conv(String name, boolean normalize, boolean addSelfLoops) {
            return nn.lg_conv(name, normalize, addSelfLoops);
        }

        public static LGConv LGConv(String name, boolean normalize, boolean addSelfLoops) {
            return nn.LGConv(name, normalize, addSelfLoops);
        }

        public static LGConv lg_conv(boolean normalize, boolean addSelfLoops) {
            return nn.lg_conv(normalize, addSelfLoops);
        }

        public static LGConv LGConv(boolean normalize, boolean addSelfLoops) {
            return nn.LGConv(normalize, addSelfLoops);
        }

        public static MFConv mf_conv(String name, long inChannels, long outChannels, int maxDegree, boolean hasBias) {
            return nn.mf_conv(name, inChannels, outChannels, maxDegree, hasBias);
        }

        public static MFConv MFConv(String name, long inChannels, long outChannels, int maxDegree, boolean hasBias) {
            return nn.MFConv(name, inChannels, outChannels, maxDegree, hasBias);
        }

        public static MFConv mf_conv(long inChannels, long outChannels, int maxDegree, boolean hasBias) {
            return nn.mf_conv(inChannels, outChannels, maxDegree, hasBias);
        }

        public static MFConv MFConv(long inChannels, long outChannels, int maxDegree, boolean hasBias) {
            return nn.MFConv(inChannels, outChannels, maxDegree, hasBias);
        }

        public static MixHopConv mix_hop_conv(String name, long inChannels, long outChannels, List<Integer> powers, boolean normalize) {
            return nn.mix_hop_conv(name, inChannels, outChannels, powers, normalize);
        }

        public static MixHopConv MixHopConv(String name, long inChannels, long outChannels, List<Integer> powers, boolean normalize) {
            return nn.MixHopConv(name, inChannels, outChannels, powers, normalize);
        }

        public static MixHopConv mix_hop_conv(long inChannels, long outChannels, List<Integer> powers, boolean normalize) {
            return nn.mix_hop_conv(inChannels, outChannels, powers, normalize);
        }

        public static MixHopConv MixHopConv(long inChannels, long outChannels, List<Integer> powers, boolean normalize) {
            return nn.MixHopConv(inChannels, outChannels, powers, normalize);
        }

        public static NNConv nn_conv(String name, long inChannels, long outChannels, Module mlp) {
            return nn.nn_conv(name, inChannels, outChannels, mlp);
        }

        public static NNConv NNConv(String name, long inChannels, long outChannels, Module mlp) {
            return nn.NNConv(name, inChannels, outChannels, mlp);
        }

        public static NNConv nn_conv(long inChannels, long outChannels, Module mlp) {
            return nn.nn_conv(inChannels, outChannels, mlp);
        }

        public static NNConv NNConv(long inChannels, long outChannels, Module mlp) {
            return nn.NNConv(inChannels, outChannels, mlp);
        }

        public static NNConv nn_conv(String name, long inChannels, long outChannels, Module mlp, String aggr, boolean rootWeight, boolean hasBias) {
            return nn.nn_conv(name, inChannels, outChannels, mlp, aggr, rootWeight, hasBias);
        }

        public static NNConv NNConv(String name, long inChannels, long outChannels, Module mlp, String aggr, boolean rootWeight, boolean hasBias) {
            return nn.NNConv(name, inChannels, outChannels, mlp, aggr, rootWeight, hasBias);
        }

        public static NNConv nn_conv(long inChannels, long outChannels, Module mlp, String aggr, boolean rootWeight, boolean hasBias) {
            return nn.nn_conv(inChannels, outChannels, mlp, aggr, rootWeight, hasBias);
        }

        public static NNConv NNConv(long inChannels, long outChannels, Module mlp, String aggr, boolean rootWeight, boolean hasBias) {
            return nn.NNConv(inChannels, outChannels, mlp, aggr, rootWeight, hasBias);
        }

        public static PANConv pan_conv(String name, long inChannels, long outChannels, int filterSize) {
            return nn.pan_conv(name, inChannels, outChannels, filterSize);
        }

        public static PANConv PANConv(String name, long inChannels, long outChannels, int filterSize) {
            return nn.PANConv(name, inChannels, outChannels, filterSize);
        }

        public static PANConv pan_conv(long inChannels, long outChannels, int filterSize) {
            return nn.pan_conv(inChannels, outChannels, filterSize);
        }

        public static PANConv PANConv(long inChannels, long outChannels, int filterSize) {
            return nn.PANConv(inChannels, outChannels, filterSize);
        }

        public static PDNConv pdn_conv(String name, long inChannels, long outChannels, int edgeDim, int hiddenChannels, boolean normalize, boolean hasBias) {
            return nn.pdn_conv(name, inChannels, outChannels, edgeDim, hiddenChannels, normalize, hasBias);
        }

        public static PDNConv PDNConv(String name, long inChannels, long outChannels, int edgeDim, int hiddenChannels, boolean normalize, boolean hasBias) {
            return nn.PDNConv(name, inChannels, outChannels, edgeDim, hiddenChannels, normalize, hasBias);
        }

        public static PDNConv pdn_conv(long inChannels, long outChannels, int edgeDim, int hiddenChannels, boolean normalize, boolean hasBias) {
            return nn.pdn_conv(inChannels, outChannels, edgeDim, hiddenChannels, normalize, hasBias);
        }

        public static PDNConv PDNConv(long inChannels, long outChannels, int edgeDim, int hiddenChannels, boolean normalize, boolean hasBias) {
            return nn.PDNConv(inChannels, outChannels, edgeDim, hiddenChannels, normalize, hasBias);
        }

        public static PNAConv pna_conv(String name, long inChannels, long outChannels, String[] aggregators, String[] scalers, double avgDegree) {
            return nn.pna_conv(name, inChannels, outChannels, aggregators, scalers, avgDegree);
        }

        public static PNAConv PNAConv(String name, long inChannels, long outChannels, String[] aggregators, String[] scalers, double avgDegree) {
            return nn.PNAConv(name, inChannels, outChannels, aggregators, scalers, avgDegree);
        }

        public static PNAConv pna_conv(long inChannels, long outChannels, String[] aggregators, String[] scalers, double avgDegree) {
            return nn.pna_conv(inChannels, outChannels, aggregators, scalers, avgDegree);
        }

        public static PNAConv PNAConv(long inChannels, long outChannels, String[] aggregators, String[] scalers, double avgDegree) {
            return nn.PNAConv(inChannels, outChannels, aggregators, scalers, avgDegree);
        }

        public static PPFConv ppf_conv(String name, Module localNN, Module globalNN, boolean addSelfLoops) {
            return nn.ppf_conv(name, localNN, globalNN, addSelfLoops);
        }

        public static PPFConv PPFConv(String name, Module localNN, Module globalNN, boolean addSelfLoops) {
            return nn.PPFConv(name, localNN, globalNN, addSelfLoops);
        }

        public static PPFConv ppf_conv(Module localNN, Module globalNN, boolean addSelfLoops) {
            return nn.ppf_conv(localNN, globalNN, addSelfLoops);
        }

        public static PPFConv PPFConv(Module localNN, Module globalNN, boolean addSelfLoops) {
            return nn.PPFConv(localNN, globalNN, addSelfLoops);
        }

        public static PointGNNConv point_gnn_conv(String name, Module mlpH, Module mlpF, Module mlpG) {
            return nn.point_gnn_conv(name, mlpH, mlpF, mlpG);
        }

        public static PointGNNConv PointGNNConv(String name, Module mlpH, Module mlpF, Module mlpG) {
            return nn.PointGNNConv(name, mlpH, mlpF, mlpG);
        }

        public static PointGNNConv point_gnn_conv(Module mlpH, Module mlpF, Module mlpG) {
            return nn.point_gnn_conv(mlpH, mlpF, mlpG);
        }

        public static PointGNNConv PointGNNConv(Module mlpH, Module mlpF, Module mlpG) {
            return nn.PointGNNConv(mlpH, mlpF, mlpG);
        }

        public static PointGNNConv point_gnn_conv(String name, Module mlpH, Module mlpF, Module mlpG, String aggr) {
            return nn.point_gnn_conv(name, mlpH, mlpF, mlpG, aggr);
        }

        public static PointGNNConv PointGNNConv(String name, Module mlpH, Module mlpF, Module mlpG, String aggr) {
            return nn.PointGNNConv(name, mlpH, mlpF, mlpG, aggr);
        }

        public static PointGNNConv point_gnn_conv(Module mlpH, Module mlpF, Module mlpG, String aggr) {
            return nn.point_gnn_conv(mlpH, mlpF, mlpG, aggr);
        }

        public static PointGNNConv PointGNNConv(Module mlpH, Module mlpF, Module mlpG, String aggr) {
            return nn.PointGNNConv(mlpH, mlpF, mlpG, aggr);
        }

        public static PointGNNConv point_gnn_conv(String name, SequentialImpl mlpH, SequentialImpl mlpF, SequentialImpl mlpG) {
            return nn.point_gnn_conv(name, mlpH, mlpF, mlpG);
        }

        public static PointGNNConv PointGNNConv(String name, SequentialImpl mlpH, SequentialImpl mlpF, SequentialImpl mlpG) {
            return nn.PointGNNConv(name, mlpH, mlpF, mlpG);
        }

        public static PointGNNConv point_gnn_conv(SequentialImpl mlpH, SequentialImpl mlpF, SequentialImpl mlpG) {
            return nn.point_gnn_conv(mlpH, mlpF, mlpG);
        }

        public static PointGNNConv PointGNNConv(SequentialImpl mlpH, SequentialImpl mlpF, SequentialImpl mlpG) {
            return nn.PointGNNConv(mlpH, mlpF, mlpG);
        }

        public static PointNetConv point_net_conv(String name, SequentialImpl localNN, SequentialImpl globalNN, boolean addSelfLoops) {
            return nn.point_net_conv(name, localNN, globalNN, addSelfLoops);
        }

        public static PointNetConv PointNetConv(String name, SequentialImpl localNN, SequentialImpl globalNN, boolean addSelfLoops) {
            return nn.PointNetConv(name, localNN, globalNN, addSelfLoops);
        }

        public static PointNetConv point_net_conv(SequentialImpl localNN, SequentialImpl globalNN, boolean addSelfLoops) {
            return nn.point_net_conv(localNN, globalNN, addSelfLoops);
        }

        public static PointNetConv PointNetConv(SequentialImpl localNN, SequentialImpl globalNN, boolean addSelfLoops) {
            return nn.PointNetConv(localNN, globalNN, addSelfLoops);
        }

        public static PointTransformerConv point_transformer_conv(String name, long inChannels, long outChannels, Module posNN, Module attnNN) {
            return nn.point_transformer_conv(name, inChannels, outChannels, posNN, attnNN);
        }

        public static PointTransformerConv PointTransformerConv(String name, long inChannels, long outChannels, Module posNN, Module attnNN) {
            return nn.PointTransformerConv(name, inChannels, outChannels, posNN, attnNN);
        }

        public static PointTransformerConv point_transformer_conv(long inChannels, long outChannels, Module posNN, Module attnNN) {
            return nn.point_transformer_conv(inChannels, outChannels, posNN, attnNN);
        }

        public static PointTransformerConv PointTransformerConv(long inChannels, long outChannels, Module posNN, Module attnNN) {
            return nn.PointTransformerConv(inChannels, outChannels, posNN, attnNN);
        }

        public static PointTransformerConv point_transformer_conv(String name, long inChannels, long outChannels, long posDim, Module posNN, Module attnNN) {
            return nn.point_transformer_conv(name, inChannels, outChannels, posDim, posNN, attnNN);
        }

        public static PointTransformerConv PointTransformerConv(String name, long inChannels, long outChannels, long posDim, Module posNN, Module attnNN) {
            return nn.PointTransformerConv(name, inChannels, outChannels, posDim, posNN, attnNN);
        }

        public static PointTransformerConv point_transformer_conv(long inChannels, long outChannels, long posDim, Module posNN, Module attnNN) {
            return nn.point_transformer_conv(inChannels, outChannels, posDim, posNN, attnNN);
        }

        public static PointTransformerConv PointTransformerConv(long inChannels, long outChannels, long posDim, Module posNN, Module attnNN) {
            return nn.PointTransformerConv(inChannels, outChannels, posDim, posNN, attnNN);
        }

        public static RGATConv rgat_conv(String name, long inChannels, long outChannels, int numRelations, int heads, boolean concat) {
            return nn.rgat_conv(name, inChannels, outChannels, numRelations, heads, concat);
        }

        public static RGATConv RGATConv(String name, long inChannels, long outChannels, int numRelations, int heads, boolean concat) {
            return nn.RGATConv(name, inChannels, outChannels, numRelations, heads, concat);
        }

        public static RGATConv rgat_conv(long inChannels, long outChannels, int numRelations, int heads, boolean concat) {
            return nn.rgat_conv(inChannels, outChannels, numRelations, heads, concat);
        }

        public static RGATConv RGATConv(long inChannels, long outChannels, int numRelations, int heads, boolean concat) {
            return nn.RGATConv(inChannels, outChannels, numRelations, heads, concat);
        }

        public static RGCNConv rgcn_conv(String name, long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias) {
            return nn.rgcn_conv(name, inChannels, outChannels, numRelations, rootWeight, hasBias);
        }

        public static RGCNConv RGCNConv(String name, long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias) {
            return nn.RGCNConv(name, inChannels, outChannels, numRelations, rootWeight, hasBias);
        }

        public static RGCNConv rgcn_conv(long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias) {
            return nn.rgcn_conv(inChannels, outChannels, numRelations, rootWeight, hasBias);
        }

        public static RGCNConv RGCNConv(long inChannels, long outChannels, int numRelations, boolean rootWeight, boolean hasBias) {
            return nn.RGCNConv(inChannels, outChannels, numRelations, rootWeight, hasBias);
        }

        public static ResGatedGraphConv res_gated_graph_conv(String name, long inChannels, long outChannels) {
            return nn.res_gated_graph_conv(name, inChannels, outChannels);
        }

        public static ResGatedGraphConv ResGatedGraphConv(String name, long inChannels, long outChannels) {
            return nn.ResGatedGraphConv(name, inChannels, outChannels);
        }

        public static ResGatedGraphConv res_gated_graph_conv(long inChannels, long outChannels) {
            return nn.res_gated_graph_conv(inChannels, outChannels);
        }

        public static ResGatedGraphConv ResGatedGraphConv(long inChannels, long outChannels) {
            return nn.ResGatedGraphConv(inChannels, outChannels);
        }

        public static ResGatedGraphConv res_gated_graph_conv(String name, long inChannels, long outChannels, Integer edgeDim, boolean rootWeight, boolean hasBias) {
            return nn.res_gated_graph_conv(name, inChannels, outChannels, edgeDim, rootWeight, hasBias);
        }

        public static ResGatedGraphConv ResGatedGraphConv(String name, long inChannels, long outChannels, Integer edgeDim, boolean rootWeight, boolean hasBias) {
            return nn.ResGatedGraphConv(name, inChannels, outChannels, edgeDim, rootWeight, hasBias);
        }

        public static ResGatedGraphConv res_gated_graph_conv(long inChannels, long outChannels, Integer edgeDim, boolean rootWeight, boolean hasBias) {
            return nn.res_gated_graph_conv(inChannels, outChannels, edgeDim, rootWeight, hasBias);
        }

        public static ResGatedGraphConv ResGatedGraphConv(long inChannels, long outChannels, Integer edgeDim, boolean rootWeight, boolean hasBias) {
            return nn.ResGatedGraphConv(inChannels, outChannels, edgeDim, rootWeight, hasBias);
        }

        public static SAGEConv sage_conv(String name, long inDim, long outDim) {
            return nn.sage_conv(name, inDim, outDim);
        }

        public static SAGEConv SAGEConv(String name, long inDim, long outDim) {
            return nn.SAGEConv(name, inDim, outDim);
        }

        public static SAGEConv sage_conv(long inDim, long outDim) {
            return nn.sage_conv(inDim, outDim);
        }

        public static SAGEConv SAGEConv(long inDim, long outDim) {
            return nn.SAGEConv(inDim, outDim);
        }

        public static SAGEConv sage_conv(String name, long inDim, long outDim, boolean normalize, boolean bias) {
            return nn.sage_conv(name, inDim, outDim, normalize, bias);
        }

        public static SAGEConv SAGEConv(String name, long inDim, long outDim, boolean normalize, boolean bias) {
            return nn.SAGEConv(name, inDim, outDim, normalize, bias);
        }

        public static SAGEConv sage_conv(long inDim, long outDim, boolean normalize, boolean bias) {
            return nn.sage_conv(inDim, outDim, normalize, bias);
        }

        public static SAGEConv SAGEConv(long inDim, long outDim, boolean normalize, boolean bias) {
            return nn.SAGEConv(inDim, outDim, normalize, bias);
        }

        public static SAGEConv sage_conv(String name, long inDim, long outDim, boolean normalize, boolean bias, boolean rootWeight, boolean applyRelu) {
            return nn.sage_conv(name, inDim, outDim, normalize, bias, rootWeight, applyRelu);
        }

        public static SAGEConv SAGEConv(String name, long inDim, long outDim, boolean normalize, boolean bias, boolean rootWeight, boolean applyRelu) {
            return nn.SAGEConv(name, inDim, outDim, normalize, bias, rootWeight, applyRelu);
        }

        public static SAGEConv sage_conv(long inDim, long outDim, boolean normalize, boolean bias, boolean rootWeight, boolean applyRelu) {
            return nn.sage_conv(inDim, outDim, normalize, bias, rootWeight, applyRelu);
        }

        public static SAGEConv SAGEConv(long inDim, long outDim, boolean normalize, boolean bias, boolean rootWeight, boolean applyRelu) {
            return nn.SAGEConv(inDim, outDim, normalize, bias, rootWeight, applyRelu);
        }

        public static SAGEConvV2 sage_conv_v2(String name, long inDimSrc, long outDim) {
            return nn.sage_conv_v2(name, inDimSrc, outDim);
        }

        public static SAGEConvV2 SAGEConvV2(String name, long inDimSrc, long outDim) {
            return nn.SAGEConvV2(name, inDimSrc, outDim);
        }

        public static SAGEConvV2 sage_conv_v2(long inDimSrc, long outDim) {
            return nn.sage_conv_v2(inDimSrc, outDim);
        }

        public static SAGEConvV2 SAGEConvV2(long inDimSrc, long outDim) {
            return nn.SAGEConvV2(inDimSrc, outDim);
        }

        public static SAGEConvV2 sage_conv_v2(String name, long inDimSrc, long inDimDst, long outDim) {
            return nn.sage_conv_v2(name, inDimSrc, inDimDst, outDim);
        }

        public static SAGEConvV2 SAGEConvV2(String name, long inDimSrc, long inDimDst, long outDim) {
            return nn.SAGEConvV2(name, inDimSrc, inDimDst, outDim);
        }

        public static SAGEConvV2 sage_conv_v2(long inDimSrc, long inDimDst, long outDim) {
            return nn.sage_conv_v2(inDimSrc, inDimDst, outDim);
        }

        public static SAGEConvV2 SAGEConvV2(long inDimSrc, long inDimDst, long outDim) {
            return nn.SAGEConvV2(inDimSrc, inDimDst, outDim);
        }

        public static SAGEConvV2 sage_conv_v2(String name, long inDimSrc, long inDimDst, long outDim, boolean normalize, boolean bias) {
            return nn.sage_conv_v2(name, inDimSrc, inDimDst, outDim, normalize, bias);
        }

        public static SAGEConvV2 SAGEConvV2(String name, long inDimSrc, long inDimDst, long outDim, boolean normalize, boolean bias) {
            return nn.SAGEConvV2(name, inDimSrc, inDimDst, outDim, normalize, bias);
        }

        public static SAGEConvV2 sage_conv_v2(long inDimSrc, long inDimDst, long outDim, boolean normalize, boolean bias) {
            return nn.sage_conv_v2(inDimSrc, inDimDst, outDim, normalize, bias);
        }

        public static SAGEConvV2 SAGEConvV2(long inDimSrc, long inDimDst, long outDim, boolean normalize, boolean bias) {
            return nn.SAGEConvV2(inDimSrc, inDimDst, outDim, normalize, bias);
        }

        public static SAGEConvV3 sage_conv_v3(String name, long inChannels, long outChannels) {
            return nn.sage_conv_v3(name, inChannels, outChannels);
        }

        public static SAGEConvV3 SAGEConvV3(String name, long inChannels, long outChannels) {
            return nn.SAGEConvV3(name, inChannels, outChannels);
        }

        public static SAGEConvV3 sage_conv_v3(long inChannels, long outChannels) {
            return nn.sage_conv_v3(inChannels, outChannels);
        }

        public static SAGEConvV3 SAGEConvV3(long inChannels, long outChannels) {
            return nn.SAGEConvV3(inChannels, outChannels);
        }

        public static SAGEConvV3 sage_conv_v3(String name, long[] inChannels, long outChannels) {
            return nn.sage_conv_v3(name, inChannels, outChannels);
        }

        public static SAGEConvV3 SAGEConvV3(String name, long[] inChannels, long outChannels) {
            return nn.SAGEConvV3(name, inChannels, outChannels);
        }

        public static SAGEConvV3 sage_conv_v3(long[] inChannels, long outChannels) {
            return nn.sage_conv_v3(inChannels, outChannels);
        }

        public static SAGEConvV3 SAGEConvV3(long[] inChannels, long outChannels) {
            return nn.SAGEConvV3(inChannels, outChannels);
        }

        public static SAGEConvV3 sage_conv_v3(String name, long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
            return nn.sage_conv_v3(name, inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
        }

        public static SAGEConvV3 SAGEConvV3(String name, long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
            return nn.SAGEConvV3(name, inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
        }

        public static SAGEConvV3 sage_conv_v3(long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
            return nn.sage_conv_v3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
        }

        public static SAGEConvV3 SAGEConvV3(long inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
            return nn.SAGEConvV3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
        }

        public static SAGEConvV3 sage_conv_v3(String name, long[] inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
            return nn.sage_conv_v3(name, inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
        }

        public static SAGEConvV3 SAGEConvV3(String name, long[] inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
            return nn.SAGEConvV3(name, inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
        }

        public static SAGEConvV3 sage_conv_v3(long[] inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
            return nn.sage_conv_v3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
        }

        public static SAGEConvV3 SAGEConvV3(long[] inChannels, long outChannels, String aggr, boolean normalize, boolean rootWeight, boolean project, boolean bias) {
            return nn.SAGEConvV3(inChannels, outChannels, aggr, normalize, rootWeight, project, bias);
        }

        public static SGConv sg_conv(String name, long inChannels, long outChannels, int K) {
            return nn.sg_conv(name, inChannels, outChannels, K);
        }

        public static SGConv SGConv(String name, long inChannels, long outChannels, int K) {
            return nn.SGConv(name, inChannels, outChannels, K);
        }

        public static SGConv sg_conv(long inChannels, long outChannels, int K) {
            return nn.sg_conv(inChannels, outChannels, K);
        }

        public static SGConv SGConv(long inChannels, long outChannels, int K) {
            return nn.SGConv(inChannels, outChannels, K);
        }

        public static SGConv sg_conv(String name, long inChannels, long outChannels, int K, boolean addSelfLoops, boolean cached) {
            return nn.sg_conv(name, inChannels, outChannels, K, addSelfLoops, cached);
        }

        public static SGConv SGConv(String name, long inChannels, long outChannels, int K, boolean addSelfLoops, boolean cached) {
            return nn.SGConv(name, inChannels, outChannels, K, addSelfLoops, cached);
        }

        public static SGConv sg_conv(long inChannels, long outChannels, int K, boolean addSelfLoops, boolean cached) {
            return nn.sg_conv(inChannels, outChannels, K, addSelfLoops, cached);
        }

        public static SGConv SGConv(long inChannels, long outChannels, int K, boolean addSelfLoops, boolean cached) {
            return nn.SGConv(inChannels, outChannels, K, addSelfLoops, cached);
        }

        public static SSGConv ssg_conv(String name, long inChannels, long outChannels, double alpha, int K) {
            return nn.ssg_conv(name, inChannels, outChannels, alpha, K);
        }

        public static SSGConv SSGConv(String name, long inChannels, long outChannels, double alpha, int K) {
            return nn.SSGConv(name, inChannels, outChannels, alpha, K);
        }

        public static SSGConv ssg_conv(long inChannels, long outChannels, double alpha, int K) {
            return nn.ssg_conv(inChannels, outChannels, alpha, K);
        }

        public static SSGConv SSGConv(long inChannels, long outChannels, double alpha, int K) {
            return nn.SSGConv(inChannels, outChannels, alpha, K);
        }

        public static SSGConv ssg_conv(String name, long inChannels, long outChannels, double alpha, int K, boolean hasBias) {
            return nn.ssg_conv(name, inChannels, outChannels, alpha, K, hasBias);
        }

        public static SSGConv SSGConv(String name, long inChannels, long outChannels, double alpha, int K, boolean hasBias) {
            return nn.SSGConv(name, inChannels, outChannels, alpha, K, hasBias);
        }

        public static SSGConv ssg_conv(long inChannels, long outChannels, double alpha, int K, boolean hasBias) {
            return nn.ssg_conv(inChannels, outChannels, alpha, K, hasBias);
        }

        public static SSGConv SSGConv(long inChannels, long outChannels, double alpha, int K, boolean hasBias) {
            return nn.SSGConv(inChannels, outChannels, alpha, K, hasBias);
        }

        public static SSGConv ssg_conv(String name, long inChannels, long outChannels, double alpha, int K, boolean hasBias, boolean addSelfLoops) {
            return nn.ssg_conv(name, inChannels, outChannels, alpha, K, hasBias, addSelfLoops);
        }

        public static SSGConv SSGConv(String name, long inChannels, long outChannels, double alpha, int K, boolean hasBias, boolean addSelfLoops) {
            return nn.SSGConv(name, inChannels, outChannels, alpha, K, hasBias, addSelfLoops);
        }

        public static SSGConv ssg_conv(long inChannels, long outChannels, double alpha, int K, boolean hasBias, boolean addSelfLoops) {
            return nn.ssg_conv(inChannels, outChannels, alpha, K, hasBias, addSelfLoops);
        }

        public static SSGConv SSGConv(long inChannels, long outChannels, double alpha, int K, boolean hasBias, boolean addSelfLoops) {
            return nn.SSGConv(inChannels, outChannels, alpha, K, hasBias, addSelfLoops);
        }

        public static SignedConv signed_conv(String name, long inChannels, long outChannels, boolean firstAggr, boolean hasBias) {
            return nn.signed_conv(name, inChannels, outChannels, firstAggr, hasBias);
        }

        public static SignedConv SignedConv(String name, long inChannels, long outChannels, boolean firstAggr, boolean hasBias) {
            return nn.SignedConv(name, inChannels, outChannels, firstAggr, hasBias);
        }

        public static SignedConv signed_conv(long inChannels, long outChannels, boolean firstAggr, boolean hasBias) {
            return nn.signed_conv(inChannels, outChannels, firstAggr, hasBias);
        }

        public static SignedConv SignedConv(long inChannels, long outChannels, boolean firstAggr, boolean hasBias) {
            return nn.SignedConv(inChannels, outChannels, firstAggr, hasBias);
        }

        public static SimpleConv simple_conv(String name) {
            return nn.simple_conv(name);
        }

        public static SimpleConv SimpleConv(String name) {
            return nn.SimpleConv(name);
        }

        public static SimpleConv simple_conv() {
            return nn.simple_conv();
        }

        public static SimpleConv SimpleConv() {
            return nn.SimpleConv();
        }

        public static SimpleConv simple_conv(String name, String aggr) {
            return nn.simple_conv(name, aggr);
        }

        public static SimpleConv SimpleConv(String name, String aggr) {
            return nn.SimpleConv(name, aggr);
        }

        public static SimpleConv simple_conv(String name, String aggr, String combineRoot) {
            return nn.simple_conv(name, aggr, combineRoot);
        }

        public static SimpleConv SimpleConv(String name, String aggr, String combineRoot) {
            return nn.SimpleConv(name, aggr, combineRoot);
        }

        public static SplineConv spline_conv(String name, long inChannels, long outChannels, int dim, int kernelSize) {
            return nn.spline_conv(name, inChannels, outChannels, dim, kernelSize);
        }

        public static SplineConv SplineConv(String name, long inChannels, long outChannels, int dim, int kernelSize) {
            return nn.SplineConv(name, inChannels, outChannels, dim, kernelSize);
        }

        public static SplineConv spline_conv(long inChannels, long outChannels, int dim, int kernelSize) {
            return nn.spline_conv(inChannels, outChannels, dim, kernelSize);
        }

        public static SplineConv SplineConv(long inChannels, long outChannels, int dim, int kernelSize) {
            return nn.SplineConv(inChannels, outChannels, dim, kernelSize);
        }

        public static SplineConv spline_conv(String name, long inChannels, long outChannels, int dim, int kernelSize, int degree, boolean rootWeight, boolean hasBias) {
            return nn.spline_conv(name, inChannels, outChannels, dim, kernelSize, degree, rootWeight, hasBias);
        }

        public static SplineConv SplineConv(String name, long inChannels, long outChannels, int dim, int kernelSize, int degree, boolean rootWeight, boolean hasBias) {
            return nn.SplineConv(name, inChannels, outChannels, dim, kernelSize, degree, rootWeight, hasBias);
        }

        public static SplineConv spline_conv(long inChannels, long outChannels, int dim, int kernelSize, int degree, boolean rootWeight, boolean hasBias) {
            return nn.spline_conv(inChannels, outChannels, dim, kernelSize, degree, rootWeight, hasBias);
        }

        public static SplineConv SplineConv(long inChannels, long outChannels, int dim, int kernelSize, int degree, boolean rootWeight, boolean hasBias) {
            return nn.SplineConv(inChannels, outChannels, dim, kernelSize, degree, rootWeight, hasBias);
        }

        public static SuperGATConv super_gat_conv(String name, long inChannels, long outChannels, int heads, boolean concat, String attentionType) {
            return nn.super_gat_conv(name, inChannels, outChannels, heads, concat, attentionType);
        }

        public static SuperGATConv SuperGATConv(String name, long inChannels, long outChannels, int heads, boolean concat, String attentionType) {
            return nn.SuperGATConv(name, inChannels, outChannels, heads, concat, attentionType);
        }

        public static SuperGATConv super_gat_conv(long inChannels, long outChannels, int heads, boolean concat, String attentionType) {
            return nn.super_gat_conv(inChannels, outChannels, heads, concat, attentionType);
        }

        public static SuperGATConv SuperGATConv(long inChannels, long outChannels, int heads, boolean concat, String attentionType) {
            return nn.SuperGATConv(inChannels, outChannels, heads, concat, attentionType);
        }

        public static TAGConv tag_conv(String name, long inChannels, long outChannels, int K) {
            return nn.tag_conv(name, inChannels, outChannels, K);
        }

        public static TAGConv TAGConv(String name, long inChannels, long outChannels, int K) {
            return nn.TAGConv(name, inChannels, outChannels, K);
        }

        public static TAGConv tag_conv(long inChannels, long outChannels, int K) {
            return nn.tag_conv(inChannels, outChannels, K);
        }

        public static TAGConv TAGConv(long inChannels, long outChannels, int K) {
            return nn.TAGConv(inChannels, outChannels, K);
        }

        public static TAGConv tag_conv(String name, long inChannels, long outChannels, int K, boolean normalize, boolean addSelfLoops) {
            return nn.tag_conv(name, inChannels, outChannels, K, normalize, addSelfLoops);
        }

        public static TAGConv TAGConv(String name, long inChannels, long outChannels, int K, boolean normalize, boolean addSelfLoops) {
            return nn.TAGConv(name, inChannels, outChannels, K, normalize, addSelfLoops);
        }

        public static TAGConv tag_conv(long inChannels, long outChannels, int K, boolean normalize, boolean addSelfLoops) {
            return nn.tag_conv(inChannels, outChannels, K, normalize, addSelfLoops);
        }

        public static TAGConv TAGConv(long inChannels, long outChannels, int K, boolean normalize, boolean addSelfLoops) {
            return nn.TAGConv(inChannels, outChannels, K, normalize, addSelfLoops);
        }

        public static TransformerConv transformer_conv(String name, long inChannels, long outChannels, long heads) {
            return nn.transformer_conv(name, inChannels, outChannels, heads);
        }

        public static TransformerConv TransformerConv(String name, long inChannels, long outChannels, long heads) {
            return nn.TransformerConv(name, inChannels, outChannels, heads);
        }

        public static TransformerConv transformer_conv(long inChannels, long outChannels, long heads) {
            return nn.transformer_conv(inChannels, outChannels, heads);
        }

        public static TransformerConv TransformerConv(long inChannels, long outChannels, long heads) {
            return nn.TransformerConv(inChannels, outChannels, heads);
        }

        public static TransformerConv transformer_conv(String name, long inChannels, long outChannels, long heads, boolean concat, boolean rootWeight, double beta) {
            return nn.transformer_conv(name, inChannels, outChannels, heads, concat, rootWeight, beta);
        }

        public static TransformerConv TransformerConv(String name, long inChannels, long outChannels, long heads, boolean concat, boolean rootWeight, double beta) {
            return nn.TransformerConv(name, inChannels, outChannels, heads, concat, rootWeight, beta);
        }

        public static TransformerConv transformer_conv(long inChannels, long outChannels, long heads, boolean concat, boolean rootWeight, double beta) {
            return nn.transformer_conv(inChannels, outChannels, heads, concat, rootWeight, beta);
        }

        public static TransformerConv TransformerConv(long inChannels, long outChannels, long heads, boolean concat, boolean rootWeight, double beta) {
            return nn.TransformerConv(inChannels, outChannels, heads, concat, rootWeight, beta);
        }

        public static TransformerConvV2 transformer_conv_v2(String name, long inChannels, long outChannels, long heads) {
            return nn.transformer_conv_v2(name, inChannels, outChannels, heads);
        }

        public static TransformerConvV2 TransformerConvV2(String name, long inChannels, long outChannels, long heads) {
            return nn.TransformerConvV2(name, inChannels, outChannels, heads);
        }

        public static TransformerConvV2 transformer_conv_v2(long inChannels, long outChannels, long heads) {
            return nn.transformer_conv_v2(inChannels, outChannels, heads);
        }

        public static TransformerConvV2 TransformerConvV2(long inChannels, long outChannels, long heads) {
            return nn.TransformerConvV2(inChannels, outChannels, heads);
        }

        public static WLConv wl_conv(String name) {
            return nn.wl_conv(name);
        }

        public static WLConv WLConv(String name) {
            return nn.WLConv(name);
        }

        public static WLConv wl_conv() {
            return nn.wl_conv();
        }

        public static WLConv WLConv() {
            return nn.WLConv();
        }

        public static WLConvContinuous wl_conv_continuous(String name) {
            return nn.wl_conv_continuous(name);
        }

        public static WLConvContinuous WLConvContinuous(String name) {
            return nn.WLConvContinuous(name);
        }

        public static WLConvContinuous wl_conv_continuous() {
            return nn.wl_conv_continuous();
        }

        public static WLConvContinuous WLConvContinuous() {
            return nn.WLConvContinuous();
        }

        public static XConv x_conv(String name, long inChannels, long outChannels, int dim, int kernelSize, Integer hiddenChannels, int dilation, boolean hasBias) {
            return nn.x_conv(name, inChannels, outChannels, dim, kernelSize, hiddenChannels, dilation, hasBias);
        }

        public static XConv XConv(String name, long inChannels, long outChannels, int dim, int kernelSize, Integer hiddenChannels, int dilation, boolean hasBias) {
            return nn.XConv(name, inChannels, outChannels, dim, kernelSize, hiddenChannels, dilation, hasBias);
        }

        public static XConv x_conv(long inChannels, long outChannels, int dim, int kernelSize, Integer hiddenChannels, int dilation, boolean hasBias) {
            return nn.x_conv(inChannels, outChannels, dim, kernelSize, hiddenChannels, dilation, hasBias);
        }

        public static XConv XConv(long inChannels, long outChannels, int dim, int kernelSize, Integer hiddenChannels, int dilation, boolean hasBias) {
            return nn.XConv(inChannels, outChannels, dim, kernelSize, hiddenChannels, dilation, hasBias);
        }

        public static TransE trans_e(String name, long numNodes, long numRels, long hiddenChannels) {
            return nn.trans_e(name, numNodes, numRels, hiddenChannels);
        }

        public static TransE TransE(String name, long numNodes, long numRels, long hiddenChannels) {
            return nn.TransE(name, numNodes, numRels, hiddenChannels);
        }

        public static TransE trans_e(long numNodes, long numRels, long hiddenChannels) {
            return nn.trans_e(numNodes, numRels, hiddenChannels);
        }

        public static TransE TransE(long numNodes, long numRels, long hiddenChannels) {
            return nn.TransE(numNodes, numRels, hiddenChannels);
        }

        public static TransE trans_e(String name, long numNodes, long numRels, long hiddenChannels, long p) {
            return nn.trans_e(name, numNodes, numRels, hiddenChannels, p);
        }

        public static TransE TransE(String name, long numNodes, long numRels, long hiddenChannels, long p) {
            return nn.TransE(name, numNodes, numRels, hiddenChannels, p);
        }

        public static TransE trans_e(long numNodes, long numRels, long hiddenChannels, long p) {
            return nn.trans_e(numNodes, numRels, hiddenChannels, p);
        }

        public static TransE TransE(long numNodes, long numRels, long hiddenChannels, long p) {
            return nn.TransE(numNodes, numRels, hiddenChannels, p);
        }

        public static DistMult dist_mult(String name, long numNodes, long numRels, long hiddenChannels) {
            return nn.dist_mult(name, numNodes, numRels, hiddenChannels);
        }

        public static DistMult DistMult(String name, long numNodes, long numRels, long hiddenChannels) {
            return nn.DistMult(name, numNodes, numRels, hiddenChannels);
        }

        public static DistMult dist_mult(long numNodes, long numRels, long hiddenChannels) {
            return nn.dist_mult(numNodes, numRels, hiddenChannels);
        }

        public static DistMult DistMult(long numNodes, long numRels, long hiddenChannels) {
            return nn.DistMult(numNodes, numRels, hiddenChannels);
        }

        public static ComplEx complex(String name, long numNodes, long numRels, long hiddenChannels) {
            return nn.complex(name, numNodes, numRels, hiddenChannels);
        }

        public static ComplEx ComplEx(String name, long numNodes, long numRels, long hiddenChannels) {
            return nn.ComplEx(name, numNodes, numRels, hiddenChannels);
        }

        public static ComplEx complex(long numNodes, long numRels, long hiddenChannels) {
            return nn.complex(numNodes, numRels, hiddenChannels);
        }

        public static ComplEx ComplEx(long numNodes, long numRels, long hiddenChannels) {
            return nn.ComplEx(numNodes, numRels, hiddenChannels);
        }

        public static RotatE rotate(String name, long numNodes, long numRels, long hiddenChannels) {
            return nn.rotate(name, numNodes, numRels, hiddenChannels);
        }

        public static RotatE RotatE(String name, long numNodes, long numRels, long hiddenChannels) {
            return nn.RotatE(name, numNodes, numRels, hiddenChannels);
        }

        public static RotatE rotate(long numNodes, long numRels, long hiddenChannels) {
            return nn.rotate(numNodes, numRels, hiddenChannels);
        }

        public static RotatE RotatE(long numNodes, long numRels, long hiddenChannels) {
            return nn.RotatE(numNodes, numRels, hiddenChannels);
        }

        public static RotatE rotate(String name, long numNodes, long numRels, long hiddenChannels, double phaseInit) {
            return nn.rotate(name, numNodes, numRels, hiddenChannels, phaseInit);
        }

        public static RotatE RotatE(String name, long numNodes, long numRels, long hiddenChannels, double phaseInit) {
            return nn.RotatE(name, numNodes, numRels, hiddenChannels, phaseInit);
        }

        public static RotatE rotate(long numNodes, long numRels, long hiddenChannels, double phaseInit) {
            return nn.rotate(numNodes, numRels, hiddenChannels, phaseInit);
        }

        public static RotatE RotatE(long numNodes, long numRels, long hiddenChannels, double phaseInit) {
            return nn.RotatE(numNodes, numRels, hiddenChannels, phaseInit);
        }

        public static ARGA arga(String name, GenericModule encoder, GenericModule discriminator) {
            return nn.arga(name, encoder, discriminator);
        }

        public static ARGA ARGA(String name, GenericModule encoder, GenericModule discriminator) {
            return nn.ARGA(name, encoder, discriminator);
        }

        public static ARGA arga(GenericModule encoder, GenericModule discriminator) {
            return nn.arga(encoder, discriminator);
        }

        public static ARGA ARGA(GenericModule encoder, GenericModule discriminator) {
            return nn.ARGA(encoder, discriminator);
        }

        public static ARLinkPredictor ar_link_predictor(String name, long numNodes, long dim, double margin) {
            return nn.ar_link_predictor(name, numNodes, dim, margin);
        }

        public static ARLinkPredictor ARLinkPredictor(String name, long numNodes, long dim, double margin) {
            return nn.ARLinkPredictor(name, numNodes, dim, margin);
        }

        public static ARLinkPredictor ar_link_predictor(long numNodes, long dim, double margin) {
            return nn.ar_link_predictor(numNodes, dim, margin);
        }

        public static ARLinkPredictor ARLinkPredictor(long numNodes, long dim, double margin) {
            return nn.ARLinkPredictor(numNodes, dim, margin);
        }

        public static DeepGCNLayer deep_gcn_layer(String name, Module conv, Module norm, Module act, double dropout) {
            return nn.deep_gcn_layer(name, conv, norm, act, dropout);
        }

        public static DeepGCNLayer DeepGCNLayer(String name, Module conv, Module norm, Module act, double dropout) {
            return nn.DeepGCNLayer(name, conv, norm, act, dropout);
        }

        public static DeepGCNLayer deep_gcn_layer(Module conv, Module norm, Module act, double dropout) {
            return nn.deep_gcn_layer(conv, norm, act, dropout);
        }

        public static DeepGCNLayer DeepGCNLayer(Module conv, Module norm, Module act, double dropout) {
            return nn.DeepGCNLayer(conv, norm, act, dropout);
        }

        public static DeepGraphInfomax deep_graph_infomax(String name, Module encoder, long hiddenDim) {
            return nn.deep_graph_infomax(name, encoder, hiddenDim);
        }

        public static DeepGraphInfomax DeepGraphInfomax(String name, Module encoder, long hiddenDim) {
            return nn.DeepGraphInfomax(name, encoder, hiddenDim);
        }

        public static DeepGraphInfomax deep_graph_infomax(Module encoder, long hiddenDim) {
            return nn.deep_graph_infomax(encoder, hiddenDim);
        }

        public static DeepGraphInfomax DeepGraphInfomax(Module encoder, long hiddenDim) {
            return nn.DeepGraphInfomax(encoder, hiddenDim);
        }

        public static EdgeCNN edge_cnn(String name, long inChannels, long outChannels, int k) {
            return nn.edge_cnn(name, inChannels, outChannels, k);
        }

        public static EdgeCNN EdgeCNN(String name, long inChannels, long outChannels, int k) {
            return nn.EdgeCNN(name, inChannels, outChannels, k);
        }

        public static EdgeCNN edge_cnn(long inChannels, long outChannels, int k) {
            return nn.edge_cnn(inChannels, outChannels, k);
        }

        public static EdgeCNN EdgeCNN(long inChannels, long outChannels, int k) {
            return nn.EdgeCNN(inChannels, outChannels, k);
        }

        public static GAE gae(String name, Module encoder) {
            return nn.gae(name, encoder);
        }

        public static GAE GAE(String name, Module encoder) {
            return nn.GAE(name, encoder);
        }

        public static GAE gae(Module encoder) {
            return nn.gae(encoder);
        }

        public static GAE GAE(Module encoder) {
            return nn.GAE(encoder);
        }

        public static GAE gae(String name, Module encoder, InnerProductDecoder decoder) {
            return nn.gae(name, encoder, decoder);
        }

        public static GAE GAE(String name, Module encoder, InnerProductDecoder decoder) {
            return nn.GAE(name, encoder, decoder);
        }

        public static GAE gae(Module encoder, InnerProductDecoder decoder) {
            return nn.gae(encoder, decoder);
        }

        public static GAE GAE(Module encoder, InnerProductDecoder decoder) {
            return nn.GAE(encoder, decoder);
        }

        public static GAT gat(String name, long inChannels, long hiddenChannels, long outChannels, long heads, long outHeads, double dropout) {
            return nn.gat(name, inChannels, hiddenChannels, outChannels, heads, outHeads, dropout);
        }

        public static GAT GAT(String name, long inChannels, long hiddenChannels, long outChannels, long heads, long outHeads, double dropout) {
            return nn.GAT(name, inChannels, hiddenChannels, outChannels, heads, outHeads, dropout);
        }

        public static GAT gat(long inChannels, long hiddenChannels, long outChannels, long heads, long outHeads, double dropout) {
            return nn.gat(inChannels, hiddenChannels, outChannels, heads, outHeads, dropout);
        }

        public static GAT GAT(long inChannels, long hiddenChannels, long outChannels, long heads, long outHeads, double dropout) {
            return nn.GAT(inChannels, hiddenChannels, outChannels, heads, outHeads, dropout);
        }

        public static GCNEncoder gcn_encoder(String name, long in, long out) {
            return nn.gcn_encoder(name, in, out);
        }

        public static GCNEncoder GCNEncoder(String name, long in, long out) {
            return nn.GCNEncoder(name, in, out);
        }

        public static GCNEncoder gcn_encoder(long in, long out) {
            return nn.gcn_encoder(in, out);
        }

        public static GCNEncoder GCNEncoder(long in, long out) {
            return nn.GCNEncoder(in, out);
        }

        public static GIN gin(String name, long inChannels, long hiddenChannels, long outChannels, int numLayers, double dropout) {
            return nn.gin(name, inChannels, hiddenChannels, outChannels, numLayers, dropout);
        }

        public static GIN GIN(String name, long inChannels, long hiddenChannels, long outChannels, int numLayers, double dropout) {
            return nn.GIN(name, inChannels, hiddenChannels, outChannels, numLayers, dropout);
        }

        public static GIN gin(long inChannels, long hiddenChannels, long outChannels, int numLayers, double dropout) {
            return nn.gin(inChannels, hiddenChannels, outChannels, numLayers, dropout);
        }

        public static GIN GIN(long inChannels, long hiddenChannels, long outChannels, int numLayers, double dropout) {
            return nn.GIN(inChannels, hiddenChannels, outChannels, numLayers, dropout);
        }

        public static GraphUNet graph_u_net(String name, long inChan, long hiddenChan, long outChan, double poolRatio) {
            return nn.graph_u_net(name, inChan, hiddenChan, outChan, poolRatio);
        }

        public static GraphUNet GraphUNet(String name, long inChan, long hiddenChan, long outChan, double poolRatio) {
            return nn.GraphUNet(name, inChan, hiddenChan, outChan, poolRatio);
        }

        public static GraphUNet graph_u_net(long inChan, long hiddenChan, long outChan, double poolRatio) {
            return nn.graph_u_net(inChan, hiddenChan, outChan, poolRatio);
        }

        public static GraphUNet GraphUNet(long inChan, long hiddenChan, long outChan, double poolRatio) {
            return nn.GraphUNet(inChan, hiddenChan, outChan, poolRatio);
        }

        public static GroupAddRev group_add_rev(String name, Module F, Module G, double dropout) {
            return nn.group_add_rev(name, F, G, dropout);
        }

        public static GroupAddRev GroupAddRev(String name, Module F, Module G, double dropout) {
            return nn.GroupAddRev(name, F, G, dropout);
        }

        public static GroupAddRev group_add_rev(Module F, Module G, double dropout) {
            return nn.group_add_rev(F, G, dropout);
        }

        public static GroupAddRev GroupAddRev(Module F, Module G, double dropout) {
            return nn.GroupAddRev(F, G, dropout);
        }

        public static HeteroJumpingKnowledge hetero_jumping_knowledge(String name, Set<String> nodeTypes, String mode, long channels, int numLayers) {
            return nn.hetero_jumping_knowledge(name, nodeTypes, mode, channels, numLayers);
        }

        public static HeteroJumpingKnowledge HeteroJumpingKnowledge(String name, Set<String> nodeTypes, String mode, long channels, int numLayers) {
            return nn.HeteroJumpingKnowledge(name, nodeTypes, mode, channels, numLayers);
        }

        public static HeteroJumpingKnowledge hetero_jumping_knowledge(Set<String> nodeTypes, String mode, long channels, int numLayers) {
            return nn.hetero_jumping_knowledge(nodeTypes, mode, channels, numLayers);
        }

        public static HeteroJumpingKnowledge HeteroJumpingKnowledge(Set<String> nodeTypes, String mode, long channels, int numLayers) {
            return nn.HeteroJumpingKnowledge(nodeTypes, mode, channels, numLayers);
        }

        public static InnerProductDecoder inner_product_decoder(String name) {
            return nn.inner_product_decoder(name);
        }

        public static InnerProductDecoder InnerProductDecoder(String name) {
            return nn.InnerProductDecoder(name);
        }

        public static InnerProductDecoder inner_product_decoder() {
            return nn.inner_product_decoder();
        }

        public static InnerProductDecoder InnerProductDecoder() {
            return nn.InnerProductDecoder();
        }

        public static JumpingKnowledge jumping_knowledge(String name, String mode, long channels, int numLayers) {
            return nn.jumping_knowledge(name, mode, channels, numLayers);
        }

        public static JumpingKnowledge JumpingKnowledge(String name, String mode, long channels, int numLayers) {
            return nn.JumpingKnowledge(name, mode, channels, numLayers);
        }

        public static JumpingKnowledge jumping_knowledge(String mode, long channels, int numLayers) {
            return nn.jumping_knowledge(mode, channels, numLayers);
        }

        public static JumpingKnowledge JumpingKnowledge(String mode, long channels, int numLayers) {
            return nn.JumpingKnowledge(mode, channels, numLayers);
        }

        public static LPFormer lp_former(String name, long dim) {
            return nn.lp_former(name, dim);
        }

        public static LPFormer LPFormer(String name, long dim) {
            return nn.LPFormer(name, dim);
        }

        public static LPFormer lp_former(long dim) {
            return nn.lp_former(dim);
        }

        public static LPFormer LPFormer(long dim) {
            return nn.LPFormer(dim);
        }

        public static LightGCN light_gcn(String name, long numNodes, long embeddingDim, int numLayers) {
            return nn.light_gcn(name, numNodes, embeddingDim, numLayers);
        }

        public static LightGCN LightGCN(String name, long numNodes, long embeddingDim, int numLayers) {
            return nn.LightGCN(name, numNodes, embeddingDim, numLayers);
        }

        public static LightGCN light_gcn(long numNodes, long embeddingDim, int numLayers) {
            return nn.light_gcn(numNodes, embeddingDim, numLayers);
        }

        public static LightGCN LightGCN(long numNodes, long embeddingDim, int numLayers) {
            return nn.LightGCN(numNodes, embeddingDim, numLayers);
        }

        public static MaskLabel mask_label(String name, long numClasses, long outChannels, int method) {
            return nn.mask_label(name, numClasses, outChannels, method);
        }

        public static MaskLabel MaskLabel(String name, long numClasses, long outChannels, int method) {
            return nn.MaskLabel(name, numClasses, outChannels, method);
        }

        public static MaskLabel mask_label(long numClasses, long outChannels, int method) {
            return nn.mask_label(numClasses, outChannels, method);
        }

        public static MaskLabel MaskLabel(long numClasses, long outChannels, int method) {
            return nn.MaskLabel(numClasses, outChannels, method);
        }

        public static MetaLayer meta_layer(String name, Module edgeModel, Module nodeModel, Module globalModel) {
            return nn.meta_layer(name, edgeModel, nodeModel, globalModel);
        }

        public static MetaLayer MetaLayer(String name, Module edgeModel, Module nodeModel, Module globalModel) {
            return nn.MetaLayer(name, edgeModel, nodeModel, globalModel);
        }

        public static MetaLayer meta_layer(Module edgeModel, Module nodeModel, Module globalModel) {
            return nn.meta_layer(edgeModel, nodeModel, globalModel);
        }

        public static MetaLayer MetaLayer(Module edgeModel, Module nodeModel, Module globalModel) {
            return nn.MetaLayer(edgeModel, nodeModel, globalModel);
        }

        public static MetaPath2Vec meta_path2_vec(String name, long numNodes, long embeddingDim) {
            return nn.meta_path2_vec(name, numNodes, embeddingDim);
        }

        public static MetaPath2Vec MetaPath2Vec(String name, long numNodes, long embeddingDim) {
            return nn.MetaPath2Vec(name, numNodes, embeddingDim);
        }

        public static MetaPath2Vec meta_path2_vec(long numNodes, long embeddingDim) {
            return nn.meta_path2_vec(numNodes, embeddingDim);
        }

        public static MetaPath2Vec MetaPath2Vec(long numNodes, long embeddingDim) {
            return nn.MetaPath2Vec(numNodes, embeddingDim);
        }

        public static NeuralFingerprint neural_fingerprint(String name, long inChannels, long hiddenChannels, long out_channels, int numLayers) {
            return nn.neural_fingerprint(name, inChannels, hiddenChannels, out_channels, numLayers);
        }

        public static NeuralFingerprint NeuralFingerprint(String name, long inChannels, long hiddenChannels, long out_channels, int numLayers) {
            return nn.NeuralFingerprint(name, inChannels, hiddenChannels, out_channels, numLayers);
        }

        public static NeuralFingerprint neural_fingerprint(long inChannels, long hiddenChannels, long out_channels, int numLayers) {
            return nn.neural_fingerprint(inChannels, hiddenChannels, out_channels, numLayers);
        }

        public static NeuralFingerprint NeuralFingerprint(long inChannels, long hiddenChannels, long out_channels, int numLayers) {
            return nn.NeuralFingerprint(inChannels, hiddenChannels, out_channels, numLayers);
        }

        public static Node2Vec node2_vec(String name, long numNodes, long embeddingDim) {
            return nn.node2_vec(name, numNodes, embeddingDim);
        }

        public static Node2Vec Node2Vec(String name, long numNodes, long embeddingDim) {
            return nn.Node2Vec(name, numNodes, embeddingDim);
        }

        public static Node2Vec node2_vec(long numNodes, long embeddingDim) {
            return nn.node2_vec(numNodes, embeddingDim);
        }

        public static Node2Vec Node2Vec(long numNodes, long embeddingDim) {
            return nn.Node2Vec(numNodes, embeddingDim);
        }

        public static PMLP pmlp(String name, long inChannels, long hiddenChannels, long outChannels, int K, int numLayers) {
            return nn.pmlp(name, inChannels, hiddenChannels, outChannels, K, numLayers);
        }

        public static PMLP PMLP(String name, long inChannels, long hiddenChannels, long outChannels, int K, int numLayers) {
            return nn.PMLP(name, inChannels, hiddenChannels, outChannels, K, numLayers);
        }

        public static PMLP pmlp(long inChannels, long hiddenChannels, long outChannels, int K, int numLayers) {
            return nn.pmlp(inChannels, hiddenChannels, outChannels, K, numLayers);
        }

        public static PMLP PMLP(long inChannels, long hiddenChannels, long outChannels, int K, int numLayers) {
            return nn.PMLP(inChannels, hiddenChannels, outChannels, K, numLayers);
        }

        public static PNA pna(String name, long inChannels, long hiddenChannels, long outChannels, int numLayers, String[] aggregators, String[] scalers, double avgDegree) {
            return nn.pna(name, inChannels, hiddenChannels, outChannels, numLayers, aggregators, scalers, avgDegree);
        }

        public static PNA PNA(String name, long inChannels, long hiddenChannels, long outChannels, int numLayers, String[] aggregators, String[] scalers, double avgDegree) {
            return nn.PNA(name, inChannels, hiddenChannels, outChannels, numLayers, aggregators, scalers, avgDegree);
        }

        public static PNA pna(long inChannels, long hiddenChannels, long outChannels, int numLayers, String[] aggregators, String[] scalers, double avgDegree) {
            return nn.pna(inChannels, hiddenChannels, outChannels, numLayers, aggregators, scalers, avgDegree);
        }

        public static PNA PNA(long inChannels, long hiddenChannels, long outChannels, int numLayers, String[] aggregators, String[] scalers, double avgDegree) {
            return nn.PNA(inChannels, hiddenChannels, outChannels, numLayers, aggregators, scalers, avgDegree);
        }

        public static PNAEncoder pna_encoder(String name, long in, long out, double avgDegree) {
            return nn.pna_encoder(name, in, out, avgDegree);
        }

        public static PNAEncoder PNAEncoder(String name, long in, long out, double avgDegree) {
            return nn.PNAEncoder(name, in, out, avgDegree);
        }

        public static PNAEncoder pna_encoder(long in, long out, double avgDegree) {
            return nn.pna_encoder(in, out, avgDegree);
        }

        public static PNAEncoder PNAEncoder(long in, long out, double avgDegree) {
            return nn.PNAEncoder(in, out, avgDegree);
        }

        public static SGFormer sg_former(String name, long inChannels, long hiddenChannels, long outChannels) {
            return nn.sg_former(name, inChannels, hiddenChannels, outChannels);
        }

        public static SGFormer SGFormer(String name, long inChannels, long hiddenChannels, long outChannels) {
            return nn.SGFormer(name, inChannels, hiddenChannels, outChannels);
        }

        public static SGFormer sg_former(long inChannels, long hiddenChannels, long outChannels) {
            return nn.sg_former(inChannels, hiddenChannels, outChannels);
        }

        public static SGFormer SGFormer(long inChannels, long hiddenChannels, long outChannels) {
            return nn.SGFormer(inChannels, hiddenChannels, outChannels);
        }

        public static SchNet schnet(String name, long hiddenChannels, long numFilters, int numInteractions, int numGaussians, double cutoff) {
            return nn.schnet(name, hiddenChannels, numFilters, numInteractions, numGaussians, cutoff);
        }

        public static SchNet SchNet(String name, long hiddenChannels, long numFilters, int numInteractions, int numGaussians, double cutoff) {
            return nn.SchNet(name, hiddenChannels, numFilters, numInteractions, numGaussians, cutoff);
        }

        public static SchNet schnet(long hiddenChannels, long numFilters, int numInteractions, int numGaussians, double cutoff) {
            return nn.schnet(hiddenChannels, numFilters, numInteractions, numGaussians, cutoff);
        }

        public static SchNet SchNet(long hiddenChannels, long numFilters, int numInteractions, int numGaussians, double cutoff) {
            return nn.SchNet(hiddenChannels, numFilters, numInteractions, numGaussians, cutoff);
        }

        public static SchNetInteraction schnet_interaction(String name, long hiddenChannels, long numFilters, int numGaussians, double cutoff) {
            return nn.schnet_interaction(name, hiddenChannels, numFilters, numGaussians, cutoff);
        }

        public static SchNetInteraction SchNetInteraction(String name, long hiddenChannels, long numFilters, int numGaussians, double cutoff) {
            return nn.SchNetInteraction(name, hiddenChannels, numFilters, numGaussians, cutoff);
        }

        public static SchNetInteraction schnet_interaction(long hiddenChannels, long numFilters, int numGaussians, double cutoff) {
            return nn.schnet_interaction(hiddenChannels, numFilters, numGaussians, cutoff);
        }

        public static SchNetInteraction SchNetInteraction(long hiddenChannels, long numFilters, int numGaussians, double cutoff) {
            return nn.SchNetInteraction(hiddenChannels, numFilters, numGaussians, cutoff);
        }

        public static SchNetInteraction schnet_interaction(String name, Module m) {
            return nn.schnet_interaction(name, m);
        }

        public static SchNetInteraction SchNetInteraction(String name, Module m) {
            return nn.SchNetInteraction(name, m);
        }

        public static SchNetInteraction schnet_interaction(Module m) {
            return nn.schnet_interaction(m);
        }

        public static SchNetInteraction SchNetInteraction(Module m) {
            return nn.SchNetInteraction(m);
        }

        public static VGAE vgae(String name, Module encoder) {
            return nn.vgae(name, encoder);
        }

        public static VGAE VGAE(String name, Module encoder) {
            return nn.VGAE(name, encoder);
        }

        public static VGAE vgae(Module encoder) {
            return nn.vgae(encoder);
        }

        public static VGAE VGAE(Module encoder) {
            return nn.VGAE(encoder);
        }

        public static ViSNet vis_net(String name, long hiddenDim) {
            return nn.vis_net(name, hiddenDim);
        }

        public static ViSNet ViSNet(String name, long hiddenDim) {
            return nn.ViSNet(name, hiddenDim);
        }

        public static ViSNet vis_net(long hiddenDim) {
            return nn.vis_net(hiddenDim);
        }

        public static ViSNet ViSNet(long hiddenDim) {
            return nn.ViSNet(hiddenDim);
        }

        public static BatchNorm batch_norm(String name, long inChannels) {
            return nn.batch_norm(name, inChannels);
        }

        public static BatchNorm BatchNorm(String name, long inChannels) {
            return nn.BatchNorm(name, inChannels);
        }

        public static BatchNorm batch_norm(long inChannels) {
            return nn.batch_norm(inChannels);
        }

        public static BatchNorm BatchNorm(long inChannels) {
            return nn.BatchNorm(inChannels);
        }

        public static BatchNorm batch_norm(String name, long inChannels, boolean allowSingleElement) {
            return nn.batch_norm(name, inChannels, allowSingleElement);
        }

        public static BatchNorm BatchNorm(String name, long inChannels, boolean allowSingleElement) {
            return nn.BatchNorm(name, inChannels, allowSingleElement);
        }

        public static BatchNorm batch_norm(long inChannels, boolean allowSingleElement) {
            return nn.batch_norm(inChannels, allowSingleElement);
        }

        public static BatchNorm BatchNorm(long inChannels, boolean allowSingleElement) {
            return nn.BatchNorm(inChannels, allowSingleElement);
        }

        public static BatchNorm batch_norm(String name, long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats, boolean allowSingleElement) {
            return nn.batch_norm(name, inChannels, eps, momentum, affine, trackRunningStats, allowSingleElement);
        }

        public static BatchNorm BatchNorm(String name, long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats, boolean allowSingleElement) {
            return nn.BatchNorm(name, inChannels, eps, momentum, affine, trackRunningStats, allowSingleElement);
        }

        public static BatchNorm batch_norm(long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats, boolean allowSingleElement) {
            return nn.batch_norm(inChannels, eps, momentum, affine, trackRunningStats, allowSingleElement);
        }

        public static BatchNorm BatchNorm(long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats, boolean allowSingleElement) {
            return nn.BatchNorm(inChannels, eps, momentum, affine, trackRunningStats, allowSingleElement);
        }

        public static DiffGroupNorm diff_group_norm(String name, long inChannels, int groups, double eps) {
            return nn.diff_group_norm(name, inChannels, groups, eps);
        }

        public static DiffGroupNorm DiffGroupNorm(String name, long inChannels, int groups, double eps) {
            return nn.DiffGroupNorm(name, inChannels, groups, eps);
        }

        public static DiffGroupNorm diff_group_norm(long inChannels, int groups, double eps) {
            return nn.diff_group_norm(inChannels, groups, eps);
        }

        public static DiffGroupNorm DiffGroupNorm(long inChannels, int groups, double eps) {
            return nn.DiffGroupNorm(inChannels, groups, eps);
        }

        public static GraphNorm graph_norm(String name, long inChannels) {
            return nn.graph_norm(name, inChannels);
        }

        public static GraphNorm GraphNorm(String name, long inChannels) {
            return nn.GraphNorm(name, inChannels);
        }

        public static GraphNorm graph_norm(long inChannels) {
            return nn.graph_norm(inChannels);
        }

        public static GraphNorm GraphNorm(long inChannels) {
            return nn.GraphNorm(inChannels);
        }

        public static GraphNorm graph_norm(String name, long inChannels, double eps) {
            return nn.graph_norm(name, inChannels, eps);
        }

        public static GraphNorm GraphNorm(String name, long inChannels, double eps) {
            return nn.GraphNorm(name, inChannels, eps);
        }

        public static GraphNorm graph_norm(long inChannels, double eps) {
            return nn.graph_norm(inChannels, eps);
        }

        public static GraphNorm GraphNorm(long inChannels, double eps) {
            return nn.GraphNorm(inChannels, eps);
        }

        public static GraphSizeNorm graph_size_norm(String name) {
            return nn.graph_size_norm(name);
        }

        public static GraphSizeNorm GraphSizeNorm(String name) {
            return nn.GraphSizeNorm(name);
        }

        public static GraphSizeNorm graph_size_norm() {
            return nn.graph_size_norm();
        }

        public static GraphSizeNorm GraphSizeNorm() {
            return nn.GraphSizeNorm();
        }

        public static HeteroBatchNorm hetero_batch_norm(String name, long inChannels, int numTypes, double eps, double momentum, boolean affine, boolean trackRunningStats) {
            return nn.hetero_batch_norm(name, inChannels, numTypes, eps, momentum, affine, trackRunningStats);
        }

        public static HeteroBatchNorm HeteroBatchNorm(String name, long inChannels, int numTypes, double eps, double momentum, boolean affine, boolean trackRunningStats) {
            return nn.HeteroBatchNorm(name, inChannels, numTypes, eps, momentum, affine, trackRunningStats);
        }

        public static HeteroBatchNorm hetero_batch_norm(long inChannels, int numTypes, double eps, double momentum, boolean affine, boolean trackRunningStats) {
            return nn.hetero_batch_norm(inChannels, numTypes, eps, momentum, affine, trackRunningStats);
        }

        public static HeteroBatchNorm HeteroBatchNorm(long inChannels, int numTypes, double eps, double momentum, boolean affine, boolean trackRunningStats) {
            return nn.HeteroBatchNorm(inChannels, numTypes, eps, momentum, affine, trackRunningStats);
        }

        public static HeteroLayerNorm hetero_layer_norm(String name, long inChannels, String[] nodeTypes) {
            return nn.hetero_layer_norm(name, inChannels, nodeTypes);
        }

        public static HeteroLayerNorm HeteroLayerNorm(String name, long inChannels, String[] nodeTypes) {
            return nn.HeteroLayerNorm(name, inChannels, nodeTypes);
        }

        public static HeteroLayerNorm hetero_layer_norm(long inChannels, String[] nodeTypes) {
            return nn.hetero_layer_norm(inChannels, nodeTypes);
        }

        public static HeteroLayerNorm HeteroLayerNorm(long inChannels, String[] nodeTypes) {
            return nn.HeteroLayerNorm(inChannels, nodeTypes);
        }

        public static HeteroLayerNorm hetero_layer_norm(String name, long inChannels, String[] nodeTypes, double eps, boolean affine, String mode) {
            return nn.hetero_layer_norm(name, inChannels, nodeTypes, eps, affine, mode);
        }

        public static HeteroLayerNorm HeteroLayerNorm(String name, long inChannels, String[] nodeTypes, double eps, boolean affine, String mode) {
            return nn.HeteroLayerNorm(name, inChannels, nodeTypes, eps, affine, mode);
        }

        public static HeteroLayerNorm hetero_layer_norm(long inChannels, String[] nodeTypes, double eps, boolean affine, String mode) {
            return nn.hetero_layer_norm(inChannels, nodeTypes, eps, affine, mode);
        }

        public static HeteroLayerNorm HeteroLayerNorm(long inChannels, String[] nodeTypes, double eps, boolean affine, String mode) {
            return nn.HeteroLayerNorm(inChannels, nodeTypes, eps, affine, mode);
        }

        public static InstanceNorm instance_norm(String name, long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats) {
            return nn.instance_norm(name, inChannels, eps, momentum, affine, trackRunningStats);
        }

        public static InstanceNorm InstanceNorm(String name, long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats) {
            return nn.InstanceNorm(name, inChannels, eps, momentum, affine, trackRunningStats);
        }

        public static InstanceNorm instance_norm(long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats) {
            return nn.instance_norm(inChannels, eps, momentum, affine, trackRunningStats);
        }

        public static InstanceNorm InstanceNorm(long inChannels, double eps, double momentum, boolean affine, boolean trackRunningStats) {
            return nn.InstanceNorm(inChannels, eps, momentum, affine, trackRunningStats);
        }

        public static LayerNorm layer_norm(String name, long inChannels) {
            return nn.layer_norm(name, inChannels);
        }

        public static LayerNorm LayerNorm(String name, long inChannels) {
            return nn.LayerNorm(name, inChannels);
        }

        public static LayerNorm layer_norm(long inChannels) {
            return nn.layer_norm(inChannels);
        }

        public static LayerNorm LayerNorm(long inChannels) {
            return nn.LayerNorm(inChannels);
        }

        public static LayerNorm layer_norm(String name, long inChannels, double eps, boolean affine) {
            return nn.layer_norm(name, inChannels, eps, affine);
        }

        public static LayerNorm LayerNorm(String name, long inChannels, double eps, boolean affine) {
            return nn.LayerNorm(name, inChannels, eps, affine);
        }

        public static LayerNorm layer_norm(long inChannels, double eps, boolean affine) {
            return nn.layer_norm(inChannels, eps, affine);
        }

        public static LayerNorm LayerNorm(long inChannels, double eps, boolean affine) {
            return nn.LayerNorm(inChannels, eps, affine);
        }

        public static MeanSubtractionNorm mean_subtraction_norm(String name) {
            return nn.mean_subtraction_norm(name);
        }

        public static MeanSubtractionNorm MeanSubtractionNorm(String name) {
            return nn.MeanSubtractionNorm(name);
        }

        public static MeanSubtractionNorm mean_subtraction_norm() {
            return nn.mean_subtraction_norm();
        }

        public static MeanSubtractionNorm MeanSubtractionNorm() {
            return nn.MeanSubtractionNorm();
        }

        public static MessageNorm message_norm(String name) {
            return nn.message_norm(name);
        }

        public static MessageNorm MessageNorm(String name) {
            return nn.MessageNorm(name);
        }

        public static MessageNorm message_norm() {
            return nn.message_norm();
        }

        public static MessageNorm MessageNorm() {
            return nn.MessageNorm();
        }

        public static MessageNorm message_norm(String name, double initScale) {
            return nn.message_norm(name, initScale);
        }

        public static MessageNorm MessageNorm(String name, double initScale) {
            return nn.MessageNorm(name, initScale);
        }

        public static MessageNorm message_norm(double initScale) {
            return nn.message_norm(initScale);
        }

        public static MessageNorm MessageNorm(double initScale) {
            return nn.MessageNorm(initScale);
        }

        public static MessageNorm message_norm(String name, double initScale, double eps) {
            return nn.message_norm(name, initScale, eps);
        }

        public static MessageNorm MessageNorm(String name, double initScale, double eps) {
            return nn.MessageNorm(name, initScale, eps);
        }

        public static MessageNorm message_norm(double initScale, double eps) {
            return nn.message_norm(initScale, eps);
        }

        public static MessageNorm MessageNorm(double initScale, double eps) {
            return nn.MessageNorm(initScale, eps);
        }

        public static PairNorm pair_norm(String name) {
            return nn.pair_norm(name);
        }

        public static PairNorm PairNorm(String name) {
            return nn.PairNorm(name);
        }

        public static PairNorm pair_norm() {
            return nn.pair_norm();
        }

        public static PairNorm PairNorm() {
            return nn.PairNorm();
        }

        public static PairNorm pair_norm(String name, double scale, boolean scaleIndividually) {
            return nn.pair_norm(name, scale, scaleIndividually);
        }

        public static PairNorm PairNorm(String name, double scale, boolean scaleIndividually) {
            return nn.PairNorm(name, scale, scaleIndividually);
        }

        public static PairNorm pair_norm(double scale, boolean scaleIndividually) {
            return nn.pair_norm(scale, scaleIndividually);
        }

        public static PairNorm PairNorm(double scale, boolean scaleIndividually) {
            return nn.PairNorm(scale, scaleIndividually);
        }

        public static PairNorm pair_norm(String name, double scale, boolean scaleIndividually, double eps) {
            return nn.pair_norm(name, scale, scaleIndividually, eps);
        }

        public static PairNorm PairNorm(String name, double scale, boolean scaleIndividually, double eps) {
            return nn.PairNorm(name, scale, scaleIndividually, eps);
        }

        public static PairNorm pair_norm(double scale, boolean scaleIndividually, double eps) {
            return nn.pair_norm(scale, scaleIndividually, eps);
        }

        public static PairNorm PairNorm(double scale, boolean scaleIndividually, double eps) {
            return nn.PairNorm(scale, scaleIndividually, eps);
        }

        public static ASAPooling asa_pooling(String name, long inChannels, double ratio) {
            return nn.asa_pooling(name, inChannels, ratio);
        }

        public static ASAPooling ASAPooling(String name, long inChannels, double ratio) {
            return nn.ASAPooling(name, inChannels, ratio);
        }

        public static ASAPooling asa_pooling(long inChannels, double ratio) {
            return nn.asa_pooling(inChannels, ratio);
        }

        public static ASAPooling ASAPooling(long inChannels, double ratio) {
            return nn.ASAPooling(inChannels, ratio);
        }

        public static DMoNPooling dmon_pooling(String name, long inChannels, long numClusters) {
            return nn.dmon_pooling(name, inChannels, numClusters);
        }

        public static DMoNPooling DMoNPooling(String name, long inChannels, long numClusters) {
            return nn.DMoNPooling(name, inChannels, numClusters);
        }

        public static DMoNPooling dmon_pooling(long inChannels, long numClusters) {
            return nn.dmon_pooling(inChannels, numClusters);
        }

        public static DMoNPooling DMoNPooling(long inChannels, long numClusters) {
            return nn.DMoNPooling(inChannels, numClusters);
        }

        public static DenseMinCutPool dense_min_cut_pool(String name, long inChannels, long numClusters) {
            return nn.dense_min_cut_pool(name, inChannels, numClusters);
        }

        public static DenseMinCutPool DenseMinCutPool(String name, long inChannels, long numClusters) {
            return nn.DenseMinCutPool(name, inChannels, numClusters);
        }

        public static DenseMinCutPool dense_min_cut_pool(long inChannels, long numClusters) {
            return nn.dense_min_cut_pool(inChannels, numClusters);
        }

        public static DenseMinCutPool DenseMinCutPool(long inChannels, long numClusters) {
            return nn.DenseMinCutPool(inChannels, numClusters);
        }

        public static EdgePooling edge_pooling(String name, long inChannels) {
            return nn.edge_pooling(name, inChannels);
        }

        public static EdgePooling EdgePooling(String name, long inChannels) {
            return nn.EdgePooling(name, inChannels);
        }

        public static EdgePooling edge_pooling(long inChannels) {
            return nn.edge_pooling(inChannels);
        }

        public static EdgePooling EdgePooling(long inChannels) {
            return nn.EdgePooling(inChannels);
        }

        public static EdgePooling edge_pooling(String name, long inChannels, boolean addToEdgeScore) {
            return nn.edge_pooling(name, inChannels, addToEdgeScore);
        }

        public static EdgePooling EdgePooling(String name, long inChannels, boolean addToEdgeScore) {
            return nn.EdgePooling(name, inChannels, addToEdgeScore);
        }

        public static EdgePooling edge_pooling(long inChannels, boolean addToEdgeScore) {
            return nn.edge_pooling(inChannels, addToEdgeScore);
        }

        public static EdgePooling EdgePooling(long inChannels, boolean addToEdgeScore) {
            return nn.EdgePooling(inChannels, addToEdgeScore);
        }

        public static EdgePooling edge_pooling(String name, long inChannels, boolean addToEdgeScore, double dropout, EdgePooling.ScoreFunction scoreFunction, boolean coalesceCoarseEdges) {
            return nn.edge_pooling(name, inChannels, addToEdgeScore, dropout, scoreFunction, coalesceCoarseEdges);
        }

        public static EdgePooling EdgePooling(String name, long inChannels, boolean addToEdgeScore, double dropout, EdgePooling.ScoreFunction scoreFunction, boolean coalesceCoarseEdges) {
            return nn.EdgePooling(name, inChannels, addToEdgeScore, dropout, scoreFunction, coalesceCoarseEdges);
        }

        public static EdgePooling edge_pooling(long inChannels, boolean addToEdgeScore, double dropout, EdgePooling.ScoreFunction scoreFunction, boolean coalesceCoarseEdges) {
            return nn.edge_pooling(inChannels, addToEdgeScore, dropout, scoreFunction, coalesceCoarseEdges);
        }

        public static EdgePooling EdgePooling(long inChannels, boolean addToEdgeScore, double dropout, EdgePooling.ScoreFunction scoreFunction, boolean coalesceCoarseEdges) {
            return nn.EdgePooling(inChannels, addToEdgeScore, dropout, scoreFunction, coalesceCoarseEdges);
        }

        public static MemPooling mem_pooling(String name, long inDim, long numClusters) {
            return nn.mem_pooling(name, inDim, numClusters);
        }

        public static MemPooling MemPooling(String name, long inDim, long numClusters) {
            return nn.MemPooling(name, inDim, numClusters);
        }

        public static MemPooling mem_pooling(long inDim, long numClusters) {
            return nn.mem_pooling(inDim, numClusters);
        }

        public static MemPooling MemPooling(long inDim, long numClusters) {
            return nn.MemPooling(inDim, numClusters);
        }

        public static PANPooling pan_pooling(String name, long inDim, double ratio) {
            return nn.pan_pooling(name, inDim, ratio);
        }

        public static PANPooling PANPooling(String name, long inDim, double ratio) {
            return nn.PANPooling(name, inDim, ratio);
        }

        public static PANPooling pan_pooling(long inDim, double ratio) {
            return nn.pan_pooling(inDim, ratio);
        }

        public static PANPooling PANPooling(long inDim, double ratio) {
            return nn.PANPooling(inDim, ratio);
        }

        public static SAGPooling sag_pooling(String name, long inChannels, double ratio) {
            return nn.sag_pooling(name, inChannels, ratio);
        }

        public static SAGPooling SAGPooling(String name, long inChannels, double ratio) {
            return nn.SAGPooling(name, inChannels, ratio);
        }

        public static SAGPooling sag_pooling(long inChannels, double ratio) {
            return nn.sag_pooling(inChannels, ratio);
        }

        public static SAGPooling SAGPooling(long inChannels, double ratio) {
            return nn.SAGPooling(inChannels, ratio);
        }

        public static TopKPooling top_k_pooling(String name, long inChannels, double ratio) {
            return nn.top_k_pooling(name, inChannels, ratio);
        }

        public static TopKPooling TopKPooling(String name, long inChannels, double ratio) {
            return nn.TopKPooling(name, inChannels, ratio);
        }

        public static TopKPooling top_k_pooling(long inChannels, double ratio) {
            return nn.top_k_pooling(inChannels, ratio);
        }

        public static TopKPooling TopKPooling(long inChannels, double ratio) {
            return nn.TopKPooling(inChannels, ratio);
        }

        public static GATConv gat_conv(String name, long inChannels, long outChannels, long heads) {
            return nn.gat_conv(name, inChannels, outChannels, heads);
        }

        public static GATConv GATConv(String name, long inChannels, long outChannels, long heads) {
            return nn.GATConv(name, inChannels, outChannels, heads);
        }

        public static GATConv gat_conv(long inChannels, long outChannels, long heads) {
            return nn.gat_conv(inChannels, outChannels, heads);
        }

        public static GATConv GATConv(long inChannels, long outChannels, long heads) {
            return nn.GATConv(inChannels, outChannels, heads);
        }

        public static GATConvV2 gat_conv_v2(String name, long inChannels, long outChannels, long heads) {
            return nn.gat_conv_v2(name, inChannels, outChannels, heads);
        }

        public static GATConvV2 GATConvV2(String name, long inChannels, long outChannels, long heads) {
            return nn.GATConvV2(name, inChannels, outChannels, heads);
        }

        public static GATConvV2 gat_conv_v2(long inChannels, long outChannels, long heads) {
            return nn.gat_conv_v2(inChannels, outChannels, heads);
        }

        public static GATConvV2 GATConvV2(long inChannels, long outChannels, long heads) {
            return nn.GATConvV2(inChannels, outChannels, heads);
        }

        public static GATConvFinal gat_conv_final(String name, long inChannels, long outChannels, long heads) {
            return nn.gat_conv_final(name, inChannels, outChannels, heads);
        }

        public static GATConvFinal GATConvFinal(String name, long inChannels, long outChannels, long heads) {
            return nn.GATConvFinal(name, inChannels, outChannels, heads);
        }

        public static GATConvFinal gat_conv_final(long inChannels, long outChannels, long heads) {
            return nn.gat_conv_final(inChannels, outChannels, heads);
        }

        public static GATConvFinal GATConvFinal(long inChannels, long outChannels, long heads) {
            return nn.GATConvFinal(inChannels, outChannels, heads);
        }

        public static Tensor global_add_pool(Tensor x, Tensor batch) {
            return nn.global_add_pool(x, batch);
        }

        public static Tensor global_mean_pool(Tensor x, Tensor batch) {
            return nn.global_mean_pool(x, batch);
        }

        public static Tensor global_max_pool(Tensor x, Tensor batch) {
            return nn.global_max_pool(x, batch);
        }

        public static Tensor global_pool(Tensor x, Tensor batch, String type) {
            return nn.global_pool(x, batch, type);
        }
    }
}
