package samples.demo.layer;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.geometric.data.GraphData;
import org.bytedeco.pytorch.geometric.nn.nn;
import org.bytedeco.pytorch.geometric.nn.conv.GCNConv;
import org.bytedeco.pytorch.geometric.nn.conv.GATConv;
import org.bytedeco.pytorch.geometric.nn.conv.GINConv;
import org.bytedeco.pytorch.geometric.nn.conv.SAGEConv;
import org.bytedeco.pytorch.geometric.nn.kge.ComplEx;
import org.bytedeco.pytorch.geometric.nn.kge.DistMult;
import org.bytedeco.pytorch.geometric.nn.kge.RotatE;
import org.bytedeco.pytorch.geometric.nn.kge.TransE;
import org.bytedeco.pytorch.geometric.nn.model.GAT;
import org.bytedeco.pytorch.geometric.nn.model.GIN;
import org.bytedeco.pytorch.geometric.nn.model.GCNEncoder;
import org.bytedeco.pytorch.geometric.nn.norm.BatchNorm;
import org.bytedeco.pytorch.geometric.nn.norm.GraphNorm;
import org.bytedeco.pytorch.geometric.nn.norm.LayerNorm;
import org.bytedeco.pytorch.geometric.nn.pooling.TopKPooling;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.nn.modules.container.SharedModuleVector;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.function.Supplier;

import static org.bytedeco.pytorch.global.torch.dropout;
import static org.bytedeco.pytorch.global.torch.log_softmax;
import static org.bytedeco.pytorch.global.torch.relu;

/**
 * 验证 {@link org.bytedeco.pytorch.geometric.nn.nn} / {@code nn.GNN} 工厂：
 * 创建 conv / kge / model / norm / pooling 层，并走一遍前向。
 */
public class GeometricNNFactoryBenchmark {

    private static final int WARMUP = 1;
    private static final int ITERS = 3;
    private static final long IN = 8;
    private static final long OUT = 8;
    private static final long N = 32;
    private static final long E = 96;

    private static int passed = 0;
    private static int failed = 0;
    private static final List<String> failures = new ArrayList<>();
    private static final List<String> rows = new ArrayList<>();

    /** 用 geometric nn 工厂注册两层 GCN，对齐 SimpleGCN。 */
    public static class FactoryGCN extends Module {
        private GCNConv conv1;
        private GCNConv conv2;

        public FactoryGCN(long numNodeFeatures, long numClasses, long hiddenChannels) {
            super("FactoryGCN");
            nn.withParent(this, () -> {
                this.conv1 = nn.GNN.gcn_conv("conv1", numNodeFeatures, hiddenChannels);
                this.conv2 = nn.GNN.GCNConv("conv2", hiddenChannels, numClasses);
            });
        }

        public Tensor forward(GraphData data) {
            Tensor x = data.x;
            Tensor edgeIndex = data.edge_index;
            x = relu(conv1.forward(x, edgeIndex));
            x = dropout(x, 0.5, is_training());
            x = conv2.forward(x, edgeIndex);
            return log_softmax(x, 1);
        }
    }

    public static void main(String[] args) {
        torch.manual_seed(7);
        System.out.println("=== Geometric nn / nn.GNN Factory Benchmark ===");
        System.out.printf(Locale.ROOT, "N=%d E=%d in=%d out=%d warmup=%d iters=%d%n%n",
                N, E, IN, OUT, WARMUP, ITERS);

        try (PointerScope scope = new PointerScope()) {
            Tensor x = torch.randn(N, IN);
            Tensor edgeIndex = randomEdges(N, E);
            Tensor batch = torch.zeros(new long[]{N}, edgeIndex.options());
            Tensor adj = torch.eye(N).unsqueeze(0);
            Tensor xDense = x.unsqueeze(0);
            Tensor edgeType = torch.zeros(new long[]{edgeIndex.size(1)}, edgeIndex.options());

            // ---- named registration via withParent + nn.GNN ----
            run("FactoryGCN.register", () -> {
                FactoryGCN model = new FactoryGCN(IN, 2, OUT);
                SharedModuleVector kids = model.children();
                if (kids.size() < 2) {
                    throw new AssertionError("FactoryGCN expected >=2 children, got " + kids.size());
                }
                GraphData data = new GraphData(x, edgeIndex);
                model.train(true);
                Tensor out = model.forward(data);
                if (out.size(0) != N || out.size(1) != 2) {
                    throw new AssertionError("FactoryGCN shape " + Arrays.toString(out.shape()));
                }
                checkFinite(out);
            });

            run("withParent.named.gcn_conv", () -> {
                Module parent = new Module("FactoryParent");
                final GCNConv[] holder = new GCNConv[1];
                nn.withParent(parent, () -> holder[0] = nn.gcn_conv("conv1", IN, OUT));
                if (!parent.named_children().contains("conv1")) {
                    throw new AssertionError("named gcn_conv did not register conv1");
                }
                Tensor y = holder[0].forward(x, edgeIndex);
                if (y.size(1) != OUT) {
                    throw new AssertionError("feat " + y.size(1));
                }
                checkFinite(y);
            });

            run("nn.GNN.GCNConv.unnamed", () -> {
                GCNConv conv = nn.GNN.GCNConv(IN, OUT);
                Tensor y = conv.forward(x, edgeIndex);
                if (y.size(0) != N || y.size(1) != OUT) {
                    throw new AssertionError(Arrays.toString(y.shape()));
                }
                checkFinite(y);
            });

            // ---- conv (unnamed factory, same happy-path as NNConvBenchmark) ----
            bench("GCNConv", () -> nn.gcn_conv(IN, OUT),
                    m -> ((GCNConv) m).forward(x, edgeIndex), OUT);
            bench("GCNConv.Pascal", () -> nn.GCNConv(IN, OUT),
                    m -> ((GCNConv) m).forward(x, edgeIndex), OUT);
            bench("GCNConvV2", () -> nn.gcn_conv_v2(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.GCNConvV2) m).forward(x, edgeIndex), OUT);
            bench("GCNConvV3", () -> nn.GCNConvV3(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.GCNConvV3) m).forward(x, edgeIndex), OUT);
            bench("SAGEConv", () -> nn.sage_conv(IN, OUT),
                    m -> ((SAGEConv) m).forward(x, edgeIndex), OUT);
            bench("SAGEConvV2", () -> nn.SAGEConvV2(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.SAGEConvV2) m).forward(x, edgeIndex), OUT);
            bench("SAGEConvV3", () -> nn.sage_conv_v3(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.SAGEConvV3) m).forward(x, edgeIndex), OUT);
            bench("GraphConv", () -> nn.graph_conv(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.GraphConv) m).forward(x, edgeIndex), OUT);
            bench("GATConv", () -> nn.gat_conv(IN, OUT, 2),
                    m -> ((GATConv) m).forward(x, edgeIndex), 2 * OUT);
            bench("GATConvV2", () -> nn.GATConvV2(IN, OUT, 2, 0.2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.GATConvV2) m).forward(x, edgeIndex), 2 * OUT);
            bench("GATv2Conv", () -> nn.gatv2_conv(IN, OUT, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.GATv2Conv) m).forward(x, edgeIndex), 2 * OUT);
            bench("TransformerConv", () -> nn.transformer_conv(IN, OUT, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.TransformerConv) m).forward(x, edgeIndex), 2 * OUT);
            bench("ChebConv", () -> nn.cheb_conv(IN, OUT, 2, "sym", true),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.ChebConv) m).forward(x, edgeIndex), OUT);
            bench("ARMAConv", () -> nn.arma_conv(IN, OUT, 1, 1),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.ARMAConv) m).forward(x, edgeIndex), OUT);
            bench("SGConv", () -> nn.sg_conv(IN, OUT, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.SGConv) m).forward(x, edgeIndex), OUT);
            bench("SSGConv", () -> nn.ssg_conv(IN, OUT, 0.1, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.SSGConv) m).forward(x, edgeIndex), OUT);
            bench("TAGConv", () -> nn.tag_conv(IN, OUT, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.TAGConv) m).forward(x, edgeIndex), OUT);
            bench("APPNP", () -> nn.appnp(3, 0.1),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.APPNP) m).forward(x, edgeIndex), IN);
            bench("AGNNConv", () -> nn.agnn_conv(),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.AGNNConv) m).forward(x, edgeIndex), IN);
            bench("LEConv", () -> nn.le_conv(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.LEConv) m).forward(x, edgeIndex), OUT);
            bench("LGConv", () -> nn.lg_conv(),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.LGConv) m).forward(x, edgeIndex), IN);
            bench("SimpleConv", () -> nn.simple_conv(),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.SimpleConv) m).forward(x, edgeIndex), IN);
            bench("GatedGraphConv", () -> nn.gated_graph_conv(IN, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.GatedGraphConv) m).forward(x, edgeIndex), IN);
            bench("GENConv", () -> nn.gen_conv(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.GENConv) m).forward(x, edgeIndex), OUT);
            bench("ResGatedGraphConv", () -> nn.res_gated_graph_conv(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.ResGatedGraphConv) m).forward(x, edgeIndex), OUT);
            bench("FeaStConv", () -> nn.fea_st_conv(IN, OUT, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.FeaStConv) m).forward(x, edgeIndex), OUT);
            bench("ClusterGCNConv", () -> nn.cluster_gcn_conv(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.ClusterGCNConv) m).forward(x, edgeIndex), OUT);
            bench("EdgeConv", () -> nn.edge_conv(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.EdgeConv) m).forward(x, edgeIndex), OUT);
            bench("CGConv", () -> nn.cg_conv(IN),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.CGConv) m).forward(x, edgeIndex), IN);
            bench("FAConv", () -> nn.fa_conv(IN, 0.1f, 0.0f, true),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.FAConv) m).forward(x, edgeIndex), IN);
            bench("PANConv", () -> nn.pan_conv(IN, OUT, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.PANConv) m).forward(x, edgeIndex), OUT);
            bench("MFConv", () -> nn.mf_conv(IN, OUT, 10, true),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.MFConv) m).forward(x, edgeIndex), OUT);
            bench("SuperGATConv", () -> nn.super_gat_conv(IN, OUT, 2, true, "MX"),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.SuperGATConv) m).forward(x, edgeIndex), 2 * OUT);
            bench("WLConvContinuous", () -> nn.wl_conv_continuous(),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.WLConvContinuous) m).forward(x, edgeIndex), IN);
            bench("PNAConv", () -> nn.pna_conv(IN, OUT,
                            new String[]{"mean", "max", "min"},
                            new String[]{"identity", "amplification"},
                            4.0),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.PNAConv) m).forward(x, edgeIndex), OUT);

            bench("GINConv", () -> {
                SequentialImpl mlp = new SequentialImpl();
                mlp.push_back(new LinearImpl(IN, OUT));
                mlp.push_back(new ReLUImpl());
                mlp.push_back(new LinearImpl(OUT, OUT));
                return nn.gin_conv(mlp, true);
            }, m -> ((GINConv) m).forward(x, edgeIndex), OUT);

            bench("GINEConv", () -> {
                SequentialImpl mlp = new SequentialImpl();
                mlp.push_back(new LinearImpl(IN, OUT));
                mlp.push_back(new ReLUImpl());
                mlp.push_back(new LinearImpl(OUT, OUT));
                return nn.gine_conv(mlp, 0.0, true, null, (int) IN);
            }, m -> ((org.bytedeco.pytorch.geometric.nn.conv.GINEConv) m).forward(x, edgeIndex), OUT);

            bench("GCN2Conv", () -> nn.gcn2_conv(IN, 0.1f, 0.5f, 1, true, true),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.GCN2Conv) m).forward(x, edgeIndex), IN);
            bench("SignedConv", () -> nn.signed_conv(IN, OUT, true, true),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.SignedConv) m).forward(x, edgeIndex, edgeIndex), 2 * OUT);
            bench("RGCNConv", () -> nn.rgcn_conv(IN, OUT, 2, true, true),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.RGCNConv) m).forward(x, edgeIndex, edgeType), OUT);
            bench("FastRGCNConv", () -> nn.fast_rgcn_conv(IN, OUT, 2, true, true),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.FastRGCNConv) m).forward(x, edgeIndex, edgeType), OUT);
            bench("FiLMConv", () -> nn.film_conv(IN, OUT, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.FiLMConv) m).forward(x, edgeIndex, edgeType), OUT);
            bench("HypergraphConv", () -> nn.hypergraph_conv(IN, OUT, false, 1, true),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.HypergraphConv) m).forward(x, edgeIndex), OUT);

            bench("DenseGCNConv", () -> nn.dense_gcn_conv(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.DenseGCNConv) m).forward(xDense, adj), OUT, true);
            bench("DenseSAGEConv", () -> nn.dense_sage_conv(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.DenseSAGEConv) m).forward(xDense, adj), OUT, true);
            bench("DenseGraphConv", () -> nn.dense_graph_conv(IN, OUT),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.DenseGraphConv) m).forward(xDense, adj), OUT, true);
            bench("DenseGATConv", () -> nn.dense_gat_conv(IN, OUT, 2),
                    m -> ((org.bytedeco.pytorch.geometric.nn.conv.DenseGATConv) m).forward(xDense, adj), 2 * OUT, true);

            // ---- norms ----
            bench("BatchNorm", () -> nn.batch_norm(IN),
                    m -> ((BatchNorm) m).forward(x), IN);
            bench("LayerNorm", () -> nn.layer_norm(IN),
                    m -> ((LayerNorm) m).forward(x), IN);
            bench("PairNorm", () -> nn.pair_norm(),
                    m -> ((org.bytedeco.pytorch.geometric.nn.norm.PairNorm) m).forward(x), IN);
            bench("GraphSizeNorm", () -> nn.graph_size_norm(),
                    m -> ((org.bytedeco.pytorch.geometric.nn.norm.GraphSizeNorm) m).forward(x, batch), IN);
            bench("GraphNorm", () -> nn.graph_norm(IN),
                    m -> ((GraphNorm) m).forward(x, batch), IN);
            bench("MeanSubtractionNorm", () -> nn.mean_subtraction_norm(),
                    m -> ((org.bytedeco.pytorch.geometric.nn.norm.MeanSubtractionNorm) m).forward(x, batch), IN);
            bench("MessageNorm", () -> nn.message_norm(),
                    m -> ((org.bytedeco.pytorch.geometric.nn.norm.MessageNorm) m).forward(x, x), IN);
            bench("DiffGroupNorm", () -> nn.diff_group_norm(IN, 2, 1e-5),
                    m -> ((org.bytedeco.pytorch.geometric.nn.norm.DiffGroupNorm) m).forward(x), IN);
            bench("InstanceNorm", () -> nn.instance_norm(IN, 1e-5, 0.1, true, true),
                    m -> ((org.bytedeco.pytorch.geometric.nn.norm.InstanceNorm) m).forward(x, batch), IN);

            // ---- pooling helpers ----
            run("global_mean_pool", () -> {
                Tensor out = nn.global_mean_pool(x, batch);
                if (out.size(0) != 1 || out.size(1) != IN) {
                    throw new AssertionError(Arrays.toString(out.shape()));
                }
                checkFinite(out);
            });
            run("nn.GNN.global_max_pool", () -> {
                Tensor out = nn.GNN.global_max_pool(x, batch);
                checkFinite(out);
            });
            run("global_add_pool", () -> checkFinite(nn.global_add_pool(x, batch)));
            run("TopKPooling.factory", () -> {
                TopKPooling pool = nn.top_k_pooling(IN, 0.5);
                Tensor[] got = pool.forwardGraph(x, edgeIndex, batch);
                if (got == null || got.length < 1) {
                    throw new AssertionError("TopKPooling empty payload");
                }
                checkFinite(got[0]);
            });
            run("SAGPooling.factory", () -> {
                Tensor[] got = nn.sag_pooling(IN, 0.5).forwardGraph(x, edgeIndex, batch);
                checkFinite(got[0]);
            });
            run("EdgePooling.factory", () -> {
                Object out = nn.edge_pooling(IN);
                if (!(out instanceof org.bytedeco.pytorch.geometric.nn.pooling.EdgePooling)) {
                    throw new AssertionError("expected EdgePooling");
                }
            });

            // ---- kge ----
            org.bytedeco.pytorch.TensorOptions longOpt = new org.bytedeco.pytorch.TensorOptions()
                    .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(torch.ScalarType.Long));
            Tensor h = torch.tensor(new long[]{0, 2, 5}, longOpt);
            Tensor r = torch.tensor(new long[]{1, 3, 4}, longOpt);
            Tensor t = torch.tensor(new long[]{2, 5, 0}, longOpt);
            run("TransE", () -> {
                TransE model = nn.trans_e(16, 8, 8, 1L);
                Tensor score = model.forward(h, r, t);
                if (score.size(0) != 3) throw new AssertionError("TransE " + Arrays.toString(score.shape()));
                checkFinite(score);
            });
            run("DistMult", () -> {
                DistMult model = nn.dist_mult(16, 8, 8);
                checkFinite(model.forward(h, r, t));
            });
            run("ComplEx", () -> {
                ComplEx model = nn.complex(16, 8, 8);
                checkFinite(model.forward(h, r, t));
            });
            run("RotatE", () -> {
                RotatE model = nn.rotate(16, 8, 8);
                checkFinite(model.forward(h, r, t));
            });
            run("nn.GNN.TransE", () -> {
                TransE model = nn.GNN.TransE(16, 8, 8);
                checkFinite(model.forward(h, r, t));
            });

            // ---- models ----
            run("GIN.model", () -> {
                GIN model = nn.gin(IN, OUT, 2, 2, 0.1);
                Tensor y = model.forward(x, edgeIndex);
                if (y.size(0) != N || y.size(1) != 2) {
                    throw new AssertionError("GIN " + Arrays.toString(y.shape()));
                }
                checkFinite(y);
            });
            run("GAT.model", () -> {
                GAT model = nn.gat(IN, OUT, 2, 2, 1, 0.1);
                Tensor y = model.forward(x, edgeIndex);
                if (y.size(0) != N) throw new AssertionError("GAT rows " + y.size(0));
                checkFinite(y);
            });
            run("GCNEncoder", () -> {
                GCNEncoder enc = nn.gcn_encoder(IN, OUT);
                Tensor z = enc.forward(x, edgeIndex);
                if (z.size(1) != OUT) throw new AssertionError("encoder feat " + z.size(1));
                checkFinite(z);
            });
            run("JumpingKnowledge", () -> {
                Object jk = nn.jumping_knowledge("cat", OUT, 2);
                if (jk == null) throw new AssertionError("JK null");
            });
            run("LightGCN", () -> {
                Object m = nn.light_gcn(N, OUT, 2);
                if (m == null) throw new AssertionError("LightGCN null");
            });
        }

        System.out.println();
        System.out.println("----- Results -----");
        System.out.printf(Locale.ROOT, "%-28s %8s %10s %s%n", "name", "status", "ms/iter", "notes");
        for (String r : rows) System.out.println(r);
        System.out.println();
        System.out.printf(Locale.ROOT, "PASSED=%d FAILED=%d TOTAL=%d%n",
                passed, failed, passed + failed);
        if (!failures.isEmpty()) {
            System.out.println("\n----- Failures -----");
            for (String f : failures) System.out.println(f);
            System.exit(1);
        }
    }

    private static Tensor randomEdges(long n, long e) {
        java.util.Random rnd = new java.util.Random(7);
        long[] flat = new long[(int) (2 * e)];
        for (int i = 0; i < e; i++) {
            flat[i] = rnd.nextInt((int) n);
            flat[(int) e + i] = rnd.nextInt((int) n);
        }
        return torch.tensor(flat).reshape(2, e);
    }

    @FunctionalInterface
    interface Forward {
        Tensor apply(Object module);
    }

    private static void bench(String name, Supplier<Object> factory, Forward fwd, long outFeat) {
        bench(name, factory, fwd, outFeat, false);
    }

    private static void bench(String name, Supplier<Object> factory, Forward fwd,
                              long outFeat, boolean dense) {
        run(name, () -> {
            Object m = factory.get();
            Tensor last = null;
            for (int i = 0; i < WARMUP; i++) {
                last = fwd.apply(m);
                checkOut(last, outFeat, dense);
            }
            long t0 = System.nanoTime();
            for (int i = 0; i < ITERS; i++) {
                last = fwd.apply(m);
            }
            long t1 = System.nanoTime();
            checkOut(last, outFeat, dense);
            double ms = (t1 - t0) / 1e6 / ITERS;
            rows.add(String.format(Locale.ROOT, "%-28s %8s %8.3f  shape=%s",
                    name, "PASS", ms, Arrays.toString(last.shape())));
        });
    }

    private static void checkOut(Tensor out, long outFeat, boolean dense) {
        checkFinite(out);
        if (dense) {
            if (out.dim() != 3) throw new AssertionError("dense expected 3D, got " + out.dim());
            if (out.size(2) != outFeat) {
                throw new AssertionError("dense feat expected " + outFeat + " got " + out.size(2));
            }
        } else {
            if (out.dim() < 2) throw new AssertionError("expected >=2D, got " + out.dim());
            if (out.size(out.dim() - 1) != outFeat) {
                long last = out.size(out.dim() - 1);
                if (out.dim() == 3 && out.size(1) * out.size(2) == outFeat) {
                    return;
                }
                throw new AssertionError("feat expected " + outFeat + " got last=" + last
                        + " shape=" + Arrays.toString(out.shape()));
            }
            if (out.size(0) != N && out.dim() == 2) {
                throw new AssertionError("rows expected " + N + " got " + out.size(0)
                        + " shape=" + Arrays.toString(out.shape()));
            }
        }
    }

    private static void checkFinite(Tensor out) {
        if (out.isnan().any().item().toBool()) throw new AssertionError("NaN in output");
        if (out.isinf().any().item().toBool()) throw new AssertionError("Inf in output");
    }

    private static void run(String name, Runnable body) {
        try {
            body.run();
            if (rows.stream().noneMatch(r -> r.startsWith(name + " "))) {
                rows.add(String.format(Locale.ROOT, "%-28s %8s %8s  ok", name, "PASS", "-"));
            }
            passed++;
            System.out.println("PASS  " + name);
        } catch (Throwable t) {
            failed++;
            String msg = t.getClass().getSimpleName() + ": " + t.getMessage();
            failures.add(name + " -> " + msg);
            rows.add(String.format(Locale.ROOT, "%-28s %8s %8s  %s",
                    name, "FAIL", "-", abbreviate(msg, 90)));
            System.err.println("FAIL  " + name + " -> " + msg);
            t.printStackTrace(System.err);
        }
    }

    private static String abbreviate(String s, int n) {
        if (s == null) return "";
        String one = s.replace('\n', ' ');
        return one.length() <= n ? one : one.substring(0, n - 3) + "...";
    }
}
