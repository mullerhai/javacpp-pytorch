/*
 * Vista self-test (Phase 2 of VistaUpgradePlan).
 *
 * Tests without native libtorch required:
 *   - ModelStats computation (params / size / FLOPs / dtype breakdown)
 *   - VistaRender.buildHtml with synthetic TraceGraph
 *   - VistaOptions defaults and builders
 *   - VistaOps (isTracing / bind / unbind)
 *   - Vista.traceFile (null / nonexistent file handling)
 */
package org.bytedeco.pytorch.plot.vista;
import org.bytedeco.pytorch.nn.modules.*;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class VistaSelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== Vista self-test ====");

        // ── 1) ModelStats from mock TraceGraph ───────────────────────────────
        TraceGraph graph = new TraceGraph();

        // Linear(in=512, out=1024) → 512 × 1024 = 524,288 fp32 params
        ModuleInfo linear1 = new ModuleInfo(
                "LinearImpl",
                Map.of(
                        "weight", new ModuleInfo.ParamInfo(new long[]{1024, 512}, true),
                        "bias",   new ModuleInfo.ParamInfo(new long[]{1024},     false)),
                Map.of("in_features", 512, "out_features", 1024),
                null);
        graph.moduleInfo().put("linear1", linear1);

        // Conv2d(64→128, k=3) → 64 × 128 × 3 × 3 = 73,728 params
        ModuleInfo conv2d = new ModuleInfo(
                "Conv2dImpl",
                Map.of("weight", new ModuleInfo.ParamInfo(new long[]{128, 64, 3, 3}, true)),
                Map.of("in_channels", 64, "out_channels", 128, "kernel_size", 3),
                null);
        graph.moduleInfo().put("conv2d", conv2d);

        // Embedding(vocab=30000, dim=768) → 30,000 × 768 = 23,040,000 params
        ModuleInfo embed = new ModuleInfo(
                "EmbeddingImpl",
                Map.of("weight", new ModuleInfo.ParamInfo(new long[]{30000, 768}, true)),
                Map.of("num_embeddings", 30000, "embedding_dim", 768),
                null);
        graph.moduleInfo().put("embed", embed);

        // LayerNorm (no params)
        ModuleInfo layernorm = new ModuleInfo(
                "LayerNormImpl",
                Collections.emptyMap(),
                Map.of("normalized_shape", 768, "eps", 1e-5),
                null);
        graph.moduleInfo().put("layernorm", layernorm);

        // ModelStats computation
        ModelStats stats = ModelStats.from(graph);
        check("modelStats not null", stats != null);
        check("totalParams ≈ 23.6M",
                Math.abs(stats.totalParams - 23_638_016L) < 10_000);
        check("trainableParams > 0", stats.trainableParams > 0);
        check("frozenParams = 1024 (linear bias)",
                stats.frozenParams == 1024);
        check("modelSizeMB > 0", stats.modelSizeMB > 0);
        check("modelSizeMB ≈ 90-100 MB (fp32)",
                stats.modelSizeMB > 90 && stats.modelSizeMB < 110);
        check("estimatedMacs > 0", stats.estimatedMacs > 0);
        check("moduleStats sorted desc",
                stats.moduleStats.size() >= 3
                        && stats.moduleStats.get(0).paramCount > stats.moduleStats.get(1).paramCount
                        && stats.moduleStats.get(1).paramCount > stats.moduleStats.get(2).paramCount);
        check("embed is largest",
                stats.moduleStats.get(0).type.contains("Embedding"));
        check("linear is 2nd largest",
                stats.moduleStats.get(1).type.contains("Linear"));
        check("conv2d is 3rd largest",
                stats.moduleStats.get(2).type.contains("Conv"));
        check("stats.summary() non-empty",
                stats.summary() != null && !stats.summary().isEmpty()
                        && stats.summary().contains("M")); // formatted as M params
        check("stats.toMap() has keys",
                stats.toMap().containsKey("totalParams")
                        && stats.toMap().containsKey("modelSizeMB")
                        && stats.toMap().containsKey("estimatedMacs")
                        && stats.toMap().containsKey("moduleStats")
                        && stats.toMap().containsKey("bytesByDtype"));

        // Empty graph
        ModelStats empty = ModelStats.from(new TraceGraph());
        check("empty graph → 0 params", empty.totalParams == 0);
        check("empty graph → empty summary", empty.summary() != null);

        // Null graph
        ModelStats nullStats = ModelStats.from(null);
        check("null graph → 0 params", nullStats.totalParams == 0);

        // Conv-only stats
        TraceGraph convGraph = new TraceGraph();
        convGraph.moduleInfo().put("conv", conv2d);
        ModelStats convStats = ModelStats.from(convGraph);
        check("conv-only: totalParams=73728", convStats.totalParams == 73_728L);
        check("conv-only: estimatedMacs>0", convStats.estimatedMacs > 0);

        // dtype breakdown — fp16 Linear
        TraceGraph dtypeGraph = new TraceGraph();
        ModuleInfo fp16Linear = new ModuleInfo(
                "LinearImpl",
                Map.of("weight", new ModuleInfo.ParamInfo(new long[]{256, 128}, false)),
                Map.of("dtype", "Half", "in_features", 128, "out_features", 256),
                null);
        dtypeGraph.moduleInfo().put("fp16_linear", fp16Linear);
        ModelStats dtypeStats = ModelStats.from(dtypeGraph);
        check("dtype breakdown present", !dtypeStats.bytesByDtype.isEmpty());

        // ── 2) VistaRender.buildHtml ────────────────────────────────────────
        TraceGraph renderGraph = new TraceGraph();
        GraphNode n1 = new GraphNode(NodeType.INPUT, false);
        GraphNode n2 = new GraphNode(NodeType.MODULE, false);
        GraphNode n3 = new GraphNode(NodeType.OUTPUT, false);
        renderGraph.adjList().put("input_0", n2);
        n2.addEdge(new GraphEdge("linear1", "(1,512)"));
        renderGraph.moduleInfo().put("linear1", linear1);

        VistaOptions opts = VistaOptions.defaults();
        String html = VistaRender.buildHtml(renderGraph, opts, "test-vista-001");
        check("buildHtml returns HTML string", html != null && html.length() > 1000);
        check("HTML contains stats bar", html.contains("vx-stats"));
        check("HTML contains SVG", html.contains("<svg"));
        check("HTML contains adj_list JSON key", html.contains("adj_list"));
        check("HTML contains moduleInfo JSON key", html.contains("moduleInfo"));
        check("HTML contains model_stats in JSON", html.contains("\"model_stats\""));
        check("HTML contains totalParams in JSON", html.contains("\"totalParams\""));
        check("HTML contains estimatedMacs in JSON", html.contains("\"estimatedMacs\""));
        check("HTML contains updateStats function", html.contains("function updateStats"));
        check("HTML contains modelSizeMB in JSON", html.contains("\"modelSizeMB\""));
        check("HTML contains moduleStats in JSON", html.contains("\"moduleStats\""));
        check("HTML contains fmtK param formatter", html.contains("fmtK"));
        check("HTML contains stats bar with params text", html.contains("params"));
        check("HTML contains macs in stats bar", html.contains("macs"));
        check("HTML contains trainable badge", html.contains("✓") || html.contains("trainable"));
        check("HTML does not crash updateStats", !html.contains("TypeError"));

        // Null options
        String html2 = VistaRender.buildHtml(renderGraph, null, "test2");
        check("buildHtml with null opts", html2 != null && html2.length() > 1000);

        // Null uniqueId
        String html3 = VistaRender.buildHtml(renderGraph, opts, null);
        check("buildHtml with null uniqueId", html3 != null && html3.length() > 1000);

        // Null graph → should throw (NPE propagated)
        try {
            VistaRender.buildHtml(null, opts, "x");
            check("buildHtml(null) throws", false);
        } catch (IllegalArgumentException | NullPointerException e) {
            check("buildHtml(null) throws", true);
        }

        // Empty graph (no nodes)
        TraceGraph emptyGraph = new TraceGraph();
        String htmlEmpty = VistaRender.buildHtml(emptyGraph, opts, "empty");
        check("empty graph → valid HTML", htmlEmpty != null && htmlEmpty.length() > 100);

        // ── 3) VistaOptions ───────────────────────────────────────────────
        VistaOptions o1 = VistaOptions.defaults();
        check("defaults not null", o1 != null);
        check("defaults height >= 560", o1.height() >= 560);
        check("defaults openBrowser=true", o1.openBrowser());
        check("defaults showCompressedView=false", !o1.showCompressedView());
        check("defaults showModuleAttrNames=false", !o1.showModuleAttrNames());
        check("defaults collapseDepth >= 0", o1.collapseModulesAfterDepth() >= 0);
        check("defaults exportFormat=null", o1.exportFormat() == null);
        check("defaults exportPath=null", o1.exportPath() == null);
        check("defaults evalMode=true", o1.evalMode());
        check("defaults showNonGradientNodes=true", o1.showNonGradientNodes());

        // Builder-style: fluent setters (no static builder() method)
        VistaOptions o2 = VistaOptions.defaults();
        o2.height(900);
        o2.openBrowser(true);
        o2.showCompressedView(true);
        o2.collapseModulesAfterDepth(2);
        o2.width(1200);
        o2.evalMode(true);
        o2.showNonGradientNodes(false);
        check("builder height=900", o2.height() == 900);
        check("builder openBrowser=true", o2.openBrowser());
        check("builder showCompressedView=true", o2.showCompressedView());
        check("builder collapseDepth=2", o2.collapseModulesAfterDepth() == 2);
        check("builder width=1200", o2.width() == 1200);
        check("builder evalMode=true", o2.evalMode());
        check("builder showNonGradientNodes=false", !o2.showNonGradientNodes());

        // Fluent chaining (setters return VistaOptions)
        VistaOptions o3 = VistaOptions.defaults();
        VistaOptions r3 = o3.height(800).openBrowser(true);
        check("fluent chaining returns same instance", r3 == o3);
        check("fluent height=800", o3.height() == 800);
        check("fluent openBrowser=true", o3.openBrowser());

        // toString
        String str = o2.toString();
        check("VistaOptions.toString non-empty", str != null && str.length() > 0);

        // ── 4) VistaOps ──────────────────────────────────────────────────
        check("VistaOps.isTracing() initially false", !VistaOps.isTracing());
        check("VistaOps.current() initially null", VistaOps.current() == null);

        // bind/unbind
        VistaOps.unbind(null); // no-op
        check("VistaOps.unbind(null) safe", true);

        // ── 5) Vista.traceFile ───────────────────────────────────────────
        // Nonexistent file → should throw
        String bad = "/tmp/does_not_exist_" + System.nanoTime() + ".structure.json";
        try {
            Vista.traceFile(bad);
            check("traceFile nonexistent → throws", false);
        } catch (Exception e) {
            check("traceFile nonexistent → throws", true);
        }

        // Empty/null string → should throw
        try {
            Vista.traceFile("");
            check("traceFile empty string → throws", false);
        } catch (Exception | Error e) {
            check("traceFile empty string → throws", true);
        }

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("Vista self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}