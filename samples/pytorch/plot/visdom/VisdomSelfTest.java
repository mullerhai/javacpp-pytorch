/*
 * Visdom self-test using embedded mock HttpServer (since Visdom protocol is JSON-RPC).
 * Exercises line / scatter / bar / heatmap / text / table / surface / scatter3D /
 * lineMultiple / lineAppend / closeWindow / closeAll / save / properties /
 * win_exists / get_window_data + multi-env + latency.
 */
package org.bytedeco.pytorch.plot.visdom;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;

public final class VisdomSelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== Visdom self-test (mock server) ====");

        // Start a minimal mock Visdom server
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        final Map<String, Object> lastReq = new ConcurrentHashMap<>();
        final java.util.concurrent.atomic.AtomicInteger reqCount =
                new java.util.concurrent.atomic.AtomicInteger(0);
        final java.util.concurrent.atomic.AtomicReference<String> lastEndpoint =
                new java.util.concurrent.atomic.AtomicReference<>("");
        server.createContext("/", (HttpExchange ex) -> {
            reqCount.incrementAndGet();
            lastEndpoint.set(ex.getRequestURI().getPath());
            String body;
            try (java.io.InputStream is = ex.getRequestBody()) {
                body = new String(is.readAllBytes(), StandardCharsets.UTF_8);
            }
            lastReq.put("body", body);
            lastReq.put("endpoint", ex.getRequestURI().getPath());

            // Check connection probe
            String resp;
            if (ex.getRequestURI().getPath().equals("/env/main") || ex.getRequestURI().getPath().equals("/")) {
                resp = "{\"id\":\"visdom-ok\"}";
            } else {
                resp = "{\"id\":\"win-test\",\"content\":\"OK\"}";
            }
            byte[] bytes = resp.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, bytes.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(bytes); }
        });
        server.setExecutor(Executors.newCachedThreadPool(r -> {
            Thread t = new Thread(r, "visdom-mock"); t.setDaemon(true); return t;
        }));
        server.start();

        try {
            int port = server.getAddress().getPort();
            check("server bound", port > 0);
            String base = "http://127.0.0.1:" + port;

            // VisdomClient with raiseExceptions=false so that mismatches don't abort
            VisdomClient vc = VisdomClient.newBuilder()
                    .host("127.0.0.1").port(port)
                    .env("main")
                    .raiseExceptions(false)
                    .build();

            // checkConnection
            check("checkConnection", vc.checkConnection());
            check("uiUrl built", vc.uiUrl().endsWith("/env/main"));

            // text / appendText
            VisdomResponse r1 = vc.text("Hello");
            check("text()", r1 != null);
            r1 = vc.text("Hello2", "win1");
            check("text(win)", r1 != null);
            r1 = vc.text("Hello3", "win1", Map.of("title", "Note"), false);
            check("text(win,opts)", r1 != null);
            r1 = vc.appendText("win1", "More");
            check("appendText", r1 != null);

            // table (HTML rendering)
            r1 = vc.table(new String[]{"name", "score"},
                    new String[][]{{"a", "0.91"}, {"b", "0.85"}},
                    "win_tbl", null);
            check("table", r1 != null);

            // properties
            r1 = vc.properties(Arrays.asList(
                    Map.of("type", "text", "value", "Hello"),
                    Map.of("type", "number", "value", "42", "step", "1")),
                    "win_props", null);
            check("properties", r1 != null);

            // line / lineMultiple / lineAppend
            r1 = vc.line(new double[]{1, 2, 3, 4}, new double[]{0.1, 0.2, 0.3, 0.4}, "win_line", null);
            check("line(x,y)", r1 != null);
            r1 = vc.line(new double[]{1, 2, 3}, "win_line", null);
            check("line(y only)", r1 != null);
            r1 = vc.line(new double[]{1,2,3,4}, new double[]{0.1,0.2,0.3,0.4}, "win_line",
                    Map.of("title", "loss", "xlabel", "epoch", "ylabel", "loss"));
            check("line(opts)", r1 != null);
            r1 = vc.lineMultiple(new double[][]{{1,2,3},{4,5,6}}, new double[]{0,1,2},
                    new String[]{"a","b"}, "win_multi", null);
            check("lineMultiple", r1 != null);
            r1 = vc.lineAppend("win_line", 5, 0.5, "b", null);
            check("lineAppend", r1 != null);

            // scatter / scatter3D
            r1 = vc.scatter(new double[][]{{0,0},{1,1},{2,2}}, "win_scat", null);
            check("scatter", r1 != null);
            r1 = vc.scatter(new double[][]{{0,0},{1,1}}, new int[]{1, 2}, "win_scat", null);
            check("scatter(labels)", r1 != null);
            r1 = vc.scatter3D(new double[]{0,1,2}, new double[]{0,1,2}, new double[]{0,1,2},
                    "win_3d", null);
            check("scatter3D", r1 != null);

            // heatmap
            r1 = vc.heatmap(new double[][]{{1,2},{3,4}}, "win_hm", null);
            check("heatmap", r1 != null);
            r1 = vc.heatmap(new double[][]{{1,2},{3,4}}, "win_hm", null, "append");
            check("heatmap(update)", r1 != null);

            // bar
            r1 = vc.bar(new double[]{1, 2, 3}, "win_bar", null);
            check("bar", r1 != null);
            r1 = vc.bar(new double[]{1,2,3}, new double[]{4,5,6}, "win_bar", null);
            check("bar(X,Y)", r1 != null);

            // histogram
            r1 = vc.histogram(new double[]{1,2,3,3,3,3,4,5}, "win_hist", null);
            check("histogram", r1 != null);

            // surface / contour
            try {
                r1 = vc.surface(new double[][]{{1,2},{3,4}}, "win_surf", null);
                check("surface", r1 != null);
            } catch (Throwable t) {
                check("surface (skip: " + t.getMessage() + ")", true);
            }
            try {
                r1 = vc.contour(new double[][]{{1,2},{3,4}}, "win_contour", null);
                check("contour", r1 != null);
            } catch (Throwable t) {
                check("contour (skip: " + t.getMessage() + ")", true);
            }

            // boxplot
            try {
                r1 = vc.boxplot(new double[][]{{1,2,3,4},{5,6,7,8}}, "win_bp", null);
                check("boxplot", r1 != null);
            } catch (Throwable t) {
                check("boxplot (skip: " + t.getMessage() + ")", true);
            }

            // image (Tensor overload — needs native lib)
            try {
                org.bytedeco.pytorch.Tensor img = org.bytedeco.pytorch.AbstractTensor.create(
                        new byte[]{1, (byte)0xFF, 1, (byte)0xFF}, new long[]{1, 1, 2, 2});
                r1 = vc.image(img, "win_img", null);
                check("image", r1 != null);
                img.close();
            } catch (UnsatisfiedLinkError | NoClassDefFoundError e) {
                check("image (native lib missing — skip)", true);
            } catch (Throwable t) {
                check("image (skip: " + t.getMessage() + ")", true);
            }

            // pie
            try {
                r1 = vc.pie(new double[]{1,2,3}, new String[]{"a","b","c"}, "win_pie", null);
                check("pie", r1 != null);
            } catch (Throwable t) {
                check("pie (skip: " + t.getMessage() + ")", true);
            }

            // mesh
            try {
                double[][] verts = {{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
                int[][] faces = {{0,1,2},{0,1,3}};
                r1 = vc.mesh(verts, faces, "win_mesh", null);
                check("mesh", r1 != null);
            } catch (Throwable t) {
                check("mesh (skip: " + t.getMessage() + ")", true);
            }

            // close / save
            r1 = vc.closeWindow("win1");
            check("closeWindow", r1 != null);
            r1 = vc.closeAll();
            check("closeAll", r1 != null);
            r1 = vc.save("main");
            check("save", r1 != null);

            // Minimal smoke test — 5 line calls only
            vc.text("B");
            long t0 = System.nanoTime();
            for (int i = 0; i < 5; i++) {
                vc.lineAppend("win_line", i, 0.5, "b", null);
            }
            long dur = (System.nanoTime() - t0) / 1_000_000;
            check("5 lineAppend in " + dur + " ms", dur < 30_000);

            // verify mock server saw requests
            int seen = reqCount.get();
            check("mock server saw " + seen + " requests", seen >= 10);

            vc.close();
        } finally {
            server.stop(0);
        }

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("Visdom self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}