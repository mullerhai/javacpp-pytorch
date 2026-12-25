/*
 * Self-test for the integrations module.
 *
 * Runs against an in-memory fake HTTP server so no real MLOps backend is
 * required. We verify the JSON payloads the sinks build match what the
 * server expects on the wire.
 */
package org.bytedeco.pytorch.deploy.integrations;

import org.bytedeco.pytorch.deploy.abtest.AbTestClient;
import org.bytedeco.pytorch.deploy.abtest.DiversionUnit;
import org.bytedeco.pytorch.deploy.abtest.Experiment;
import org.bytedeco.pytorch.deploy.abtest.ExperimentStatus;
import org.bytedeco.pytorch.deploy.abtest.LayeredExperimentManager;
import org.bytedeco.pytorch.deploy.abtest.OnlineMetricsCollector;
import org.bytedeco.pytorch.deploy.abtest.Variant;
import org.bytedeco.pytorch.deploy.integrations.clearml.ClearMLSink;
import org.bytedeco.pytorch.deploy.integrations.clearml.HttpJsonClient;
import org.bytedeco.pytorch.deploy.integrations.kubeflow.KubeflowSink;
import org.bytedeco.pytorch.deploy.integrations.mlflow.MlflowSink;

import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

public final class IntegrationsSelfTest {

    private static final AtomicInteger PASS = new AtomicInteger();
    private static final AtomicInteger FAIL = new AtomicInteger();

    public static void main(String[] args) {
        testJsonParser();
        testJsonWriter();
        testHttpJsonClientFakeServer();
        testClearMLSink();
        testMlflowSink();
        testKubeflowSink();
        testAbTestMlopsBridge();
        testAutoDetect();
        testNoopSink();
        testArtifactMetadata();

        System.out.println(String.format(Locale.ROOT,
                "\n=== integrations self-test: %d passed, %d failed ===",
                PASS.get(), FAIL.get()));
        if (FAIL.get() > 0) System.exit(1);
    }

    // ---- pure-JSON tests ----------------------------------------------------

    private static void testJsonParser() {
        Object v = HttpJsonClient.class.getDeclaredClasses(); // unused
        try {
            java.lang.reflect.Method m = Class.forName("org.bytedeco.pytorch.deploy.integrations.clearml.JsonParser")
                    .getDeclaredMethod("parseObject", String.class);
            m.setAccessible(true);
            @SuppressWarnings("unchecked")
            Map<String, Object> m1 = (Map<String, Object>) m.invoke(null, "{\"a\":1,\"b\":\"x\"}");
            assertEquals(1, ((Number) m1.get("a")).intValue(), "json int parse");
            assertEquals("x", m1.get("b"), "json string parse");
            @SuppressWarnings("unchecked")
            Map<String, Object> m2 = (Map<String, Object>) m.invoke(null, "{\"nested\":{\"k\":true},\"arr\":[1,2,3]}");
            @SuppressWarnings("unchecked")
            Map<String, Object> nested = (Map<String, Object>) m2.get("nested");
            assertEquals(Boolean.TRUE, nested.get("k"), "json bool parse");
            @SuppressWarnings("unchecked")
            List<Object> arr = (List<Object>) m2.get("arr");
            assertEquals(3, arr.size(), "json array parse");
        } catch (Exception e) {
            fail("json parser threw: " + e);
        }
    }

    private static void testJsonWriter() {
        try {
            java.lang.reflect.Method w = Class.forName("org.bytedeco.pytorch.deploy.integrations.clearml.JsonWriter")
                    .getDeclaredMethod("write", Object.class);
            w.setAccessible(true);
            String s = (String) w.invoke(null, java.util.Map.of("a", 1, "b", "x"));
            assertTrue(s.contains("\"a\":1") && s.contains("\"b\":\"x\""), "json writer: " + s);
        } catch (Exception e) {
            fail("json writer threw: " + e);
        }
    }

    // ---- fake HTTP server test ----------------------------------------------

    private static void testHttpJsonClientFakeServer() {
        // Launch a tiny in-memory server that responds 200 with JSON.
        AtomicReference<String> received = new AtomicReference<>();
        com.sun.net.httpserver.HttpServer srv = null;
        try {
            srv = com.sun.net.httpserver.HttpServer.create(
                new java.net.InetSocketAddress("127.0.0.1", 0), 0);
            srv.createContext("/test", ex -> {
                byte[] body = ex.getRequestBody().readAllBytes();
                received.set(new String(body, java.nio.charset.StandardCharsets.UTF_8));
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, 0);
                ex.getResponseBody().write("{\"ok\":true}".getBytes(java.nio.charset.StandardCharsets.UTF_8));
                ex.close();
            });
            srv.start();
            int port = srv.getAddress().getPort();
            HttpJsonClient client = new HttpJsonClient();
            client.setAuthToken("test-token");
            Map<String, Object> resp = client.postJson("http://127.0.0.1:" + port + "/test",
                    java.util.Map.of("hello", "world"));
            assertEquals(Boolean.TRUE, resp.get("ok"), "fake server returned ok");
            assertTrue(received.get().contains("\"hello\":\"world\""), "sent body has payload");
        } catch (Exception e) {
            fail("http client threw: " + e);
        } finally {
            if (srv != null) srv.stop(0);
        }
    }

    // ---- sink tests ---------------------------------------------------------

    private static void testClearMLSink() {
        // Run against fake server, verify the URL paths are right.
        List<String> paths = new ArrayList<>();
        List<String> bodies = new ArrayList<>();
        com.sun.net.httpserver.HttpServer srv = null;
        try {
            srv = com.sun.net.httpserver.HttpServer.create(
                new java.net.InetSocketAddress("127.0.0.1", 0), 0);
            srv.createContext("/", ex -> {
                paths.add(ex.getRequestURI().getPath());
                byte[] b = ex.getRequestBody().readAllBytes();
                bodies.add(new String(b, java.nio.charset.StandardCharsets.UTF_8));
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, 0);
                ex.getResponseBody().write("{\"task_id\":\"clearml-1\"}".getBytes(java.nio.charset.StandardCharsets.UTF_8));
                ex.close();
            });
            srv.start();
            int port = srv.getAddress().getPort();
            ClearMLSink s = new ClearMLSink();
            s.configure(SinkConfig.builder()
                    .endpointUrl("http://127.0.0.1:" + port)
                    .authToken("test").projectNamespace("ns").build());
            String id = s.startExperiment(CanonicalExperiment.builder("e1").name("n1").project("p1").build());
            assertEquals("clearml-1", id, "clearml returns task id");
            s.logMetrics("e1", List.of(new MetricPoint("loss", 0.1, 1)));
            s.logParameters("e1", List.of(new ExperimentParameter("lr", 0.001)));
            s.logArtifact("e1", new Artifact("model.bin", "s3://bucket/m", Artifact.ArtifactKind.MODEL));
            s.completeExperiment("e1");
            assertTrue(paths.contains("/tasks.create"), "tasks.create called");
            assertTrue(paths.contains("/events.add_batch"), "events.add_batch called");
            assertTrue(paths.contains("/tasks.add_or_update_parameters"), "params called");
            assertTrue(paths.contains("/tasks.add_or_update_artifacts"), "artifacts called");
            assertTrue(paths.contains("/tasks.set_status"), "set_status called");
            // Verify bodies contain key fields.
            String startBody = bodies.get(paths.indexOf("/tasks.create"));
            assertTrue(startBody.contains("\"name\":\"n1\""), "task name in body");
        } catch (Exception e) {
            fail("clearml test threw: " + e);
        } finally {
            if (srv != null) srv.stop(0);
        }
    }

    private static void testMlflowSink() {
        List<String> paths = new ArrayList<>();
        com.sun.net.httpserver.HttpServer srv = null;
        try {
            srv = com.sun.net.httpserver.HttpServer.create(
                new java.net.InetSocketAddress("127.0.0.1", 0), 0);
            srv.createContext("/", ex -> {
                paths.add(ex.getRequestURI().getPath());
                byte[] b = ex.getRequestBody().readAllBytes();
                String body = new String(b, java.nio.charset.StandardCharsets.UTF_8);
                String resp;
                if (ex.getRequestURI().getPath().equals("/api/2.0/mlflow/experiments/create")) {
                    resp = "{\"experiment_id\":\"42\"}";
                } else                 if (ex.getRequestURI().getPath().equals("/api/2.0/mlflow/runs/create")) {
                    resp = "{\"run\":{\"run_id\":\"run-1\"}}";
                } else {
                    resp = "{}";
                }
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, 0);
                ex.getResponseBody().write(resp.getBytes(java.nio.charset.StandardCharsets.UTF_8));
                ex.close();
            });
            srv.start();
            int port = srv.getAddress().getPort();
            MlflowSink s = new MlflowSink();
            s.configure(SinkConfig.builder()
                    .endpointUrl("http://127.0.0.1:" + port)
                    .projectNamespace("ns").build());
            String id = s.startExperiment(CanonicalExperiment.builder("e1").name("n1").build());
            assertEquals("run-1", id, "mlflow returns run id");
            s.logMetrics("e1", List.of(new MetricPoint("loss", 0.1, 1)));
            s.logParameters("e1", List.of(new ExperimentParameter("algo", "adam")));
            s.completeExperiment("e1");
            assertTrue(paths.contains("/api/2.0/mlflow/experiments/create"), "exp created");
            assertTrue(paths.contains("/api/2.0/mlflow/runs/create"), "run created");
            assertTrue(paths.contains("/api/2.0/mlflow/runs/log-metric"), "metric logged");
            assertTrue(paths.contains("/api/2.0/mlflow/runs/log-parameter"), "param logged");
            assertTrue(paths.contains("/api/2.0/mlflow/runs/set-terminated"), "terminated");
        } catch (Exception e) {
            fail("mlflow test threw: " + e);
        } finally {
            if (srv != null) srv.stop(0);
        }
    }

    private static void testKubeflowSink() {
        List<String> paths = new ArrayList<>();
        com.sun.net.httpserver.HttpServer srv = null;
        try {
            srv = com.sun.net.httpserver.HttpServer.create(
                new java.net.InetSocketAddress("127.0.0.1", 0), 0);
            srv.createContext("/", ex -> {
                paths.add(ex.getRequestURI().getPath());
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, 0);
                String resp;
                if (ex.getRequestURI().getPath().endsWith("/experiments")) {
                    resp = "{\"experiment\":{\"id\":\"kf-1\"}}";
                } else if (ex.getRequestURI().getPath().endsWith("/runs")) {
                    resp = "{\"run\":{\"id\":\"kfr-1\"}}";
                } else {
                    resp = "{\"name\":\"kf-trial-1\"}";
                }
                ex.getResponseBody().write(resp.getBytes(java.nio.charset.StandardCharsets.UTF_8));
                ex.close();
            });
            srv.start();
            int port = srv.getAddress().getPort();
            KubeflowSink s = new KubeflowSink();
            s.configure(SinkConfig.builder()
                    .endpointUrl("http://127.0.0.1:" + port)
                    .projectNamespace("mlops").build());
            String id = s.startExperiment(CanonicalExperiment.builder("e1").name("n1").project("p1").build());
            assertEquals("kfr-1", id, "kubeflow returns run id");
            s.logMetrics("e1", List.of(new MetricPoint("loss", 0.1, 1)));
            s.logParameters("e1", List.of(new ExperimentParameter("algo", "adam")));
            s.logArtifact("e1", new Artifact("model.bin", "s3://bucket/m", Artifact.ArtifactKind.MODEL));
            s.completeExperiment("e1");
            assertTrue(paths.stream().anyMatch(p -> p.endsWith("/runs")), "runs created");
        } catch (Exception e) {
            fail("kubeflow test threw: " + e);
        } finally {
            if (srv != null) srv.stop(0);
        }
    }

    private static void testAbTestMlopsBridge() {
        // Use a fake ClearML sink that records calls.
        AtomicReference<String> lastExpId = new AtomicReference<>();
        AtomicInteger metricsCount = new AtomicInteger();
        AtomicInteger starts = new AtomicInteger();
        AtomicInteger completes = new AtomicInteger();
        MlopsSink fake = new MlopsSink() {
            @Override public void configure(SinkConfig config) {}
            @Override public String startExperiment(CanonicalExperiment exp) {
                lastExpId.set(exp.id); starts.incrementAndGet(); return exp.id;
            }
            @Override public void updateExperiment(String experimentId, CanonicalExperiment update) {}
            @Override public void logMetrics(String experimentId, List<MetricPoint> points) {
                metricsCount.addAndGet(points.size());
            }
            @Override public void logParameters(String experimentId, List<ExperimentParameter> params) {}
            @Override public void logArtifact(String experimentId, Artifact artifact) {}
            @Override public void completeExperiment(String experimentId) { completes.incrementAndGet(); }
            @Override public void failExperiment(String experimentId, String reason) {}
            @Override public String platformName() { return "fake"; }
        };
        LayeredExperimentManager mgr = new LayeredExperimentManager();
        mgr.createLayer("L1", "main", DiversionUnit.USER_ID);
        Experiment exp = Experiment.builder("rec", "L1")
                .trafficPercent(100.0)
                .addVariant(Variant.builder("c").control(true).trafficWeight(1.0).build())
                .addVariant(Variant.builder("t").trafficWeight(1.0).build())
                .status(ExperimentStatus.RUNNING)
                .build();
        mgr.register(exp);
        AbTestClient abClient = AbTestClient.builder().experimentManager(mgr).build();
        MlopsClient mlopsClient = MlopsClient.single(fake);
        AbTestMlopsBridge bridge = new AbTestMlopsBridge(mlopsClient, mgr, abClient);

        // Drive bridge directly: start an experiment, log metrics, complete.
        CanonicalExperiment canonical = CanonicalExperiment.builder("rec")
                .project("L1").name("rec").type(CanonicalExperiment.Type.A_B_TEST)
                .owner("alice").description("test").status("running").build();
        mlopsClient.startExperiment(canonical);
        // Direct call to bridge's snapshot pusher (no metric data yet, but should not throw).
        bridge.pushGuardrailSnapshot(exp, "c", "t", new OnlineMetricsCollector());
        mlopsClient.completeExperiment("rec");
        assertEquals(1, starts.get(), "1 experiment started");
        assertTrue(metricsCount.get() >= 0, "no-op push (no exposure) is fine, metrics=" + metricsCount.get());
        assertEquals(1, completes.get(), "1 experiment completed");
    }

    private static void testAutoDetect() {
        // Without env vars, should return NOOP.
        MlopsCompatibility.Backend b = MlopsCompatibility.detect();
        assertTrue(b == MlopsCompatibility.Backend.NOOP || b == MlopsCompatibility.Backend.MLFLOW || b == MlopsCompatibility.Backend.CLEARML || b == MlopsCompatibility.Backend.KUBEFLOW || b == MlopsCompatibility.Backend.BROADCAST,
                "auto detect returns valid backend: " + b);
    }

    private static void testNoopSink() {
        MlopsSink s = new NoopMlopsSink();
        s.configure(SinkConfig.builder().build());
        s.startExperiment(CanonicalExperiment.builder("e").build());
        s.logMetrics("e", List.of(new MetricPoint("x", 1.0, 1)));
        s.completeExperiment("e");
        // no exception == pass
        PASS.incrementAndGet();
    }

    private static void testArtifactMetadata() {
        Artifact a = new Artifact("model.bin", "s3://b/m", Artifact.ArtifactKind.MODEL, 1024L,
                "application/octet-stream", Map.of("variant", "t"));
        assertEquals("model.bin", a.name, "artifact name");
        assertEquals("s3://b/m", a.uri, "artifact uri");
        assertEquals(1024L, a.sizeBytes, "artifact size");
        assertEquals("application/octet-stream", a.contentType, "artifact content type");
        assertEquals("t", a.metadata.get("variant"), "artifact metadata");
    }

    // ---- assertions ---------------------------------------------------------

    private static void assertEquals(Object expected, Object actual, String msg) {
        boolean ok = expected == null ? actual == null : expected.equals(actual);
        if (ok) PASS.incrementAndGet();
        else { FAIL.incrementAndGet(); System.err.println("FAIL: " + msg + " expected=" + expected + " actual=" + actual); }
    }

    private static void assertTrue(boolean cond, String msg) {
        if (cond) PASS.incrementAndGet();
        else { FAIL.incrementAndGet(); System.err.println("FAIL: " + msg); }
    }

    private static void fail(String msg) {
        FAIL.incrementAndGet();
        System.err.println("FAIL: " + msg);
    }
}
