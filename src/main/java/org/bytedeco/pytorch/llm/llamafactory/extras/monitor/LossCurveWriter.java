/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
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
package org.bytedeco.pytorch.llm.llamafactory.extras.monitor;

import org.bytedeco.pytorch.plot.matplot.Matplotlib;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Logger;

/**
 * ★ The {@code plot_loss} artefact (upstream {@code trainer.plot_loss}).
 *
 * <h2>What upstream writes</h2>
 * <p>Upstream LLaMA-Factory writes two files into the output directory when
 * {@code plot_loss: true}:</p>
 * <ul>
 *   <li>{@code training_loss.png} — the loss curve;</li>
 *   <li>{@code trainer_state.json} — the log history the curve is drawn
 *       from, so the plot can be redrawn later.</li>
 * </ul>
 *
 * <h2>Why the JSON comes first</h2>
 * <p>The JSON is the durable artefact: the PNG is a rendering of it. If
 * the plotting backend is unavailable (a headless build without the
 * rasteriser, or a machine without a display), the run must still leave
 * the log behind — otherwise {@code plot_loss: true} would silently
 * produce nothing and the loss history would be lost with the process.
 * So the JSON is written first and unconditionally; the PNG is a
 * best-effort rendering on top of it, and a failure to render is logged
 * as a warning, never as an error.</p>
 *
 * <h2>The JSON shape</h2>
 * <p>The file is the HuggingFace {@code TrainerState} shape: a list of
 * log records, each holding the step and the metrics of that step.</p>
 *
 * <pre>{@code
 * {"log_history": [
 *   {"loss": 2.31, "step": 10},
 *   {"loss": 1.94, "step": 20}
 * ]}
 * }</pre>
 */
public final class LossCurveWriter {

    private static final Logger LOG = Logger.getLogger(LossCurveWriter.class.getName());

    private final Path outputDir;
    private final List<Map<String, Object>> logHistory = new ArrayList<>();

    public LossCurveWriter(Path outputDir) {
        this.outputDir = outputDir == null ? null : outputDir.toAbsolutePath().normalize();
    }

    /**
     * Records one step.
     *
     * @param step    the global step
     * @param metrics the metrics of that step
     */
    public synchronized void record(int step, Map<String, Double> metrics) {
        if (metrics == null || metrics.isEmpty()) {
            return;
        }
        Map<String, Object> entry = new LinkedHashMap<>();
        entry.put("step", step);
        for (Map.Entry<String, Double> e : metrics.entrySet()) {
            if (e.getKey() == null || e.getValue() == null) continue;
            // The step is stored once, at the top level.
            if ("global_step".equals(e.getKey())) continue;
            entry.put(e.getKey(), e.getValue());
        }
        logHistory.add(entry);
    }

    /** The recorded history. */
    public synchronized List<Map<String, Object>> history() {
        return List.copyOf(logHistory);
    }

    /**
     * Writes the {@code trainer_state.json} (always) and the
     * {@code training_loss.png} (best effort).
     *
     * @return the directory the artefacts were written to, or {@code null}
     *         when nothing was written
     */
    public Path write() {
        if (outputDir == null || logHistory.isEmpty()) {
            return null;
        }
        try {
            Files.createDirectories(outputDir);
        } catch (IOException e) {
            LOG.warning("Could not create the output directory for the loss curve: "
                    + e.getMessage());
            return null;
        }
        Path json = outputDir.resolve("trainer_state.json");
        try {
            Files.writeString(json, toJson(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            LOG.warning("Could not write " + json + ": " + e.getMessage());
            return null;
        }
        writePlot();
        return outputDir;
    }

    /**
     * Renders the loss curve.
     *
     * <p>Never throws: a plotting failure is a missing picture, not a
     * failed training run.</p>
     */
    private void writePlot() {
        double[] xs = new double[logHistory.size()];
        double[] ys = new double[logHistory.size()];
        int n = 0;
        for (int i = 0; i < logHistory.size(); i++) {
            Map<String, Object> e = logHistory.get(i);
            Object loss = e.get("loss");
            if (!(loss instanceof Number num)) {
                continue;
            }
            xs[n] = toDouble(e.get("step"), n);
            ys[n] = num.doubleValue();
            n++;
        }
        if (n == 0) {
            return;
        }
        try {
            Matplotlib.figsize(10, 6);
            Matplotlib.title("Training loss");
            Matplotlib.xlabel("step");
            Matplotlib.ylabel("loss");
            Matplotlib.plot(xs, ys, "train");
            Matplotlib.grid(true);
            Matplotlib.tight_layout();
            Matplotlib.savefig(outputDir.resolve("training_loss.png").toString());
        } catch (Throwable t) {
            LOG.warning("Could not render the loss curve (the JSON history was "
                    + "written anyway): " + t);
        } finally {
            try {
                Matplotlib.close();
            } catch (Throwable ignored) {
            }
        }
    }

    private static double toDouble(Object o, int fallback) {
        if (o instanceof Number n) return n.doubleValue();
        return fallback;
    }

    /** The JSON body of the {@code trainer_state.json}. */
    private String toJson() {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n  \"log_history\": [\n");
        for (int i = 0; i < logHistory.size(); i++) {
            Map<String, Object> e = logHistory.get(i);
            sb.append("    {");
            boolean first = true;
            for (Map.Entry<String, Object> en : e.entrySet()) {
                if (!first) sb.append(", ");
                first = false;
                sb.append(quote(en.getKey())).append(": ");
                Object v = en.getValue();
                if (v instanceof Number || v instanceof Boolean) {
                    sb.append(v);
                } else {
                    sb.append(quote(String.valueOf(v)));
                }
            }
            sb.append("}");
            if (i < logHistory.size() - 1) sb.append(",");
            sb.append("\n");
        }
        sb.append("  ]\n}\n");
        return sb.toString();
    }

    private static String quote(String s) {
        if (s == null) return "\"\"";
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"")
                .replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t") + "\"";
    }
}
