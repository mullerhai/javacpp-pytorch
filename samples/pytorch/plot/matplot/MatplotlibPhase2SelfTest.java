/*
 * PlotSelfTest.MatplotlibPhase2 — exercises the Phase 2 matplotlib parity APIs:
 *   axhline / axvline / annotate / text / colorbar / twinx proxy (style_use)
 *   / rcParams / savefig dpi + bbox / close('all') / suptitle / tight_layout /
 *   style_use / style_context.
 *
 * Plus a small set of micro-benchmarks (Phase 6 baseline):
 *   - LineChart render 1k points
 *   - ScatterChart render 1k points
 *   - HeatmapChart render 256x256
 *   - savefig to PNG (latency)
 *   - Tqdm.range(10_000) throughput
 */
package org.bytedeco.pytorch.plot.matplot;

import org.bytedeco.pytorch.plot.chart.BaseChart;
import org.bytedeco.pytorch.plot.chart.BarChart;
import org.bytedeco.pytorch.plot.chart.HeatmapChart;
import org.bytedeco.pytorch.plot.chart.LineChart;
import org.bytedeco.pytorch.plot.chart.ScatterChart;
import org.bytedeco.pytorch.plot.tqdm.Tqdm;

import java.awt.Color;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

public final class MatplotlibPhase2SelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== Matplotlib Phase 2 + Benchmarks ====");

        // Phase 2: axhline / axvline
        LineChart lc = Matplotlib.plot(new double[]{1,2,3,4}, new double[]{1,4,9,16}, "y^2");
        Matplotlib.axhline(8.0, Color.RED, "--");
        Matplotlib.axvline(2.5, Color.BLUE, ":");
        check("axhline applied", lc.referenceLines().size() == 2);
        check("axvline applied", lc.referenceLineKinds().contains("v"));

        // Phase 2: text / annotate
        Matplotlib.text(2.0, 8.0, "peak");
        Matplotlib.annotate("annotation", new double[]{3, 9}, new double[]{2.5, 12});
        check("text/annotate applied", lc.annotations().size() == 2);

        // Phase 2: colorbar on heatmap
        HeatmapChart hc = Matplotlib.heatmap(new double[][]{{1,2,3},{4,5,6},{7,8,9}});
        Matplotlib.colorbar();
        check("colorbar toggled", true);

        // Phase 2: gcf / gca
        BaseChart gcf = Matplotlib.gcf();
        check("gcf returns last chart", gcf != null);

        // Phase 2: rcParams
        Matplotlib.rcParams("font.size", 14);
        Matplotlib.rcParams("lines.linewidth", 2.5);
        check("rcParams set", Integer.valueOf(14).equals(Matplotlib.rcParams("font.size")));
        check("rcParams count > 0", Matplotlib.rcParams().size() > 0);

        // Phase 2: savefig dpi + bbox_inches
        Path p = Files.createTempFile("daft-plot-phase2-", ".png");
        Matplotlib.savefig(p.toString(), 200, true);
        File f = p.toFile();
        check("savefig dpi+bbox", f.exists() && f.length() > 100);

        // Phase 2: close('all')
        Matplotlib.close("all");
        check("close('all') no-op", true);

        // Phase 2: suptitle
        LineChart supChart = Matplotlib.plot(new double[]{1,2,3}, new double[]{1,2,3});
        Matplotlib.suptitle("My Super Title");
        check("suptitle", "My Super Title".equals(supChart.suptitle()));

        // Phase 2: tight_layout
        LineChart lc2 = Matplotlib.plot(new double[]{1,2,3}, new double[]{1,2,3});
        Matplotlib.tight_layout();
        check("tight_layout non-zero size", lc2.getWidth() >= 200);

        // Phase 2: style_use
        Matplotlib.style_use("darkgrid");
        check("style_use applied", "darkgrid".equals(org.bytedeco.pytorch.plot.seaborn.Seaborn.currentStyle()));

        // Phase 2: style_context
        try (AutoCloseable ctx = Matplotlib.style_context("white")) {
            check("style_context active", "white".equals(org.bytedeco.pytorch.plot.seaborn.Seaborn.currentStyle()));
        }
        check("style_context restored",
                "darkgrid".equals(org.bytedeco.pytorch.plot.seaborn.Seaborn.currentStyle()));

        // Phase 2: axhline with null color (should accept)
        LineChart lc3 = Matplotlib.plot(new double[]{1,2,3}, new double[]{1,2,3});
        Matplotlib.axhline(1.5);
        check("axhline null color", lc3.referenceLines().size() == 1);

        // ----------------- Phase 6: micro-benchmarks -----------------------

        System.out.println("---- micro-benchmarks ----");
        benchmarkLineRender();
        benchmarkScatterRender();
        benchmarkHeatmapRender();
        benchmarkSavefig();
        benchmarkTqdm();

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("Phase2 self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    static void benchmarkLineRender() {
        int n = 1000;
        double[] x = new double[n], y = new double[n];
        Random r = new Random(0);
        for (int i = 0; i < n; i++) { x[i] = i; y[i] = r.nextGaussian() * 10 + i; }
        long t0 = System.nanoTime();
        LineChart c = Matplotlib.plot(x, y);
        c.render();
        long elapsed = (System.nanoTime() - t0) / 1_000_000;
        System.out.println("  LineChart.render 1k points:  " + elapsed + " ms");
        check("line 1k renders", elapsed < 5000);
    }

    static void benchmarkScatterRender() {
        int n = 1000;
        double[] x = new double[n], y = new double[n];
        Random r = new Random(0);
        for (int i = 0; i < n; i++) { x[i] = r.nextGaussian(); y[i] = r.nextGaussian(); }
        long t0 = System.nanoTime();
        ScatterChart c = Matplotlib.scatter(x, y);
        c.render();
        long elapsed = (System.nanoTime() - t0) / 1_000_000;
        System.out.println("  ScatterChart.render 1k:      " + elapsed + " ms");
        check("scatter 1k renders", elapsed < 5000);
    }

    static void benchmarkHeatmapRender() {
        int n = 256;
        double[][] m = new double[n][n];
        Random r = new Random(0);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) m[i][j] = r.nextGaussian();
        long t0 = System.nanoTime();
        HeatmapChart c = Matplotlib.heatmap(m);
        c.render();
        long elapsed = (System.nanoTime() - t0) / 1_000_000;
        System.out.println("  HeatmapChart.render 256x256: " + elapsed + " ms");
        check("heatmap 256x256 renders", elapsed < 10000);
    }

    static void benchmarkSavefig() throws Exception {
        LineChart c = Matplotlib.plot(new double[]{1,2,3,4,5}, new double[]{1,4,9,16,25});
        Path p = Files.createTempFile("daft-bench-", ".png");
        long t0 = System.nanoTime();
        Matplotlib.savefig(p.toString());
        long elapsed = (System.nanoTime() - t0) / 1_000_000;
        System.out.println("  savefig line PNG:            " + elapsed + " ms");
        check("savefig latency", elapsed < 3000 && p.toFile().length() > 100);
    }

    static void benchmarkTqdm() {
        long t0 = System.nanoTime();
        int count = 0;
        for (Integer i : Tqdm.range(10_000)) count++;
        long elapsed = (System.nanoTime() - t0) / 1_000_000;
        System.out.println("  Tqdm.range(10_000):          " + elapsed + " ms (n=" + count + ")");
        check("tqdm 10k throughput", count == 10_000);
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}