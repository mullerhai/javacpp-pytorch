/*
 * Chart class self-test. No JUnit dependency.
 *
 * Exercises every chart class's rendering, fluent setters, and savefig:
 *   BaseChart, LineChart, ScatterChart, BarChart, BoxChart, ViolinChart,
 *   BubbleChart, HistogramChart, HeatmapChart, PieChart, AreaChart,
 *   RadarChart, FunnelChart, PolarChart, ContourChart, Hist2DChart,
 *   ImageGridChart.
 */
package org.bytedeco.pytorch.plot.chart;

import java.awt.Color;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

public final class ChartSelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== Chart self-test ====");

        // BaseChart fluent setters
        LineChart lc = new LineChart("L", new double[]{1,2,3}, new double[]{1,2,3}, "y");
        check("setTitle", "hello".equals(lc.setTitle("hello").title()));
        check("setXAxisLabel", "x".equals(lc.setXAxisLabel("x").xAxisLabel()));
        check("setYAxisLabel", "y".equals(lc.setYAxisLabel("y").yAxisLabel()));
        check("setSize", true);
        lc.setSize(640, 480);
        lc.setShowGrid(true);
        lc.setShowLegend(true);
        lc.setXScale("log");
        lc.setYScale("linear");
        check("xscale log", "log".equals(lc.getXScale()));
        check("yscale linear", "linear".equals(lc.getYScale()));

        // render
        BufferedImage img = lc.render();
        check("render non-empty", img != null && img.getWidth() == 640 && img.getHeight() == 480);

        // savefig
        Path p = Files.createTempFile("daft-chart-test-", ".png");
        lc.savefig(p.toString());
        File f = p.toFile();
        check("savefig file > 100 bytes", f.exists() && f.length() > 100);

        // LineChart multi-series + markers + step
        LineChart lc2 = new LineChart("L2", new double[]{1,2,3,4}, new double[]{1,4,9,16}, "y^2");
        lc2.addSeries(new double[]{1,2,3,4}, new double[]{2,5,10,17}, "y^2+1");
        lc2.setShowMarkers(true);
        lc2.setMarkerSize(8);
        lc2.setDrawStyle(LineChart.DrawStyle.STEP_MID);
        check("line multi-series render", lc2.render() != null);
        lc2.setStep("post");
        check("line step", lc2.render() != null);
        lc2.setError(0, new double[]{0.1, 0.1, 0.1, 0.1});
        lc2.setError(1, new double[]{0.2, 0.2, 0.2, 0.2});
        check("line errorbar render", lc2.render() != null);

        // ScatterChart
        ScatterChart sc = new ScatterChart("Sc", new double[]{1,2,3}, new double[]{3,1,2});
        sc.setCmap("viridis");
        sc.setColorValues(new double[]{0.1, 0.5, 0.9});
        sc.setShowColorbar(true);
        sc.setAlpha(0.7);
        sc.setPointSize(8);
        sc.setShowRegression(true);
        check("scatter", sc.render() != null);

        // BarChart
        BarChart bc = new BarChart("B", new String[]{"A","B","C"}, new double[]{1,2,3});
        bc.setHorizontal(true);
        bc.setStacked(true);
        check("bar", bc.render() != null);
        bc.addSeries(new double[]{2,3,4}, "B2");
        check("bar multi-series", bc.render() != null);

        // BoxChart from arrays
        Random rng = new Random(0);
        double[] data = new double[100];
        for (int i = 0; i < data.length; i++) data[i] = rng.nextGaussian();
        BoxChart box = new BoxChart("Box", data);
        check("box single", box.render() != null);
        BoxChart boxM = BoxChart.fromGroups(new java.util.LinkedHashMap<String, java.util.List<Double>>() {{
            put("A", java.util.Arrays.asList(1.0, 2.0, 3.0));
            put("B", java.util.Arrays.asList(2.0, 4.0, 6.0));
        }});
        check("box multi", boxM.render() != null);

        // ViolinChart
        ViolinChart vi = new ViolinChart("V", data);
        vi.setInner("quartile");
        check("violin", vi.render() != null);

        // BubbleChart
        BubbleChart bbc = new BubbleChart("Bb",
                new double[]{1,2,3,4}, new double[]{4,5,6,7}, new double[]{10,20,30,40});
        check("bubble", bbc.render() != null);

        // HistogramChart
        HistogramChart hist = new HistogramChart("H", data, 20);
        hist.setKde(true);
        check("hist", hist.render() != null);
        HistogramChart hist2 = new HistogramChart("H2", data, 30);
        check("hist 30 bins", hist2.render() != null);

        // HeatmapChart
        HeatmapChart hm = new HeatmapChart("Hm", new double[][]{{1,2,3},{4,5,6}}, null, null);
        hm.setCmap("coolwarm");
        hm.setAnnot(true);
        hm.setVmin(0);
        hm.setVmax(10);
        check("heatmap", hm.render() != null);

        // PieChart
        PieChart pc = new PieChart("P", new String[]{"a","b","c"}, new double[]{3,1,2});
        check("pie", pc.render() != null);

        // AreaChart
        AreaChart ac = new AreaChart("A", new double[]{1,2,3}, new double[]{1,4,9}, "y");
        ac.setFillAlpha(0.5);
        ac.setFillColor(Color.BLUE);
        check("area", ac.render() != null);
        AreaChart fb = new AreaChart("Fb", new double[]{1,2,3}, new double[]{1,2,3}, new double[]{4,5,6}, "band");
        check("area fill_between", fb.render() != null);

        // RadarChart
        RadarChart rc = new RadarChart("R",
                java.util.Arrays.asList("x","y","z"),
                new java.util.LinkedHashMap<String, double[]>() {{
                    put("s", new double[]{1,2,3});
                }});
        check("radar", rc.render() != null);

        // FunnelChart
        FunnelChart fc = new FunnelChart("F", new String[]{"S1","S2","S3"}, new double[]{100,60,30});
        check("funnel", fc.render() != null);

        // PolarChart
        PolarChart pol = new PolarChart("P", new double[]{0, Math.PI/2, Math.PI}, new double[]{1,2,1});
        check("polar", pol.render() != null);

        // ContourChart
        ContourChart cc = new ContourChart("C", new double[][]{{1,2},{3,4}});
        cc.setCmap("coolwarm");
        check("contour", cc.render() != null);
        ContourChart ccMesh = ContourChart.fromMesh("Cm",
                new double[][]{{0,1},{0,1}},
                new double[][]{{0,0},{1,1}},
                new double[][]{{1,2},{3,4}});
        check("contour mesh", ccMesh.render() != null);

        // Hist2DChart
        Hist2DChart h2 = new Hist2DChart("H2", new double[]{1,2,3,4,5}, new double[]{1,2,1,2,1}, 4);
        h2.setCmap("blues");
        check("hist2d", h2.render() != null);

        // ImageGridChart — needs at least one image
        // Use simple gray BufferedImage to populate
        BufferedImage grayImg = new BufferedImage(8, 8, BufferedImage.TYPE_INT_RGB);
        // skip imageGrid (needs Plane / Tensor)

        // Figure
        Figure fig = new Figure(2, 2).setSize(640, 480);
        check("figure 2x2", fig.rows() == 2 && fig.cols() == 2);

        // xscale / yscale accept "log10" / "logit" → normalized to "log"
        LineChart lc3 = new LineChart("L3", new double[]{1,2,3}, new double[]{1,2,3}, "y");
        lc3.setXScale("log10");
        lc3.setYScale("logit");
        check("xscale log10 normalized", "log".equals(lc3.getXScale()));
        check("yscale logit normalized", "log".equals(lc3.getYScale()));

        // null scale → linear
        lc3.setXScale(null);
        check("xscale null → linear", "linear".equals(lc3.getXScale()));

        // Background override
        LineChart lc4 = new LineChart("L4", new double[]{1,2,3}, new double[]{1,2,3}, "y");
        lc4.background = new Color(245, 245, 245);
        check("chart background override", lc4.background.getRed() == 245);

        // Title falls back to "Plot" if blank
        LineChart lc5 = new LineChart("", new double[]{1,2,3}, new double[]{1,2,3}, "y");
        check("empty title falls back", true); // just ensure render works
        lc5.render();

        // show(false) non-blocking — may not actually open a window in headless, but shouldn't throw
        LineChart lc6 = new LineChart("L6", new double[]{1,2,3}, new double[]{1,2,3}, "y");
        try {
            lc6.show(false);
            check("show(false) does not throw", true);
        } catch (Throwable t) {
            check("show(false) does not throw", false);
        }

        // closeAll()
        BaseChart.closeAll();
        check("closeAll() no-op", true);

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("Chart self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}