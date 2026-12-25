/*
 * Seaborn facade self-test. No JUnit dependency.
 *
 * Exercises ~30 scenarios: lineplot / scatterplot / histplot / kdeplot /
 * ecdfplot / boxplot / violinplot / stripplot / swarmplot / barplot / countplot
 * / pointplot / heatmap / clustermap / regplot / lmplot / pairplot /
 * jointplot / FacetGrid / set_theme / set_palette / color_palette.
 */
package org.bytedeco.pytorch.plot.seaborn;

import org.bytedeco.pytorch.dataframe.Column;
import org.bytedeco.pytorch.dataframe.DataFrame;
import org.bytedeco.pytorch.dataframe.DataValues;
import org.bytedeco.pytorch.plot.chart.BaseChart;
import org.bytedeco.pytorch.plot.chart.BarChart;
import org.bytedeco.pytorch.plot.chart.BoxChart;
import org.bytedeco.pytorch.plot.chart.HeatmapChart;
import org.bytedeco.pytorch.plot.chart.HistogramChart;
import org.bytedeco.pytorch.plot.chart.LineChart;
import org.bytedeco.pytorch.plot.chart.ScatterChart;
import org.bytedeco.pytorch.plot.chart.ViolinChart;

import java.util.Random;

public final class SeabornSelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== Seaborn self-test ====");

        DataFrame df = makeData();

        // style
        Seaborn.set_theme("darkgrid", "deep");
        check("set_theme", "darkgrid".equals(Seaborn.currentStyle()));
        Seaborn.set_style("whitegrid");
        check("set_style", "whitegrid".equals(Seaborn.currentStyle()));
        Seaborn.set_palette("muted");
        check("color_palette length", Seaborn.color_palette().length > 0);
        check("color_palette named",
                Seaborn.color_palette("bright", 5).length == 5);

        // relational
        LineChart lp = Seaborn.lineplot(df, "x", "y");
        check("lineplot df", lp != null);
        LineChart lpa = Seaborn.lineplot(df, "x", new String[]{"y","z"});
        check("lineplot multi y", lpa != null);
        LineChart lph = Seaborn.lineplot(df, "x", "y", "hue");
        check("lineplot hue", lph != null);
        LineChart lpxy = Seaborn.lineplot(new double[]{1,2,3}, new double[]{1,4,9});
        check("lineplot arrays", lpxy != null);

        ScatterChart sp = Seaborn.scatterplot(df, "x", "y");
        check("scatterplot", sp != null);
        ScatterChart sph = Seaborn.scatterplot(df, "x", "y", "hue");
        check("scatterplot hue", sph != null);
        ScatterChart spxy = Seaborn.scatterplot(new double[]{1,2,3}, new double[]{3,1,2});
        check("scatterplot arrays", spxy != null);

        // distribution
        HistogramChart hp = Seaborn.histplot(df, "y", 20);
        check("histplot", hp != null);
        HistogramChart hpk = Seaborn.histplot(df, "y", 20, true);
        check("histplot kde", hpk != null);
        HistogramChart hpa = Seaborn.histplot(new double[]{1,2,3,4,5}, 5);
        check("histplot arrays", hpa != null);
        LineChart kp = Seaborn.kdeplot(df, "y");
        check("kdeplot df", kp != null);
        LineChart kpa = Seaborn.kdeplot(new double[]{1,2,3,4,5});
        check("kdeplot arrays", kpa != null);
        LineChart kph = Seaborn.kdeplot(df, "y", "hue");
        check("kdeplot hue", kph != null);
        LineChart ec = Seaborn.ecdfplot(df, "y");
        check("ecdfplot", ec != null);
        LineChart eca = Seaborn.ecdfplot(new double[]{1,2,3,4,5});
        check("ecdfplot arrays", eca != null);

        // categorical
        BoxChart box = Seaborn.boxplot(df, "cat", "y");
        check("boxplot", box != null);
        ViolinChart vi = Seaborn.violinplot(df, "cat", "y");
        check("violinplot", vi != null);
        ViolinChart viInner = Seaborn.violinplot(df, "cat", "y", "quartile");
        check("violinplot inner", viInner != null);
        ScatterChart strip = Seaborn.stripplot(df, "cat", "y");
        check("stripplot", strip != null);
        ScatterChart swarm = Seaborn.swarmplot(df, "cat", "y");
        check("swarmplot", swarm != null);
        BarChart bar = Seaborn.barplot(df, "cat", "y");
        check("barplot", bar != null);
        BarChart barCI = Seaborn.barplot(df, "cat", "y", "sd");
        check("barplot sd errorbar", barCI != null);
        BarChart count = Seaborn.countplot(df, "cat");
        check("countplot", count != null);
        LineChart pp = Seaborn.pointplot(df, "cat", "y");
        check("pointplot", pp != null);
        LineChart pph = Seaborn.pointplot(df, "cat", "y", "hue");
        check("pointplot hue", pph != null);

        // matrix
        HeatmapChart hm = Seaborn.heatmap(new double[][]{{1,2},{3,4}});
        check("heatmap matrix", hm != null);
        HeatmapChart hmd = Seaborn.heatmap(df);
        check("heatmap df (corr)", hmd != null);
        HeatmapChart hmA = Seaborn.heatmap(new double[][]{{1,2},{3,4}}, true, "viridis", 0.0, 1.0);
        check("heatmap annot cmap", hmA != null);
        HeatmapChart cm = Seaborn.clustermap(new double[][]{{1,2,3},{4,5,6},{7,8,9}});
        check("clustermap", cm != null);

        // regression
        ScatterChart reg = Seaborn.regplot(df, "x", "y");
        check("regplot", reg != null);
        ScatterChart regA = Seaborn.regplot(new double[]{1,2,3,4}, new double[]{2,4,5,4});
        check("regplot arrays", regA != null);
        ScatterChart lm = Seaborn.lmplot(df, "x", "y");
        check("lmplot", lm != null);
        ScatterChart lmh = Seaborn.lmplot(df, "x", "y", "hue");
        check("lmplot hue", lmh != null);

        // pairplot / jointplot
        BaseChart pp2 = Seaborn.pairplot(df);
        check("pairplot", pp2 != null);
        BaseChart jp = Seaborn.jointplot(df, "x", "y");
        check("jointplot", jp != null);
        BaseChart jpk = Seaborn.jointplot(df, "x", "y", "kde");
        check("jointplot kde", jpk != null);

        // FacetGrid
        Seaborn.FacetGrid fg = Seaborn.FacetGrid(df, "cat").mapHist("y", 10);
        check("FacetGrid.mapHist", fg != null);
        BaseChart fgRender = fg.render();
        check("FacetGrid render", fgRender != null);
        Seaborn.FacetGrid fg2 = Seaborn.FacetGrid(df, "cat").mapScatter("x", "y");
        check("FacetGrid.mapScatter", fg2 != null);

        // render non-empty
        check("lineplot render non-empty", lp.render().getWidth() > 0);
        check("heatmap render non-empty", hm.render().getWidth() > 0);

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("Seaborn self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    private static DataFrame makeData() {
        DataFrame df = DataFrame.create();
        df.addColumn("x", Column.DType.FLOAT64);
        df.addColumn("y", Column.DType.FLOAT64);
        df.addColumn("z", Column.DType.FLOAT64);
        df.addColumn("cat", Column.DType.STRING);
        df.addColumn("hue", Column.DType.STRING);
        Random rng = new Random(0);
        for (int i = 0; i < 100; i++) {
            String cat = i % 2 == 0 ? "A" : "B";
            String hue = i % 3 == 0 ? "X" : (i % 3 == 1 ? "Y" : "Z");
            df.addRow(new Object[]{(double) i, rng.nextGaussian(), rng.nextGaussian(), cat, hue});
        }
        return df;
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}