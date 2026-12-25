/*
 * Copyright (C) 2024 torchMuller Project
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
package org.bytedeco.pytorch.rl.stable_baselines3.common.results_plotter;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.bytedeco.pytorch.rl.stable_baselines3.common.monitor.Monitor;

/**
 * Plot training results from a directory of {@code monitor.csv} files.
 *
 * <p>Mirrors sb3's {@code common.results_plotter}: load results from {@code Monitor} CSV
 * files and provide rolling-window smoothing and plotting helpers. Actual chart rendering
 * uses the JVM-side plotting facility (the user can override the {@link Plotter} interface
 * with a JFreeChart or JavaFX implementation).</p>
 */
public final class ResultsPlotter {

    private ResultsPlotter() {}

    /**
     * One row of results.
     */
    public static class EpisodeStat {
        public final double time;
        public final float reward;
        public final float length;
        public EpisodeStat(double time, float reward, float length) {
            this.time = time;
            this.reward = reward;
            this.length = length;
        }
    }

    /**
     * Load results from a directory of {@code monitor.csv} files.
     *
     * @param directory path to the directory containing monitor.csv files.
     * @return a chronologically-sorted list of episode statistics.
     */
    public static List<EpisodeStat> loadResults(String directory) {
        File dir = new File(directory);
        if (!dir.isDirectory()) {
            throw new IllegalArgumentException("Not a directory: " + directory);
        }
        List<EpisodeStat> all = new ArrayList<>();
        for (File f : dir.listFiles()) {
            if (f.getName().endsWith(Monitor.EXT)) {
                all.addAll(loadFromFile(f));
            }
        }
        all.sort((a, b) -> Double.compare(a.time, b.time));
        return all;
    }

    private static List<EpisodeStat> loadFromFile(File f) {
        List<EpisodeStat> out = new ArrayList<>();
        try {
            java.io.BufferedReader br = new java.io.BufferedReader(new java.io.FileReader(f));
            String line;
            double offset = 0;
            boolean first = true;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("#")) continue;
                String[] cols = line.trim().split(",");
                if (cols.length < 2) continue;
                try {
                    float r = Float.parseFloat(cols[0]);
                    int l = Integer.parseInt(cols[1]);
                    double t = cols.length > 2 ? Double.parseDouble(cols[2]) : 0;
                    if (first) {
                        offset = t;
                        first = false;
                    }
                    out.add(new EpisodeStat(t - offset, r, l));
                } catch (NumberFormatException ignore) {}
            }
            br.close();
        } catch (java.io.IOException e) {
            // ignore
        }
        return out;
    }

    /**
     * Rolling-window mean of {@code values} with window {@code window}.
     */
    public static double[] rollingMean(float[] values, int window) {
        double[] out = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            int start = Math.max(0, i - window + 1);
            double sum = 0;
            for (int j = start; j <= i; j++) sum += values[j];
            out[i] = sum / (i - start + 1);
        }
        return out;
    }

    /**
     * Get the per-episode timestep axis from episode stats.
     */
    public static double[] timesteps(List<EpisodeStat> stats) {
        double[] out = new double[stats.size()];
        for (int i = 0; i < stats.size(); i++) out[i] = stats.get(i).time;
        return out;
    }

    /**
     * Get the per-episode reward axis from episode stats.
     */
    public static float[] rewards(List<EpisodeStat> stats) {
        float[] out = new float[stats.size()];
        for (int i = 0; i < stats.size(); i++) out[i] = stats.get(i).reward;
        return out;
    }

    /**
     * Pluggable plotter interface so users can plug in JFreeChart / JavaFX / etc.
     */
    public interface Plotter {
        void plot(double[] x, double[] y, String title, String xLabel, String yLabel);
    }

    /**
     * ASCII plotter: prints a low-resolution text chart to stdout. Useful for CI / no-display
     * environments.
     */
    public static class AsciiPlotter implements Plotter {
        private final int width;
        private final int height;
        public AsciiPlotter() { this(80, 20); }
        public AsciiPlotter(int width, int height) { this.width = width; this.height = height; }

        @Override
        public void plot(double[] x, double[] y, String title, String xLabel, String yLabel) {
            if (x == null || y == null || x.length == 0) return;
            double minY = Arrays.stream(y).min().orElse(0);
            double maxY = Arrays.stream(y).max().orElse(1);
            double range = Math.max(1e-9, maxY - minY);
            char[][] grid = new char[height][width];
            for (int i = 0; i < height; i++) Arrays.fill(grid[i], ' ');

            for (int xi = 0; xi < width; xi++) {
                int idx = (int) ((double) xi / width * y.length);
                if (idx >= y.length) idx = y.length - 1;
                int row = (int) ((y[idx] - minY) / range * (height - 1));
                if (row < 0) row = 0;
                if (row >= height) row = height - 1;
                grid[height - 1 - row][xi] = '*';
            }
            System.out.println(title);
            for (char[] g : grid) System.out.println(new String(g));
            System.out.println("y_min=" + minY + " y_max=" + maxY + " " + yLabel + " vs " + xLabel);
        }
    }

    /** Plot training curves for a directory of monitor.csv files. */
    public static void plotResults(String directory, int rollingWindow, Plotter plotter) {
        List<EpisodeStat> stats = loadResults(directory);
        if (stats.isEmpty()) {
            System.out.println("No monitor.csv files found in " + directory);
            return;
        }
        double[] x = timesteps(stats);
        float[] y = rewards(stats);
        double[] smoothed = rollingMean(y, rollingWindow);
        if (plotter == null) plotter = new AsciiPlotter();
        plotter.plot(x, smoothed, "Training rewards (" + stats.size() + " episodes, window=" + rollingWindow + ")",
            "timesteps", "reward");
    }
}
