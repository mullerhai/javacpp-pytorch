/*
 * Copyright (C) 2024 torchMuller Project
 */
package samples;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import org.bytedeco.pytorch.data.numpy.NPRandomGen;

/**
 * Bit-exactness check of {@link NPRandomGen} against NumPy 2.5.
 *
 * <p>Every Gymnasium episode in Java is only comparable with Python if the
 * underlying random stream is <i>identical</i>.  This harness replays golden
 * vectors produced by {@code tools/gen_numpy_rng_vectors.py} and asserts
 * equality to the last bit.</p>
 *
 * <p>Why this matters more than any other single test in the project: a single
 * mismatched draw shifts the entire stream, so every subsequent observation
 * diverges and no learning curve can ever be compared.</p>
 */
public class NumpyRngParityCheck {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) throws IOException {
        Path path = Path.of(args.length > 0 ? args[0] : "pytorch/samples/samples/numpy_rng_vectors.json");
        if (!Files.exists(path)) {
            System.out.println("vector file not found: " + path
                    + "  (run tools/gen_numpy_rng_vectors.py first)");
            System.exit(2);
        }
        JsonObject root = JsonParser.parseString(Files.readString(path)).getAsJsonObject();
        JsonArray seeds = root.getAsJsonArray("seeds");
        JsonObject vectors = root.getAsJsonObject("vectors");

        System.out.println("============================================================");
        System.out.println(" NumPy PCG64 Bit-Exactness Check");
        System.out.println("============================================================");

        int[] seedList = new int[seeds.size()];
        for (int i = 0; i < seeds.size(); i++) seedList[i] = seeds.get(i).getAsInt();

        // ---- nextDouble ----------------------------------------------------
        checkDoubles("nextDouble", vectors, seedList,
                (g, n) -> {
                    double[] out = new double[n];
                    for (int i = 0; i < n; i++) out[i] = g.nextDouble();
                    return out;
                });

        // ---- uniform -------------------------------------------------------
        checkDoubles("uniform_m005_005", vectors, seedList,
                (g, n) -> g.uniform(-0.05, 0.05, n).asDoubleArray());
        checkDoubles("uniform_0_1", vectors, seedList,
                (g, n) -> g.uniform(0.0, 1.0, n).asDoubleArray());

        // ---- standardNormal ------------------------------------------------
        checkDoubles("standardNormal", vectors, seedList,
                (g, n) -> g.standardNormal(n).asDoubleArray());

        // ---- integers ------------------------------------------------------
        checkInts("integers_0_10", vectors, seedList, (g, n) -> {
            int[] o = new int[n];
            for (int i = 0; i < n; i++) o[i] = g.nextInt(0, 10);
            return o;
        });
        checkInts("integers_0_3", vectors, seedList, (g, n) -> {
            int[] o = new int[n];
            for (int i = 0; i < n; i++) o[i] = g.nextInt(0, 3);
            return o;
        });
        checkInts("integers_0_2", vectors, seedList, (g, n) -> {
            int[] o = new int[n];
            for (int i = 0; i < n; i++) o[i] = g.nextInt(0, 2);
            return o;
        });
        checkInts("integers_5_20", vectors, seedList, (g, n) -> {
            int[] o = new int[n];
            for (int i = 0; i < n; i++) o[i] = g.nextInt(5, 20);
            return o;
        });
        checkInts("integers_0_100", vectors, seedList, (g, n) -> {
            int[] o = new int[n];
            for (int i = 0; i < n; i++) o[i] = g.nextInt(0, 100);
            return o;
        });

        // ---- permutation / shuffle ----------------------------------------
        checkInts("permutation16", vectors, seedList, (g, n) -> {
            long[] p = g.permutation(16).asLongArray();
            int[] out = new int[p.length];
            for (int i = 0; i < out.length; i++) out[i] = (int) p[i];
            return out;
        });
        checkInts("shuffle16", vectors, seedList, (g, n) -> {
            int[] a = new int[16];
            for (int i = 0; i < 16; i++) a[i] = i;
            g.shuffle(a);
            return a;
        });

        // ---- choice without replacement ------------------------------------
        checkChoice("choice_10_5", vectors, seedList, 10, 5);
        checkChoice("choice_20_8", vectors, seedList, 20, 8);
        checkChoice("choice_52_10", vectors, seedList, 52, 10);

        // ---- weighted choice -----------------------------------------------
        checkWeightedChoice("weighted_choice_FH_07", vectors, seedList);

        System.out.println("============================================================");
        System.out.println(" RESULT: " + passed + " passed, " + failed + " failed");
        System.out.println("============================================================");
        if (failed > 0) System.exit(1);
    }

    // ── checkers ----------------------------------------------------------

    private interface DoubleSource {
        double[] get(NPRandomGen.Generator g, int n);
    }

    private interface IntSource {
        int[] get(NPRandomGen.Generator g, int n);
    }

    private static void checkDoubles(String name, JsonObject vectors, int[] seeds,
                                     DoubleSource src) {
        if (!vectors.has(name)) { skip(name); return; }
        double[] expected = readDoubles(vectors.getAsJsonArray(name));
        int per = expected.length / seeds.length;
        boolean ok = true;
        double worst = 0;
        int worstIdx = -1;
        for (int s = 0; s < seeds.length; s++) {
            NPRandomGen.Generator g = NPRandomGen.defaultRng(seeds[s]);
            double[] got = src.get(g, per);
            for (int i = 0; i < per; i++) {
                double d = Math.abs(got[i] - expected[s * per + i]);
                if (d > worst) { worst = d; worstIdx = s * per + i; }
                if (d != 0.0) ok = false;
            }
        }
        report(name, ok, ok ? "bit-exact over " + expected.length + " values"
                : "max|Δ|=" + worst + " at index " + worstIdx);
    }

    private static void checkInts(String name, JsonObject vectors, int[] seeds,
                                  IntSource src) {
        if (!vectors.has(name)) { skip(name); return; }
        int[] expected = readInts(vectors.getAsJsonArray(name));
        int per = expected.length / seeds.length;
        boolean ok = true;
        int worstIdx = -1;
        int gotVal = -1;
        for (int s = 0; s < seeds.length; s++) {
            NPRandomGen.Generator g = NPRandomGen.defaultRng(seeds[s]);
            int[] got = src.get(g, per);
            for (int i = 0; i < per; i++) {
                if (got[i] != expected[s * per + i]) {
                    ok = false;
                    if (worstIdx < 0) { worstIdx = s * per + i; gotVal = got[i]; }
                }
            }
        }
        report(name, ok, ok ? "bit-exact over " + expected.length + " values"
                : "first mismatch at index " + worstIdx
                    + " (got " + gotVal + " != " + expected[worstIdx] + ")");
    }

    private static void checkChoice(String name, JsonObject vectors, int[] seeds,
                                    int pop, int size) {
        if (!vectors.has(name)) { skip(name); return; }
        int[] expected = readInts(vectors.getAsJsonArray(name));
        boolean ok = true;
        int worstIdx = -1;
        int[] got = null;
        for (int s = 0; s < seeds.length; s++) {
            NPRandomGen.Generator g = NPRandomGen.defaultRng(seeds[s]);
            got = g.choiceWithoutReplacement(pop, size);
            for (int i = 0; i < size; i++) {
                if (got[i] != expected[s * size + i]) {
                    ok = false;
                    if (worstIdx < 0) worstIdx = s * size + i;
                }
            }
        }
        report(name, ok, ok ? "bit-exact over " + expected.length + " values"
                : "first mismatch at index " + worstIdx
                    + " (got " + (got != null ? got[worstIdx % size] : "?")
                    + " != " + expected[worstIdx] + ")");
    }

    private static void checkWeightedChoice(String name, JsonObject vectors, int[] seeds) {
        if (!vectors.has(name)) { skip(name); return; }
        int[] expected = readInts(vectors.getAsJsonArray(name));
        boolean ok = true;
        int worstIdx = -1;
        int got = -1;
        for (int s = 0; s < seeds.length; s++) {
            NPRandomGen.Generator g = NPRandomGen.defaultRng(seeds[s]);
            for (int i = 0; i < 16; i++) {
                got = g.choiceWeighted(new double[]{0.7, 0.3});
                int exp = expected[s * 16 + i];
                if (got != exp) {
                    ok = false;
                    if (worstIdx < 0) worstIdx = s * 16 + i;
                }
            }
        }
        report(name, ok, ok ? "bit-exact over " + expected.length + " values"
                : "first mismatch at index " + worstIdx
                    + " (got " + got + " != " + expected[worstIdx] + ")");
    }

    // ── helpers -----------------------------------------------------------

    private static String got0(JsonObject vectors, String name, int idx) {
        return "?";
    }

    private static void report(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  ✓ " + name + "  (" + detail + ")");
        } else {
            failed++;
            System.out.println("  ✗ " + name + "  (" + detail + ")");
        }
    }

    private static void skip(String name) {
        System.out.println("  ~ " + name + "  (not present in the vector file)");
    }

    private static double[] readDoubles(JsonArray arr) {
        double[] out = new double[arr.size()];
        for (int i = 0; i < out.length; i++) out[i] = arr.get(i).getAsDouble();
        return out;
    }

    private static int[] readInts(JsonArray arr) {
        int[] out = new int[arr.size()];
        for (int i = 0; i < out.length; i++) out[i] = arr.get(i).getAsInt();
        return out;
    }
}
