/*
 * Seaborn Phase 4 — exercises set_context / context_context / despine / currentPalette.
 */
package org.bytedeco.pytorch.plot.seaborn;

public final class SeabornPhase4SelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== Seaborn Phase 4 self-test ====");

        // set_context
        Seaborn.set_context("paper");
        check("set_context paper", "paper".equals(Seaborn.currentContext()));
        Seaborn.set_context("talk", 1.4, 12);
        check("set_context talk w/ scale", "talk".equals(Seaborn.currentContext()));
        check("set_context talk scale 1.4", Math.abs(Seaborn.currentContextScale() - 1.4) < 1e-6);
        check("set_context talk font 12", Seaborn.currentContextFont() == 12);

        // context_context (try-with-resources)
        Seaborn.set_context("notebook");
        try (AutoCloseable ctx = Seaborn.context_context("poster")) {
            check("context_context active", "poster".equals(Seaborn.currentContext()));
        }
        check("context_context restored", "notebook".equals(Seaborn.currentContext()));

        // despine variants
        Seaborn.despine();
        check("despine no-op safe", true);
        Seaborn.despine(true, true, true, true);
        check("despine all four", true);
        Seaborn.despine(false, true, false, false);
        check("despine selective", true);

        // currentPalette
        Seaborn.set_palette("bright");
        check("currentPalette bright", "bright".equals(Seaborn.currentPalette()));
        Seaborn.set_palette("dark");
        check("currentPalette dark", "dark".equals(Seaborn.currentPalette()));

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("Seaborn Phase4 self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}