/*
 * tqdm progress bar self-test. No JUnit dependency.
 *
 * Exercises ~25 scenarios: range / trange / of / wrap / manual /
 * update / reset / setPostfix / setLeave / setDisable / setAscii /
 * setNcols / setColour / close / write.
 */
package org.bytedeco.pytorch.plot.tqdm;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;

public final class TqdmSelfTest {

    private static int passed = 0;
    private static int failed = 0;
    private static String lastFailure = null;

    public static void main(String[] args) throws Exception {
        System.out.println("==== tqdm self-test ====");

        // 1. range(n)
        int count = 0;
        for (Integer i : Tqdm.range(10)) count++;
        check("range(10) yields 10", count == 10);

        // 2. trange alias
        int c2 = 0;
        for (Integer i : Tqdm.trange(20)) c2++;
        check("trange(20) yields 20", c2 == 20);

        // 3. range(start, end, step)
        int c3 = 0;
        for (Integer i : Tqdm.range(0, 100, 5)) c3++;
        check("range(0,100,5) yields 20", c3 == 20);

        // 4. range with negative step
        int c4 = 0;
        for (Integer i : Tqdm.range(10, 0, -1)) c4++;
        check("range(10,0,-1) yields 10", c4 == 10);

        // 5. range throws on step=0
        boolean threw = false;
        try { Tqdm.range(0, 10, 0); } catch (IllegalArgumentException e) { threw = true; }
        check("range throws on step=0", threw);

        // 6. of(iterable)
        List<Integer> data = Arrays.asList(1, 2, 3, 4, 5);
        int c6 = 0;
        for (Integer i : Tqdm.of(data)) c6++;
        check("of(iterable) yields", c6 == 5);

        // 7. of(iterator, total)
        int c7 = 0;
        for (Integer i : Tqdm.of(data.iterator(), data.size())) c7++;
        check("of(iterator, total)", c7 == 5);

        // 8. of(iterator) without total
        int c8 = 0;
        for (Integer i : Tqdm.of(data.iterator())) c8++;
        check("of(iterator) no-total", c8 == 5);

        // 9. wrap
        int c9 = 0;
        for (Integer i : Tqdm.wrap(data)) c9++;
        check("wrap", c9 == 5);

        // 10. manual with total
        try (TqdmBar<Void> bar = Tqdm.manual(100)) {
            for (int i = 0; i < 5; i++) bar.update(20);
        }
        check("manual(100) + 5 updates of 20", true);

        // 11. manual no total
        try (TqdmBar<Void> bar = Tqdm.manual()) {
            for (int i = 0; i < 3; i++) bar.update();
        }
        check("manual() unknown total", true);

        // 12. setDescription
        try (TqdmBar<Integer> bar = Tqdm.range(5)) {
            bar.setDescription("epoch 1");
            int c = 0; for (Integer i : bar) c++;
            check("setDescription consumed", c == 5);
        }

        // 13. set_description alias
        try (TqdmBar<Integer> bar = Tqdm.range(5)) {
            bar.set_description("epoch 2");
            int c = 0; for (Integer i : bar) c++;
            check("set_description alias", c == 5);
        }

        // 14. setUnit
        try (TqdmBar<Integer> bar = Tqdm.range(5)) {
            bar.setUnit("bytes");
            int c = 0; for (Integer i : bar) c++;
            check("setUnit", c == 5);
        }

        // 15. setPostfix (string + map)
        try (TqdmBar<Integer> bar = Tqdm.range(3)) {
            bar.setPostfix("loss=0.1");
            bar.setPostfix(new HashMap<String, Object>() {{
                put("loss", 0.05);
                put("acc", 0.95);
            }});
            int c = 0; for (Integer i : bar) c++;
            check("setPostfix string+map", c == 3);
        }

        // 16. setLeave / leave
        try (TqdmBar<Integer> bar = Tqdm.range(3)) {
            bar.setLeave(false).leave(false);
            int c = 0; for (Integer i : bar) c++;
            check("setLeave false", c == 3);
        }

        // 17. setDisable / disable
        try (TqdmBar<Integer> bar = Tqdm.range(3)) {
            bar.setDisable(true).disable(true);
            int c = 0; for (Integer i : bar) c++;
            check("setDisable true", c == 3);
        }

        // 18. setAscii / ascii
        try (TqdmBar<Integer> bar = Tqdm.range(3)) {
            bar.setAscii(true).ascii(true);
            int c = 0; for (Integer i : bar) c++;
            check("setAscii true", c == 3);
        }

        // 19. setNcols / ncols
        try (TqdmBar<Integer> bar = Tqdm.range(3)) {
            bar.setNcols(60).ncols(40);
            int c = 0; for (Integer i : bar) c++;
            check("setNcols", c == 3);
        }

        // 20. setColour
        try (TqdmBar<Integer> bar = Tqdm.range(3)) {
            bar.setColour(ProgressBarColor.BLUE);
            bar.setColour("red");
            int c = 0; for (Integer i : bar) c++;
            check("setColour", c == 3);
        }

        // 21. setMinInterval / set_mininterval
        try (TqdmBar<Integer> bar = Tqdm.range(3)) {
            bar.setMinInterval(0.001).set_mininterval(0.002);
            int c = 0; for (Integer i : bar) c++;
            check("setMinInterval", c == 3);
        }

        // 22. update / reset / reset(total)
        try (TqdmBar<Void> bar = Tqdm.manual(50)) {
            bar.update(10);
            bar.update(10);
            bar.update(10);
            bar.reset();
            bar.update();
            bar.reset(100);
        }
        check("update + reset + reset(total)", true);

        // 23. write to a stream
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        Tqdm.write("hello world", new PrintStream(baos));
        check("Tqdm.write", baos.toString().contains("hello world"));

        // 24. defaultOut is stderr
        check("defaultOut is stderr", Tqdm.defaultOut() == System.err);

        // 25. Iterable second iteration: result is unspecified — just check it doesn't infinite-loop.
        boolean secondSafe;
        try (TqdmBar<Integer> bar = Tqdm.range(5)) {
            for (Integer i : bar) {}
            try {
                int cnt = 0;
                for (Integer i : bar) cnt++;
                secondSafe = true;
            } catch (NoSuchElementException e) { secondSafe = true; }
        }
        check("second iteration is safe (no hang)", secondSafe);

        // 26. stream() helper
        long streamSum = Tqdm.stream(Tqdm.range(10)).mapToLong(Integer::longValue).sum();
        check("Tqdm.stream sum 0..9", streamSum == 45);

        // 27. setBarWidth
        try (TqdmBar<Integer> bar = Tqdm.range(3)) {
            bar.setBarWidth(40);
            int c = 0; for (Integer i : bar) c++;
            check("setBarWidth", c == 3);
        }

        System.out.println("passed=" + passed + " failed=" + failed);
        if (failed > 0) {
            throw new AssertionError("Tqdm self-test failures: " + failed
                    + (lastFailure != null ? "; last=" + lastFailure : ""));
        }
    }

    static void check(String name, boolean cond) {
        if (cond) { passed++; }
        else { failed++; lastFailure = name; System.out.println("  FAIL: " + name); }
    }
}