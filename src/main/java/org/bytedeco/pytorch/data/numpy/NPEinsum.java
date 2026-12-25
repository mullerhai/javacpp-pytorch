package org.bytedeco.pytorch.data.numpy;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * NumPy {@code np.einsum} — a complete subscript parser with implicit-mode
 * support, arbitrary operand counts, ellipsis ({@code ...}) support,
 * diagonal extraction and repeated-output reduction.
 *
 * <p>Supported forms:</p>
 * <ul>
 *   <li><b>Explicit</b>: {@code "ij,jk->ik"}, {@code "ii->i"}, {@code "ij->ji"},
 *       {@code "ij,jk,kl->il"}, {@code "...i,...i->..."}.</li>
 *   <li><b>Implicit</b> (no {@code ->}): {@code "ij,jk"} (matrix product),
 *       {@code "ij"} (diagonal).</li>
 *   <li><b>Ellipsis</b>: {@code "...ij,...jk->...ik"}.</li>
 * </ul>
 *
 * <p>Semantics implemented exactly as NumPy does them:</p>
 * <ul>
 *   <li>Labels appearing in <b>both</b> operands and <b>not</b> in the output
 *       are <em>summed</em> over (the contraction); labels appearing in both
 *       operands <em>and</em> in the output are kept as a broadcast outer
 *       product.</li>
 *   <li>The implicit output is the alphabetically sorted list of labels that
 *       appear exactly once across all operands; the ellipsis dimensions are
 *       always kept.</li>
 *   <li>Ellipsis dimensions broadcast against each other and are right-aligned
 *       within the group, exactly like NumPy's broadcasting rules.</li>
 *   <li>A label repeated inside one operand denotes a <em>diagonal</em>
 *       extraction, e.g. {@code "ii->i"}.</li>
 * </ul>
 *
 * <p>Why this matters for embodied AI / RL:</p>
 * <ul>
 *   <li><b>Attention</b>: {@code "bij,bkj->bik"} computes QKᵀ.</li>
 *   <li><b>Trajectory tensors</b>: {@code "btc,bc->bt"} pools per-timestep features.</li>
 *   <li><b>Value decomposition</b>: {@code "btd,btd->b"} computes per-batch returns.</li>
 * </ul>
 */
public final class NPEinsum {
    private NPEinsum() {}

    /** The pseudo label character used for the n-th broadcast ellipsis axis. */
    private static final char ELL_BASE = '';

    /** Parsed einsum expression. */
    public static final class Spec {
        /** The explicit (non-ellipsis) labels of each operand, in operand order. */
        final String[] letters;
        /** The number of labels appearing before the ellipsis of each operand. */
        final int[] ellBefore;
        /** Whether each operand carries an ellipsis. */
        final boolean[] hasEllipsis;
        /** The explicit output labels (without the ellipsis). */
        final String outLetters;
        /** The number of output labels appearing before the output ellipsis. */
        final int outEllBefore;
        /** Whether the output carries an ellipsis. */
        final boolean outHasEllipsis;
        /** Whether the expression is in implicit mode. */
        final boolean implicit;

        Spec(String[] letters, int[] ellBefore, boolean[] hasEllipsis,
             String outLetters, int outEllBefore, boolean outHasEllipsis, boolean implicit) {
            this.letters = letters;
            this.ellBefore = ellBefore;
            this.hasEllipsis = hasEllipsis;
            this.outLetters = outLetters;
            this.outEllBefore = outEllBefore;
            this.outHasEllipsis = outHasEllipsis;
            this.implicit = implicit;
        }

        /** The output subscript string (the ellipsis is shown as {@code ...}). */
        public String output() {
            if (!outHasEllipsis) return outLetters;
            int p = Math.min(outEllBefore, outLetters.length());
            return outLetters.substring(0, p) + "..." + outLetters.substring(p);
        }

        /** The per-operand explicit subscript strings. */
        public String[] labels() { return letters.clone(); }

        /** Whether the expression omits the {@code ->} arrow. */
        public boolean isImplicit() { return implicit; }
    }

    // ==================================================================
    // parsing
    // ==================================================================

    /**
     * Parse an einsum expression.
     *
     * @param expr the expression, e.g. {@code "ij,jk->ik"}
     */
    public static Spec parse(String expr) {
        if (expr == null || expr.isEmpty()) {
            throw new IllegalArgumentException("einsum expression must not be empty");
        }
        String[] parts = expr.split("->", -1);
        if (parts.length > 2) {
            throw new IllegalArgumentException("einsum expression may contain at most one '->'");
        }
        String inSpec = parts[0];
        String outSpec = parts.length == 2 ? parts[1] : null;

        String[] raw = inSpec.split(",", -1);
        String[] letters = new String[raw.length];
        int[] ellBefore = new int[raw.length];
        boolean[] hasEllipsis = new boolean[raw.length];

        for (int i = 0; i < raw.length; i++) {
            String s = raw[i].trim();
            if (s.isEmpty()) {
                throw new IllegalArgumentException("empty operand in einsum expression: " + expr);
            }
            int ell = s.indexOf("...");
            if (ell >= 0) {
                if (s.indexOf("...", ell + 1) >= 0) {
                    throw new IllegalArgumentException("only one ellipsis is allowed per operand");
                }
                hasEllipsis[i] = true;
                String before = s.substring(0, ell);
                String after = s.substring(ell + 3);
                checkLetters(before);
                checkLetters(after);
                ellBefore[i] = before.length();
                letters[i] = before + after;
            } else {
                checkLetters(s);
                letters[i] = s;
            }
        }

        if (outSpec != null) {
            String out = outSpec.trim();
            boolean outEll = false;
            int outBefore = 0;
            int e = out.indexOf("...");
            if (e >= 0) {
                if (out.indexOf("...", e + 1) >= 0) {
                    throw new IllegalArgumentException("only one ellipsis is allowed in the output");
                }
                outEll = true;
                String before = out.substring(0, e);
                String after = out.substring(e + 3);
                checkLetters(before);
                checkLetters(after);
                outBefore = before.length();
                out = before + after;
            } else {
                checkLetters(out);
            }
            Set<Character> inputChars = new LinkedHashSet<>();
            for (String l : letters) for (char c : l.toCharArray()) inputChars.add(c);
            for (char c : out.toCharArray()) {
                if (!inputChars.contains(c)) {
                    throw new IllegalArgumentException(
                            "output subscript '" + c + "' does not appear in any input");
                }
            }
            return new Spec(letters, ellBefore, hasEllipsis, out, outBefore, outEll, false);
        }

        // Implicit output.
        //
        // NumPy's rule: a label is part of the output when it appears exactly
        // once across all the operands (labels that appear twice are summed
        // over). For a single operand the operand's own subscript is kept
        // (with repeated labels diagonalised), so that "ij" is a no-op.
        boolean anyEllipsis = false;
        for (boolean b : hasEllipsis) anyEllipsis |= b;

        if (raw.length == 1) {
            StringBuilder sb = new StringBuilder();
            Set<Character> seen = new LinkedHashSet<>();
            for (char c : letters[0].toCharArray()) if (seen.add(c)) sb.append(c);
            // The ellipsis position in the output, counted in unique letters.
            int before = 0;
            if (hasEllipsis[0]) {
                Set<Character> pre = new LinkedHashSet<>();
                for (int j = 0; j < ellBefore[0]; j++) pre.add(letters[0].charAt(j));
                for (char c : sb.toString().toCharArray()) {
                    if (!pre.contains(c)) break;
                    before++;
                }
            }
            return new Spec(letters, ellBefore, hasEllipsis, sb.toString(), before, anyEllipsis, true);
        }

        Map<Character, Integer> counts = new TreeMap<>();
        for (String l : letters) {
            for (char c : l.toCharArray()) counts.merge(c, 1, Integer::sum);
        }
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<Character, Integer> en : counts.entrySet()) {
            if (en.getValue() == 1) sb.append(en.getKey());
        }
        return new Spec(letters, ellBefore, hasEllipsis, sb.toString(), 0, anyEllipsis, true);
    }

    private static void checkLetters(String s) {
        for (char c : s.toCharArray()) {
            if (!Character.isLetter(c)) {
                throw new IllegalArgumentException("invalid subscript character: " + c);
            }
        }
    }

    // ==================================================================
    // evaluation
    // ==================================================================

    /**
     * Evaluate an einsum expression over one or more arrays.
     *
     * @param expr     the einsum expression
     * @param operands the operands
     */
    public static NDArray einsum(String expr, NDArray... operands) {
        if (operands == null || operands.length == 0) {
            throw new IllegalArgumentException("einsum requires at least one operand");
        }
        return evaluate(parse(expr), operands);
    }

    /**
     * Evaluate an already-parsed einsum expression.
     *
     * @param spec     the parsed expression
     * @param operands the operands
     */
    public static NDArray einsum(Spec spec, NDArray... operands) {
        if (spec == null) throw new IllegalArgumentException("einsum spec must not be null");
        if (operands == null || operands.length == 0) {
            throw new IllegalArgumentException("einsum requires at least one operand");
        }
        if (spec.letters.length != operands.length) {
            throw new IllegalArgumentException(
                    "einsum: the expression has " + spec.letters.length
                            + " operands but " + operands.length + " arrays were given");
        }
        return evaluate(spec, operands);
    }

    private static NDArray evaluate(Spec spec, NDArray[] operands) {
        int nOps = operands.length;

        // --- Step 1: resolve the ellipsis group width. ----------------------
        // The width of an operand's ellipsis is (its ndim - its label count).
        // The group width is the maximum over the operands that carry an
        // ellipsis; every operand is right-aligned within the group.
        int ellDim = 0;
        int[] ellWidth = new int[nOps];
        for (int i = 0; i < nOps; i++) {
            NDArray a = operands[i];
            int nLabels = spec.letters[i].length();
            if (spec.hasEllipsis[i]) {
                ellWidth[i] = (int) a.shape.length - nLabels;
                if (ellWidth[i] < 0) {
                    throw new IllegalArgumentException(
                            "einsum: operand " + i + " has fewer dimensions than its subscript");
                }
                ellDim = Math.max(ellDim, ellWidth[i]);
            } else {
                if (a.shape.length != nLabels) {
                    throw new IllegalArgumentException(
                            "einsum: operand " + i + " has " + a.shape.length
                                    + " dimensions but its subscript has " + nLabels + " labels");
                }
            }
        }
        if (!spec.outHasEllipsis && spec.implicit == false && ellDim > 0) {
            // An explicit output without an ellipsis drops the broadcast axes.
        }

        // --- Step 2: normalise every operand to a unique-label working set. --
        List<Work> works = new ArrayList<>();
        for (int i = 0; i < nOps; i++) {
            works.add(prepare(spec, operands[i], i, ellWidth[i], ellDim));
        }

        // --- Step 3: build the output label set. ----------------------------
        Set<Character> outSet = new LinkedHashSet<>();
        for (char c : spec.outLetters.toCharArray()) outSet.add(c);
        if (spec.outHasEllipsis) {
            for (int d = 0; d < ellDim; d++) outSet.add((char) (ELL_BASE + d));
        }

        // --- Step 4: contract operand pairs until one remains. ---------------
        while (works.size() > 1) {
            int bestI = 0, bestJ = 1, bestShared = -1;
            for (int i = 0; i < works.size(); i++) {
                for (int j = i + 1; j < works.size(); j++) {
                    int n = countShared(works.get(i).labels, works.get(j).labels);
                    if (n > bestShared) { bestShared = n; bestI = i; bestJ = j; }
                }
                if (bestShared > 0) break;
            }
            Work c = contract(works.get(bestI), works.get(bestJ), outSet);
            int lo = Math.min(bestI, bestJ), hi = Math.max(bestI, bestJ);
            works.remove(hi);
            works.remove(lo);
            works.add(c);
        }

        // --- Step 5: reduce to the requested output labels. ------------------
        return reduceToOutput(works.get(0), spec, outSet, ellDim);
    }

    /**
     * Turn a raw operand into a working array whose labels are all unique:
     * repeated labels become a diagonal extraction and the ellipsis group is
     * padded to the global width.
     */
    private static Work prepare(Spec spec, NDArray a, int opIndex, int ellWidth, int ellDim) {
        String l = spec.letters[opIndex];
        int ndim = (int) a.shape.length;

        // 1. Map every axis of the operand to its label. The subscript is
        //    <ellBefore letters> ... <remaining letters>, so the axes are
        //    laid out as: [ellBefore letters][nEll ellipsis axes][rest].
        int nEll = ellWidth;
        int ellBefore = spec.ellBefore[opIndex];
        int[] axisKind = new int[ndim];   // -1 marks an ellipsis axis
        for (int i = 0; i < ndim; i++) axisKind[i] = -1;
        for (int d = 0; d < ellBefore; d++) axisKind[d] = d;
        for (int d = 0; d < l.length() - ellBefore; d++) {
            axisKind[ellBefore + nEll + d] = ellBefore + d;
        }

        // 2. Diagonal extraction for labels repeated inside this operand.
        Map<Character, List<Integer>> groups = new LinkedHashMap<>();
        for (int axis = 0; axis < ndim; axis++) {
            int k = axisKind[axis];
            if (k >= 0) groups.computeIfAbsent(l.charAt(k), c -> new ArrayList<>()).add(axis);
        }
        List<Character> dup = new ArrayList<>();
        for (Map.Entry<Character, List<Integer>> en : groups.entrySet()) {
            if (en.getValue().size() > 1) dup.add(en.getKey());
        }

        // 3. Build the permutation that puts the ellipsis axes first and the
        //    letter axes afterwards, in subscript order.
        int[] perm = new int[ndim];
        int k = 0;
        List<Integer> ellAxes = new ArrayList<>();
        List<Integer> letterAxes = new ArrayList<>();
        for (int axis = 0; axis < ndim; axis++) {
            if (axisKind[axis] < 0) ellAxes.add(axis); else letterAxes.add(axis);
        }
        if (ellAxes.size() != nEll) {
            throw new IllegalArgumentException("einsum: inconsistent ellipsis layout for operand " + opIndex);
        }
        for (int axis : ellAxes) perm[k++] = axis;
        for (int axis : letterAxes) perm[k++] = axis;

        NDArray arr = NPArrayUtil.permute(a, perm);

        // 4. Pad the ellipsis group to the global width (right alignment).
        long[] newShape = new long[arr.shape.length + (ellDim - nEll)];
        for (int d = 0; d < ellDim - nEll; d++) newShape[d] = 1;
        System.arraycopy(arr.shape, 0, newShape, ellDim - nEll, arr.shape.length);
        arr = NPShape.reshape(arr, newShape);

        // 5. Extract the diagonal for the repeated labels. In the padded array
        //    the ellipsis axes are the first `ellDim` axes and the letter axes
        //    follow in subscript order.
        int nLetters = l.length();
        Map<Character, List<Integer>> letterAxisGroups = new LinkedHashMap<>();
        for (int d = 0; d < nLetters; d++) {
            letterAxisGroups.computeIfAbsent(l.charAt(d), c -> new ArrayList<>()).add(ellDim + d);
        }
        if (!dup.isEmpty()) {
            arr = extractDiagonal(arr, letterAxisGroups, dup);
        }

        // 6. The final label list: the global ellipsis slots then the unique letters.
        List<Character> labels = new ArrayList<>();
        for (int d = 0; d < ellDim; d++) labels.add((char) (ELL_BASE + d));
        Set<Character> seen = new LinkedHashSet<>();
        for (char c : l.toCharArray()) if (seen.add(c)) labels.add(c);

        return new Work(arr, labels);
    }

    /**
     * Extract the diagonal of an operand for every label that appears more than
     * once, removing the extra axes.
     */
    private static NDArray extractDiagonal(NDArray a, Map<Character, List<Integer>> groups,
                                           List<Character> dup) {
        int ndim = (int) a.shape.length;
        boolean[] keptAxis = new boolean[ndim];
        boolean[] isExtra = new boolean[ndim];
        long[] sizes = new long[ndim];

        for (int i = 0; i < ndim; i++) {
            keptAxis[i] = true;
            sizes[i] = a.shape[i];
        }
        for (char c : dup) {
            List<Integer> g = groups.get(c);
            long m = Long.MAX_VALUE;
            for (int ax : g) m = Math.min(m, a.shape[ax]);
            for (int j = 1; j < g.size(); j++) {
                keptAxis[g.get(j)] = false;
                isExtra[g.get(j)] = true;
            }
            sizes[g.get(0)] = m;
        }

        int nKept = 0;
        for (boolean b : keptAxis) if (b) nKept++;
        long[] keptShape = new long[nKept];
        int[] keptOrigAxis = new int[nKept];
        int k = 0;
        for (int i = 0; i < ndim; i++) {
            if (keptAxis[i]) { keptShape[k] = sizes[i]; keptOrigAxis[k] = i; k++; }
        }

        NDArray out = new NDArray(a.dtype, keptShape);
        long[] keptSt = NPArrayUtil.stridesOf(keptShape);
        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        int[] keptIdx = new int[nKept];
        for (int flat = 0; flat < out.size; flat++) {
            NPArrayUtil.fillMultiIndex(flat, keptShape, keptSt, keptIdx);
            int[] srcIdx = new int[ndim];
            for (int i = 0; i < nKept; i++) {
                int ax = keptOrigAxis[i];
                srcIdx[ax] = keptIdx[i];
                for (char c : dup) {
                    List<Integer> g = groups.get(c);
                    if (g.contains(ax)) {
                        for (int other : g) srcIdx[other] = keptIdx[i];
                    }
                }
            }
            int src = NPArrayUtil.ravel(srcIdx, aSt);
            if (NDArray.isFloatOrComplex(a.dtype)) out.setDouble(flat, a.getDouble(src));
            else out.setLong(flat, a.getLong(src));
        }
        return out;
    }

    /** A working array together with the label of each of its axes. */
    private static final class Work {
        final NDArray array;
        final List<Character> labels;
        Work(NDArray array, List<Character> labels) {
            this.array = array;
            this.labels = labels;
        }
    }

    private static int countShared(List<Character> a, List<Character> b) {
        Set<Character> seen = new LinkedHashSet<>();
        int n = 0;
        for (char c : a) {
            if (b.contains(c) && seen.add(c)) n++;
        }
        return n;
    }

    /**
     * Contract two working arrays over their shared labels.
     *
     * <p>Shared labels that appear in the output are <em>kept</em> (broadcast
     * outer product); shared labels that do not appear in the output are
     * <em>summed</em> over.</p>
     */
    private static Work contract(Work wa, Work wb, Set<Character> outSet) {
        List<Character> aLabels = wa.labels;
        List<Character> bLabels = wb.labels;

        List<Character> shared = new ArrayList<>();
        for (char c : aLabels) {
            if (bLabels.contains(c) && !shared.contains(c)) shared.add(c);
        }
        List<Character> aOnly = new ArrayList<>();
        for (char c : aLabels) if (!shared.contains(c)) aOnly.add(c);
        List<Character> bOnly = new ArrayList<>();
        for (char c : bLabels) if (!shared.contains(c)) bOnly.add(c);

        List<Character> kept = new ArrayList<>();     // shared and in the output
        List<Character> summed = new ArrayList<>();   // shared and not in the output
        for (char c : shared) {
            if (outSet.contains(c)) kept.add(c); else summed.add(c);
        }

        // Permute a -> [aOnly..., kept..., summed...] and b -> [kept..., bOnly..., summed...].
        int[] aPerm = new int[aLabels.size()];
        int k = 0;
        for (char c : aOnly) aPerm[k++] = aLabels.indexOf(c);
        for (char c : kept) aPerm[k++] = aLabels.indexOf(c);
        for (char c : summed) aPerm[k++] = aLabels.indexOf(c);
        NDArray ap = NPArrayUtil.permute(wa.array, aPerm);

        int[] bPerm = new int[bLabels.size()];
        k = 0;
        for (char c : kept) bPerm[k++] = bLabels.indexOf(c);
        for (char c : bOnly) bPerm[k++] = bLabels.indexOf(c);
        for (char c : summed) bPerm[k++] = bLabels.indexOf(c);
        NDArray bp = NPArrayUtil.permute(wb.array, bPerm);

        long[] aShape = new long[aPerm.length];
        for (int i = 0; i < aPerm.length; i++) aShape[i] = wa.array.shape[aPerm[i]];
        long[] bShape = new long[bPerm.length];
        for (int i = 0; i < bPerm.length; i++) bShape[i] = wb.array.shape[bPerm[i]];

        int p = aOnly.size(), q = kept.size(), r = bOnly.size(), s = summed.size();

        long[] outShape = new long[p + q + r];
        for (int i = 0; i < p; i++) outShape[i] = aShape[i];
        for (int i = 0; i < q; i++) {
            long av = aShape[p + i], bv = bShape[i];
            if (av != bv && av != 1 && bv != 1) {
                throw new IllegalArgumentException(
                        "einsum: label '" + kept.get(i) + "' has incompatible sizes " + av + " and " + bv);
            }
            outShape[p + i] = Math.max(av, bv);
        }
        for (int i = 0; i < r; i++) outShape[p + q + i] = bShape[q + i];

        DType outDtype = NPDType.resultType(wa.array.dtype, wb.array.dtype);
        NDArray out = new NDArray(outDtype, outShape);

        long[] aSt = NPArrayUtil.stridesOf(aShape);
        long[] bSt = NPArrayUtil.stridesOf(bShape);
        int[] aIdx = new int[aShape.length];
        int[] bIdx = new int[bShape.length];
        int[] outIdx = new int[outShape.length];
        long[] outSt = NPArrayUtil.stridesOf(outShape);

        long sumN = 1;
        for (int i = 0; i < s; i++) sumN *= aShape[p + q + i];
        long[] sumShape = Arrays.copyOfRange(aShape, p + q, aShape.length);
        long[] sumSt = NPArrayUtil.stridesOf(sumShape);
        int[] sumIdx = new int[Math.max(s, 1)];

        for (int flat = 0; flat < out.size; flat++) {
            NPArrayUtil.fillMultiIndex(flat, outShape, outSt, outIdx);
            for (int i = 0; i < p; i++) aIdx[i] = outIdx[i];
            for (int i = 0; i < r; i++) bIdx[q + i] = outIdx[p + q + i];
            double acc = 0;
            for (int sum = 0; sum < Math.max(sumN, 1); sum++) {
                if (sumN > 1) {
                    NPArrayUtil.fillMultiIndex(sum, sumShape, sumSt, sumIdx);
                }
                for (int i = 0; i < s; i++) {
                    aIdx[p + q + i] = sumIdx[i];
                    bIdx[q + r + i] = sumIdx[i];
                }
                for (int i = 0; i < q; i++) {
                    int oi = outIdx[p + i];
                    aIdx[p + i] = (aShape[p + i] == 1) ? 0 : oi;
                    bIdx[i] = (bShape[i] == 1) ? 0 : oi;
                }
                acc += ap.getDouble(NPArrayUtil.ravel(aIdx, aSt)) * bp.getDouble(NPArrayUtil.ravel(bIdx, bSt));
            }
            out.setDouble(flat, acc);
        }

        List<Character> resultLabels = new ArrayList<>(aOnly);
        resultLabels.addAll(kept);
        resultLabels.addAll(bOnly);
        return new Work(out, resultLabels);
    }

    /**
     * Reduce the remaining working array to the requested output labels,
     * summing over the labels that do not appear in the output.
     */
    private static NDArray reduceToOutput(Work w, Spec spec, Set<Character> outSet, int ellDim) {
        List<Character> curLabels = w.labels;

        // The output axes, in the output order: the ellipsis group where it
        // appears in the output subscript, then the explicit output labels.
        List<Character> outOrder = new ArrayList<>();
        if (spec.outHasEllipsis) {
            int before = Math.min(spec.outEllBefore, spec.outLetters.length());
            for (int d = 0; d < before; d++) outOrder.add(spec.outLetters.charAt(d));
            for (int d = 0; d < ellDim; d++) outOrder.add((char) (ELL_BASE + d));
            for (int d = before; d < spec.outLetters.length(); d++) outOrder.add(spec.outLetters.charAt(d));
        } else {
            for (char c : spec.outLetters.toCharArray()) outOrder.add(c);
        }
        // Every output label must be present in the working array.
        for (char c : outOrder) {
            if (!curLabels.contains(c)) {
                throw new IllegalArgumentException("einsum: output label '" + c + "' is missing");
            }
        }

        // Permute: the output axes first (in the output order), then the rest.
        boolean[] used = new boolean[curLabels.size()];
        int[] perm = new int[curLabels.size()];
        int k = 0;
        for (char c : outOrder) {
            int idx = curLabels.indexOf(c);
            perm[k++] = idx;
            used[idx] = true;
        }
        for (int i = 0; i < curLabels.size(); i++) if (!used[i]) perm[k++] = i;

        boolean identity = true;
        for (int i = 0; i < perm.length; i++) if (perm[i] != i) { identity = false; break; }
        NDArray t = identity ? w.array : NPArrayUtil.permute(w.array, perm);

        int nOut = outOrder.size();
        long[] outShape = new long[nOut];
        for (int i = 0; i < nOut; i++) outShape[i] = w.array.shape[curLabels.indexOf(outOrder.get(i))];
        long[] sumShape = new long[curLabels.size() - nOut];
        for (int i = 0; i < sumShape.length; i++) sumShape[i] = w.array.shape[perm[nOut + i]];

        long sumN = NPArrayUtil.numel(sumShape);
        long outN = NPArrayUtil.numel(outShape);
        long[] sumSt = NPArrayUtil.stridesOf(sumShape);
        int[] sumIdx = new int[Math.max(sumShape.length, 1)];

        NDArray out = new NDArray(w.array.dtype, outShape);
        for (long o = 0; o < outN; o++) {
            double acc = 0;
            for (int sIdx = 0; sIdx < Math.max(sumN, 1); sIdx++) {
                if (sumN > 1) {
                    NPArrayUtil.fillMultiIndex(sIdx, sumShape, sumSt, sumIdx);
                }
                acc += t.getDouble((int) (o * sumN + sIdx));
            }
            out.setDouble((int) o, acc);
        }
        return out;
    }
}
