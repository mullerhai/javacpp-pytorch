/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * or as provided in the accompanying LICENSE.txt file that accompanied this code.
 * If you did not receive a copy of the License, see the LICENSE.txt file.
 */
package org.bytedeco.pytorch.llm.data.pretrain;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Document-level near-duplicate detection.
 *
 * <p>Duplicates are the single most damaging defect in a pretraining
 * corpus. They waste compute, they cause the model to memorise rather than
 * generalise, and they distort the loss curve so badly that the scaling-law
 * fit becomes meaningless.</p>
 *
 * <p>This implements the standard industry approach: an <b>exact-match
 * hash pass</b> followed by a <b>MinHash / LSH near-duplicate pass</b> with
 * a configurable Jaccard threshold.</p>
 *
 * <p>MinHash is the right structure here because it gives an unbiased
 * estimate of the Jaccard similarity $J(A,B) = |A \cap B| / |A \cup B|$
 * from a small fixed-size signature, and LSH buckets documents with high
 * estimated similarity together in $O(n)$ time, which makes exact
 * all-pairs comparison unnecessary at corpus scale.</p>
 *
 * <p>The signature is computed over <b>word shingles</b> (n-grams of
 * consecutive words), not characters: for natural-language corpora, word
 * shingles are far more discriminative than character shingles and avoid
 * flagging documents that share boilerplate.</p>
 */
public final class DocumentDeduplicator {

    /** The default number of hash functions in the MinHash signature. */
    public static final int DEFAULT_NUM_HASHES = 128;

    /** The default shingle size, in words. */
    public static final int DEFAULT_SHINGLE_SIZE = 5;

    /** The default Jaccard threshold above which two documents are duplicates. */
    public static final double DEFAULT_THRESHOLD = 0.8;

    private final int numHashes;
    private final int shingleSize;
    private final double threshold;
    private final int numBands;

    private final Map<Long, List<Integer>> lshBuckets = new HashMap<>();
    private final List<int[]> signatures = new ArrayList<>();
    private final Map<String, Integer> exactHashes = new HashMap<>();

    // Statistics.
    private int totalSeen = 0;
    private int exactDuplicates = 0;
    private int nearDuplicates = 0;

    public DocumentDeduplicator() {
        this(DEFAULT_NUM_HASHES, DEFAULT_SHINGLE_SIZE, DEFAULT_THRESHOLD);
    }

    public DocumentDeduplicator(int numHashes, int shingleSize, double threshold) {
        this.numHashes = Math.max(16, numHashes);
        this.shingleSize = Math.max(1, shingleSize);
        this.threshold = threshold;
        // The number of bands is derived from the desired threshold, using
        // the standard LSH parameterisation:
        //   b = numHashes / (2 * threshold^2)   (approximately)
        // clamped to a sane range so that a very high threshold does not
        // degenerate into a single band (which would make every document a
        // candidate of every other).
        int b = (int) Math.round(this.numHashes / (2.0 * threshold * threshold));
        this.numBands = Math.max(1, Math.min(this.numHashes, b));
    }

    /**
     * Whether a document is a duplicate of one already seen.
     *
     * <p>The document is registered when it is <b>not</b> a duplicate; the
     * caller should keep it only when this method returns false.</p>
     */
    public boolean isDuplicate(String text) {
        if (text == null || text.trim().isEmpty()) return true;
        totalSeen++;

        // --- Exact match ------------------------------------------------
        String exact = exactHash(text);
        if (exactHashes.containsKey(exact)) {
            exactDuplicates++;
            return true;
        }

        // --- Near duplicate (MinHash + LSH) ------------------------------
        int[] sig = signature(text);
        if (!isNearDuplicate(sig)) {
            // Register only non-duplicates, so that a duplicate of a
            // duplicate does not evict the original from the index.
            exactHashes.put(exact, signatures.size());
            signatures.add(sig);
            for (int band = 0; band < numBands; band++) {
                long key = bandKey(sig, band);
                lshBuckets.computeIfAbsent(key, k -> new ArrayList<>()).add(signatures.size() - 1);
            }
            return false;
        }

        nearDuplicates++;
        return true;
    }

    /**
     * Filters a list of documents, keeping only the unique ones.
     */
    public List<String> deduplicate(List<String> documents) {
        List<String> out = new ArrayList<>();
        for (String d : documents) {
            if (!isDuplicate(d)) out.add(d);
        }
        return out;
    }

    private boolean isNearDuplicate(int[] sig) {
        // Only documents that share an LSH band are candidates.
        java.util.Set<Integer> candidates = new java.util.HashSet<>();
        for (int band = 0; band < numBands; band++) {
            List<Integer> bucket = lshBuckets.get(bandKey(sig, band));
            if (bucket != null) candidates.addAll(bucket);
        }
        for (int idx : candidates) {
            if (estimateJaccard(sig, signatures.get(idx)) >= threshold) return true;
        }
        return false;
    }

    /**
     * Estimates the Jaccard similarity from two MinHash signatures.
     */
    public static double estimateJaccard(int[] a, int[] b) {
        if (a == null || b == null || a.length != b.length || a.length == 0) return 0.0;
        int same = 0;
        for (int i = 0; i < a.length; i++) if (a[i] == b[i]) same++;
        return (double) same / a.length;
    }

    /**
     * Computes the MinHash signature of a document.
     */
    public int[] signature(String text) {
        int[] sig = new int[numHashes];
        java.util.Arrays.fill(sig, Integer.MAX_VALUE);
        List<Long> shingles = shingles(text);
        if (shingles.isEmpty()) {
            java.util.Arrays.fill(sig, 0);
            return sig;
        }
        for (int h = 0; h < numHashes; h++) {
            int min = Integer.MAX_VALUE;
            for (long sh : shingles) {
                int v = mix(sh, h);
                if (v < min) min = v;
            }
            sig[h] = min;
        }
        return sig;
    }

    /**
     * The word shingles of a document, hashed to 64-bit values.
     */
    public List<Long> shingles(String text) {
        String[] words = text.toLowerCase().split("\\s+");
        List<Long> out = new ArrayList<>();
        if (words.length == 0) return out;
        if (words.length < shingleSize) {
            out.add(hash64(String.join(" ", words)));
            return out;
        }
        for (int i = 0; i + shingleSize <= words.length; i++) {
            StringBuilder sb = new StringBuilder();
            for (int j = 0; j < shingleSize; j++) {
                if (j > 0) sb.append(' ');
                sb.append(words[i + j]);
            }
            out.add(hash64(sb.toString()));
        }
        return out;
    }

    private long bandKey(int[] sig, int band) {
        int rows = numHashes / numBands;
        int start = band * rows;
        int end = (band == numBands - 1) ? numHashes : start + rows;
        long h = 1125899906842597L;
        for (int i = start; i < end; i++) {
            h = h * 31 + sig[i];
        }
        return h ^ (band * 0x9E3779B97F4A7C15L);
    }

    private static int mix(long sh, int h) {
        long x = sh + h * 0x9E3779B97F4A7C15L;
        x = (x ^ (x >>> 30)) * 0xBF58476D1CE4E5B9L;
        x = (x ^ (x >>> 27)) * 0x94D049BB133111EBL;
        x = x ^ (x >>> 31);
        return (int) (x & 0x7FFFFFFF);
    }

    private static long hash64(String s) {
        long h = 1125899906842597L;
        for (int i = 0; i < s.length(); i++) {
            h = 31 * h + s.charAt(i);
        }
        return h & 0x7FFFFFFFFFFFFFFFL;
    }

    private static String exactHash(String text) {
        return String.valueOf(hash64(text.trim().replaceAll("\\s+", " ")));
    }

    // =====================================================================
    // Statistics
    // =====================================================================

    public int totalSeen() { return totalSeen; }
    public int exactDuplicates() { return exactDuplicates; }
    public int nearDuplicates() { return nearDuplicates; }
    public int uniqueCount() { return signatures.size(); }

    /**
     * The duplicate rate, in [0, 1].
     */
    public double duplicateRate() {
        return totalSeen == 0 ? 0.0 : (double) (exactDuplicates + nearDuplicates) / totalSeen;
    }

    /**
     * The deduplication report.
     */
    public String report() {
        return String.format("Dedup{total=%d, unique=%d, exact=%d, near=%d, rate=%.2f%%}",
                totalSeen, uniqueCount(), exactDuplicates, nearDuplicates,
                duplicateRate() * 100);
    }
}
