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
package org.bytedeco.pytorch.llm.tokenizers.trainers;

import org.bytedeco.pytorch.llm.tokenizers.AddedToken;
import org.bytedeco.pytorch.llm.tokenizers.models.Model;
import org.bytedeco.pytorch.llm.tokenizers.models.UnigramModel;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;
import java.util.function.Function;

/**
 * 1-to-1 port of tokenizers-rs {@code UnigramTrainer}
 * ({@code src/models/unigram/trainer.rs} + {@code lattice.rs} +
 * {@code model.rs} {@code populate_nodes}).
 *
 * <p>Algorithm, exactly as upstream:
 * <ol>
 *   <li>Seed pieces: every single character (weighted by sentence count)
 *       plus every frequent substring (suffix-array freq × char length,
 *       substrings containing the {@code '\0'} sentence boundary excluded,
 *       length ≤ {@code maxPieceLength}), scores converted to log-probs.
 *       Training always starts with a {@code <UNK>} piece (score NaN) at id 0.</li>
 *   <li>Bayesianified EM: E-step runs forward/backward
 *       ({@code populate_marginal}) over a {@link Lattice} per sentence;
 *       M-step re-estimates scores as
 *       {@code digamma(freq) − digamma(Σ freq)} dropping pieces with
 *       expected frequency &lt; 0.5 (unk always kept).</li>
 *   <li>Pruning: each piece is resegmented with the second-best lattice
 *       segmentation; candidates are ranked by Viterbi likelihood loss and
 *       the vocabulary shrinks by {@code shrinkingFactor} per outer loop
 *       down to {@code 1.1 × vocabSize}.</li>
 *   <li>Finalize: all required chars (every char in the corpus plus
 *       {@code initialAlphabet}) are guaranteed present (missing ones get
 *       {@code minScore + 0.0001·k}), pieces are sorted by score descending,
 *       truncated to {@code vocabSize − specials}, and the special tokens
 *       (score 0.0) are prepended. {@code unkId} resolution and the
 *       "insert unk at 0" behaviour mirror Rust exactly.</li>
 * </ol>
 *
 * <p>Positions inside the lattice are codepoint indices instead of Rust
 * byte offsets; the two are isomorphic because pieces only ever start/end
 * on character boundaries.
 */
public final class UnigramTrainer implements Trainer {

    public boolean showProgress = true;
    public int vocabSize = 8000;
    public int nSubIterations = 2;
    public double shrinkingFactor = 0.75;
    public List<AddedToken> specialTokens = new ArrayList<>();
    public Set<Integer> initialAlphabet = new LinkedHashSet<>();
    public String unkToken = null;
    public int maxPieceLength = 16;
    public int seedSize = 1_000_000;

    protected Map<String, Long> words = new LinkedHashMap<>();
    private List<AddedToken> trainedSpecials = null;

    private static final double K_UNK_PENALTY = 10.0;

    public UnigramTrainer() {}

    public static Builder builder() { return new Builder(); }

    public static final class Builder {
        final UnigramTrainer t = new UnigramTrainer();
        public Builder showProgress(boolean v) { t.showProgress = v; return this; }
        public Builder vocabSize(int v) { t.vocabSize = v; return this; }
        public Builder nSubIterations(int v) { t.nSubIterations = v; return this; }
        public Builder shrinkingFactor(double v) { t.shrinkingFactor = v; return this; }
        public Builder specialTokens(List<AddedToken> v) { t.specialTokens = new ArrayList<>(v); return this; }
        public Builder specialTokens(String... v) {
            t.specialTokens = new ArrayList<>();
            for (String s : v) t.specialTokens.add(AddedToken.of(0, s, true));
            return this;
        }
        public Builder initialAlphabet(Set<Integer> v) { t.initialAlphabet = new LinkedHashSet<>(v); return this; }
        public Builder unkToken(String v) { t.unkToken = v; return this; }
        public Builder maxPieceLength(int v) { t.maxPieceLength = v; return this; }
        public Builder seedSize(int v) { t.seedSize = v; return this; }
        public UnigramTrainer build() { return t; }
    }

    // Rust accessors
    public boolean showProgress() { return showProgress; }
    public void setShowProgress(boolean v) { showProgress = v; }
    public int vocabSize() { return vocabSize; }
    public void setVocabSize(int v) { vocabSize = v; }
    public int nSubIterations() { return nSubIterations; }
    public void setNSubIterations(int v) { nSubIterations = v; }
    public double shrinkingFactor() { return shrinkingFactor; }
    public void setShrinkingFactor(double v) { shrinkingFactor = v; }
    public void setSpecialTokens(List<AddedToken> v) { specialTokens = new ArrayList<>(v); }
    public Set<Integer> initialAlphabet() { return initialAlphabet; }
    public void setInitialAlphabet(Set<Integer> v) { initialAlphabet = new LinkedHashSet<>(v); }
    public String unkToken() { return unkToken; }
    public void setUnkToken(String v) { unkToken = v; }
    public int maxPieceLength() { return maxPieceLength; }
    public void setMaxPieceLength(int v) { maxPieceLength = v; }
    public int seedSize() { return seedSize; }
    public void setSeedSize(int v) { seedSize = v; }

    @Override public boolean shouldShowProgress() { return showProgress; }

    @Override public void feed(Iterable<String> sequences, Function<String, List<String>> process) {
        Map<String, Long> m = new LinkedHashMap<>();
        for (String s : sequences) {
            if (s == null) continue;
            for (String w : process.apply(s)) if (!w.isEmpty()) m.merge(w, 1L, Long::sum);
        }
        words = m;
    }

    /** Rust {@code feed} equivalent when word counts are already known (unit tests). */
    public void feedWordCounts(Map<String, Long> wc) { words = new LinkedHashMap<>(wc); }

    @Override public List<AddedToken> specialTokens() {
        if (trainedSpecials != null) return trainedSpecials;
        return List.copyOf(specialTokens);
    }

    private record Sentence(String text, int count) {}
    private record PieceScore(String token, double score) {}

    @Override public Model train(Model template) {
        List<Sentence> sentences = new ArrayList<>();
        for (Map.Entry<String, Long> e : words.entrySet()) {
            sentences.add(new Sentence(e.getKey(), (int) Math.min(Integer.MAX_VALUE, e.getValue())));
        }
        return doTrain(sentences);
    }

    public UnigramModel doTrain(Map<String, Long> wc) {
        feedWordCounts(wc);
        return (UnigramModel) train(null);
    }

    public UnigramModel doTrain(List<Sentence> sentences) {
        // 1. Seed pieces (with training <UNK> at 0).
        List<PieceScore> pieces = new ArrayList<>();
        pieces.add(new PieceScore("<UNK>", Double.NaN));
        pieces.addAll(makeSeedSentencePieces(sentences));

        int desiredVocabSize = (vocabSize * 11) / 10; // * 1.1

        Set<String> requiredChars = requiredChars(sentences);
        if (requiredChars.size() > vocabSize) {
            throw new IllegalArgumentException(
                    "The vocabulary is not large enough to contain all chars");
        }

        WorkingModel newModel = new WorkingModel(pieces, 0, false);
        while (true) {
            // Sub-EM iterations
            for (int iter = 0; iter < nSubIterations; iter++) {
                double[] expected = runEStep(newModel, sentences);
                pieces = runMStep(pieces, expected);
                newModel = new WorkingModel(pieces, 0, false);
            }
            if (pieces.size() <= desiredVocabSize) break;
            pieces = pruneSentencePieces(newModel, pieces, sentences);
            newModel = new WorkingModel(pieces, 0, false);
        }
        return finalizeModel(newModel, requiredChars);
    }

    // ---- seed pieces -----------------------------------------------------------

    private boolean isValidSentencePiece(int[] cps) {
        return cps.length > 0 && cps.length <= maxPieceLength;
    }

    private static void toLogProb(List<PieceScore> pieces) {
        double sum = 0.0;
        for (PieceScore p : pieces) sum += p.score();
        double logSum = Math.log(sum);
        for (int i = 0; i < pieces.size(); i++) {
            PieceScore p = pieces.get(i);
            pieces.set(i, new PieceScore(p.token(), Math.log(p.score()) - logSum));
        }
    }

    private List<PieceScore> makeSeedSentencePieces(List<Sentence> sentences) {
        Map<Integer, Long> allChars = new HashMap<>();
        // Flat corpus exactly as Rust: each distinct sentence once,
        // '\0'-separated (sentence counts only weight the basic chars).
        int totalLen = 0;
        for (Sentence s : sentences) {
            if (s.text().isEmpty()) continue;
            totalLen += s.text().codePointCount(0, s.text().length()) + 1;
        }
        int[] flat = new int[totalLen];
        int fp = 0;
        for (Sentence s : sentences) {
            String w = s.text();
            if (w.isEmpty()) continue;
            int[] cps = w.codePoints().toArray();
            for (int cp : cps) {
                if (cp != 0) allChars.merge(cp, (long) s.count(), Long::sum);
                flat[fp++] = cp;
            }
            flat[fp++] = 0;
        }

        List<PieceScore> seed = new ArrayList<>();
        // Basic chars first, sorted by Reverse((count, char)).
        List<Map.Entry<Integer, Long>> chars = new ArrayList<>(allChars.entrySet());
        chars.sort((a, b) -> {
            int c = Long.compare(b.getValue(), a.getValue());
            return c != 0 ? c : Integer.compare(b.getKey(), a.getKey());
        });
        for (Map.Entry<Integer, Long> e : chars) {
            seed.add(new PieceScore(new String(Character.toChars(e.getKey())), e.getValue()));
        }

        // Frequent substrings: esaxx suffix-array (ESA) nodes of the flat
        // corpus — maximal LCP intervals, NOT every substring. Each node
        // contributes (substring, freq = interval size) exactly once;
        // nodes with len <= 1, len > maxPieceLength, or containing '\0'
        // are filtered like Rust `make_seed_sentence_pieces`.
        List<Object[]> subs = new ArrayList<>();
        int n = flat.length;
        if (n >= 2) {
            int[] sa = buildSuffixArray(flat);
            int[] lcp = buildLcp(flat, sa); // lcp[i] = LCP(sa[i], sa[i+1])
            int[] stV = new int[n + 1];
            int[] stL = new int[n + 1];
            int sp = 0;
            stV[sp] = 0; stL[sp] = 0; sp++;
            for (int i = 1; i < n; i++) {
                int h = lcp[i - 1];
                int left = i - 1;
                while (sp > 0 && stV[sp - 1] > h) {
                    sp--;
                    collectInterval(flat, sa, stL[sp], i - 1, stV[sp], subs);
                    left = stL[sp];
                }
                if (stV[sp - 1] < h) {
                    stV[sp] = h; stL[sp] = left; sp++;
                }
            }
            while (sp > 0) {
                sp--;
                if (stV[sp] > 0) collectInterval(flat, sa, stL[sp], n - 1, stV[sp], subs);
            }
        }
        subs.sort((a, b) -> {
            int c = Long.compare((Long) b[0], (Long) a[0]);
            if (c != 0) return c;
            return compareCodePoints((int[]) b[2], (int[]) a[2]); // descending string
        });
        for (Object[] s : subs) {
            seed.add(new PieceScore((String) s[1], (Long) s[0]));
            if (seed.size() >= seedSize) break;
        }
        toLogProb(seed);
        return seed;
    }

    private void collectInterval(int[] flat, int[] sa, int l, int r, int len, List<?> subsRaw) {
        if (len <= 1 || len > maxPieceLength) return;
        int start = sa[l];
        for (int j = start; j < start + len; j++) {
            if (flat[j] == 0) return; // Rust: string.contains('\0') filtered
        }
        long freq = (long) (r - l + 1);
        int[] cps = java.util.Arrays.copyOfRange(flat, start, start + len);
        @SuppressWarnings("unchecked")
        List<Object[]> subs = (List<Object[]>) (List<?>) subsRaw;
        subs.add(new Object[]{freq * len, new String(flat, start, len), cps});
    }

    /** Suffix array by doubling + counting sort (O(n log n)). */
    static int[] buildSuffixArray(int[] s) {
        int n = s.length;
        int[] sa = new int[n];
        int[] rank = new int[n];
        if (n == 0) return sa;
        int[] sortedVals = java.util.Arrays.copyOf(s, n);
        java.util.Arrays.sort(sortedVals);
        int distinct = 0;
        for (int i = 0; i < n; i++) {
            if (i == 0 || sortedVals[i] != sortedVals[i - 1]) distinct++;
        }
        int[] valRank = new int[n];
        for (int i = 0; i < n; i++) {
            valRank[i] = i == 0 ? 0 : valRank[i - 1] + (sortedVals[i] != sortedVals[i - 1] ? 1 : 0);
        }
        for (int i = 0; i < n; i++) {
            sa[i] = i;
            int lo = 0, hi = n - 1, key = s[i];
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (sortedVals[mid] < key) lo = mid + 1; else hi = mid;
            }
            rank[i] = valRank[lo];
        }
        int rankCount = distinct;
        int[] tmp = new int[n];
        for (int k = 1; k < n; k <<= 1) {
            sa = countingSort(sa, rank, k, rankCount);
            sa = countingSort(sa, rank, 0, rankCount);
            tmp[sa[0]] = 0;
            int nr = 0;
            for (int i = 1; i < n; i++) {
                int cur = sa[i], prev = sa[i - 1];
                int cur1 = rank[cur], prev1 = rank[prev];
                int cur2 = cur + k < n ? rank[cur + k] : -1;
                int prev2 = prev + k < n ? rank[prev + k] : -1;
                if (cur1 != prev1 || cur2 != prev2) nr++;
                tmp[cur] = nr;
            }
            System.arraycopy(tmp, 0, rank, 0, n);
            rankCount = nr + 1;
            if (rankCount == n) break;
        }
        return sa;
    }

    private static int[] countingSort(int[] sa, int[] rank, int k, int rankCount) {
        int n = sa.length;
        int size = rankCount + 1;
        int[] cnt = new int[size];
        for (int idx : sa) {
            int key = idx + k < n ? rank[idx + k] + 1 : 0;
            cnt[key]++;
        }
        int sum = 0;
        for (int i = 0; i < size; i++) {
            int c = cnt[i];
            cnt[i] = sum;
            sum += c;
        }
        int[] out = new int[n];
        for (int idx : sa) {
            int key = idx + k < n ? rank[idx + k] + 1 : 0;
            out[cnt[key]++] = idx;
        }
        return out;
    }

    /** Kasai LCP: result[i] = lcp(suffix sa[i], suffix sa[i+1]). */
    static int[] buildLcp(int[] s, int[] sa) {
        int n = s.length;
        int[] lcp = new int[Math.max(0, n - 1)];
        if (n < 2) return lcp;
        int[] rankPos = new int[n];
        for (int i = 0; i < n; i++) rankPos[sa[i]] = i;
        int h = 0;
        for (int i = 0; i < n; i++) {
            int r = rankPos[i];
            if (r == 0) continue;
            int j = sa[r - 1];
            while (i + h < n && j + h < n && s[i + h] == s[j + h]) h++;
            lcp[r - 1] = h;
            if (h > 0) h--;
        }
        return lcp;
    }

    private static int compareCodePoints(int[] a, int[] b) {
        int n = Math.min(a.length, b.length);
        for (int i = 0; i < n; i++) {
            int c = Integer.compare(a[i], b[i]);
            if (c != 0) return c;
        }
        return Integer.compare(a.length, b.length);
    }

    private Set<String> requiredChars(List<Sentence> sentences) {
        Set<String> req = new LinkedHashSet<>();
        for (Sentence s : sentences) {
            s.text().codePoints().forEach(cp -> req.add(new String(Character.toChars(cp))));
        }
        for (int cp : initialAlphabet) req.add(new String(Character.toChars(cp)));
        return req;
    }

    // ---- E / M steps -----------------------------------------------------------

    private double[] runEStep(WorkingModel model, List<Sentence> sentences) {
        double[] expected = new double[model.len()];
        for (Sentence s : sentences) {
            Lattice lattice = new Lattice(s.text());
            model.populateNodes(lattice);
            double z = lattice.populateMarginal(s.count(), expected);
            if (Double.isNaN(z)) {
                throw new IllegalStateException("likelihood is NAN. Input sentence may be too long.");
            }
        }
        return expected;
    }

    private List<PieceScore> runMStep(List<PieceScore> pieces, double[] expected) {
        if (pieces.size() != expected.length) {
            throw new IllegalStateException("Those two iterators are supposed to be the same length ("
                    + expected.length + " vs " + pieces.size() + ")");
        }
        List<PieceScore> newPieces = new ArrayList<>(Math.max(0, vocabSize));
        double sum = 0.0;
        final double threshold = 0.5;
        for (int i = 0; i < pieces.size(); i++) {
            double freq = expected[i];
            if (i == 0) { // always keep unk
                newPieces.add(new PieceScore(pieces.get(i).token(), Double.NaN));
                continue;
            }
            if (freq < threshold) continue;
            newPieces.add(new PieceScore(pieces.get(i).token(), freq));
            sum += freq;
        }
        double logSum = digamma(sum);
        List<PieceScore> out = new ArrayList<>(newPieces.size());
        for (PieceScore p : newPieces) out.add(new PieceScore(p.token(), digamma(p.score()) - logSum));
        return out;
    }

    static double digamma(double x) {
        double result = 0.0;
        while (x < 7.0) {
            result -= 1.0 / x;
            x += 1.0;
        }
        x -= 0.5;
        double xx = 1.0 / x;
        double xx2 = xx * xx;
        double xx4 = xx2 * xx2;
        result += Math.log(x) + (1.0 / 24.0) * xx2 - 7.0 / 960.0 * xx4
                + (31.0 / 8064.0) * xx4 * xx2 - (127.0 / 30720.0) * xx4 * xx4;
        return result;
    }

    // ---- pruning ---------------------------------------------------------------

    private List<PieceScore> pruneSentencePieces(WorkingModel model,
                                                 List<PieceScore> pieces,
                                                 List<Sentence> sentences) {
        int n = pieces.size();
        boolean[] alwaysKeep = new boolean[n];
        java.util.Arrays.fill(alwaysKeep, true);
        List<List<Integer>> alternatives = new ArrayList<>(n);
        for (int i = 0; i < n; i++) alternatives.add(new ArrayList<>());

        int bosId = n + 1;
        int eosId = n + 2;

        for (int id = 0; id < n; id++) {
            if (id == 0) { alwaysKeep[id] = false; continue; }
            String token = pieces.get(id).token();
            Lattice lattice = new Lattice(token, bosId, eosId);
            model.populateNodes(lattice);
            List<List<Node>> nbests = lattice.nbest(2);
            if (nbests.size() == 1) {
                alwaysKeep[id] = true;
            } else if (!nbests.isEmpty() && nbests.get(0).size() >= 2) {
                alwaysKeep[id] = false;
            } else if (!nbests.isEmpty() && nbests.get(0).size() == 1) {
                alwaysKeep[id] = true;
                for (Node node : nbests.get(1)) alternatives.get(id).add(node.id);
            }
        }

        double vsum = 0.0;
        double[] freq = new double[n];
        List<List<Integer>> inverted = new ArrayList<>(n);
        for (int i = 0; i < n; i++) inverted.add(new ArrayList<>());
        for (int i = 0; i < sentences.size(); i++) {
            Sentence s = sentences.get(i);
            Lattice lattice = new Lattice(s.text(), bosId, eosId);
            model.populateNodes(lattice);
            vsum += s.count();
            for (Node nodeRef : lattice.viterbi()) {
                int id = nodeRef.id;
                if (id < 0 || id >= n) continue;
                freq[id] += s.count();
                inverted.get(id).add(i);
            }
        }

        double sum = 0.0;
        for (double f : freq) sum += f;
        double logsum = Math.log(sum);

        record Cand(int id, double loss) {}
        List<Cand> candidates = new ArrayList<>();
        List<PieceScore> newPieces = new ArrayList<>(Math.max(0, vocabSize));
        newPieces.add(pieces.get(0));

        for (int id = 1; id < n; id++) {
            String token = pieces.get(id).token();
            double score = pieces.get(id).score();
            if (freq[id] == 0.0 && !alwaysKeep[id]) {
                continue;
            } else if (alternatives.get(id).isEmpty()) {
                newPieces.add(new PieceScore(token, score));
            } else {
                double f = 0.0;
                for (int idx : inverted.get(id)) f += sentences.get(idx).count();
                if (f == 0.0 || Double.isNaN(f)) continue;
                f /= vsum;
                double logprobSp = Math.log(freq[id]) - logsum;
                // Faithful to upstream: alternatives.len() is the outer vec
                // size (pieces count), not alternatives[id].size().
                double logsumAlt = Math.log(sum + freq[id] * (alternatives.size() - 1));
                double logprobAlt = 0.0;
                for (int alt : alternatives.get(id)) {
                    logprobAlt += Math.log(freq[alt] + freq[id]) - logsumAlt;
                }
                double loss = f * (logprobSp - logprobAlt);
                if (Double.isNaN(loss)) throw new IllegalStateException("");
                candidates.add(new Cand(id, loss));
            }
        }

        int desiredVocabSize = (vocabSize * 11) / 10;
        int prunedSize = (int) (pieces.size() * shrinkingFactor);
        prunedSize = Math.max(desiredVocabSize, prunedSize);

        candidates.sort((a, b) -> Double.compare(b.loss(), a.loss()));
        for (Cand c : candidates) {
            if (newPieces.size() == prunedSize) break;
            PieceScore p = pieces.get(c.id());
            newPieces.add(new PieceScore(p.token(), p.score()));
        }
        return newPieces;
    }

    // ---- finalize --------------------------------------------------------------

    private UnigramModel finalizeModel(WorkingModel model, Set<String> requiredChars) {
        double minScorePenalty = 0.0;
        final double penaltyDelta = 0.0001;

        List<PieceScore> pieces = new ArrayList<>();
        Set<String> inserted = new LinkedHashSet<>();
        inserted.add("<UNK>");

        Map<String, Double> existing = new HashMap<>();
        for (PieceScore p : model.pieces) existing.put(p.token(), p.score());

        List<String> required = new ArrayList<>(requiredChars);
        required.sort(UnigramTrainer::compareStringsByCodePoint);
        for (String c : required) {
            Double t = existing.get(c);
            if (t != null) {
                inserted.add(c);
                pieces.add(new PieceScore(c, t));
            } else {
                double score = model.minScore + minScorePenalty;
                inserted.add(c);
                pieces.add(new PieceScore(c, score));
                minScorePenalty += penaltyDelta;
            }
        }

        Integer unkId;
        boolean needAddUnk;
        if (unkToken != null) {
            int found = -1;
            for (int i = 0; i < specialTokens.size(); i++) {
                if (specialTokens.get(i).content().equals(unkToken)) { found = i; break; }
            }
            if (found >= 0) { unkId = found; needAddUnk = false; }
            else { unkId = 0; needAddUnk = true; }
        } else {
            unkId = null;
            needAddUnk = false;
        }

        int vocabWithoutSpecials = vocabSize - specialTokens.size() - (needAddUnk ? 1 : 0);
        for (PieceScore p : model.pieces) {
            if (inserted.contains(p.token())) continue;
            inserted.add(p.token());
            pieces.add(new PieceScore(p.token(), Double.isNaN(p.score()) ? 0.0 : p.score()));
            if (pieces.size() == vocabWithoutSpecials) break;
        }
        pieces.sort((a, b) -> Double.compare(b.score(), a.score()));

        List<PieceScore> specials = new ArrayList<>();
        for (AddedToken t : specialTokens) specials.add(new PieceScore(t.content(), 0.0));
        if (needAddUnk) specials.add(0, new PieceScore(unkToken, 0.0));

        List<UnigramModel.Piece> finalPieces = new ArrayList<>(specials.size() + pieces.size());
        for (PieceScore p : specials) finalPieces.add(new UnigramModel.Piece(p.token(), p.score()));
        for (PieceScore p : pieces) finalPieces.add(new UnigramModel.Piece(p.token(), p.score()));

        UnigramModel result = new UnigramModel(finalPieces, unkId, model.byteFallback, true);

        // Resolved special tokens with final model ids.
        List<AddedToken> resolved = new ArrayList<>();
        Map<String, Integer> vocab = result.getVocab();
        for (AddedToken t : specialTokens) {
            Integer id = vocab.get(t.content());
            if (id != null) resolved.add(new AddedToken(id, t.content(), t.singleWord(),
                    t.lstrip(), t.rstrip(), t.normalized(), t.special()));
        }
        if (needAddUnk && unkToken != null && !hasContent(resolved, unkToken)) {
            resolved.add(0, AddedToken.of(0, unkToken, true));
        }
        trainedSpecials = List.copyOf(resolved);
        return result;
    }

    private static boolean hasContent(List<AddedToken> list, String content) {
        for (AddedToken t : list) if (t.content().equals(content)) return true;
        return false;
    }

    private static int compareStringsByCodePoint(String a, String b) {
        return compareCodePoints(a.codePoints().toArray(), b.codePoints().toArray());
    }

    // ---- working model (Rust Unigram during training) --------------------------

    static final class WorkingModel {
        final List<PieceScore> pieces;
        final Map<Integer, List<Integer>> byFirstCp = new HashMap<>();
        final Map<String, Integer> tokenToId = new HashMap<>();
        final int[][] pieceCps;
        final double minScore;
        final Integer unkId;
        final boolean byteFallback;
        final int bosId;
        final int eosId;
        private final TrieNode root = new TrieNode();

        static final class TrieNode {
            final Map<Integer, TrieNode> children = new HashMap<>();
            int id = -1;
        }

        WorkingModel(List<PieceScore> pieces, Integer unkId, boolean byteFallback) {
            this.pieces = pieces;
            this.unkId = unkId;
            this.byteFallback = byteFallback;
            int n = pieces.size();
            this.bosId = n + 1;
            this.eosId = n + 2;
            this.pieceCps = new int[n][];
            double min = Double.POSITIVE_INFINITY;
            for (int i = 0; i < n; i++) {
                PieceScore p = pieces.get(i);
                tokenToId.put(p.token(), i);
                int[] cps = p.token().codePoints().toArray();
                pieceCps[i] = cps;
                if (p.score() < min) min = p.score(); // NaN comparisons false, like Rust
                TrieNode cur = root;
                for (int cp : cps) cur = cur.children.computeIfAbsent(cp, k -> new TrieNode());
                cur.id = i;
            }
            this.minScore = Double.isInfinite(min) ? 0.0 : min;
        }

        int len() { return pieces.size(); }

        void populateNodes(Lattice lattice) {
            double unkScore = minScore - K_UNK_PENALTY;
            int len = lattice.len();
            for (int beginPos = 0; beginPos < len; beginPos++) {
                boolean hasSingleNode = false;
                TrieNode node = root;
                for (int end = beginPos; end < len; end++) {
                    node = node.children.get(lattice.cps[end]);
                    if (node == null) break;
                    if (node.id >= 0) {
                        int id = node.id;
                        lattice.insert(beginPos, end - beginPos + 1, pieces.get(id).score(), id);
                        if (end - beginPos + 1 == 1) hasSingleNode = true;
                    }
                }
                if (!hasSingleNode && unkId != null) {
                    lattice.insert(beginPos, 1, unkScore, unkId);
                }
            }
        }
    }

    // ---- Lattice (1-to-1 port of lattice.rs) ------------------------------------

    static final class Node {
        int id;          // vocabulary id
        int nodeId;      // local lattice id
        int pos;
        int length;
        Node prev;
        double backtraceScore;
        double score;
        Node(int id, int nodeId, int pos, int length, double score) {
            this.id = id; this.nodeId = nodeId; this.pos = pos;
            this.length = length; this.score = score;
        }
    }

    static final class Hypothesis {
        final Node nodeRef;
        final Hypothesis next;
        final double fx;
        final double gx;
        Hypothesis(Node nodeRef, Hypothesis next, double fx, double gx) {
            this.nodeRef = nodeRef; this.next = next; this.fx = fx; this.gx = gx;
        }
    }

    static final class Lattice {
        final String sentence;
        final int[] cps;
        final int len;
        final List<Node> nodes = new ArrayList<>();
        final List<List<Node>> beginNodes = new ArrayList<>();
        final List<List<Node>> endNodes = new ArrayList<>();
        final int bosId;
        final int eosId;

        Lattice(String sentence) {
            this(sentence, -1, -1);
        }

        Lattice(String sentence, int bosId, int eosId) {
            this.sentence = sentence;
            this.cps = sentence.codePoints().toArray();
            this.len = cps.length;
            int n = eosId >= 0 ? eosId : 0;
            this.bosId = bosId >= 0 ? bosId : n + 1;
            this.eosId = eosId >= 0 ? eosId : n + 2;
            for (int i = 0; i <= len; i++) {
                beginNodes.add(new ArrayList<>());
                endNodes.add(new ArrayList<>());
            }
            Node bos = new Node(this.bosId, 0, 0, 0, 0.0);
            Node eos = new Node(this.eosId, 1, len, 0, 0.0);
            beginNodes.get(len).add(eos);
            endNodes.get(0).add(bos);
            nodes.add(bos);
            nodes.add(eos);
        }

        int len() { return len; }
        Node bosNode() { return endNodes.get(0).get(0); }
        Node eosNode() { return beginNodes.get(len).get(0); }

        void insert(int pos, int length, double score, int id) {
            int nodeId = nodes.size();
            Node node = new Node(id, nodeId, pos, length, score);
            beginNodes.get(pos).add(node);
            endNodes.get(pos + length).add(node);
            nodes.add(node);
        }

        List<Node> viterbi() {
            int pos = 0;
            while (pos <= len) {
                if (beginNodes.get(pos).isEmpty()) return List.of();
                for (Node rnode : beginNodes.get(pos)) {
                    rnode.prev = null;
                    double bestScore = 0.0;
                    Node bestNode = null;
                    for (Node lnode : endNodes.get(pos)) {
                        double score = lnode.backtraceScore + rnode.score;
                        if (bestNode == null || score > bestScore) {
                            bestNode = lnode;
                            bestScore = score;
                        }
                    }
                    if (bestNode == null) return List.of();
                    rnode.prev = bestNode;
                    rnode.backtraceScore = bestScore;
                }
                if (pos < len) pos++; else break;
            }
            List<Node> results = new ArrayList<>();
            Node prev = beginNodes.get(len).get(0).prev;
            if (prev == null) return results;
            Node node = prev;
            while (node.prev != null) {
                results.add(node);
                node = node.prev;
            }
            java.util.Collections.reverse(results);
            return results;
        }

        List<List<Node>> nbest(int n) {
            if (n == 0) return List.of();
            if (n == 1) return List.of(viterbi());
            Comparator<Hypothesis> byFx = (a, b) -> Double.compare(a.fx, b.fx);
            PriorityQueue<Hypothesis> agenda = new PriorityQueue<>(byFx.reversed());
            List<List<Node>> hypotheses = new ArrayList<>();
            Node eos = eosNode();
            agenda.add(new Hypothesis(eos, null, eos.score, eos.score));
            viterbi();
            while (!agenda.isEmpty()) {
                Hypothesis top = agenda.poll();
                Node node = top.nodeRef;
                if (node.id == bosNode().id) {
                    List<Node> hypothesis = new ArrayList<>();
                    Hypothesis next = top.next;
                    while (next != null && next.next != null) {
                        hypothesis.add(next.nodeRef);
                        next = next.next;
                    }
                    hypotheses.add(hypothesis);
                    if (hypotheses.size() == n) return hypotheses;
                } else {
                    for (Node lnode : endNodes.get(node.pos)) {
                        double fx = lnode.backtraceScore + top.gx;
                        double gx = lnode.score + top.gx;
                        agenda.add(new Hypothesis(lnode, top, fx, gx));
                    }
                    if (agenda.size() > 100_000) {
                        int keep = Math.min(512, n * 10);
                        List<Hypothesis> kept = new ArrayList<>(keep);
                        for (int i = 0; i < keep && !agenda.isEmpty(); i++) kept.add(agenda.poll());
                        agenda.clear();
                        agenda.addAll(kept);
                    }
                }
            }
            return hypotheses;
        }

        double populateMarginal(double freq, double[] expected) {
            int nNodes = nodes.size();
            double[] alpha = new double[nNodes];
            double[] beta = new double[nNodes];
            for (int pos = 0; pos <= len; pos++) {
                for (Node rnode : beginNodes.get(pos)) {
                    for (Node lnode : endNodes.get(pos)) {
                        int lid = lnode.nodeId;
                        int rid = rnode.nodeId;
                        alpha[rid] = logSumExp(alpha[rid], lnode.score + alpha[lid],
                                lnode == endNodes.get(pos).get(0));
                    }
                }
            }
            for (int pos = len; pos >= 0; pos--) {
                for (Node lnode : endNodes.get(pos)) {
                    for (Node rnode : beginNodes.get(pos)) {
                        int lid = lnode.nodeId;
                        int rid = rnode.nodeId;
                        beta[lid] = logSumExp(beta[lid], rnode.score + beta[rid],
                                rnode == beginNodes.get(pos).get(0));
                    }
                }
            }
            int eosIdLocal = beginNodes.get(len).get(0).nodeId;
            double z = alpha[eosIdLocal];
            for (int pos = 0; pos < len; pos++) {
                for (Node node : beginNodes.get(pos)) {
                    int nodeId = node.nodeId;
                    int id = node.id;
                    double total = alpha[nodeId] + node.score + beta[nodeId] - z;
                    expected[id] += freq * Math.exp(total);
                }
            }
            return freq * z;
        }

        static double logSumExp(double x, double y, boolean initMode) {
            if (initMode) return y;
            double vmin = Math.min(x, y);
            double vmax = Math.max(x, y);
            final double kMinusLogEpsilon = 50.0;
            if (vmax > vmin + kMinusLogEpsilon) return vmax;
            return vmax + Math.log(Math.exp(vmin - vmax) + 1.0);
        }
    }
}
