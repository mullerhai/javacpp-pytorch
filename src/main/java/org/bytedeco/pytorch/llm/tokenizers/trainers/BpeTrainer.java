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
 *     http://www.gnu.org/licenses/llm/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.tokenizers.trainers;

import org.bytedeco.pytorch.llm.tokenizers.AddedToken;
import org.bytedeco.pytorch.llm.tokenizers.BytesToUnicode;
import org.bytedeco.pytorch.llm.tokenizers.models.BpeModel;
import org.bytedeco.pytorch.llm.tokenizers.models.Model;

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
 * 1-to-1 port of tokenizers-rs {@code BpeTrainer}
 * ({@code src/models/bpe/trainer.rs} + {@code word.rs} {@code Word::merge}).
 *
 * <ul>
 *   <li>special tokens first into the vocabulary (in order, de-duplicated);</li>
 *   <li>initial alphabet = chars seen in words (weighted by word count) merged
 *       with {@code initialAlphabet} (forced count {@code usize::MAX});
 *       {@code limitAlphabet} keeps the most frequent, then the kept set is
 *       inserted sorted by Unicode codepoint;</li>
 *   <li>words are tokenized into initial symbols, applying
 *       {@code continuingSubwordPrefix} (non-first) / {@code endOfWordSuffix}
 *       (last) and inserting any newly-formed symbols into the vocab;</li>
 *   <li>merges are popped from a max-heap ordered by pair count descending,
 *       tie-break ascending pair-id tuple — exactly the Rust
 *       {@code OctonaryHeap<Merge>} order — until {@code vocabSize} is reached
 *       or the top count drops below {@code minFrequency};</li>
 *   <li>{@code maxTokenLength} follows Rust {@code Word::merge}: the merge is
 *       always applied to the word, but a neighbouring pair is only reported
 *       as a count change when the combined symbol length is
 *       {@code < maxTokenLength}.</li>
 * </ul>
 */
public final class BpeTrainer implements Trainer {

    public long minFrequency = 0;
    public int vocabSize = 30000;
    public boolean showProgress = true;
    public List<AddedToken> specialTokens = new ArrayList<>();
    public Integer limitAlphabet = null;
    public Set<Integer> initialAlphabet = new LinkedHashSet<>();
    public String continuingSubwordPrefix = null;
    public String endOfWordSuffix = null;
    public Integer maxTokenLength = null;

    protected Map<String, Long> words = new LinkedHashMap<>();
    private List<AddedToken> trainedSpecials = null;

    public BpeTrainer() {}

    public BpeTrainer(long minFrequency, int vocabSize) {
        this.minFrequency = minFrequency;
        this.vocabSize = vocabSize;
    }

    /** GPT-2 byte-level alphabet: codepoints of {@link BytesToUnicode} for all 256 bytes. */
    public static Set<Integer> byteLevelAlphabet() {
        Set<Integer> s = new LinkedHashSet<>();
        for (int b = 0; b < 256; b++) s.add((int) BytesToUnicode.encodeByte(b));
        return s;
    }

    public static Builder builder() { return new Builder(); }

    public static final class Builder {
        final BpeTrainer t = new BpeTrainer();
        public Builder minFrequency(long v) { t.minFrequency = v; return this; }
        public Builder vocabSize(int v) { t.vocabSize = v; return this; }
        public Builder showProgress(boolean v) { t.showProgress = v; return this; }
        public Builder specialTokens(List<AddedToken> v) { t.specialTokens = new ArrayList<>(v); return this; }
        public Builder specialTokens(String... v) {
            t.specialTokens = new ArrayList<>();
            for (String s : v) t.specialTokens.add(AddedToken.of(0, s, true));
            return this;
        }
        public Builder limitAlphabet(int v) { t.limitAlphabet = v; return this; }
        public Builder initialAlphabet(Set<Integer> v) { t.initialAlphabet = new LinkedHashSet<>(v); return this; }
        public Builder continuingSubwordPrefix(String v) { t.continuingSubwordPrefix = v; return this; }
        public Builder endOfWordSuffix(String v) { t.endOfWordSuffix = v; return this; }
        public Builder maxTokenLength(Integer v) { t.maxTokenLength = v; return this; }
        public BpeTrainer build() { return t; }
    }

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

    protected void setTrainedSpecials(List<AddedToken> s) { trainedSpecials = List.copyOf(s); }

    @Override public Model train(Model template) { return doTrain(words, template); }

    /** Train directly from word counts (Rust {@code do_train}). */
    public BpeModel doTrain(Map<String, Long> wc) { return doTrain(wc, null); }

    public BpeModel doTrain(Map<String, Long> wordCounts, Model template) {
        LinkedHashMap<String, Integer> w2id = new LinkedHashMap<>();
        List<String> id2w = new ArrayList<>();
        final int maxLen = maxTokenLength == null ? Integer.MAX_VALUE : maxTokenLength;

        // 1. special tokens
        for (AddedToken t : specialTokens) {
            if (!w2id.containsKey(t.content())) {
                id2w.add(t.content());
                w2id.put(t.content(), id2w.size() - 1);
            }
        }

        // 2. initial alphabet
        Map<Integer, Long> alphabet = new HashMap<>();
        for (Map.Entry<String, Long> e : wordCounts.entrySet()) {
            String w = e.getKey();
            long cnt = e.getValue();
            for (int i = 0; i < w.length(); ) {
                int cp = w.codePointAt(i);
                i += Character.charCount(cp);
                alphabet.merge(cp, cnt, Long::sum);
            }
        }
        for (int cp : initialAlphabet) alphabet.put(cp, Long.MAX_VALUE);
        List<Map.Entry<Integer, Long>> kept = new ArrayList<>(alphabet.entrySet());
        int toRemove = limitAlphabet == null ? 0 : Math.max(0, alphabet.size() - limitAlphabet);
        if (toRemove > 0) {
            kept.sort(Map.Entry.comparingByValue());
            kept = new ArrayList<>(kept.subList(toRemove, kept.size()));
        }
        kept.sort(Map.Entry.comparingByKey());
        for (Map.Entry<Integer, Long> e : kept) {
            String s = new String(Character.toChars(e.getKey()));
            if (!w2id.containsKey(s)) {
                id2w.add(s);
                w2id.put(s, id2w.size() - 1);
            }
        }

        // 3. tokenize words into symbols
        List<List<Sym>> wordList = new ArrayList<>();
        List<Long> counts = new ArrayList<>();
        for (Map.Entry<String, Long> e : wordCounts.entrySet()) {
            counts.add(e.getValue());
            List<Sym> cur = new ArrayList<>();
            int[] cps = e.getKey().codePoints().toArray();
            for (int idx = 0; idx < cps.length; idx++) {
                String s = new String(Character.toChars(cps[idx]));
                if (!w2id.containsKey(s)) continue;
                if (idx > 0 && continuingSubwordPrefix != null) s = continuingSubwordPrefix + s;
                if (idx == cps.length - 1 && endOfWordSuffix != null) s = s + endOfWordSuffix;
                Integer id = w2id.get(s);
                if (id == null) {
                    id = id2w.size();
                    id2w.add(s);
                    w2id.put(s, id);
                }
                cur.add(new Sym(id, 1));
            }
            wordList.add(cur);
        }

        // 4. count pairs
        Map<Pair, Integer> pairCounts = new HashMap<>();
        Map<Pair, Set<Integer>> whereToUpdate = new HashMap<>();
        for (int wi = 0; wi < wordList.size(); wi++) {
            List<Sym> syms = wordList.get(wi);
            int cnt = counts.get(wi).intValue();
            for (int i = 0; i + 1 < syms.size(); i++) {
                Pair p = new Pair(syms.get(i).c, syms.get(i + 1).c);
                pairCounts.merge(p, cnt, Integer::sum);
                whereToUpdate.computeIfAbsent(p, k -> new LinkedHashSet<>()).add(wi);
            }
        }
        PriorityQueue<Merge> queue = new PriorityQueue<>(MERGE_ORDER);
        for (Map.Entry<Pair, Set<Integer>> e : whereToUpdate.entrySet()) {
            int c = pairCounts.getOrDefault(e.getKey(), 0);
            if (c > 0) queue.add(new Merge(e.getKey(), c, e.getValue()));
        }
        whereToUpdate.clear();

        // 5. merges
        List<Pair> mergePairs = new ArrayList<>();
        while (w2id.size() < vocabSize) {
            Merge top = queue.poll();
            if (top == null) break;
            int cur = pairCounts.getOrDefault(top.pair, 0);
            if (top.count != cur) {
                if (cur > 0) queue.add(new Merge(top.pair, cur, top.pos));
                continue;
            }
            if (top.count < 1 || minFrequency > top.count) break;

            String partA = id2w.get(top.pair.a);
            String partB = id2w.get(top.pair.b);
            if (continuingSubwordPrefix != null && partB.startsWith(continuingSubwordPrefix)) {
                partB = partB.substring(continuingSubwordPrefix.length());
            }
            String newToken = partA + partB;
            Integer existing = w2id.get(newToken);
            int newId;
            if (existing == null) {
                newId = id2w.size();
                id2w.add(newToken);
                w2id.put(newToken, newId);
            } else {
                newId = existing;
            }
            mergePairs.add(top.pair);

            Map<Pair, Integer> delta = new HashMap<>();
            Map<Pair, Set<Integer>> changedWhere = new HashMap<>();
            for (int wi : top.pos) {
                if (wi < 0 || wi >= wordList.size()) continue;
                List<long[]> changes = wordMerge(wordList.get(wi), top.pair.a, top.pair.b, newId, maxLen);
                for (long[] ch : changes) {
                    Pair p = new Pair((int) ch[0], (int) ch[1]);
                    delta.merge(p, (int) (ch[2] * counts.get(wi)), Integer::sum);
                    if (ch[2] > 0) changedWhere.computeIfAbsent(p, k -> new LinkedHashSet<>()).add(wi);
                }
            }
            for (Map.Entry<Pair, Integer> e : delta.entrySet()) {
                pairCounts.merge(e.getKey(), e.getValue(), Integer::sum);
            }
            for (Map.Entry<Pair, Set<Integer>> e : changedWhere.entrySet()) {
                whereToUpdate.computeIfAbsent(e.getKey(), k -> new LinkedHashSet<>()).addAll(e.getValue());
            }
            for (Map.Entry<Pair, Set<Integer>> e : whereToUpdate.entrySet()) {
                int c = pairCounts.getOrDefault(e.getKey(), 0);
                if (c > 0) queue.add(new Merge(e.getKey(), c, e.getValue()));
            }
            whereToUpdate.clear();
        }

        List<String> merges = new ArrayList<>(mergePairs.size());
        for (Pair p : mergePairs) merges.add(id2w.get(p.a) + " " + id2w.get(p.b));

        // Resolved special tokens (model ids), flags preserved from trainer config.
        List<AddedToken> resolved = new ArrayList<>();
        for (AddedToken t : specialTokens) {
            Integer id = w2id.get(t.content());
            if (id != null) resolved.add(new AddedToken(id, t.content(), t.singleWord(), t.lstrip(), t.rstrip(), t.normalized(), t.special()));
        }
        setTrainedSpecials(resolved);

        // Options preserved from template like Rust (only vocab/merges/cont/eow overwritten).
        String unk = null;
        boolean fuse = false, byteFallback = false, ignoreMerges = false;
        if (template instanceof BpeModel bm) {
            unk = bm.unkToken();
            fuse = bm.fuseUnk();
            byteFallback = bm.byteFallback();
            ignoreMerges = bm.ignoreMerges();
        }
        return new BpeModel(w2id, merges, unk,
                continuingSubwordPrefix == null ? "" : continuingSubwordPrefix,
                endOfWordSuffix == null ? "" : endOfWordSuffix,
                fuse, byteFallback, ignoreMerges);
    }

    // ---- Rust Word / Merge internals ----

    static final class Sym {
        int c; int len;
        Sym(int c, int len) { this.c = c; this.len = len; }
    }

    record Pair(int a, int b) {}

    static final class Merge {
        final Pair pair; long count; final Set<Integer> pos;
        Merge(Pair pair, long count, Set<Integer> pos) { this.pair = pair; this.count = count; this.pos = pos; }
    }

    /** count descending, then pair ascending — OctonaryHeap pop order. */
    static final Comparator<Merge> MERGE_ORDER = (a, b) -> {
        if (a.count != b.count) return Long.compare(b.count, a.count);
        int c = Integer.compare(a.pair.a, b.pair.a);
        return c != 0 ? c : Integer.compare(a.pair.b, b.pair.b);
    };

    /** Rust {@code Word::merge}: returns (pairA, pairB, delta) triples. */
    static List<long[]> wordMerge(List<Sym> syms, int c1, int c2, int replacement, int maxLen) {
        List<long[]> changes = new ArrayList<>();
        int i = 0;
        while (i < syms.size()) {
            if (syms.get(i).c == c1 && i + 1 < syms.size() && syms.get(i + 1).c == c2) {
                Sym first = syms.get(i), second = syms.get(i + 1);
                Sym ns = new Sym(replacement, first.len + second.len);
                if (i > 0) {
                    changes.add(new long[]{syms.get(i - 1).c, first.c, -1});
                    if (syms.get(i - 1).len + ns.len < maxLen) {
                        changes.add(new long[]{syms.get(i - 1).c, replacement, 1});
                    }
                }
                syms.set(i, ns);
                syms.remove(i + 1);
                if (i < syms.size() - 1) {
                    changes.add(new long[]{second.c, syms.get(i + 1).c, -1});
                    if (syms.get(i + 1).len + ns.len < maxLen) {
                        changes.add(new long[]{replacement, syms.get(i + 1).c, 1});
                    }
                }
            }
            i++;
        }
        return changes;
    }
}
