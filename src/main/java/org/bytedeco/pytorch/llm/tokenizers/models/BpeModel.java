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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.tokenizers.models;

import org.bytedeco.pytorch.llm.tokenizers.BytesToUnicode;
import org.bytedeco.pytorch.llm.tokenizers.JsonMaps;
import org.bytedeco.pytorch.llm.tokenizers.pretokenizers.PreToken;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * HuggingFace BPE model — rank-ordered pairwise merges (GPT-2 / Llama / Qwen / DeepSeek).
 *
 * <p>Does <b>not</b> use classic {@code </w>} end-of-word markers. Word boundaries are
 * expressed via ByteLevel {@code Ġ}, Metaspace {@code ▁}, or {@code end_of_word_suffix}.
 */
public final class BpeModel implements Model {

    private final Map<String, Integer> vocab;
    private final Map<Integer, String> idToToken;
    private final Map<String, Integer> mergeRank; // "a b" → rank
    private final String unkToken;
    private final Integer unkId;
    private final String continuingSubwordPrefix;
    private final String endOfWordSuffix;
    private final boolean fuseUnk;
    private final boolean byteFallback;
    private final boolean ignoreMerges;

    public String continuingSubwordPrefix() { return continuingSubwordPrefix; }
    public String endOfWordSuffix() { return endOfWordSuffix; }
    public boolean fuseUnk() { return fuseUnk; }
    public boolean ignoreMerges() { return ignoreMerges; }

    public BpeModel(Map<String, Integer> vocab,
                    List<String> merges,
                    String unkToken,
                    String continuingSubwordPrefix,
                    String endOfWordSuffix,
                    boolean fuseUnk,
                    boolean byteFallback,
                    boolean ignoreMerges) {
        this.vocab = Collections.unmodifiableMap(new LinkedHashMap<>(Objects.requireNonNull(vocab, "vocab")));
        this.idToToken = new HashMap<>(this.vocab.size() * 2);
        for (Map.Entry<String, Integer> e : this.vocab.entrySet()) {
            idToToken.put(e.getValue(), e.getKey());
        }
        this.mergeRank = new HashMap<>();
        if (merges != null) {
            for (int i = 0; i < merges.size(); i++) {
                String m = merges.get(i);
                if (m != null && !m.isEmpty()) {
                    mergeRank.put(m, i);
                }
            }
        }
        this.unkToken = unkToken;
        this.unkId = unkToken == null ? null : this.vocab.get(unkToken);
        this.continuingSubwordPrefix = continuingSubwordPrefix == null ? "" : continuingSubwordPrefix;
        this.endOfWordSuffix = endOfWordSuffix == null ? "" : endOfWordSuffix;
        this.fuseUnk = fuseUnk;
        this.byteFallback = byteFallback;
        this.ignoreMerges = ignoreMerges;
    }

    public static BpeModel fromJson(Map<String, Object> m) {
        Map<String, Integer> vocab = JsonMaps.asStringIntMap(m.get("vocab"));
        List<String> merges = parseMerges(m.get("merges"));
        String unk = JsonMaps.asString(m.get("unk_token"));
        String cont = JsonMaps.asString(m.get("continuing_subword_prefix"));
        String eow = JsonMaps.asString(m.get("end_of_word_suffix"));
        boolean fuseUnk = JsonMaps.asBoolean(m, "fuse_unk", false);
        boolean byteFallback = JsonMaps.asBoolean(m, "byte_fallback", false);
        boolean ignoreMerges = JsonMaps.asBoolean(m, "ignore_merges", false);
        return new BpeModel(vocab, merges, unk, cont, eow, fuseUnk, byteFallback, ignoreMerges);
    }

    /**
     * HF stores merges either as {@code ["a b", ...]} or {@code [["a","b"], ...]}.
     */
    @SuppressWarnings("unchecked")
    public static List<String> parseMerges(Object mergesObj) {
        List<String> out = new ArrayList<>();
        if (mergesObj == null) return out;
        List<Object> list = JsonMaps.asList(mergesObj);
        if (list == null) return out;
        for (Object item : list) {
            if (item instanceof String s) {
                // skip version header lines if any
                if (s.startsWith("#") || s.startsWith("version")) continue;
                out.add(s);
            } else if (item instanceof List<?> pair) {
                if (pair.size() >= 2) {
                    out.add(String.valueOf(pair.get(0)) + " " + String.valueOf(pair.get(1)));
                }
            }
        }
        return out;
    }

    @Override
    public List<Token> tokenize(List<PreToken> pretokens) {
        List<Token> out = new ArrayList<>();
        if (pretokens == null) return out;
        for (PreToken p : pretokens) {
            if (p.added()) {
                out.add(new Token(p.addedId(), p.value(), p.start(), p.end(), true));
                continue;
            }
            String word = p.value();
            if (word.isEmpty()) continue;

            // ignore_merges: if the whole word is in vocab, emit as one token
            if (ignoreMerges) {
                Integer whole = vocab.get(word);
                if (whole != null) {
                    out.add(new Token(whole, word, p.start(), p.end()));
                    continue;
                }
            }

            List<String> symbols = bpe(word);
            int[][] symOffs = symbolOffsets(word, symbols, p.start(), p.end());
            boolean first = true;
            for (int si = 0; si < symbols.size(); si++) {
                String sym = symbols.get(si);
                int ts = symOffs[si][0], te = symOffs[si][1];
                String piece = sym;
                if (!first && !continuingSubwordPrefix.isEmpty()
                        && !piece.startsWith(continuingSubwordPrefix)) {
                    // continuing prefix is usually already baked into vocab keys for WordPiece-like BPE;
                    // for standard byte-level BPE this is empty.
                }
                first = false;
                Integer id = vocab.get(piece);
                if (id != null) {
                    out.add(new Token(id, piece, ts, te));
                } else if (byteFallback) {
                    // Emit <0xHH> for each UTF-8 byte of the original symbol chars
                    // In HF byte_fallback, the symbol is treated as a unicode string and each
                    // UTF-8 byte of that string becomes <0xHH> if present in vocab.
                    byte[] raw = piece.getBytes(StandardCharsets.UTF_8);
                    for (byte b : raw) {
                        String bt = String.format("<0x%02X>", b & 0xff);
                        Integer bid = vocab.get(bt);
                        if (bid != null) {
                            out.add(new Token(bid, bt, ts, te));
                        } else if (unkId != null) {
                            out.add(new Token(unkId, unkToken, ts, te));
                        }
                    }
                } else if (unkId != null) {
                    out.add(new Token(unkId, unkToken, ts, te));
                }
                // else drop unknown
            }
        }

        if (fuseUnk && unkId != null && out.size() > 1) {
            List<Token> fused = new ArrayList<>(out.size());
            for (Token t : out) {
                if (!fused.isEmpty() && t.id() == unkId
                        && fused.get(fused.size() - 1).id() == unkId) {
                    continue; // fuse consecutive unks
                }
                fused.add(t);
            }
            return fused;
        }
        return out;
    }


    /** Per-symbol [start,end) offsets in original (UTF-16) coordinates. ByteLevel-encoded
     *  pretokens carry one char per UTF-8 byte, so map byte ranges through the decoded
     *  codepoints; a range splitting a codepoint covers that whole codepoint. Falls back
     *  to cumulative codepoint lengths for non-byte-level pretokens. */
    static int[][] symbolOffsets(String word, List<String> symbols, int pStart, int pEnd) {
        int[][] offs = new int[symbols.size()][2];
        byte[] bytes = new byte[word.length()];
        boolean byteLevel = true;
        for (int i = 0; i < word.length(); i++) {
            int b = BytesToUnicode.decodeChar(word.charAt(i));
            if (b < 0) { byteLevel = false; break; }
            bytes[i] = (byte) b;
        }
        if (byteLevel) {
            // byteOffset -> utf16Offset maps, per codepoint
            java.util.List<int[]> cps = new java.util.ArrayList<>(); // [byteStart, byteEnd, utf16Start, utf16End)
            int u = 0;
            for (int i = 0; i < bytes.length; ) {
                int b0 = bytes[i] & 0xff;
                int blen = (b0 < 0x80) ? 1 : (b0 < 0xe0) ? 2 : (b0 < 0xf0) ? 3 : 4;
                blen = Math.min(blen, bytes.length - i);
                int cp = new String(bytes, i, blen, StandardCharsets.UTF_8).codePointAt(0);
                int ulen = Character.charCount(cp);
                cps.add(new int[]{i, i + blen, u, u + ulen});
                i += blen; u += ulen;
            }
            int bytePos = 0;
            for (int si = 0; si < symbols.size(); si++) {
                int blen = symbols.get(si).length(); // one encoded char per byte
                int b0 = bytePos, b1 = bytePos + blen;
                int us = uEnd(cps, b0, true), ue = uEnd(cps, Math.max(b0, b1 - 1), false);
                if (b1 <= b0) { us = uEnd(cps, Math.min(b0, bytes.length), true); ue = us; }
                offs[si][0] = pStart + us; offs[si][1] = pStart + ue;
                bytePos = b1;
            }
            return offs;
        }
        int cur = pStart;
        for (int si = 0; si < symbols.size(); si++) {
            String sym = symbols.get(si);
            int len = sym.codePointCount(0, sym.length());
            // adjust for surrogate pairs: codepoint count != utf16 length; use utf16 length of decoded-ish sym
            len = sym.length();
            offs[si][0] = cur; offs[si][1] = Math.min(pEnd, cur + len);
            cur += len;
        }
        return offs;
    }
    private static int uEnd(java.util.List<int[]> cps, int bytePos, boolean isStart) {
        for (int[] c : cps) {
            if (bytePos >= c[0] && bytePos < c[1]) return isStart ? c[2] : c[3];
        }
        if (!cps.isEmpty() && bytePos >= cps.get(cps.size() - 1)[1]) return cps.get(cps.size() - 1)[3];
        return 0;
    }

    /**
     * Apply BPE merges to a single pretok string (already ByteLevel-encoded if applicable).
     * Characters are the initial symbols.
     */
    public List<String> bpe(String token) {
        if (token == null || token.isEmpty()) return List.of();
        if (mergeRank.isEmpty()) {
            // no merges: each char is a symbol; optionally end_of_word_suffix on last
            List<String> chars = new ArrayList<>(token.length());
            for (int i = 0; i < token.length(); ) {
                int cp = token.codePointAt(i);
                i += Character.charCount(cp);
                chars.add(new String(Character.toChars(cp)));
            }
            if (!endOfWordSuffix.isEmpty() && !chars.isEmpty()) {
                int last = chars.size() - 1;
                chars.set(last, chars.get(last) + endOfWordSuffix);
            }
            return chars;
        }

        // Initial symbols: individual Unicode code points (chars for BMP)
        List<String> word = new ArrayList<>(token.length());
        for (int i = 0; i < token.length(); ) {
            int cp = token.codePointAt(i);
            int n = Character.charCount(cp);
            word.add(token.substring(i, i + n));
            i += n;
        }
        if (!endOfWordSuffix.isEmpty() && !word.isEmpty()) {
            int last = word.size() - 1;
            word.set(last, word.get(last) + endOfWordSuffix);
        }

        while (word.size() > 1) {
            int bestRank = Integer.MAX_VALUE;
            int bestIdx = -1;
            for (int i = 0; i + 1 < word.size(); i++) {
                String pair = word.get(i) + " " + word.get(i + 1);
                Integer rank = mergeRank.get(pair);
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) break;

            String merged = word.get(bestIdx) + word.get(bestIdx + 1);
            List<String> next = new ArrayList<>(word.size() - 1);
            int i = 0;
            while (i < word.size()) {
                if (i == bestIdx) {
                    next.add(merged);
                    i += 2;
                } else {
                    next.add(word.get(i));
                    i++;
                }
            }
            word = next;
        }
        return word;
    }

    @Override
    public Map<String, Integer> getVocab() {
        return vocab;
    }

    @Override
    public String idToToken(int id) {
        return idToToken.get(id);
    }

    @Override
    public int tokenToId(String token) {
        Integer id = vocab.get(token);
        return id == null ? -1 : id;
    }

    public boolean byteFallback() { return byteFallback; }
    public String unkToken() { return unkToken; }
    public Integer unkId() { return unkId; }
    public Map<String, Integer> mergeRank() { return Collections.unmodifiableMap(mergeRank); }
}
