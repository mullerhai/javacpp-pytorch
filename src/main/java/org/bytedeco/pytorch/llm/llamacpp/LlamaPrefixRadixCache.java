/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamacpp;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * ★★★ The prefix radix cache — "the same prompt, computed once".
 *
 * <h2>★ The problem it solves</h2>
 * <p>Every enterprise LLM deployment has a long, identical preamble: a
 * system prompt, a few-shot block, a retrieved-document blob. In a chat
 * deployment that preamble is re-sent with <b>every single request</b>.
 * If it is 800 tokens and the machine decodes 5,000 tokens/s, the
 * preamble alone costs 160 ms of pure, <b>identical</b> work per
 * request.</p>
 *
 * <p>A hash map keyed by the whole prompt does not help: two requests
 * share the first 800 tokens but differ in the last 10, so the full
 * prompts hash differently and nothing is reused. What is needed is a
 * structure that finds the <b>longest common prefix</b> of two token
 * sequences in near-constant time.</p>
 *
 * <h2>★ The structure</h2>
 * <p>A <b>radix tree</b> over the token ids. Each edge is labelled with a
 * <b>run</b> of tokens (a slice of an array), so a path of length N is
 * stored in O(depth) nodes rather than O(N) nodes — a 800-token system
 * prompt is one edge, not 800 nodes.</p>
 *
 * <pre>
 *   root
 *    ├── [10, 20, 30] ──────────────▶ node A   (the shared system prompt)
 *    │      └── [40, 50] ───────────▶ node B
 *    └── [10, 20, 31] ──────────────▶ node C
 * </pre>
 *
 * <p>Lookup walks down the tree, matching runs token by token. The
 * number of tokens matched is the length of the reusable prefix.</p>
 *
 * <h2>★ The eviction policy</h2>
 * <p>LRU on the <b>leaves</b>. A leaf is a cached prefix that no longer
 * has children — it is the "end" of a cached sequence. When the cache is
 * over budget the least-recently-used leaf is evicted, and with it every
 * ancestor that has no other surviving descendants (the radix tree's
 * nodes are shared, so an internal node may still be needed by another
 * branch).</p>
 *
 * <h2>★ Integration with the paged KV</h2>
 * <p>The radix cache stores only the <b>token ids</b> and the reference
 * to the KV blocks, never the KV payload itself. When a new request
 * arrives, the cache says "the first N tokens are already computed" and
 * the engine calls {@link LlamaPagedKvCache#sharePrefix}, which does
 * the copy-on-write bookkeeping on the blocks. The two structures have
 * separate lifetimes: the radix cache may forget a prefix while its KV
 * blocks are still alive (the blocks are freed by their own refcount).</p>
 *
 * <h2>★ Thread safety</h2>
 * <p>Guarded by a single lock. The critical sections are short (a tree
 * walk over a handful of edges), so contention is low; the expensive
 * part — the actual KV copy — happens outside the lock.</p>
 */
public final class LlamaPrefixRadixCache {

    /** One edge of the radix tree: a run of tokens plus a child. */
    private static final class Node {
        /** The token run on the edge leading <b>into</b> this node. */
        int[] tokens = new int[0];
        /** The child index for each possible next token. */
        Map<Integer, Node> children = new HashMap<>();
        /** The KV blocks backing this node (when it is a cached prefix). */
        int[] blocks;
        /** The sequence id that produced this node. */
        String sequenceId;
        /** The LRU tick of the last access. */
        long lastUsed;
        /** The number of tokens from the root down to this node. */
        int depth;
        /** How many live children this node has (for the eviction walk). */
        int liveChildren;
    }

    private final Node root = new Node();
    private final Object lock = new Object();

    /** Maximum number of cached leaves before eviction kicks in. */
    private final int maxEntries;

    /** Maximum number of tokens held across all cached prefixes. */
    private final long maxTokens;

    private long cachedTokens;
    private int leafCount;

    private final AtomicLong hits = new AtomicLong();
    private final AtomicLong misses = new AtomicLong();
    private final AtomicLong evictions = new AtomicLong();
    private final AtomicLong insertions = new AtomicLong();

    /** The result of a prefix lookup. */
    public static final class Match {
        /** The number of tokens that can be reused. */
        public final int tokens;
        /** The KV blocks of the matched prefix. */
        public final int[] blocks;
        /** The sequence id that created the matched prefix. */
        public final String sequenceId;

        Match(int tokens, int[] blocks, String sequenceId) {
            this.tokens = tokens;
            this.blocks = blocks;
            this.sequenceId = sequenceId;
        }

        public boolean hit() { return tokens > 0; }

        @Override
        public String toString() {
            return "Match[" + tokens + " tokens]";
        }
    }

    public LlamaPrefixRadixCache(int maxEntries, long maxTokens) {
        this.maxEntries = Math.max(1, maxEntries);
        this.maxTokens = Math.max(1, maxTokens);
    }

    // ---- lookup -----------------------------------------------------------

    /**
     * Finds the longest cached prefix of {@code tokenIds}.
     *
     * @return the match; {@code tokens == 0} means a full miss
     */
    public Match lookup(int[] tokenIds) {
        if (tokenIds == null || tokenIds.length == 0) {
            return new Match(0, null, null);
        }
        synchronized (lock) {
            int matched = 0;
            Node node = root;
            Node last = null;
            long now = System.nanoTime();
            while (matched < tokenIds.length) {
                Node child = node.children.get(tokenIds[matched]);
                if (child == null) break;
                int run = matchRun(child.tokens, tokenIds, matched);
                if (run == 0) break;
                matched += run;
                node = child;
                last = child;
            }
            if (matched == 0 || last == null) {
                misses.incrementAndGet();
                return new Match(0, null, null);
            }
            hits.incrementAndGet();
            last.lastUsed = now;
            // A node's own blocks cover the prefix up to its depth.
            return new Match(last.depth, last.blocks, last.sequenceId);
        }
    }

    /** The number of tokens of {@code child.tokens} that match the input. */
    private static int matchRun(int[] child, int[] input, int offset) {
        int n = Math.min(child.length, input.length - offset);
        int i = 0;
        while (i < n && child[i] == input[offset + i]) i++;
        return i;
    }

    // ---- insertion --------------------------------------------------------

    /**
     * Stores a prefix so that later requests can reuse it.
     *
     * @param tokenIds   the full token sequence
     * @param prefixLen how many of the tokens are cached (the rest is
     *                  generated output, which is not a reusable prefix
     *                  unless explicitly requested)
     * @param blocks    the KV blocks backing the prefix
     * @param sequenceId the sequence that produced it
     */
    public void insert(int[] tokenIds, int prefixLen, int[] blocks, String sequenceId) {
        if (tokenIds == null || prefixLen <= 0) return;
        int len = Math.min(prefixLen, tokenIds.length);
        synchronized (lock) {
            Node node = root;
            int consumed = 0;
            long now = System.nanoTime();
            while (consumed < len) {
                int key = tokenIds[consumed];
                Node child = node.children.get(key);
                if (child == null) {
                    child = new Node();
                    child.tokens = java.util.Arrays.copyOfRange(tokenIds, consumed, len);
                    child.depth = node.depth + child.tokens.length;
                    child.sequenceId = sequenceId;
                    child.blocks = blocks == null ? null : blocks.clone();
                    child.lastUsed = now;
                    node.children.put(key, child);
                    node.liveChildren++;
                    consumed = len;
                    break;
                }
                int run = matchRun(child.tokens, tokenIds, consumed);
                if (run < child.tokens.length) {
                    // Split the edge: the common part stays, the rest forks.
                    Node fork = new Node();
                    fork.tokens = java.util.Arrays.copyOfRange(child.tokens, run, child.tokens.length);
                    fork.depth = child.depth;
                    fork.blocks = child.blocks;
                    fork.sequenceId = child.sequenceId;
                    fork.lastUsed = now;
                    fork.children = child.children;
                    fork.liveChildren = child.children.size();
                    child.tokens = java.util.Arrays.copyOfRange(child.tokens, 0, run);
                    child.depth = node.depth + run;
                    child.children = new HashMap<>();
                    child.children.put(fork.tokens[0], fork);
                    child.liveChildren = 1;
                    node.children.put(key, child);
                    consumed += run;
                    // Continue into the fork with the remaining tokens.
                    node = fork;
                    Node newChild = new Node();
                    newChild.tokens = java.util.Arrays.copyOfRange(tokenIds, consumed, len);
                    newChild.depth = node.depth + newChild.tokens.length;
                    newChild.sequenceId = sequenceId;
                    newChild.blocks = blocks == null ? null : blocks.clone();
                    newChild.lastUsed = now;
                    node.children.put(tokenIds[consumed], newChild);
                    node.liveChildren++;
                    consumed = len;
                    break;
                }
                consumed += run;
                node = child;
                child.lastUsed = now;
            }
            insertions.incrementAndGet();
            cachedTokens += len;
            leafCount++;
            evictIfNeeded(now);
        }
    }

    /** Evicts the least-recently-used leaves until the budget is respected. */
    private void evictIfNeeded(long now) {
        while ((leafCount > maxEntries || cachedTokens > maxTokens) && leafCount > 0) {
            Node victim = findLruLeaf(root);
            if (victim == null) break;
            removeLeaf(root, victim);
            leafCount--;
            cachedTokens = Math.max(0, cachedTokens - victim.depth);
            evictions.incrementAndGet();
        }
    }

    /** Finds the least-recently-used leaf in the tree. */
    private Node findLruLeaf(Node node) {
        Node best = null;
        for (Node c : node.children.values()) {
            if (c.children.isEmpty()) {
                if (best == null || c.lastUsed < best.lastUsed) best = c;
            } else {
                Node deeper = findLruLeaf(c);
                if (deeper != null && (best == null || deeper.lastUsed < best.lastUsed)) {
                    best = deeper;
                }
            }
        }
        return best;
    }

    /**
     * Removes a leaf (by identity) and prunes the ancestors that became
     * childless.
     *
     * <p>The pruning is what keeps the radix tree's memory proportional
     * to the <b>live</b> prefixes: an internal node that has no surviving
     * descendant is dead weight and is dropped.</p>
     */
    private void removeLeaf(Node parent, Node victim) {
        removeRecursive(parent, victim);
    }

    /** Returns true when the node was removed (and therefore pruned). */
    private boolean removeRecursive(Node node, Node victim) {
        // First, try to remove the victim from this node's children.
        for (Map.Entry<Integer, Node> e : node.children.entrySet()) {
            if (e.getValue() == victim) {
                node.children.remove(e.getKey());
                if (node.liveChildren > 0) node.liveChildren--;
                return true;
            }
        }
        // Otherwise, recurse; a child that becomes empty is pruned.
        for (Map.Entry<Integer, Node> e : new ArrayList<>(node.children.entrySet())) {
            Node child = e.getValue();
            if (removeRecursive(child, victim)) {
                if (child.children.isEmpty()) {
                    node.children.remove(e.getKey());
                    if (node.liveChildren > 0) node.liveChildren--;
                }
                return true;
            }
        }
        return false;
    }

    // ---- reporting --------------------------------------------------------

    public long hitCount() { return hits.get(); }
    public long missCount() { return misses.get(); }
    public long evictionCount() { return evictions.get(); }
    public long insertionCount() { return insertions.get(); }

    /** The prefix-cache hit ratio (0 when nothing was looked up). */
    public double hitRatio() {
        long h = hits.get(), m = misses.get();
        long t = h + m;
        return t == 0 ? 0.0 : (double) h / t;
    }

    /** A snapshot of the cache's state. */
    public Map<String, Object> stats() {
        synchronized (lock) {
            Map<String, Object> m = new java.util.LinkedHashMap<>();
            m.put("entries", leafCount);
            m.put("cached_tokens", cachedTokens);
            m.put("max_entries", maxEntries);
            m.put("max_tokens", maxTokens);
            m.put("hit_ratio", hitRatio());
            m.put("hits", hits.get());
            m.put("misses", misses.get());
            m.put("evictions", evictions.get());
            m.put("insertions", insertions.get());
            return m;
        }
    }

    /** Drops every cached prefix. */
    public void clear() {
        synchronized (lock) {
            root.children.clear();
            cachedTokens = 0;
            leafCount = 0;
        }
    }
}
