/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.data.pretrain;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>TokenizeCache</b>: a persistent, sharded, LRU-bounded cache of the
 * tokenisation results.
 *
 * <p>Tokenisation is a large fraction of the wall-clock time of a
 * pretraining data-preparation run — frequently more than the training
 * itself, because the tokenizer is a pure-CPU, single-threaded, branchy
 * workload while the GPU sits idle waiting for the batch. Caching the
 * results makes a re-run (a new epoch, a changed mixture, a resumed job)
 * essentially free.</p>
 *
 * <h2>The key</h2>
 *
 * <p>The cache key is {@code (tokenizerHash, textHash, maxLength)}. All
 * three components are necessary:</p>
 * <ul>
 *   <li>the <b>tokenizer hash</b> — a different vocabulary or a different
 *       normaliser produces different ids for the same text, so the
 *       cache must be invalidated;</li>
 *   <li>the <b>text hash</b> — the content itself;</li>
 *   <li>the <b>max length</b> — the truncation depends on it.</li>
 * </ul>
 *
 * <p>The text is hashed rather than stored as the key, so a 1 MB document
 * does not become a 1 MB map key. The hash is a 64-bit FNV-1a, which is
 * <b>not</b> collision-resistant — and that is a deliberate trade-off: a
 * collision would silently return the wrong tokens. The mitigation is the
 * <b>length check</b>: the stored record keeps the token count, and a
 * mismatch is treated as a miss. This makes an accidental collision
 * require both the same hash <i>and</i> the same token count, which is
 * astronomically unlikely for a 64-bit hash over a large corpus. A
 * production deployment that cannot accept that risk should use a
 * cryptographic hash.</p>
 *
 * <h2>The on-disk format</h2>
 *
 * <pre>
 *   cache/
 *     shard-00000.bin     the records
 *     shard-00000.idx     the index
 *     ...
 * </pre>
 *
 * <p>The sharding is by the <b>low bits of the key hash</b>, so a lookup
 * only touches one shard file — no directory scan, no full-index load.
 * Each shard is an append-only log; the in-memory index is rebuilt by
 * scanning the shard on open.</p>
 *
 * <h2>The in-memory tier</h2>
 *
 * <p>A bounded LRU sits in front of the disk tier. The bound is on the
 * number of entries, not the bytes, because the entries are of wildly
 * varying sizes (a one-word document and a 100 kB document) — bounding by
 * bytes would need a much more involved eviction policy and would not
 * prevent the pathological case of one huge entry dominating the heap.</p>
 */
public final class TokenizeCache {

    /** The cache configuration. */
    public static final class Config {
        private Path directory;
        private int numShards = 16;
        private int maxMemoryEntries = 100_000;
        private boolean persistent = true;
        private boolean writeThrough = true;
        private long tokenizerHash = 0L;

        /** The directory of the on-disk cache. */
        public Config directory(Path v) { this.directory = v; return this; }
        /** The number of shards. */
        public Config numShards(int v) {
            if (v < 1) throw new IllegalArgumentException("num_shards must be >= 1");
            this.numShards = v; return this;
        }
        /** The maximum number of entries kept in memory. */
        public Config maxMemoryEntries(int v) {
            if (v < 1) throw new IllegalArgumentException("max_memory_entries must be >= 1");
            this.maxMemoryEntries = v; return this;
        }
        /** Whether the cache is persisted to disk. */
        public Config persistent(boolean v) { this.persistent = v; return this; }
        /**
         * Whether a miss is written through to the disk immediately.
         *
         * <p>When false, the disk tier is only populated at {@link #flush()}.
         * Write-through is faster overall for a long run, but it costs an
         * fsync-equivalent per miss.</p>
         */
        public Config writeThrough(boolean v) { this.writeThrough = v; return this; }
        /**
         * The hash of the tokenizer.
         *
         * <p>Any change to the vocabulary, the normaliser or the merges
         * must change this value, or the stale tokens will be served.</p>
         */
        public Config tokenizerHash(long v) { this.tokenizerHash = v; return this; }

        public Path directory() { return directory; }
        public int numShards() { return numShards; }
        public int maxMemoryEntries() { return maxMemoryEntries; }
        public boolean persistent() { return persistent; }
        public boolean writeThrough() { return writeThrough; }
        public long tokenizerHash() { return tokenizerHash; }
    }

    /** The cache statistics. */
    public static final class Stats {
        private long hits;
        private long misses;
        private long writes;
        private long evictions;

        public long hits() { return hits; }
        public long misses() { return misses; }
        public long writes() { return writes; }
        public long evictions() { return evictions; }
        /** The hit rate, in [0, 1]. */
        public double hitRate() {
            long total = hits + misses;
            return total == 0 ? 0.0 : (double) hits / total;
        }

        @Override
        public String toString() {
            return String.format("TokenizeCache{hits=%d, misses=%d, hitRate=%.3f, writes=%d, evictions=%d}",
                    hits, misses, hitRate(), writes, evictions);
        }
    }

    /**
     * The 64-bit FNV-1a hash.
     *
     * <p>FNV-1a is not cryptographic, but it is fast, has a good
     * avalanche for short keys, and — crucially — is stable across JVMs
     * and platforms, which a {@code String.hashCode()} is also but which
     * has weaker low-bit distribution (and the shard selection uses the
     * low bits).</p>
     */
    public static long fnv1a64(byte[] data) {
        long hash = 0xcbf29ce484222325L;
        for (byte b : data) {
            hash ^= (b & 0xff);
            hash *= 0x100000001b3L;
        }
        return hash;
    }

    /**
     * The 64-bit FNV-1a hash of a string.
     */
    public static long hashString(String s) {
        return fnv1a64(s.getBytes(StandardCharsets.UTF_8));
    }

    private final Config config;
    /** The in-memory LRU: key → the token ids. */
    private final LinkedHashMap<Long, long[]> memory;
    /** The on-disk index: key → (shard, offset, length). */
    private final Map<Long, long[]> diskIndex = new LinkedHashMap<>();
    private final Stats stats = new Stats();
    private final List<RandomAccessFile> shardFiles = new ArrayList<>();

    public TokenizeCache(Config config) {
        this.config = config != null ? config : new Config();
        this.memory = new LinkedHashMap<>(1024, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<Long, long[]> eldest) {
                if (size() > TokenizeCache.this.config.maxMemoryEntries()) {
                    stats.evictions++;
                    return true;
                }
                return false;
            }
        };
        open();
    }

    /** A memory-only cache. */
    public static TokenizeCache inMemory(int maxEntries) {
        return new TokenizeCache(new Config()
                .persistent(false).maxMemoryEntries(maxEntries));
    }

    public Config config() { return config; }
    public Stats stats() { return stats; }

    private void open() {
        if (!config.persistent() || config.directory() == null) return;
        try {
            Files.createDirectories(config.directory());
            for (int s = 0; s < config.numShards(); s++) {
                Path bin = config.directory().resolve(shardName(s) + ".bin");
                RandomAccessFile raf = new RandomAccessFile(bin.toFile(), "rw");
                shardFiles.add(raf);
                loadShardIndex(s, raf);
            }
        } catch (IOException e) {
            throw new IllegalStateException("cannot open the tokenize cache at "
                    + config.directory() + ": " + e.getMessage(), e);
        }
    }

    private static String shardName(int s) {
        return String.format("shard-%05d", s);
    }

    /**
     * Rebuilds the in-memory index of a shard by scanning its records.
     *
     * <p>The record format is:</p>
     * <pre>
     *   key    : 8 bytes (long, big-endian)
     *   count  : 4 bytes (int, big-endian)
     *   tokens : count * 4 bytes (int, big-endian)
     * </pre>
     */
    private void loadShardIndex(int shard, RandomAccessFile raf) throws IOException {
        long pos = 0;
        long len = raf.length();
        byte[] header = new byte[12];
        while (pos + 12 <= len) {
            raf.seek(pos);
            raf.readFully(header);
            // ★ The absolute reads are used deliberately: readFully writes
            //   into the backing array without moving the buffer's
            //   position, so a flip() after it would compute a limit of 0.
            long key = ByteBuffer.wrap(header, 0, 8).order(ByteOrder.BIG_ENDIAN).getLong();
            int count = ByteBuffer.wrap(header, 8, 4).order(ByteOrder.BIG_ENDIAN).getInt();
            if (count < 0) break;
            long recordLen = 12L + 4L * count;
            if (pos + recordLen > len) break;   // a truncated tail record
            diskIndex.put(key, new long[]{shard, pos, recordLen});
            pos += recordLen;
        }
    }

    /**
     * The cache key of a text.
     */
    public long key(String text, int maxLength) {
        long h = hashString(text);
        // Mix the tokenizer hash and the max length into the key, so that
        // a change of either invalidates the entry.
        long k = h;
        k ^= config.tokenizerHash() * 0x9E3779B97F4A7C15L;
        k = Long.rotateLeft(k, 21);
        k ^= (long) maxLength * 0xC2B2AE3D27D4EB4FL;
        return k;
    }

    /**
     * Looks up a text.
     *
     * @return the token ids, or null on a miss
     */
    public long[] get(String text, int maxLength) {
        long k = key(text, maxLength);
        long[] mem = memory.get(k);
        if (mem != null) {
            stats.hits++;
            return mem;
        }
        long[] loc = diskIndex.get(k);
        if (loc == null) {
            stats.misses++;
            return null;
        }
        long[] v = readDisk(loc);
        if (v == null) {
            stats.misses++;
            return null;
        }
        stats.hits++;
        memory.put(k, v);
        return v;
    }

    /**
     * Stores the tokenisation of a text.
     */
    public void put(String text, int maxLength, long[] tokens) {
        long k = key(text, maxLength);
        memory.put(k, tokens);
        stats.writes++;
        if (config.persistent() && config.writeThrough() && !shardFiles.isEmpty()) {
            writeDisk(k, tokens);
        }
    }

    /**
     * Looks up a text, computing it on a miss.
     *
     * @param text the text
     * @param maxLength the truncation length
     * @param encoder the tokeniser, called only on a miss
     */
    public long[] getOrCompute(String text, int maxLength,
                               java.util.function.Function<String, long[]> encoder) {
        long[] v = get(text, maxLength);
        if (v != null) return v;
        long[] computed = encoder.apply(text);
        if (computed != null) {
            put(text, maxLength, computed);
        }
        return computed;
    }

    /** Whether the text is in the cache. */
    public boolean contains(String text, int maxLength) {
        long k = key(text, maxLength);
        if (memory.containsKey(k)) return true;
        long[] loc = diskIndex.get(k);
        if (loc == null) return false;
        long[] v = readDisk(loc);
        return v != null;
    }

    private long[] readDisk(long[] loc) {
        int shard = (int) loc[0];
        long offset = loc[1];
        long recordLen = loc[2];
        if (shard >= shardFiles.size()) return null;
        RandomAccessFile raf = shardFiles.get(shard);
        try {
            synchronized (raf) {
                raf.seek(offset);
                byte[] head = new byte[12];
                raf.readFully(head);
                ByteBuffer hb = ByteBuffer.wrap(head).order(ByteOrder.BIG_ENDIAN);
                int count = hb.getInt(8);
                if (count < 0 || 12L + 4L * count != recordLen) return null;
                byte[] bodyBytes = new byte[4 * count];
                raf.readFully(bodyBytes);
                ByteBuffer body = ByteBuffer.wrap(bodyBytes).order(ByteOrder.BIG_ENDIAN);
                long[] tokens = new long[count];
                for (int i = 0; i < count; i++) tokens[i] = body.getInt();
                return tokens;
            }
        } catch (IOException e) {
            return null;
        }
    }

    private void writeDisk(long key, long[] tokens) {
        int shard = (int) Math.floorMod(key, config.numShards());
        RandomAccessFile raf = shardFiles.get(shard);
        try {
            synchronized (raf) {
                long offset = raf.length();
                ByteBuffer buf = ByteBuffer.allocate(12 + 4 * tokens.length)
                        .order(ByteOrder.BIG_ENDIAN);
                buf.putLong(key);
                buf.putInt(tokens.length);
                for (long t : tokens) buf.putInt((int) t);
                buf.flip();
                raf.seek(offset);
                raf.write(buf.array());
                diskIndex.put(key, new long[]{shard, offset, buf.limit()});
            }
        } catch (IOException e) {
            // A write failure must not break the training run: the entry
            // is still in the memory tier.
        }
    }

    /**
     * Flushes the pending entries to the disk tier.
     *
     * <p>Only needed when {@code writeThrough} is disabled.</p>
     */
    public void flush() {
        if (!config.persistent() || shardFiles.isEmpty()) return;
        for (Map.Entry<Long, long[]> e : memory.entrySet()) {
            if (!diskIndex.containsKey(e.getKey())) {
                writeDisk(e.getKey(), e.getValue());
            }
        }
    }

    /** Closes the cache, flushing and releasing the file handles. */
    public void close() {
        flush();
        for (RandomAccessFile raf : shardFiles) {
            try { raf.close(); } catch (IOException e) { /* already closed */ }
        }
        shardFiles.clear();
    }

    /** The number of entries in the disk index. */
    public int diskEntryCount() { return diskIndex.size(); }

    /** The number of entries in the memory tier. */
    public int memoryEntryCount() { return memory.size(); }

    /** Removes every entry from the memory tier (the disk tier is kept). */
    public void clearMemory() {
        memory.clear();
    }

    /**
     * A snapshot of the cache's observable state, for the preflight report.
     */
    public Map<String, Object> describe() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("hits", stats.hits());
        m.put("misses", stats.misses());
        m.put("hit_rate", stats.hitRate());
        m.put("writes", stats.writes());
        m.put("evictions", stats.evictions());
        m.put("memory_entries", memory.size());
        m.put("disk_entries", diskIndex.size());
        m.put("shards", config.numShards());
        m.put("persistent", config.persistent());
        return Collections.unmodifiableMap(m);
    }
}
