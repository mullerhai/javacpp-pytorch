/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject of the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.data.pretrain;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>ShardWriter</b>: writes the tokenised corpus as a set of binary
 * shards with an accompanying index.
 *
 * <h2>The format</h2>
 *
 * <pre>
 *   out/
 *     tokens.bin      the concatenated token ids, int32 big-endian
 *     index.json      per-shard {offset, length, count}
 *     meta.json       the corpus metadata (tokenizer hash, total tokens, ...)
 * </pre>
 *
 * <p>The token stream is <b>one flat int32 array</b>, not a per-document
 * structure. This is the format that the memory-mapped data loaders expect,
 * and it means the reader can {@code mmap} the file and slice it with zero
 * copies — a per-document format would force a full parse of the shard.</p>
 *
 * <h2>Why int32 and not int16</h2>
 *
 * <p>A vocabulary above 32 768 entries does not fit in an int16. The
 * Qwen-family vocabularies are 151 936, which needs 18 bits — so int32 is
 * the minimum practical choice. A {@code uint16} variant is provided for
 * the small-vocabulary case, where it halves the disk traffic and the
 * memory-mapped footprint.</p>
 *
 * <h2>The big-endian choice</h2>
 *
 * <p>The tokens are written <b>big-endian</b> even though every mainstream
 * platform is little-endian. This is deliberate: the on-disk format is a
 * <i>data interchange</i> format, and a big-endian layout is the network
 * byte order, so a reader on any platform gets the same bytes. The reader
 * does an explicit byte-order conversion. Writing little-endian would make
 * the format platform-dependent, which breaks the "shard written on one
 * machine, read on another" workflow that sharding exists for.</p>
 *
 * <h2>The document boundaries</h2>
 *
 * <p>The index records the boundaries of every <b>document</b> as well as
 * every <b>shard</b>, so a reader can reconstruct the original documents
 * (needed by the sampler and by the packer) without a second metadata
 * file.</p>
 */
public final class ShardWriter {

    /** The token encodings. */
    public enum Encoding {
        /** 32-bit signed integers. */
        INT32(4),
        /** 16-bit signed integers (vocabulary ≤ 32 768). */
        INT16(2);

        private final int bytes;

        Encoding(int bytes) { this.bytes = bytes; }
        /** The number of bytes per token. */
        public int bytes() { return bytes; }
    }

    /**
     * The writer configuration.
     */
    public static final class Config {
        private Path outputDirectory;
        private long tokensPerShard = 50_000_000L;
        private Encoding encoding = Encoding.INT32;
        private boolean writeMeta = true;
        private boolean writeIndex = true;
        private long tokenizerHash = 0L;
        private int maxDocumentsPerShard = 0;   // 0 = unlimited

        /** The output directory. */
        public Config outputDirectory(Path v) { this.outputDirectory = v; return this; }
        /** The number of tokens per shard. */
        public Config tokensPerShard(long v) {
            if (v <= 0) throw new IllegalArgumentException("tokens_per_shard must be positive");
            this.tokensPerShard = v; return this;
        }
        /** The token encoding. */
        public Config encoding(Encoding v) { this.encoding = v; return this; }
        /** Whether a {@code meta.json} is written. */
        public Config writeMeta(boolean v) { this.writeMeta = v; return this; }
        /** Whether an {@code index.json} is written. */
        public Config writeIndex(boolean v) { this.writeIndex = v; return this; }
        /** The hash of the tokenizer, recorded in the metadata. */
        public Config tokenizerHash(long v) { this.tokenizerHash = v; return this; }
        /** The maximum number of documents per shard (0 = unlimited). */
        public Config maxDocumentsPerShard(int v) { this.maxDocumentsPerShard = v; return this; }

        public Path outputDirectory() { return outputDirectory; }
        public long tokensPerShard() { return tokensPerShard; }
        public Encoding encoding() { return encoding; }
        public boolean writeMeta() { return writeMeta; }
        public boolean writeIndex() { return writeIndex; }
        public long tokenizerHash() { return tokenizerHash; }
        public int maxDocumentsPerShard() { return maxDocumentsPerShard; }
    }

    /**
     * The description of one shard.
     */
    public static final class ShardInfo {
        private final int index;
        private final long tokenOffset;
        private final long tokenCount;
        private final int documentCount;

        ShardInfo(int index, long tokenOffset, long tokenCount, int documentCount) {
            this.index = index;
            this.tokenOffset = tokenOffset;
            this.tokenCount = tokenCount;
            this.documentCount = documentCount;
        }

        public int index() { return index; }
        /** The offset of the shard in the global token stream. */
        public long tokenOffset() { return tokenOffset; }
        public long tokenCount() { return tokenCount; }
        public int documentCount() { return documentCount; }

        @Override
        public String toString() {
            return String.format("Shard{%d, offset=%d, tokens=%d, docs=%d}",
                    index, tokenOffset, tokenCount, documentCount);
        }
    }

    /**
     * The description of one document.
     */
    public static final class DocumentInfo {
        private final int shard;
        private final long offset;
        private final int length;

        DocumentInfo(int shard, long offset, int length) {
            this.shard = shard;
            this.offset = offset;
            this.length = length;
        }

        public int shard() { return shard; }
        /**
         * The <b>global</b> token offset of the document — the offset in
         * the single flat token stream, not the offset inside its shard.
         *
         * <p>The token stream is one flat file, so a per-shard offset
         * would be meaningless for the reader; the global offset is what
         * locates the document in the file.</p>
         */
        public long offset() { return offset; }
        public int length() { return length; }

        @Override
        public String toString() {
            return String.format("Doc{shard=%d, offset=%d, len=%d}", shard, offset, length);
        }
    }

    private final Config config;
    private final List<ShardInfo> shards = new ArrayList<>();
    private final List<DocumentInfo> documents = new ArrayList<>();

    private OutputStream tokenStream;
    private int currentShard = -1;
    private long currentShardTokens = 0;
    private long currentShardDocuments = 0;
    /** The global token offset at which the current shard starts. */
    private long currentShardStart = 0;
    private long globalTokenCount = 0;
    private boolean closed = false;

    public ShardWriter(Config config) {
        this.config = config != null ? config : new Config();
        if (this.config.outputDirectory() == null) {
            throw new IllegalArgumentException("the output directory is required");
        }
    }

    public Config config() { return config; }
    public List<ShardInfo> shards() { return shards; }
    public List<DocumentInfo> documents() { return documents; }
    /** The total number of tokens written. */
    public long totalTokens() { return globalTokenCount; }
    /** The total number of documents written. */
    public int totalDocuments() { return documents.size(); }

    /**
     * Writes a document.
     *
     * <p>A new shard is started when the current one would exceed the
     * token limit, or when the document limit is reached.</p>
     *
     * @param tokens the token ids of the document
     */
    public void write(long[] tokens) throws IOException {
        ensureOpen();
        if (tokens == null || tokens.length == 0) return;

        boolean needNewShard = currentShard < 0
                || currentShardTokens + tokens.length > config.tokensPerShard()
                || (config.maxDocumentsPerShard() > 0
                    && currentShardDocuments >= config.maxDocumentsPerShard());
        if (needNewShard) {
            startShard();
        }

        long docOffset = globalTokenCount;
        writeTokens(tokens);
        documents.add(new DocumentInfo(currentShard, docOffset, tokens.length));
        currentShardTokens += tokens.length;
        currentShardDocuments++;
        globalTokenCount += tokens.length;
    }

    /**
     * Writes a batch of documents.
     */
    public void writeAll(List<long[]> tokenLists) throws IOException {
        for (long[] t : tokenLists) write(t);
    }

    private void startShard() throws IOException {
        if (tokenStream != null) {
            tokenStream.flush();
            tokenStream.close();
            // Record the finished shard: its global offset is where it
            // started, and its length is what was written into it.
            shards.add(new ShardInfo(currentShard, currentShardStart,
                    currentShardTokens, (int) currentShardDocuments));
        }
        currentShard++;
        currentShardStart = globalTokenCount;
        currentShardTokens = 0;
        currentShardDocuments = 0;
        Path bin = config.outputDirectory().resolve("tokens.bin");
        tokenStream = Files.newOutputStream(bin,
                StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.APPEND);
    }

    private void writeTokens(long[] tokens) throws IOException {
        int b = config.encoding().bytes();
        ByteBuffer buf = ByteBuffer.allocate(tokens.length * b).order(ByteOrder.BIG_ENDIAN);
        if (b == 4) {
            for (long t : tokens) buf.putInt((int) t);
        } else {
            for (long t : tokens) buf.putShort((short) t);
        }
        buf.flip();
        tokenStream.write(buf.array());
    }

    private void ensureOpen() throws IOException {
        if (closed) throw new IllegalStateException("the shard writer is closed");
        if (tokenStream == null) {
            Files.createDirectories(config.outputDirectory());
            startShard();
        }
    }

    /**
     * Closes the writer and writes the index and the metadata.
     */
    public void close() throws IOException {
        if (closed) return;
        if (tokenStream != null) {
            tokenStream.flush();
            tokenStream.close();
            shards.add(new ShardInfo(currentShard, currentShardStart,
                    currentShardTokens, (int) currentShardDocuments));
            tokenStream = null;
        }
        closed = true;

        if (config.writeIndex()) {
            writeIndex();
        }
        if (config.writeMeta()) {
            writeMeta();
        }
    }

    private void writeIndex() throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"encoding\": \"").append(config.encoding().name()).append("\",\n");
        sb.append("  \"bytes_per_token\": ").append(config.encoding().bytes()).append(",\n");
        sb.append("  \"shards\": [\n");
        for (int i = 0; i < shards.size(); i++) {
            ShardInfo s = shards.get(i);
            sb.append("    {\"index\": ").append(s.index())
              .append(", \"token_offset\": ").append(s.tokenOffset())
              .append(", \"token_count\": ").append(s.tokenCount())
              .append(", \"document_count\": ").append(s.documentCount())
              .append("}");
            if (i < shards.size() - 1) sb.append(",");
            sb.append("\n");
        }
        sb.append("  ],\n");
        sb.append("  \"documents\": [\n");
        for (int i = 0; i < documents.size(); i++) {
            DocumentInfo d = documents.get(i);
            sb.append("    {\"shard\": ").append(d.shard())
              .append(", \"offset\": ").append(d.offset())
              .append(", \"length\": ").append(d.length())
              .append("}");
            if (i < documents.size() - 1) sb.append(",");
            sb.append("\n");
        }
        sb.append("  ]\n");
        sb.append("}\n");
        Path p = config.outputDirectory().resolve("index.json");
        Files.write(p, sb.toString().getBytes(StandardCharsets.UTF_8));
    }

    private void writeMeta() throws IOException {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("tokenizer_hash", config.tokenizerHash());
        m.put("encoding", config.encoding().name());
        m.put("bytes_per_token", config.encoding().bytes());
        m.put("total_tokens", globalTokenCount);
        m.put("total_documents", documents.size());
        m.put("total_shards", shards.size());
        m.put("tokens_per_shard", config.tokensPerShard());
        Path p = config.outputDirectory().resolve("meta.json");
        Files.write(p, toJson(m).getBytes(StandardCharsets.UTF_8));
    }

    /**
     * A minimal JSON serialiser for the flat maps this class writes.
     */
    static String toJson(Map<String, Object> m) {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        int i = 0;
        for (Map.Entry<String, Object> e : m.entrySet()) {
            sb.append("  \"").append(e.getKey()).append("\": ");
            Object v = e.getValue();
            if (v instanceof Number || v instanceof Boolean) {
                sb.append(v);
            } else {
                sb.append("\"").append(v).append("\"");
            }
            if (++i < m.size()) sb.append(",");
            sb.append("\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    /**
     * The reader counterpart: reads back the shards written by this class.
     */
    public static final class ShardReader {
        private final Path directory;
        private final List<DocumentInfo> documents = new ArrayList<>();
        private final List<ShardInfo> shards = new ArrayList<>();
        private final int bytesPerToken;

        public ShardReader(Path directory) throws IOException {
            this.directory = directory;
            Path meta = directory.resolve("meta.json");
            String metaJson = Files.exists(meta)
                    ? new String(Files.readAllBytes(meta), StandardCharsets.UTF_8) : "";
            int bpt = 4;
            java.util.regex.Matcher m = java.util.regex.Pattern
                    .compile("\"bytes_per_token\"\\s*:\\s*(\\d+)").matcher(metaJson);
            if (m.find()) bpt = Integer.parseInt(m.group(1));
            this.bytesPerToken = bpt;
            loadIndex();
        }

        private void loadIndex() throws IOException {
            Path idx = directory.resolve("index.json");
            if (!Files.exists(idx)) return;
            String json = new String(Files.readAllBytes(idx), StandardCharsets.UTF_8);
            // The documents array.
            java.util.regex.Matcher dm = java.util.regex.Pattern.compile(
                    "\\{\\s*\"shard\"\\s*:\\s*(\\d+)\\s*,\\s*\"offset\"\\s*:\\s*(\\d+)\\s*,"
                            + "\\s*\"length\"\\s*:\\s*(\\d+)\\s*\\}").matcher(json);
            while (dm.find()) {
                documents.add(new DocumentInfo(Integer.parseInt(dm.group(1)),
                        Long.parseLong(dm.group(2)), Integer.parseInt(dm.group(3))));
            }
            java.util.regex.Matcher sm = java.util.regex.Pattern.compile(
                    "\\{\\s*\"index\"\\s*:\\s*(\\d+)\\s*,\\s*\"token_offset\"\\s*:\\s*(\\d+)\\s*,"
                            + "\\s*\"token_count\"\\s*:\\s*(\\d+)\\s*,\\s*\"document_count\"\\s*:\\s*(\\d+)\\s*\\}")
                    .matcher(json);
            while (sm.find()) {
                shards.add(new ShardInfo(Integer.parseInt(sm.group(1)),
                        Long.parseLong(sm.group(2)), Long.parseLong(sm.group(3)),
                        Integer.parseInt(sm.group(4))));
            }
        }

        public int bytesPerToken() { return bytesPerToken; }
        public List<DocumentInfo> documents() { return documents; }
        public List<ShardInfo> shards() { return shards; }

        /**
         * Reads a document.
         */
        public long[] readDocument(int index) throws IOException {
            if (index < 0 || index >= documents.size()) {
                throw new IndexOutOfBoundsException("no document " + index);
            }
            DocumentInfo d = documents.get(index);
            Path bin = directory.resolve("tokens.bin");
            byte[] all = Files.readAllBytes(bin);
            long start = d.offset() * bytesPerToken;
            int len = d.length();
            ByteBuffer buf = ByteBuffer.wrap(all, (int) start, len * bytesPerToken)
                    .slice().order(ByteOrder.BIG_ENDIAN);
            long[] out = new long[len];
            for (int i = 0; i < len; i++) {
                out[i] = bytesPerToken == 4 ? buf.getInt() : (buf.getShort() & 0xFFFF);
            }
            return out;
        }
    }
}
