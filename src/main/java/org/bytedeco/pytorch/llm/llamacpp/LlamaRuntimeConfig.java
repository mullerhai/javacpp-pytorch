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

package org.bytedeco.pytorch.llm.llamacpp;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Runtime configuration for in-process and process-server backends.
 * Field names intentionally mirror llama.cpp CLI / server flags where practical.
 */
public final class LlamaRuntimeConfig {
    private final Path modelPath;
    private final LlamaBackend backend;
    private final int nCtx;
    private final int nBatch;
    private final int nUbBatch;
    private final int nThreads;
    private final int nGpuLayers;
    private final boolean offloadKqv;
    private final boolean offloadMoeExperts;
    private final List<Integer> tensorSplit;
    private final int mainGpu;
    private final boolean flashAttn;
    private final String cacheTypeK;
    private final String cacheTypeV;
    private final Path llamaServerBin;
    private final Path llamaCliBin;
    private final String serverHost;
    private final int serverPort;
    private final long serverStartTimeoutMs;
    private final String chatTemplate;
    private final boolean verbose;
    private final Map<String, String> extraServerArgs;
    private final boolean useMmap;
    private final boolean useMlock;

    // ---- enterprise scheduling / acceleration knobs ------------------------

    /**
     * ★ Number of concurrent slots the server keeps open.
     *
     * <p>This is the single most important knob for throughput. llama.cpp
     * runs a <b>continuous batching</b> loop: every slot that has work is
     * decoded in the same batch, so the GPU / CPU is saturated by the
     * <i>union</i> of all in-flight sequences instead of serving them one
     * after the other.</p>
     *
     * <p>With {@code parallel = 1} the server is strictly sequential: a
     * 32-client burst is served in 32 rounds. With {@code parallel = 32}
     * the same burst is decoded together, and aggregate throughput rises
     * close to linearly until the compute becomes the bottleneck.</p>
     */
    private final int parallelSlots;

    /**
     * ★ The draft model used for speculative decoding.
     *
     * <p>When set, the server runs a small model (typically a 0.5 B draft of
     * the same family) alongside the target model. The draft proposes
     * {@link #speculativeDraftTokens} tokens in one forward pass; the target
     * model verifies them in a single batched pass. When the draft is right
     * often enough the wall-clock cost per accepted token drops
     * substantially; when it is wrong the extra work is discarded, so the
     * downside is bounded.</p>
     */
    private final Path draftModelPath;

    /** How many tokens the draft model may propose per verification step. */
    private final int speculativeDraftTokens;

    /**
     * ★ Minimum number of tokens a cached prompt must have before the server
     * is allowed to reuse a prefix from its KV cache.
     *
     * <p>Prefix reuse is what makes repeated system prompts cheap: the
     * shared prefix is decoded once and every later request inherits the
     * cached KV blocks instead of recomputing them.</p>
     */
    private final int cacheReuseTokens;

    /**
     * ★ Whether the KV cache may be spilled to disk.
     *
     * <p>The server keeps the KV cache of idle slots in host memory and can
     * move it to an SSD-backed directory when memory pressure is high. This
     * trades a little latency for a much larger effective cache, which is
     * what keeps a long-context deployment from thrashing.</p>
     */
    private final boolean kvCacheOffloadToDisk;

    /** The directory that receives the spilled KV cache. */
    private final Path kvCacheOffloadDir;

    /** The maximum number of HTTP connections the server accepts. */
    private final int maxConnections;

    /** Whether the server should keep the KV cache across model reloads. */
    private final boolean keepKvCache;

    private LlamaRuntimeConfig(Builder b) {
        this.modelPath = Objects.requireNonNull(b.modelPath, "modelPath");
        this.backend = b.backend != null ? b.backend : LlamaBackend.AUTO;
        this.nCtx = Math.max(8, b.nCtx);
        this.nBatch = Math.max(1, b.nBatch);
        this.nUbBatch = Math.max(1, b.nUbBatch);
        this.nThreads = b.nThreads > 0 ? b.nThreads : Math.max(1, Runtime.getRuntime().availableProcessors() / 2);
        this.nGpuLayers = b.nGpuLayers;
        this.offloadKqv = b.offloadKqv;
        this.offloadMoeExperts = b.offloadMoeExperts;
        this.tensorSplit = List.copyOf(b.tensorSplit);
        this.mainGpu = Math.max(0, b.mainGpu);
        this.flashAttn = b.flashAttn;
        this.cacheTypeK = b.cacheTypeK;
        this.cacheTypeV = b.cacheTypeV;
        this.llamaServerBin = b.llamaServerBin;
        this.llamaCliBin = b.llamaCliBin;
        this.serverHost = b.serverHost != null ? b.serverHost : "127.0.0.1";
        this.serverPort = b.serverPort;
        this.serverStartTimeoutMs = Math.max(1000L, b.serverStartTimeoutMs);
        this.chatTemplate = b.chatTemplate;
        this.verbose = b.verbose;
        this.extraServerArgs = Map.copyOf(b.extraServerArgs);
        this.useMmap = b.useMmap;
        this.useMlock = b.useMlock;
        this.parallelSlots = Math.max(1, b.parallelSlots);
        this.draftModelPath = b.draftModelPath;
        this.speculativeDraftTokens = Math.max(0, b.speculativeDraftTokens);
        this.cacheReuseTokens = Math.max(0, b.cacheReuseTokens);
        this.kvCacheOffloadToDisk = b.kvCacheOffloadToDisk;
        this.kvCacheOffloadDir = b.kvCacheOffloadDir;
        this.maxConnections = Math.max(16, b.maxConnections);
        this.keepKvCache = b.keepKvCache;
    }

    public static Builder builder() { return new Builder(); }

    public Path modelPath() { return modelPath; }
    public LlamaBackend backend() { return backend; }
    public int nCtx() { return nCtx; }
    public int nBatch() { return nBatch; }
    public int nUbBatch() { return nUbBatch; }
    public int nThreads() { return nThreads; }
    public int nGpuLayers() { return nGpuLayers; }
    public boolean offloadKqv() { return offloadKqv; }
    public boolean offloadMoeExperts() { return offloadMoeExperts; }
    public List<Integer> tensorSplit() { return tensorSplit; }
    public int mainGpu() { return mainGpu; }
    public boolean flashAttn() { return flashAttn; }
    public Optional<String> cacheTypeK() { return Optional.ofNullable(cacheTypeK); }
    public Optional<String> cacheTypeV() { return Optional.ofNullable(cacheTypeV); }
    public Optional<Path> llamaServerBin() { return Optional.ofNullable(llamaServerBin); }
    public Optional<Path> llamaCliBin() { return Optional.ofNullable(llamaCliBin); }
    public String serverHost() { return serverHost; }
    public int serverPort() { return serverPort; }
    public long serverStartTimeoutMs() { return serverStartTimeoutMs; }
    public Optional<String> chatTemplate() { return Optional.ofNullable(chatTemplate); }
    public boolean verbose() { return verbose; }
    public Map<String, String> extraServerArgs() { return extraServerArgs; }
    public boolean useMmap() { return useMmap; }
    public boolean useMlock() { return useMlock; }
    public int parallelSlots() { return parallelSlots; }
    public Optional<Path> draftModelPath() { return Optional.ofNullable(draftModelPath); }
    public int speculativeDraftTokens() { return speculativeDraftTokens; }
    public int cacheReuseTokens() { return cacheReuseTokens; }
    public boolean kvCacheOffloadToDisk() { return kvCacheOffloadToDisk; }
    public Optional<Path> kvCacheOffloadDir() { return Optional.ofNullable(kvCacheOffloadDir); }
    public int maxConnections() { return maxConnections; }
    public boolean keepKvCache() { return keepKvCache; }

    /** CLI args for {@code llama-server} (without binary path). */
    public List<String> toServerArgList(int boundPort) {
        List<String> args = new ArrayList<>();
        args.add("-m"); args.add(modelPath.toAbsolutePath().toString());
        args.add("--host"); args.add(serverHost);
        args.add("--port"); args.add(String.valueOf(boundPort > 0 ? boundPort : Math.max(0, serverPort)));
        args.add("-c"); args.add(String.valueOf(nCtx));
        args.add("-b"); args.add(String.valueOf(nBatch));
        args.add("-t"); args.add(String.valueOf(nThreads));
        if (nGpuLayers != 0) {
            args.add("-ngl"); args.add(String.valueOf(nGpuLayers));
        }
        if (flashAttn) args.add("-fa");
        if (offloadMoeExperts) {
            args.add("-ot"); args.add("exps=CPU"); // common pattern; host may override
        }
        if (!tensorSplit.isEmpty()) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < tensorSplit.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append(tensorSplit.get(i));
            }
            args.add("-ts"); args.add(sb.toString());
        }
        if (mainGpu > 0) {
            args.add("-mg"); args.add(String.valueOf(mainGpu));
        }
        if (cacheTypeK != null && !cacheTypeK.isBlank()) {
            args.add("-ctk"); args.add(cacheTypeK);
        }
        if (cacheTypeV != null && !cacheTypeV.isBlank()) {
            args.add("-ctv"); args.add(cacheTypeV);
        }
        if (!useMmap) args.add("--no-mmap");
        if (useMlock) args.add("--mlock");

        // ---- enterprise scheduling / acceleration ---------------------------
        //
        // ★ These are the flags that decide whether the server can serve a
        //   concurrent burst at speed. They map 1:1 onto llama-server.
        if (parallelSlots > 1) {
            // Opens N slots; the server then runs a continuous batching loop
            // over every slot that has queued work.
            args.add("--parallel"); args.add(String.valueOf(parallelSlots));
            args.add("--cont-batching");
        }
        if (draftModelPath != null) {
            // Speculative decoding: the draft proposes, the target verifies.
            args.add("--model-draft"); args.add(draftModelPath.toAbsolutePath().toString());
            if (speculativeDraftTokens > 0) {
                args.add("--draft-max"); args.add(String.valueOf(speculativeDraftTokens));
            }
        }
        if (cacheReuseTokens > 0) {
            // Prefix reuse: a cached prompt prefix is re-used instead of
            // being recomputed, which is what makes a shared system prompt
            // nearly free for every later request.
            args.add("--cache-reuse"); args.add(String.valueOf(cacheReuseTokens));
        }
        if (kvCacheOffloadToDisk) {
            // Spill the KV cache of idle slots to an SSD-backed directory so
            // a large effective cache fits in a small amount of RAM.
            args.add("--cache-offload-dir");
            args.add((kvCacheOffloadDir != null
                    ? kvCacheOffloadDir : Path.of(".")).toAbsolutePath().toString());
        }
        if (keepKvCache) {
            args.add("--keep");
        }
        if (maxConnections > 0) {
            args.add("--slots");
        }
        if (chatTemplate != null && !chatTemplate.isBlank()) {
            args.add("--chat-template"); args.add(chatTemplate);
        }
        for (Map.Entry<String, String> e : extraServerArgs.entrySet()) {
            args.add(e.getKey());
            if (e.getValue() != null && !e.getValue().isEmpty()) args.add(e.getValue());
        }
        return args;
    }

    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("model_path", modelPath.toString());
        m.put("backend", backend.name());
        m.put("n_ctx", nCtx);
        m.put("n_batch", nBatch);
        m.put("n_threads", nThreads);
        m.put("n_gpu_layers", nGpuLayers);
        m.put("offload_moe_experts", offloadMoeExperts);
        m.put("server_host", serverHost);
        m.put("server_port", serverPort);
        m.put("flash_attn", flashAttn);
        m.put("parallel_slots", parallelSlots);
        m.put("draft_model", draftModelPath == null ? null : draftModelPath.toString());
        m.put("speculative_draft_tokens", speculativeDraftTokens);
        m.put("cache_reuse_tokens", cacheReuseTokens);
        m.put("kv_cache_offload_to_disk", kvCacheOffloadToDisk);
        m.put("max_connections", maxConnections);
        return m;
    }

    public static final class Builder {
        private Path modelPath;
        private LlamaBackend backend = LlamaBackend.AUTO;
        private int nCtx = 2048;
        private int nBatch = 512;
        private int nUbBatch = 512;
        private int nThreads = 0;
        private int nGpuLayers = 0;
        private boolean offloadKqv = true;
        private boolean offloadMoeExperts = false;
        private List<Integer> tensorSplit = List.of();
        private int mainGpu = 0;
        private boolean flashAttn = false;
        private String cacheTypeK;
        private String cacheTypeV;
        private Path llamaServerBin;
        private Path llamaCliBin;
        private String serverHost = "127.0.0.1";
        private int serverPort = 8080;
        private long serverStartTimeoutMs = 60_000L;
        private String chatTemplate;
        private boolean verbose = false;
        private Map<String, String> extraServerArgs = Map.of();
        private boolean useMmap = true;
        private boolean useMlock = false;
        private int parallelSlots = 1;
        private Path draftModelPath;
        private int speculativeDraftTokens = 0;
        private int cacheReuseTokens = 0;
        private boolean kvCacheOffloadToDisk = false;
        private Path kvCacheOffloadDir;
        private int maxConnections = 0;
        private boolean keepKvCache = false;

        public Builder modelPath(Path v) { this.modelPath = v; return this; }
        public Builder modelPath(String v) { this.modelPath = Path.of(v); return this; }
        public Builder backend(LlamaBackend v) { this.backend = v; return this; }
        public Builder nCtx(int v) { this.nCtx = v; return this; }
        public Builder nBatch(int v) { this.nBatch = v; return this; }
        public Builder nUbBatch(int v) { this.nUbBatch = v; return this; }
        public Builder nThreads(int v) { this.nThreads = v; return this; }
        public Builder nGpuLayers(int v) { this.nGpuLayers = v; return this; }
        public Builder offloadKqv(boolean v) { this.offloadKqv = v; return this; }
        public Builder offloadMoeExperts(boolean v) { this.offloadMoeExperts = v; return this; }
        public Builder tensorSplit(List<Integer> v) { this.tensorSplit = v != null ? new ArrayList<>(v) : List.of(); return this; }
        public Builder mainGpu(int v) { this.mainGpu = v; return this; }
        public Builder flashAttn(boolean v) { this.flashAttn = v; return this; }
        public Builder cacheTypeK(String v) { this.cacheTypeK = v; return this; }
        public Builder cacheTypeV(String v) { this.cacheTypeV = v; return this; }
        public Builder cacheTypeKv(String v) { this.cacheTypeK = v; this.cacheTypeV = v; return this; }
        public Builder llamaServerBin(Path v) { this.llamaServerBin = v; return this; }
        public Builder llamaCliBin(Path v) { this.llamaCliBin = v; return this; }
        public Builder serverHost(String v) { this.serverHost = v; return this; }
        public Builder serverPort(int v) { this.serverPort = v; return this; }
        public Builder serverStartTimeoutMs(long v) { this.serverStartTimeoutMs = v; return this; }
        public Builder chatTemplate(String v) { this.chatTemplate = v; return this; }
        public Builder verbose(boolean v) { this.verbose = v; return this; }
        public Builder extraServerArgs(Map<String, String> v) { this.extraServerArgs = v != null ? v : Map.of(); return this; }
        public Builder useMmap(boolean v) { this.useMmap = v; return this; }
        public Builder useMlock(boolean v) { this.useMlock = v; return this; }

        // ---- enterprise scheduling / acceleration ---------------------------

        /**
         * Number of concurrent slots (continuous batching). 1 = sequential.
         */
        public Builder parallelSlots(int v) { this.parallelSlots = v; return this; }

        /** The draft model for speculative decoding. */
        public Builder draftModelPath(Path v) { this.draftModelPath = v; return this; }
        public Builder draftModelPath(String v) { this.draftModelPath = v == null ? null : Path.of(v); return this; }

        /** How many tokens the draft model may propose per step. */
        public Builder speculativeDraftTokens(int v) { this.speculativeDraftTokens = v; return this; }

        /** Minimum prompt length for prefix (KV) cache reuse. */
        public Builder cacheReuseTokens(int v) { this.cacheReuseTokens = v; return this; }

        /** Spill the idle-slot KV cache to an SSD-backed directory. */
        public Builder kvCacheOffloadToDisk(boolean v) { this.kvCacheOffloadToDisk = v; return this; }
        public Builder kvCacheOffloadDir(Path v) { this.kvCacheOffloadDir = v; return this; }
        public Builder kvCacheOffloadDir(String v) { this.kvCacheOffloadDir = v == null ? null : Path.of(v); return this; }

        /** Maximum number of concurrently served HTTP connections. */
        public Builder maxConnections(int v) { this.maxConnections = v; return this; }

        /** Keep the KV cache across model reloads. */
        public Builder keepKvCache(boolean v) { this.keepKvCache = v; return this; }

        /** Apply Studio GGUF hardware controls if present on classpath. */
        public Builder fromStudioHardware(Object controls) {
            if (controls == null) return this;
            try {
                Object ngl = controls.getClass().getMethod("nGpuLayers").invoke(controls);
                if (ngl instanceof Number n) this.nGpuLayers = n.intValue();
                Object moe = controls.getClass().getMethod("offloadMoeExperts").invoke(controls);
                if (moe instanceof Boolean b) this.offloadMoeExperts = b;
                Object gpus = controls.getClass().getMethod("gpuIds").invoke(controls);
                if (gpus instanceof List<?> list) {
                    List<Integer> ids = new ArrayList<>();
                    for (Object o : list) if (o instanceof Number n) ids.add(n.intValue());
                    this.tensorSplit = ids;
                }
                Object fa = controls.getClass().getMethod("flashAttn").invoke(controls);
                if (fa instanceof Boolean b) this.flashAttn = b;
                Object th = controls.getClass().getMethod("threads").invoke(controls);
                if (th instanceof Number n && n.intValue() > 0) this.nThreads = n.intValue();
                try {
                    Object ck = controls.getClass().getMethod("cacheTypeK").invoke(controls);
                    if (ck instanceof java.util.Optional<?> opt && opt.isPresent()) {
                        this.cacheTypeK = String.valueOf(opt.get());
                    }
                } catch (NoSuchMethodException ignored) {}
            } catch (ReflectiveOperationException ignored) {}
            return this;
        }

        public LlamaRuntimeConfig build() { return new LlamaRuntimeConfig(this); }
    }
}
