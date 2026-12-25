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
package org.bytedeco.pytorch.distributed;
import org.bytedeco.pytorch.distributed.enums.StoreType;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.SizeTPointer;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.javacpp.chrono.Milliseconds;
import org.bytedeco.pytorch.ByteVector;
import org.bytedeco.pytorch.StringVector;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Rank-prefixed key/value store used for process-group rendezvous.
 *
 * <p>Supports {@link FileStore} (single-machine multi-process), {@link TCPStore}
 * (multi-machine), and {@link HashStore} (single-process in-memory — default when
 * {@code worldSize==1} so smoke tests never block on FileStore rendezvous).
 *
 * <p><b>Hang prevention:</b> FileStore paths are unique per process group
 * (UUID / {@code ACCELERATE_FILE_STORE} env / Options.fileStorePath). A fixed
 * shared path like {@code /tmp/pytorch_ddp_store_$USER} deadlocks when leftover
 * ranks or concurrent runs share the same file.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class DistributedStore implements AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private static final Set<DistributedStore> INSTANCES =
            ConcurrentHashMap.newKeySet();

    /** Optional override from MultiProcessLauncher ({@code ACCELERATE_FILE_STORE}). */
    public static final String ENV_FILE_STORE = "ACCELERATE_FILE_STORE";

    private final Options options;
    private final int rank;
    private final int worldSize;
    private final String prefix;
    private final StoreType selectedType;
    private final Store store;
    private final Path fileStorePath; // non-null only for FILE
    private final boolean ownsFileStorePath;
    /**
     * The <b>native</b> c10d {@link PrefixStore} wrapping {@link #store}.
     *
     * <p><b>Why this exists</b>: the Java-level {@link #prefix} only namespaces
     * the keys that Java code passes to {@link #set}/{@link #getString}. It does
     * <b>not</b> namespace the keys that the <b>backend</b> writes. Gloo's
     * rendezvous ({@code connectFullMesh}) writes its per-rank transport
     * addresses <b>directly into the native store</b> using raw keys. Two
     * process groups that share one physical store file therefore collide on
     * those keys: the second group reads the <b>stale</b> address of the first
     * group, tries to connect to a dead socket, and hangs forever in
     * {@code FileStore::wait}.</p>
     *
     * <p>Wrapping the native store in a {@link PrefixStore} — exactly what
     * PyTorch's {@code dist.new_group()} does — gives each group its own
     * key namespace, so multiple groups can safely share one store file.</p>
     */
    private final Store nativePrefixStore;

    public DistributedStore(Options options, int rank, int worldSize) {
        this.options = Objects.requireNonNull(options, "options");
        this.rank = rank;
        this.worldSize = worldSize;
        // Python parity: c10d::PrefixStore.
        //
        // The Java-level prefix is **group-scoped**, NOT rank-scoped. This is
        // essential: a rank-scoped prefix (e.g. "_rank_1_") makes every key
        // invisible to the other ranks, which breaks every cross-rank key
        // exchange built on top of the store —
        //
        //     dist.broadcast_object_list()   // root writes "_obj_bcast_0",
        //                                   // peers wait for the same key
        //     dist.all_gather_object()        // every rank publishes
        //                                   // "_obj_gather_<rank>" and waits
        //                                   // for the peers' keys
        //
        // With a rank-scoped prefix, rank 1 would wait forever for a key that
        // only rank 1 writes — the classic "distributed init hangs forever"
        // symptom.
        //
        // Per-rank isolation, where it is genuinely needed, is expressed by
        // putting the rank **in the key itself** (as above). Group-level
        // isolation lives in the native PrefixStore (see
        // {@link #getNativePrefixStore()}).
        String groupPrefix = options.getPrefix();
        if (groupPrefix == null || groupPrefix.isEmpty()) {
            // Fall back to the native namespace so that the Java-level key
            // space is group-scoped as well: two groups that share one
            // physical store must not collide on keys like "_obj_bcast_0".
            groupPrefix = options.getNamespace();
        }
        this.prefix = (groupPrefix == null || groupPrefix.isEmpty() ? "" : groupPrefix + "/");
        this.selectedType = resolveType(options, worldSize);
        Path fsp = null;
        boolean owns = false;
        if (selectedType == StoreType.TCP) {
            this.store = createTcpStore(options, worldSize, rank);
            this.fileStorePath = null;
            this.ownsFileStorePath = false;
        } else if (selectedType == StoreType.HASH) {
            this.store = new HashStore();
            this.fileStorePath = null;
            this.ownsFileStorePath = false;
        } else {
            AtomicReference<Boolean> ownsRef = new AtomicReference<>(false);
            fsp = resolveFileStorePath(options, ownsRef);
            owns = Boolean.TRUE.equals(ownsRef.get());
            this.store = new FileStore(fsp.toString(), worldSize);
            this.fileStorePath = fsp;
            this.ownsFileStorePath = owns;
        }

        // ── Native key namespace ──────────────────────────────────────
        // The backend writes its rendezvous keys straight into the native
        // store, bypassing the Java-level prefix. Wrap the native store in a
        // c10d::PrefixStore so that each process group owns a distinct key
        // namespace even when several groups share one physical store file.
        //
        // The namespace is derived from the caller-supplied group prefix (if
        // any) plus a per-group token. The per-group token MUST be identical
        // across all ranks of the same group (otherwise the ranks end up in
        // different namespaces and the rendezvous hangs), so it is derived
        // from the *shared* rendezvous parameters — never from a local UUID.
        String ns = options.getNamespace();
        if (ns == null || ns.isBlank()) {
            ns = options.getPrefix();
        }
        if (ns == null || ns.isBlank()) {
            ns = "pg_" + worldSize + "_" + options.getFileStorePathKey();
        }
        this.nativePrefixStore = new PrefixStore(ns + "/", this.store);

        INSTANCES.add(this);
        System.out.printf(
                "[DistributedStore] type=%s rank=%d worldSize=%d path=%s ns=%s%n",
                selectedType, rank, worldSize,
                fileStorePath != null ? fileStorePath : "(in-memory/tcp)", ns);
    }

    public static DistributedStore create(int rank, int worldSize) {
        return create(new Options(), rank, worldSize);
    }

    public static DistributedStore create(Options options, int rank, int worldSize) {
        return new DistributedStore(options, rank, worldSize);
    }

    /** Single-process smoke helper: always HashStore, never FileStore. */
    public static DistributedStore createSingleProcess() {
        return create(new Options().type(StoreType.HASH), 0, 1);
    }

    public void set(String key, String value) {
        store.set(prefix + key, value);
    }

    public void set(String key, byte[] value) {
        store.set(prefix + key, new ByteVector(value));
    }

    public String getString(String key) {
        try {
            ByteVector bv = store.get(prefix + key);
            if (bv == null || bv.empty()) {
                return null;
            }
            return new String(bv.get(), StandardCharsets.UTF_8);
        } catch (RuntimeException e) {
            return null;
        }
    }

    public byte[] getBytes(String key) {
        try {
            ByteVector bv = store.get(prefix + key);
            if (bv == null || bv.empty()) {
                return null;
            }
            return bv.get();
        } catch (RuntimeException e) {
            return null;
        }
    }

    public long add(String key, long value) {
        return store.add(prefix + key, value);
    }

    public int getInteger(String key) {
        return (int) store.add(prefix + key, 0L);
    }

    public void delete(String key) {
        store.deleteKey(prefix + key);
    }

    public boolean exists(String key) {
        return store.check(new StringVector(prefix + key));
    }

    public void waitFor(String key) {
        store._wait(new StringVector(prefix + key));
    }

    public void waitFor(String key, int timeoutMs) {
        store._wait(new StringVector(prefix + key), new Milliseconds(timeoutMs));
    }

    public Store getNativeStore() { return store; }
    /**
     * The <b>native</b> {@link PrefixStore} that namespaces this group's keys.
     *
     * <p>This is the store that must be handed to a collective backend: the
     * backend writes its rendezvous keys into it, and the prefix keeps them
     * from colliding with another group that shares the same physical
     * store.</p>
     */
    public Store getNativePrefixStore() { return nativePrefixStore; }
    public int getRank() { return rank; }
    public int getWorldSize() { return worldSize; }
    public StoreType getType() { return selectedType; }
    public Path getFileStorePath() { return fileStorePath; }
    /** The options this store was created with. */
    public Options getOptions() { return options; }
    /** The key-space prefix in effect (Python's {@code PrefixStore}). */
    public String getPrefix() { return prefix; }

    @Override
    public void close() {
        INSTANCES.remove(this);
        // Release the native prefix store (it holds a reference to the
        // underlying store; releasing it first avoids a dangling refcount).
        if (nativePrefixStore != null) {
            try {
                nativePrefixStore.close();
            } catch (Throwable ignored) {
            }
        }
        // Best-effort cleanup of unique FileStore directories we created.
        if (ownsFileStorePath && fileStorePath != null && rank == 0) {
            try {
                Files.deleteIfExists(fileStorePath);
                Path parent = fileStorePath.getParent();
                if (parent != null && parent.getFileName() != null
                        && parent.getFileName().toString().startsWith("pytorch_ddp_")) {
                    // only remove empty UUID dirs we own
                    try { Files.deleteIfExists(parent); } catch (Throwable ignored) {}
                }
            } catch (Throwable ignored) {}
        }
    }

    @Override
    public String toString() {
        return "DistributedStore{type=" + selectedType
                + ", rank=" + rank + ", worldSize=" + worldSize
                + (fileStorePath != null ? ", path=" + fileStorePath : "") + '}';
    }

    /**
     * AUTO policy:
     * <ul>
     *   <li>worldSize==1 → HASH (never block on FileStore rendezvous)</li>
     *   <li>non-local masterAddr → TCP</li>
     *   <li>else → FILE with unique path</li>
     * </ul>
     */
    private static StoreType resolveType(Options opts, int worldSize) {
        if (opts.getType() != StoreType.AUTO) {
            return opts.getType();
        }
        if (worldSize <= 1) {
            return StoreType.HASH;
        }
        String addr = opts.getMasterAddr();
        boolean multi = addr != null
                && !"127.0.0.1".equals(addr)
                && !"localhost".equalsIgnoreCase(addr);
        return multi ? StoreType.TCP : StoreType.FILE;
    }

    private static Path resolveFileStorePath(Options opts, AtomicReference<Boolean> ownsOut) {
        // 1) Explicit option
        if (opts.getFileStorePath() != null && !opts.getFileStorePath().isBlank()) {
            ownsOut.set(false);
            return asFileStoreFile(Path.of(opts.getFileStorePath()));
        }
        // 2) MultiProcessLauncher env (shared across children) — may be a directory
        String env = System.getenv(ENV_FILE_STORE);
        if (env == null || env.isBlank()) {
            env = System.getProperty("pytorch.filestore", "");
        }
        if (env != null && !env.isBlank()) {
            ownsOut.set(false);
            return asFileStoreFile(Path.of(env));
        }
        // 3) Unique path per process-group creation — prevents cross-run deadlock
        try {
            Path dir = Files.createTempDirectory("pytorch_ddp_");
            Path file = dir.resolve("store");
            ownsOut.set(true);
            return file;
        } catch (Exception e) {
            ownsOut.set(false);
            return Path.of("/tmp/pytorch_ddp_store_"
                    + System.getProperty("user.name", "user")
                    + "_" + UUID.randomUUID());
        }
    }

    /**
     * c10d {@link FileStore} requires a <em>file</em> path. MultiProcessLauncher
     * historically exports a directory via {@code ACCELERATE_FILE_STORE}; append
     * {@code /store} so all ranks share one file under that directory.
     *
     * <p><b>并发安全</b>：本方法可能被多个 rank 同时调用（它们看到的是同一个
     * 路径）。因此<b>绝不能</b>在共享路径上创建目录 —— 否则先到的 rank 会把
     * 文件路径变成目录，后续 rank 的 {@code FileStore} 构造就会抛
     * {@code Is a directory}。规则：
     * <ul>
     *   <li>路径已存在且是目录 → 取其下的 {@code store} 文件；</li>
     *   <li>路径不存在 → 当作<b>文件</b>处理（只创建父目录），多 rank 天然一致。</li>
     * </ul>
     * </p>
     */
    private static Path asFileStoreFile(Path path) {
        try {
            if (Files.isDirectory(path)) {
                return path.resolve("store");
            }
            if (!Files.exists(path)) {
                Path parent = path.getParent();
                if (parent != null) {
                    Files.createDirectories(parent);
                }
            }
        } catch (Exception ignored) {
            // fall through
        }
        return path;
    }

    private static Store createTcpStore(Options opts, int worldSize, int rank) {
        TCPStoreOptions tcpOpts = new TCPStoreOptions();
        tcpOpts.port((short) opts.getMasterPort());
        // Rank 0 is the TCPStore server for multi-process jobs.
        tcpOpts.isServer(rank == 0);
        SizeTPointer workers = tcpOpts.numWorkers();
        if (workers != null) {
            workers.put(Math.max(1, opts.getNumWorkers() > 0 ? opts.getNumWorkers() : worldSize));
        }
        tcpOpts.timeout(new Milliseconds(opts.getTimeoutMs()));
        return new TCPStore(opts.getMasterAddr(), tcpOpts);
    }

    /** Builder-style options for {@link DistributedStore}. */
    public static final class Options {
        private StoreType storeType = StoreType.AUTO;
        private int timeoutMs = 30_000; // tighter default — was 300s and masked hangs
        private String masterAddr = "127.0.0.1";
        private int masterPort = 29_500;
        private int numWorkers = 1;
        private String fileStorePath; // optional shared path for multi-proc
        /**
         * Group prefix (Python's {@code c10d::PrefixStore}).
         *
         * <p>Isolates the key space so that several subgroups can share one
         * underlying store without colliding on key names.</p>
         */
        private String prefix;

        /**
         * The <b>native</b> key namespace of this group.
         *
         * <p>Defaults to the group {@link #prefix}. Distinct process groups
         * that share one physical store file <b>must</b> be given distinct
         * namespaces, otherwise their Gloo rendezvous keys collide and the
         * second group hangs waiting for a peer address that will never
         * change.</p>
         *
         * <p>All ranks of the same group must compute the <b>same</b>
         * namespace.</p>
         */
        private String namespace;

        public Options type(StoreType t) { this.storeType = t; return this; }
        public Options timeout(int ms) { this.timeoutMs = ms; return this; }
        public Options masterAddr(String addr) { this.masterAddr = addr; return this; }
        public Options masterPort(int port) { this.masterPort = port; return this; }
        public Options numWorkers(int n) { this.numWorkers = n; return this; }
        public Options fileStorePath(String path) { this.fileStorePath = path; return this; }
        /** Group prefix isolating this store's key space (PrefixStore). */
        public Options prefix(String p) { this.prefix = p; return this; }
        /** The native key namespace of this group (defaults to {@link #prefix}). */
        public Options namespace(String ns) { this.namespace = ns; return this; }

        public StoreType getType() { return storeType; }
        public int getTimeoutMs() { return timeoutMs; }
        public String getMasterAddr() { return masterAddr; }
        public int getMasterPort() { return masterPort; }
        public int getNumWorkers() { return numWorkers; }
        public String getFileStorePath() { return fileStorePath; }
        public String getPrefix() { return prefix; }
        /** The native key namespace of this group (falls back to the prefix). */
        public String getNamespace() { return namespace; }

        /**
         * A stable, <b>cross-rank-identical</b> discriminator for the store's
         * key namespace.
         *
         * <p>It is derived from the <b>shared</b> rendezvous parameters only
         * (the store path, the master endpoint, the worker count) — never from
         * anything rank-local — so every rank of the same job computes the
         * same value and lands in the same namespace.</p>
         *
         * <p>Two groups that share one physical store file but differ in these
         * parameters get <b>different</b> namespaces, which is exactly what
         * keeps their Gloo rendezvous keys from colliding.</p>
         *
         * @return the namespace discriminator
         */
        public String getFileStorePathKey() {
            StringBuilder sb = new StringBuilder();
            String p = fileStorePath;
            if (p != null && !p.isBlank()) {
                sb.append(p.replace('/', '_').replace('\\', '_'));
            } else {
                sb.append("tcp").append('_').append(masterAddr).append('_').append(masterPort);
            }
            sb.append("_w").append(numWorkers);
            return sb.toString();
        }
    }
}
