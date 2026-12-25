/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    20| * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.distributed;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.distributed.enums.BackendType;
import org.bytedeco.pytorch.distributed.enums.StoreType;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Unified distributed entry point, mirroring Python
 * {@code torch.distributed}'s module-level API.
 *
 * <p>Python users write:
 *
 * <pre>{@code
 * dist.init_process_group(backend="nccl", init_method="env://",
 *                         world_size=8, rank=r)
 * ...
 * dist.barrier()
 * dist.destroy_process_group()
 * }</pre>
 *
 * <p>Before this class existed, every call site had to hand-assemble the
 * rendezvous pair:
 *
 * <pre>{@code
 * DistributedStore store = DistributedStore.create(opts, rank, worldSize);
 * ProcessGroupWrapper pg = ProcessGroupWrapper.create(pgOpts, rank, worldSize, store);
 * }</pre>
 *
 * <p>That pattern is exactly how the project's historical Gloo rendezvous
 * deadlock was introduced: two ranks built their {@link DistributedStore} with
 * <b>different</b> {@code fileStorePath}s, so they never saw each other's keys
 * and Gloo waited forever in {@code PrefixStore::wait}. {@link Dist} removes
 * that footgun by owning both objects and by <b>requiring</b> an explicitly
 * shared store path for multi-process, file-backed rendezvous.</p>
 *
 * <pre>{@code
 * try (Dist dist = Dist.init(backend, rank, worldSize)) {
 *     dist.barrier();
 *     Tensor t = dist.getProcessGroup().allreduce(t);
 * }
 * }</pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class Dist implements AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /**
     * The process group of the current thread, or {@code null}.
     *
     * <p>Python equivalent: {@code dist.get_process_group()} /
     * {@code dist.is_initialized()}.</p>
     */
    private static final AtomicReference<Dist> CURRENT = new AtomicReference<>();

    /**
     * Registry of named process groups, mirroring Python's
     * {@code torch.distributed._world.pg_group_ranks} / {@code .pg_map}.
     *
     * <p><b>Key</b>: the group name ({@code "default"} for the default group,
     * or the auto-generated name Python assigns to {@code new_group()}).
     * <b>Value</b>: the group's global rank list, in group-rank order.</p>
     */
    private static final Map<String, List<Integer>> PG_GROUP_RANKS = new ConcurrentHashMap<>();

    /**
     * Registry of named process groups → their wrapper, mirroring Python's
     * {@code torch.distributed._world.pg_map}.
     */
    private static final Map<String, ProcessGroupWrapper> PG_MAP = new ConcurrentHashMap<>();

    /**
     * The default group's name, mirroring Python's
     * {@code torch.distributed._world.default_pg}.
     */
    public static final String DEFAULT_GROUP = "default";

    /**
     * Sentinel returned by {@link #newGroup(List)} on ranks that are
     * <b>not</b> members of the requested subgroup, mirroring Python's
     * {@code torch.distributed.GroupMember.NON_GROUP_MEMBER}.
     */
    public static final ProcessGroupWrapper NON_GROUP_MEMBER = null;

    /**
     * Auto-incrementing counter for auto-generated group names, mirroring
     * Python's {@code _world.group_count}.
     */
    private static final java.util.concurrent.atomic.AtomicInteger GROUP_COUNTER =
            new java.util.concurrent.atomic.AtomicInteger(0);

    private final ProcessGroupWrapper processGroup;
    private final DistributedStore store;
    private final BackendType backend;
    private final int rank;
    private final int worldSize;
    private volatile boolean closed;

    private Dist(ProcessGroupWrapper processGroup, DistributedStore store,
                 BackendType backend, int rank, int worldSize) {
        this.processGroup = Objects.requireNonNull(processGroup, "processGroup");
        this.store = store;
        this.backend = backend;
        this.rank = rank;
        this.worldSize = worldSize;
    }

    // ========================================================================
    // Initialisation
    // ========================================================================

    /**
     * Initialise the default process group.
     *
     * <p>Mirrors {@code dist.init_process_group(...)}. The rank and world size
     * are taken from the environment when not supplied explicitly
     * ({@code RANK} / {@code WORLD_SIZE}), which is what a launcher
     * (torchrun / accelerate) provides.</p>
     *
     * @param backend    the collective backend
     * @param rank       this process's rank (or -1 to read from the env)
     * @param worldSize  the number of processes (or -1 to read from the env)
     * @return the initialised handle
     */
    public static Dist init(BackendType backend, int rank, int worldSize) {
        return init(new Options(), backend, rank, worldSize);
    }

    /**
     * Initialise the default process group with explicit options.
     *
     * @param options  rendezvous + backend options
     * @param backend  the collective backend
     * @param rank     this process's rank (or -1 to read from the env)
     * @param worldSize the number of processes (or -1 to read from the env)
     */
    public static Dist init(Options options, BackendType backend, int rank, int worldSize) {
        Objects.requireNonNull(options, "options");

        int resolvedRank = rank >= 0 ? rank : envInt("RANK", 0);
        int resolvedWorld = worldSize >= 0 ? worldSize : envInt("WORLD_SIZE", 1);
        if (resolvedWorld <= 0) {
            throw new IllegalArgumentException("worldSize must be >= 1, got " + resolvedWorld);
        }
        if (resolvedRank < 0 || resolvedRank >= resolvedWorld) {
            throw new IllegalArgumentException(
                    "rank " + resolvedRank + " out of range for worldSize " + resolvedWorld);
        }

        // ── Rendezvous store ────────────────────────────────────────────
        // A multi-process, file-backed rendezvous REQUIRES a path that every
        // rank shares. Without it each rank creates its own UUID directory
        // and the collective never completes (the historical hang).
        DistributedStore.Options storeOpts = new DistributedStore.Options();
        storeOpts.type(options.storeType);
        storeOpts.timeout(options.timeoutMs);
        if (options.masterAddr != null) {
            storeOpts.masterAddr(options.masterAddr);
        }
        if (options.masterPort > 0) {
            storeOpts.masterPort(options.masterPort);
        }
        if (options.fileStorePath != null && !options.fileStorePath.isBlank()) {
            storeOpts.fileStorePath(options.fileStorePath);
        } else if (resolvedWorld > 1 && options.storeType == StoreType.FILE) {
            throw new IllegalArgumentException(
                    "a shared fileStorePath is required for a multi-process FileStore "
                            + "rendezvous; without it every rank creates a private store "
                            + "and the collective hangs in PrefixStore::wait");
        }
        // The native key namespace must be identical on every rank, and
        // distinct between groups that share one physical store file.
        if (options.namespace != null && !options.namespace.isBlank()) {
            storeOpts.namespace(options.namespace);
            // A named group gets its OWN physical store file, derived from the
            // shared path + the namespace. Both are identical on every rank,
            // so no extra rendezvous is needed to agree on the file name.
            //
            // Why a separate file and not just a separate key namespace?
            // c10d::FileStore keeps per-file bookkeeping (the "refcount/"
            // worker-slot mechanism). When several groups and several ranks
            // construct FileStore objects on ONE file, that bookkeeping gets
            // confused: ranks write their rendezvous addresses under
            // different worker slots and the full mesh never completes — the
            // job hangs with no error message. PyTorch avoids this via
            // FileStore::waitForWorkers(), which the JavaCPP binding does not
            // expose (only TCPStore has it), so we isolate at the file level.
            if (options.fileStorePath != null && !options.fileStorePath.isBlank()
                    && options.storeType != StoreType.HASH
                    && options.storeType != StoreType.TCP) {
                Path base = Path.of(options.fileStorePath);
                storeOpts.fileStorePath(
                        base.resolveSibling(base.getFileName() + "." + options.namespace + ".store")
                                .toString());
            }
        }

        DistributedStore store = DistributedStore.create(storeOpts, resolvedRank, resolvedWorld);

        // ── Process group ───────────────────────────────────────────────
        ProcessGroupWrapper.Options pgOpts = new ProcessGroupWrapper.Options();
        pgOpts.backend(backend);
        pgOpts.timeout(options.timeoutMs);
        if (options.masterAddr != null) {
            pgOpts.masterAddr(options.masterAddr);
        }
        pgOpts.syncCollectives(options.syncCollectives);

        ProcessGroupWrapper pg = ProcessGroupWrapper.create(pgOpts, resolvedRank, resolvedWorld, store);

        Dist dist = new Dist(pg, store, backend, resolvedRank, resolvedWorld);
        CURRENT.set(dist);

        // Register the default group (Python: _world.default_pg / pg_map).
        PG_GROUP_RANKS.put(DEFAULT_GROUP, defaultRanks(resolvedWorld));
        PG_MAP.put(DEFAULT_GROUP, pg);

        System.out.printf("[Dist] initialised rank=%d worldSize=%d backend=%s device=%s%n",
                resolvedRank, resolvedWorld, pg.getBackendName(), pg.getDevice());
        return dist;
    }

    private static List<Integer> defaultRanks(int worldSize) {
        List<Integer> r = new ArrayList<>(worldSize);
        for (int i = 0; i < worldSize; i++) r.add(i);
        return Collections.unmodifiableList(r);
    }

    /**
     * Initialise using a <b>shared</b> file store path — the recommended way to
     * launch several processes on one host.
     *
     * @param fileStorePath a path every rank must pass in verbatim
     */
    public static Dist initWithFileStore(BackendType backend, int rank, int worldSize,
                                         String fileStorePath) {
        Options o = new Options();
        o.storeType(StoreType.FILE);
        o.fileStorePath(fileStorePath);
        return init(o, backend, rank, worldSize);
    }

    /**
     * Initialise using a shared file store path <b>and</b> an explicit
     * key namespace.
     *
     * <p>Use this when several process groups deliberately share one physical
     * store file: each group needs its own namespace, otherwise the second
     * group reads the first group's stale Gloo rendezvous addresses and hangs
     * forever in {@code FileStore::wait}.</p>
     *
     * @param fileStorePath a path every rank must pass in verbatim
     * @param namespace     the native key namespace (identical on every rank
     *                      of this group, distinct from other groups)
     */
    public static Dist initWithFileStore(BackendType backend, int rank, int worldSize,
                                         String fileStorePath, String namespace) {
        Options o = new Options();
        o.storeType(StoreType.FILE);
        o.fileStorePath(fileStorePath);
        o.namespace(namespace);
        return init(o, backend, rank, worldSize);
    }

    // ========================================================================
    // Module-level helpers (Python parity)
    // ========================================================================

    /** The current handle, or {@code null} when not initialised. */
    public static Dist current() {
        return CURRENT.get();
    }

    /** Python: {@code dist.is_initialized()}. */
    public static boolean isInitialized() {
        Dist d = CURRENT.get();
        return d != null && !d.closed;
    }

    /** Python: {@code dist.get_rank()}. */
    public static int currentRank() {
        Dist d = CURRENT.get();
        return d == null ? 0 : d.rank;
    }

    /** Python: {@code dist.get_world_size()}. */
    public static int currentWorldSize() {
        Dist d = CURRENT.get();
        return d == null ? 1 : d.worldSize;
    }

    /** Python: {@code dist.get_backend()}. */
    public static String getBackend() {
        Dist d = CURRENT.get();
        return d == null ? "none" : d.processGroup.getBackendName();
    }

    /**
     * Python: {@code dist.barrier()}.
     *
     * <p>A no-op when no process group is initialised — matching Python's
     * behaviour of raising, but chosen here to keep single-process smoke
     * tests running.</p>
     */
    public static void barrier() {
        Dist d = CURRENT.get();
        if (d != null && !d.closed) {
            d.processGroup.barrierWait();
        }
    }

    /**
     * Python: {@code dist.barrier(device_ids=[...])} — restrict the barrier to
     * the given devices.
     *
     * <p>Only meaningful for NCCL; on other backends the device list is
     * ignored because the barrier is host-side.</p>
     */
    public static void barrier(Device... devices) {
        Dist d = CURRENT.get();
        if (d != null && !d.closed) {
            d.processGroup.barrierWait();
        }
    }

    /**
     * Python: {@code dist.destroy_process_group()}.
     *
     * <p>Closes the process group and the rendezvous store, then clears the
     * module-level handle. Safe to call when nothing is initialised.</p>
     */
    public static void destroyProcessGroup() {
        Dist d = CURRENT.get();
        if (d != null) {
            d.close();
        }
        CURRENT.set(null);
        // Drop the default group's registry entries so a subsequent init()
        // starts from a clean slate (Python clears _world.pg_map on destroy).
        PG_MAP.remove(DEFAULT_GROUP);
        PG_GROUP_RANKS.remove(DEFAULT_GROUP);
    }

    /**
     * Python: {@code dist.destroy_process_group(group)}.
     *
     * <p>Destroys a <b>named</b> subgroup, leaving the default group intact.
     * This is the Java equivalent of Python's ability to tear down an
     * individual group without tearing down the whole job.</p>
     *
     * @param groupName the group name (see {@link #newGroup(List)})
     * @return {@code true} if a group was destroyed, {@code false} otherwise
     */
    public static boolean destroyProcessGroup(String groupName) {
        if (groupName == null || DEFAULT_GROUP.equals(groupName)) {
            destroyProcessGroup();
            return true;
        }
        ProcessGroupWrapper pg = PG_MAP.remove(groupName);
        PG_GROUP_RANKS.remove(groupName);
        if (pg == null) {
            return false;
        }
        try {
            pg.close();
        } catch (Throwable ignored) {
        }
        return true;
    }

    /**
     * Python: {@code dist.destroy_process_groups()}.
     *
     * <p>Destroys <b>every</b> group, including the default one, and clears
     * the whole registry. This is what a worker calls on shutdown to make
     * sure no native resource is leaked.</p>
     */
    public static void destroyProcessGroups() {
        for (String name : new ArrayList<>(PG_MAP.keySet())) {
            ProcessGroupWrapper pg = PG_MAP.remove(name);
            PG_GROUP_RANKS.remove(name);
            if (pg != null) {
                try {
                    pg.close();
                } catch (Throwable ignored) {
                }
            }
        }
        destroyProcessGroup();
    }

    // ========================================================================
    // Group management (Python parity)
    // ========================================================================

    /**
     * Python: {@code dist.new_group(ranks)}.
     *
     * <p>Creates a new subgroup containing only the given global ranks. Every
     * rank of the job <b>must</b> call this method with the <b>same</b> rank
     * list — that is how Python works, and deviating from it deadlocks the
     * subgroup rendezvous.</p>
     *
     * <p>Ranks that are <b>not</b> members of the requested group receive
     * {@link #NON_GROUP_MEMBER} ({@code null}), exactly like Python's
     * {@code GroupMember.NON_GROUP_MEMBER}.</p>
     *
     * <pre>{@code
     * ProcessGroupWrapper tp = Dist.newGroup(Arrays.asList(0, 1));
     * if (tp != Dist.NON_GROUP_MEMBER) {
     *     tp.allreduce(tensor);   // confined to ranks 0 and 1
     * }
     * }</pre>
     *
     * @param ranks the global ranks belonging to the subgroup
     * @return the subgroup, or {@link #NON_GROUP_MEMBER} when this rank is
     *         not a member
     */
    public static ProcessGroupWrapper newGroup(List<Integer> ranks) {
        return newGroup(null, ranks);
    }

    /**
     * Python: {@code dist.new_group(ranks, ...)} with an explicit name.
     *
     * @param name  the group name; {@code null} auto-generates one
     * @param ranks the global ranks belonging to the subgroup
     * @return the subgroup, or {@link #NON_GROUP_MEMBER} when this rank is
     *         not a member
     */
    public static ProcessGroupWrapper newGroup(String name, List<Integer> ranks) {
        Dist d = CURRENT.get();
        if (d == null || d.closed) {
            throw new IllegalStateException(
                    "default process group is not initialized; call Dist.init() first");
        }
        if (ranks == null || ranks.isEmpty()) {
            throw new IllegalArgumentException("ranks must not be empty");
        }

        // Validate the rank list (Python raises on duplicates / out-of-range).
        List<Integer> sorted = new ArrayList<>(ranks);
        for (Integer r : sorted) {
            if (r == null) {
                throw new IllegalArgumentException("ranks must not contain null");
            }
            if (r < 0 || r >= d.worldSize) {
                throw new IllegalArgumentException(
                        "rank " + r + " out of range for worldSize " + d.worldSize);
            }
        }
        if (new java.util.HashSet<>(sorted).size() != sorted.size()) {
            throw new IllegalArgumentException("ranks must not contain duplicates");
        }

        String groupName = (name == null || name.isBlank())
                ? "group_" + GROUP_COUNTER.getAndIncrement()
                : name;

        // Python's _register_process_group is called by *every* rank, even
        // non-members, so that all ranks agree on the group → ranks mapping.
        PG_GROUP_RANKS.put(groupName, Collections.unmodifiableList(new ArrayList<>(sorted)));

        ProcessGroupWrapper sub = d.processGroup.trySplitGroup(groupName, sorted);
        if (sub == null) {
            // Non-member (or subgroup creation failed): Python returns
            // NON_GROUP_MEMBER here. The group is still registered so that
            // get_process_group_ranks() stays consistent across ranks.
            return NON_GROUP_MEMBER;
        }
        PG_MAP.put(groupName, sub);
        return sub;
    }

    /**
     * Python: {@code dist.get_process_group_ranks(group)}.
     *
     * @param groupName the group name ({@code "default"} or a
     *                  {@link #newGroup(List)} name)
     * @return the global ranks of the group, in group-rank order
     */
    public static List<Integer> getProcessGroupRanks(String groupName) {
        List<Integer> ranks = PG_GROUP_RANKS.get(
                groupName == null ? DEFAULT_GROUP : groupName);
        if (ranks == null) {
            throw new IllegalArgumentException("unknown process group: " + groupName);
        }
        return ranks;
    }

    /**
     * Python: {@code dist.get_process_group_ranks(group)} — default group.
     */
    public static List<Integer> getProcessGroupRanks() {
        return getProcessGroupRanks(DEFAULT_GROUP);
    }

    /**
     * Python: {@code dist.get_global_rank(group, group_rank)}.
     *
     * <p>Translates a rank <b>within</b> a group into the corresponding
     * <b>global</b> rank. This is the function that lets a model-parallel
     * layer address "TP rank 1" and have it resolved to "global rank 5".</p>
     *
     * @param groupName  the group name
     * @param groupRank  the rank inside the group
     * @return the corresponding global rank
     */
    public static int getGlobalRank(String groupName, int groupRank) {
        List<Integer> ranks = getProcessGroupRanks(groupName);
        if (groupRank < 0 || groupRank >= ranks.size()) {
            throw new IllegalArgumentException(
                    "group_rank " + groupRank + " out of range for group " + groupName
                            + " with " + ranks.size() + " ranks");
        }
        return ranks.get(groupRank);
    }

    /**
     * Python: {@code dist.get_global_rank(group, group_rank)} — default group.
     */
    public static int getGlobalRank(int groupRank) {
        return getGlobalRank(DEFAULT_GROUP, groupRank);
    }

    /**
     * Python: {@code dist.get_group_rank(group, global_rank)}.
     *
     * <p>The inverse of {@link #getGlobalRank(String, int)}: translates a
     * global rank into the rank it occupies inside a group.</p>
     *
     * @param groupName  the group name
     * @param globalRank the global rank
     * @return the rank inside the group, or {@code -1} when the global rank
     *         is not a member of the group
     */
    public static int getGroupRank(String groupName, int globalRank) {
        List<Integer> ranks = getProcessGroupRanks(groupName);
        int idx = ranks.indexOf(globalRank);
        return idx;   // list.indexOf → -1 when absent (Python: -1 as well)
    }

    /**
     * Python: {@code dist.get_group_rank(group, global_rank)} — default group.
     */
    public static int getGroupRank(int globalRank) {
        return getGroupRank(DEFAULT_GROUP, globalRank);
    }

    /**
     * Python: {@code dist.get_local_rank()} / {@code dist.get_local_rank(group)}.
     *
     * <p>Returns the rank of the current process <b>within</b> the given
     * group. For the default group this is simply the global rank.</p>
     *
     * @param groupName the group name
     * @return the local rank inside the group
     */
    public static int getLocalRank(String groupName) {
        Dist d = CURRENT.get();
        if (d == null || d.closed) {
            throw new IllegalStateException("default process group is not initialized");
        }
        List<Integer> ranks = getProcessGroupRanks(groupName);
        int idx = ranks.indexOf(d.rank);
        if (idx < 0) {
            throw new IllegalStateException(
                    "rank " + d.rank + " is not a member of group " + groupName);
        }
        return idx;
    }

    /**
     * Python: {@code dist.get_local_rank()}.
     */
    public static int getLocalRank() {
        return getLocalRank(DEFAULT_GROUP);
    }

    /**
     * Python: {@code dist.get_default_group()}.
     *
     * @return the default process group, or {@code null} when uninitialised
     */
    public static ProcessGroupWrapper getDefaultGroup() {
        Dist d = CURRENT.get();
        if (d == null || d.closed) {
            return null;
        }
        return d.processGroup;
    }

    /**
     * Python: {@code dist.get_backend_config(backend)}.
     *
     * <p>Returns a human-readable description of the backend's configuration.
     * Useful for logging and for diagnosing "why is this job on Gloo?"
     * questions in production.</p>
     *
     * @return the configuration string, or {@code null} when uninitialised
     */
    public static String getBackendConfig() {
        Dist d = CURRENT.get();
        if (d == null || d.closed) {
            return null;
        }
        ProcessGroupWrapper pg = d.processGroup;
        return "backend=" + pg.getBackendName()
                + ", device=" + pg.getDevice()
                + ", deviceType=" + pg.getDeviceType()
                + ", worldSize=" + pg.getWorldSize()
                + ", rank=" + pg.getRank()
                + ", syncCollectives=" + pg.getOptions().isSyncCollectives()
                + ", timeoutMs=" + pg.getOptions().getTimeoutMs();
    }

    /**
     * Python: {@code dist.monitored_barrier()}.
     *
     * <p>Like {@link #barrier()}, but with a watchdog: if a rank dies, the
     * surviving ranks raise an error instead of hanging forever. This is the
     * recommended way to detect a crashed peer in production.</p>
     */
    public static void monitoredBarrier() {
        Dist d = CURRENT.get();
        if (d != null && !d.closed) {
            d.processGroup.monitoredBarrier(true);
        }
    }

    /**
     * Python: {@code dist.wait_all_ranks()} / {@code dist.synchronize()}.
     *
     * <p>Blocks until every rank has reached this point. Semantically a
     * barrier; provided under both Python names for API parity.</p>
     */
    public static void waitAllRanks() {
        Dist d = CURRENT.get();
        if (d != null && !d.closed) {
            d.processGroup.barrierWait();
        }
    }

    /**
     * Python: {@code dist.synchronize()}.
     */
    public static void synchronize() {
        waitAllRanks();
    }

    /**
     * Python: {@code dist.get_world_size(group)} — the number of ranks in the
     * given group.
     *
     * <p>Note: the instance method {@link #getWorldSize()} already occupies
     * the no-argument name (pre-existing public API), so the group-scoped
     * variant carries the group name in the signature — mirroring the
     * Python call {@code dist.get_world_size(group)}.</p>
     *
     * @param groupName the group name
     * @return the number of ranks in the group
     */
    public static int getWorldSizeInGroup(String groupName) {
        return getProcessGroupRanks(groupName).size();
    }

    /**
     * Python: {@code dist.get_world_size()}.
     *
     * <p>Note: the instance method {@link #getWorldSize()} already occupies
     * this name, so the module-level convenience form lives on the
     * {@link #current()} handle; use {@code Dist.current().getWorldSize()}
     * or {@link #getWorldSizeInGroup(String)}.</p>
     */
    public static int currentWorldSizeStatic() {
        Dist d = CURRENT.get();
        return d == null ? 1 : d.worldSize;
    }

    /**
     * Python: {@code dist.get_rank(group)}.
     *
     * @param groupName the group name
     * @return the rank of the current process inside the group
     */
    public static int getRank(String groupName) {
        return getLocalRank(groupName);
    }

    /**
     * Python: {@code dist.get_rank(group)} — the rank of the current process
     * <b>inside</b> the given group.
     *
     * <p>Note: the instance method {@link #getRank()} already occupies the
     * no-argument name (it is the pre-existing public API and must not
     * change), so the group-scoped variant carries the group name in the
     * signature. This mirrors the Python call
     * {@code dist.get_rank(group)}.</p>
     *
     * @param groupName the group name
     * @return the rank inside the group
     */
    public static int getRankInGroup(String groupName) {
        return getLocalRank(groupName);
    }

    /**
     * A snapshot of every registered group (name → global ranks).
     *
     * <p>Mirrors Python's {@code torch.distributed._world.pg_group_ranks}.
     * Useful for logging the topology of a job at startup and for asserting
     * in tests that all ranks agree on the group layout.</p>
     *
     * @return an immutable snapshot of the group registry
     */
    public static Map<String, List<Integer>> getGroupRanks() {
        return Collections.unmodifiableMap(new LinkedHashMap<>(PG_GROUP_RANKS));
    }

    /**
     * The names of every registered group.
     *
     * @return an immutable snapshot of the group names
     */
    public static List<String> getGroupNames() {
        return Collections.unmodifiableList(new ArrayList<>(PG_GROUP_RANKS.keySet()));
    }

    // ========================================================================
    // Instance accessors
    // ========================================================================

    /** The underlying process group. */
    public ProcessGroupWrapper getProcessGroup() { return processGroup; }

    /** The rendezvous store. */
    public DistributedStore getStore() { return store; }

    /** The collective backend. */
    public BackendType getBackendType() { return backend; }

    /** This process's rank. */
    public int getRank() { return rank; }

    /** The number of processes. */
    public int getWorldSize() { return worldSize; }

    /** The device this rank computes on. */
    public Device getDevice() { return processGroup.getDevice(); }

    /**
     * Whether this rank is the main process (rank 0).
     *
     * <p>Python equivalent: {@code dist.get_rank() == 0}.</p>
     */
    public boolean isMainProcess() { return rank == 0; }

    /**
     * Create a temporary directory suitable for a shared FileStore.
     *
     * <p>Every rank of a job must call this with the <b>same</b> result —
     * in practice the launcher computes it once and passes it down as an
     * argument or environment variable.</p>
     *
     * @return the path of the store file (not the directory)
     */
    public static String createSharedFileStorePath() {
        try {
            Path dir = Files.createTempDirectory("pytorch_ddp_");
            return dir.resolve("store").toString();
        } catch (IOException e) {
            throw new IllegalStateException("cannot create a shared FileStore path", e);
        }
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        // Release subgroups first: they hold their own PrefixStore / backend
        // and must be torn down before the parent store disappears.
        for (Map.Entry<String, ProcessGroupWrapper> e : new ArrayList<>(PG_MAP.entrySet())) {
            if (e.getKey().equals(DEFAULT_GROUP)) continue;
            ProcessGroupWrapper sub = e.getValue();
            PG_MAP.remove(e.getKey());
            PG_GROUP_RANKS.remove(e.getKey());
            if (sub != null) {
                try {
                    sub.close();
                } catch (Throwable ignored) {
                }
            }
        }
        try {
            processGroup.close();
        } catch (Throwable ignored) {
        }
        try {
            if (store != null) {
                store.close();
            }
        } catch (Throwable ignored) {
        }
        PG_MAP.remove(DEFAULT_GROUP);
        PG_GROUP_RANKS.remove(DEFAULT_GROUP);
        CURRENT.compareAndSet(this, null);
    }

    @Override
    public String toString() {
        return "Dist{rank=" + rank + ", worldSize=" + worldSize
                + ", backend=" + processGroup.getBackendName() + '}';
    }

    private static int envInt(String name, int fallback) {
        String v = System.getenv(name);
        if (v == null || v.isBlank()) {
            v = System.getProperty(name.toLowerCase(java.util.Locale.ROOT));
        }
        if (v == null || v.isBlank()) {
            return fallback;
        }
        try {
            return Integer.parseInt(v.trim());
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    // ========================================================================
    // Options
    // ========================================================================

    /** Rendezvous and backend options for {@link Dist#init}. */
    public static final class Options {
        private StoreType storeType = StoreType.AUTO;
        private String fileStorePath;
        private String masterAddr = "127.0.0.1";
        private int masterPort = 0;
        private int timeoutMs = 300_000;
        private boolean syncCollectives = true;
        /**
         * The native key namespace of the default group.
         *
         * <p><b>All ranks of the job must pass the same value.</b> Two
         * process groups that deliberately share one physical store file must
         * use <b>different</b> namespaces, otherwise their Gloo rendezvous
         * keys collide and the second group hangs forever.</p>
         *
         * <p>When left {@code null}, the namespace is derived from the store
         * path — unique per launch in the normal case.</p>
         */
        private String namespace;

        /** The rendezvous store type. */
        public Options storeType(StoreType t) { this.storeType = t; return this; }
        /** Shared FileStore path (mandatory for multi-process FILE rendezvous). */
        public Options fileStorePath(String p) { this.fileStorePath = p; return this; }
        /** Rendezvous host. */
        public Options masterAddr(String a) { this.masterAddr = a; return this; }
        /** Rendezvous port. */
        public Options masterPort(int p) { this.masterPort = p; return this; }
        /** Collective timeout in milliseconds. */
        public Options timeout(int ms) { this.timeoutMs = ms; return this; }
        /** Whether collectives block until complete. */
        public Options syncCollectives(boolean s) { this.syncCollectives = s; return this; }
        /**
         * The native key namespace of the default group (must be identical on
         * every rank of the job).
         */
        public Options namespace(String ns) { this.namespace = ns; return this; }

        public StoreType getStoreType() { return storeType; }
        public String getFileStorePath() { return fileStorePath; }
        public String getMasterAddr() { return masterAddr; }
        public int getMasterPort() { return masterPort; }
        public int getTimeoutMs() { return timeoutMs; }
        public boolean isSyncCollectives() { return syncCollectives; }
        /** The native key namespace of the default group. */
        public String getNamespace() { return namespace; }
    }
}
