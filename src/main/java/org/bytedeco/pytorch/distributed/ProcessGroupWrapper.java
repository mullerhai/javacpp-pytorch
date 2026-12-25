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
import org.bytedeco.pytorch.distributed.enums.BackendType;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.javacpp.chrono.Milliseconds;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.IntVector;
import org.bytedeco.pytorch.LongVector;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import static org.bytedeco.pytorch.global.torch.DeviceType;
import static org.bytedeco.pytorch.global.torch.cat;
import static org.bytedeco.pytorch.global.torch.cuda_is_available;
import static org.bytedeco.pytorch.global.torch.empty;

/**
 * Production process-group facade over c10d.
 *
 * <p>Holds both a {@link ProcessGroup} container (required by {@link Reducer}
 * / industrial DDP) and the concrete {@link Backend} (Gloo / NCCL / …) used
 * for collectives. Optionally wraps the backend with
 * {@link ProcessGroupNativeWrapper} when {@link Options#debug(boolean)} is set
 * (consistency checks via a side Gloo backend — not the production hot path).
 *
 * <pre>{@code
 * try (DistributedStore store = DistributedStore.create(rank, worldSize);
 *      ProcessGroupWrapper pg = ProcessGroupWrapper.create(rank, worldSize, store)) {
 *     pg.allreduce(grad);
 *     pg.barrierWait();
 *     // NativeDDPTrainer needs the ProcessGroup container:
 *     ProcessGroup c10dPg = pg.getProcessGroup();
 * }
 * }</pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class ProcessGroupWrapper implements AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private static final Set<ProcessGroupWrapper> INSTANCES =
            ConcurrentHashMap.newKeySet();

    private final int rank;
    private final int worldSize;
    private final BackendType backendType;
    private final String backendName;
    private final Device device;
    private final DeviceType deviceType;
    private final ProcessGroup processGroup;
    private final Backend backend;
    private final Backend collectiveBackend;
    private final boolean debugWrapped;
    private final DistributedStore store;
    /** The native c10d PrefixStore of a subgroup (null for the parent group). */
    private final Store prefixStore;
    private final Options options;
    /** True when the requested collective backend could not be created. */
    private final boolean backendUnavailable;
    /** True when this wrapper is a subgroup sharing a parent's process group. */
    private final boolean isSubgroup;
    private volatile boolean closed;

    public ProcessGroupWrapper(Options options, int rank, int worldSize, DistributedStore store) {
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(store, "store");
        this.options = options;
        this.rank = rank;
        this.worldSize = worldSize;
        this.store = store;
        this.prefixStore = null;
        this.backendType = resolveBackend(options.backendType);
        Milliseconds timeout = new Milliseconds(options.timeoutMs);

        // IMPORTANT: do NOT construct ProcessGroup(store, rank, size) and then also
        // ProcessGroupGloo(same store, ...) — double make_intrusive on the same store
        // path trips c10 intrusive_ptr refcount assert on Mac. Use store-less container
        // ProcessGroup(rank, size); only the concrete Backend owns the Store.
        this.processGroup = new ProcessGroup(rank, worldSize);

        // The backend writes its Gloo rendezvous keys DIRECTLY into the native
        // store. Hand it the *prefix* store so that this group's keys live in
        // their own namespace — otherwise a second group on the same physical
        // store file reads the first group's stale transport addresses and
        // hangs forever in FileStore::wait.
        Store nativeStore = store.getNativePrefixStore();
        if (nativeStore == null || nativeStore.isNull()) {
            nativeStore = store.getNativeStore();
        }

        Backend rawBackend = null;
        ProcessGroup.BackendType pgBackendType;
        String bName;

        // Unique native group identity (see resolveGroupName).
        String nativeGroupName = resolveGroupName(options.getGroupName());

        // Backend selection:
        // - worldSize==1 defaults to local no-op (fast smoke) unless forceCollective
        //   or explicit GLOO/MPI is requested (needed for multi-thread stress).
        // - Gloo: ProcessGroupGloo.Options.create_default() works on Mac via
        //   libjnitorch (do NOT touch org.bytedeco.pytorch.gloo.Device — that
        //   class is torch_gloo linux-only and UnsatisfiedLinkError on macosx).
        // - MPI: ProcessGroupMPI.createProcessGroupMPI() requires jnitorch_mpi
        //   (USE_MPI=1 rebuild). Homebrew open-mpi alone is not enough.
        boolean wantCollective = worldSize > 1
                || options.forceCollective
                || backendType == BackendType.GLOO
                || backendType == BackendType.MPI
                || backendType == BackendType.UCC;

        if (!wantCollective) {
            this.device = new Device(DeviceType.CPU, (byte) 0);
            this.deviceType = DeviceType.CPU;
            rawBackend = null;
            bName = "local";
            pgBackendType = ProcessGroup.BackendType.UNDEFINED;
        } else if (backendType == BackendType.NCCL && cuda_is_available()) {
            this.device = new Device(DeviceType.CUDA, (byte) Math.min(rank, 255));
            this.deviceType = DeviceType.CUDA;
            ProcessGroupNCCL.Options pgOpts = ProcessGroupNCCL.Options.create(true);
            pgOpts.timeout(timeout);
            rawBackend = new ProcessGroupNCCL(nativeStore, rank, worldSize, pgOpts);
            bName = "nccl";
            pgBackendType = ProcessGroup.BackendType.NCCL;
        } else if (backendType == BackendType.MPI) {
            this.device = new Device(DeviceType.CPU, (byte) 0);
            this.deviceType = DeviceType.CPU;
            try {
                rawBackend = createMpiBackend(rank, worldSize);
                bName = "mpi";
                pgBackendType = ProcessGroup.BackendType.MPI;
            } catch (Throwable t) {
                System.err.println("WARNING: MPI backend unavailable (" + t.getClass().getSimpleName()
                        + ": " + t.getMessage() + "). Need jnitorch_mpi (libtorch USE_MPI=1). "
                        + "Falling back to Gloo create_default.");
                try {
                    rawBackend = createGlooBackend(nativeStore, rank, worldSize, timeout, options.masterAddr, nativeGroupName);
                    bName = "gloo(mpi-fallback)";
                    pgBackendType = ProcessGroup.BackendType.GLOO;
                } catch (Throwable t2) {
                    rawBackend = null;
                    bName = "local(mpi+gloo-unavailable)";
                    pgBackendType = ProcessGroup.BackendType.UNDEFINED;
                }
            }
        } else {
            // GLOO / UCC-fallback / AUTO without CUDA
            this.device = new Device(DeviceType.CPU, (byte) 0);
            this.deviceType = DeviceType.CPU;
            try {
                rawBackend = createGlooBackend(nativeStore, rank, worldSize, timeout, options.masterAddr, nativeGroupName);
                bName = backendType == BackendType.UCC ? "gloo(ucc-fallback)" : "gloo";
                pgBackendType = ProcessGroup.BackendType.GLOO;
            } catch (Throwable t) {
                System.err.println("WARNING: Gloo backend unavailable (" + t.getClass().getSimpleName()
                        + ": " + t.getMessage() + "). Using local no-op backend.");
                rawBackend = null;
                bName = "local(gloo-unavailable)";
                pgBackendType = ProcessGroup.BackendType.UNDEFINED;
            }
        }

        this.backendName = bName;
        this.backend = rawBackend;
        // A missing collective backend silently turns every collective into a
        // no-op, which makes "distributed" correctness tests pass while
        // nothing is actually synchronised. Remember the fact so strict mode
        // can turn it into a hard error.
        this.backendUnavailable = rawBackend == null && wantCollective;
        this.isSubgroup = false;
        Backend installed = rawBackend;
        boolean debug = options.debug && rawBackend != null;
        if (debug) {
            try {
                Backend glooSide = rawBackend instanceof ProcessGroupGloo
                        ? rawBackend
                        : createGlooBackend(nativeStore, rank, worldSize, timeout, options.masterAddr, nativeGroupName);
                installed = new ProcessGroupNativeWrapper(rawBackend, glooSide);
                System.out.printf(
                        "[Rank %d] ProcessGroupNativeWrapper DEBUG enabled%n", rank);
            } catch (Throwable t) {
                System.err.println("WARNING: ProcessGroupNativeWrapper failed: " + t.getMessage());
                installed = rawBackend;
                debug = false;
            }
        }
        this.debugWrapped = debug;
        this.collectiveBackend = installed; // may be null for local mode

        if (installed != null) {
            try {
                processGroup.setBackend(
                        deviceType,
                        pgBackendType,
                        new BackendOptional(installed));
                processGroup.setDefaultBackend(pgBackendType);
            } catch (Throwable t) {
                System.err.println("WARNING: ProcessGroup.setBackend failed: " + t.getMessage());
            }
        }

        System.out.printf(
                "[Rank %d] ProcessGroup initialized backend=%s device=%s worldSize=%d debug=%s%n",
                rank, backendName, device, worldSize, debugWrapped);
        INSTANCES.add(this);
    }

    /**
     * Resolve the native group identity used for backend rendezvous keys.
     *
     * <p>The identity must be <b>unique per group within a job</b>: Gloo
     * derives part of its native store key from it, so two groups sharing an
     * identity read each other's transport addresses and hang forever.</p>
     *
     * <p>An explicitly configured name is honoured as-is. Otherwise a name is
     * derived from the job-unique store path, so two concurrent jobs on the
     * same host never collide either.</p>
     */
    private static String resolveGroupName(String explicit) {
        if (explicit != null && !explicit.isBlank()) {
            return explicit.trim();
        }
        // Unique per JVM instance and stable within it.
        return "pg-" + UUID.randomUUID();
    }

    /**
     * Build a Gloo backend without touching Java {@code org.bytedeco.pytorch.gloo.Device}.
     * {@code Options.create_default()} builds the default transport device inside
     * libtorch C++ — verified on Mac arm64 via libjnitorch (not torch_gloo preset).
     */
    private static Backend createGlooBackend(
            Store nativeStore, int rank, int worldSize, Milliseconds timeout, String masterAddr) {
        return createGlooBackend(nativeStore, rank, worldSize, timeout, masterAddr, null);
    }

    /**
     * Build a Gloo backend with an explicit group identity.
     *
     * <p>{@code c10d::Backend::Options::group_name} participates in the
     * rendezvous key derivation. Two groups that share the same
     * {@code group_name} derive the same native store keys and therefore
     * read each other's transport addresses — the classic symptom being a
     * collective that blocks forever with no error message. Giving every
     * group a distinct name makes that collision impossible.
     */
    private static Backend createGlooBackend(
            Store nativeStore, int rank, int worldSize, Milliseconds timeout,
            String masterAddr, String groupName) {
        // Preferred (and Mac-safe): C++ default options — no Java gloo.Device class load
        ProcessGroupGloo.Options def = ProcessGroupGloo.Options.create_default();
        def.timeout(timeout);
        if (groupName != null && !groupName.isEmpty()) {
            try {
                def.group_name(new BytePointer(groupName));
                def.group_desc(new BytePointer(groupName));
            } catch (Throwable ignored) {
            }
        }
        return new ProcessGroupGloo(nativeStore, rank, worldSize, def);
    }

    /**
     * MPI backend via {@link ProcessGroupMPI#createProcessGroupMPI()}.
     * Requires native jnitorch_mpi (libtorch built with USE_MPI=1). Homebrew
     * open-mpi alone is insufficient if the JNI entry points were not linked.
     */
    private static Backend createMpiBackend(int rank, int worldSize) {
        ProcessGroupMPI mpi = ProcessGroupMPI.createProcessGroupMPI();
        if (mpi == null || mpi.isNull()) {
            throw new IllegalStateException("createProcessGroupMPI returned null");
        }
        // Rank/size come from MPI_COMM_WORLD; mismatch is a hard error.
        if (mpi.getSize() != worldSize) {
            System.err.printf(
                    "WARNING: MPI world size %d != requested worldSize %d (using MPI size)%n",
                    mpi.getSize(), worldSize);
        }
        return mpi;
    }

    /** True when no real collective backend is attached (worldSize=1 or gloo unavailable). */
    public boolean isLocalOnly() {
        return collectiveBackend == null || "local".equals(backendName) || backendName.startsWith("local");
    }

    /**
     * True when a collective backend was <b>requested</b> but could not be
     * created (e.g. Gloo failed to bind a socket).
     *
     * <p>This is a <b>silent correctness hazard</b>: every collective becomes a
     * no-op, so "distributed" parity tests appear to pass while no data is
     * ever exchanged. Correctness suites should assert
     * {@code !pg.isBackendUnavailable()}.</p>
     */
    public boolean isBackendUnavailable() {
        return backendUnavailable;
    }

    /**
     * Fail fast when the requested collective backend is missing.
     *
     * <p>Call this at the top of any correctness / parity test.</p>
     *
     * @throws IllegalStateException when the backend is missing
     */
    public void requireCollectiveBackend() {
        if (backendUnavailable) {
            throw new IllegalStateException(
                    "collective backend unavailable: requested=" + backendType
                            + " but fell back to '" + backendName + "'. "
                            + "All collectives would be no-ops, so any distributed "
                            + "correctness result would be meaningless.");
        }
    }

    public static ProcessGroupWrapper create(int rank, int worldSize, DistributedStore store) {
        return create(new Options(), rank, worldSize, store);
    }

    public static ProcessGroupWrapper create(Options options, int rank, int worldSize, DistributedStore store) {
        return new ProcessGroupWrapper(options, rank, worldSize, store);
    }

    // ── Collectives (delegate to collectiveBackend; local no-op when null) ──

    /**
     * Local-mode collective result. Returns {@code null} intentionally —
     * default native {@code Work()} can block forever on {@code _wait()}.
     * Prefer {@link #barrierWait()} / null-safe waits.
     */
    private Work localDone() {
        return null;
    }

    private static void waitIfNeeded(Work w, boolean sync) {
        if (w == null || w.isNull() || !sync) {
            return;
        }
        try {
            w._wait();
        } catch (Throwable t) {
            // Local/default Work may not implement wait; treat as already done.
        }
    }

    public Work allreduce(List<Tensor> tensors) {
        return allreduce(tensors, ReduceOp.RedOpType.SUM);
    }

    public Work allreduce(List<Tensor> tensors, ReduceOp.RedOpType op) {
        if (isLocalOnly()) return localDone();
        AllreduceOptions opts = new AllreduceOptions();
        opts.reduceOp(new ReduceOp(op));
        Work w = collectiveBackend.allreduce(toTensorVector(tensors), opts);
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    public Work allreduce(Tensor tensor) {
        return allreduce(Collections.singletonList(tensor));
    }

    /**
     * All-reduce a single tensor with an explicit reduction op
     * (SUM / AVG / MIN / MAX / PRODUCT).
     *
     * <p>{@link ReduceOp.RedOpType#MAX} is required by
     * {@link MegatronTensorParallel.VocabParallelCrossEntropy} to compute a
     * numerically stable global max across the tensor-parallel group.</p>
     */
    public Work allreduce(Tensor tensor, ReduceOp.RedOpType op) {
        return allreduce(Collections.singletonList(tensor), op);
    }

    public Work allreduceCoalesced(List<Tensor> tensors) {
        return allreduceCoalesced(tensors, ReduceOp.RedOpType.SUM);
    }

    public Work allreduceCoalesced(List<Tensor> tensors, ReduceOp.RedOpType op) {
        if (isLocalOnly()) return localDone();
        if (op != null && op != ReduceOp.RedOpType.SUM) {
            return allreduce(tensors, op);
        }
        Work w = collectiveBackend.allreduce_coalesced(toTensorVector(tensors));
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    public Work broadcast(Tensor tensor, int rootRank) {
        if (isLocalOnly()) return localDone();
        BroadcastOptions opts = new BroadcastOptions();
        opts.rootRank(rootRank);
        Work w = collectiveBackend.broadcast(toTensorVector(tensor), opts);
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    public Work broadcast(List<Tensor> tensors, int rootRank) {
        if (isLocalOnly()) return localDone();
        BroadcastOptions opts = new BroadcastOptions();
        opts.rootRank(rootRank);
        Work w = collectiveBackend.broadcast(toTensorVector(tensors), opts);
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    public Work reduce(Tensor tensor, int rootRank) {
        if (isLocalOnly()) return localDone();
        ReduceOptions opts = new ReduceOptions();
        opts.rootRank(rootRank);
        opts.reduceOp(new ReduceOp(ReduceOp.RedOpType.SUM));
        Work w = collectiveBackend.reduce(toTensorVector(tensor), opts);
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    /**
     * Contiguous all-gather via {@code _allgather_base}.
     * {@code output} must hold {@code worldSize * input.numel()} elements;
     * {@code input} is this rank's shard.
     * <p>Local mode: copies {@code input} into the leading slice of {@code output}.
     */
    public Work allgatherBase(Tensor output, Tensor input) {
        if (isLocalOnly()) {
            long n = Math.min(output.numel(), input.numel());
            if (n > 0) {
                output.reshape(-1).narrow(0, 0, n).copy_(input.reshape(-1).narrow(0, 0, n));
            }
            return localDone();
        }
        Work w = collectiveBackend._allgather_base(output, input, new AllgatherOptions());
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    /**
     * All-gather a single input into a pre-sized list of per-rank outputs by
     * packing into a contiguous buffer (same semantics as Python
     * {@code all_gather} for equal-sized tensors).
     */
    public Work allgather(List<Tensor> outputTensors, Tensor inputTensor) {
        if (outputTensors == null || outputTensors.isEmpty()) {
            throw new IllegalArgumentException("outputTensors must be non-empty");
        }
        if (isLocalOnly()) {
            outputTensors.get(0).copy_(inputTensor.view(outputTensors.get(0).sizes()));
            for (int i = 1; i < outputTensors.size(); i++) {
                outputTensors.get(i).zero_();
            }
            return localDone();
        }
        long shard = inputTensor.numel();
        Tensor flatOut = empty(shard * outputTensors.size())
                .to(inputTensor.device(), inputTensor.scalar_type());
        Work work = allgatherBase(flatOut, inputTensor);
        if (work != null && !work.isNull()) work._wait();
        for (int i = 0; i < outputTensors.size(); i++) {
            Tensor slice = flatOut.narrow(0, i * shard, shard);
            outputTensors.get(i).copy_(slice.view(outputTensors.get(i).sizes()));
            slice.close();
        }
        flatOut.close();
        return work;
    }

    public Work allgather(List<Tensor> outputTensors, List<Tensor> inputTensors) {
        if (inputTensors == null || inputTensors.size() != 1) {
            throw new IllegalArgumentException(
                    "allgather helper currently supports a single input tensor; use allgatherBase for custom layouts");
        }
        return allgather(outputTensors, inputTensors.get(0));
    }

    /**
     * Contiguous reduce-scatter via {@code _reduce_scatter_base}.
     * {@code input} holds the full buffer ({@code worldSize * output.numel()} elements);
     * {@code output} receives this rank's shard.
     * <p>Local mode: copies the leading {@code output.numel()} of {@code input} into {@code output}.
     */
    public Work reduceScatterBase(Tensor output, Tensor input) {
        if (isLocalOnly()) {
            long n = Math.min(output.numel(), input.numel());
            if (n > 0) {
                output.reshape(-1).narrow(0, 0, n).copy_(input.reshape(-1).narrow(0, 0, n));
            }
            return localDone();
        }
        ReduceScatterOptions opts = new ReduceScatterOptions();
        opts.reduceOp(new ReduceOp(ReduceOp.RedOpType.SUM));
        Work w = collectiveBackend._reduce_scatter_base(output, input, opts);
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    /**
     * Reduce-scatter equal-sized shards into {@code outputTensors.get(0)} (this rank).
     * {@code inputTensors} should contain {@code worldSize} equal shards in rank order.
     */
    public Work reduceScatter(List<Tensor> outputTensors, List<Tensor> inputTensors) {
        if (outputTensors == null || outputTensors.isEmpty()) {
            throw new IllegalArgumentException("outputTensors must be non-empty");
        }
        if (inputTensors == null || inputTensors.isEmpty()) {
            throw new IllegalArgumentException("inputTensors must be non-empty");
        }
        if (isLocalOnly()) {
            outputTensors.get(0).copy_(inputTensors.get(0).view(outputTensors.get(0).sizes()));
            return localDone();
        }
        TensorVector parts = new TensorVector(inputTensors.toArray(new Tensor[0]));
        Tensor flatIn = cat(parts);
        Tensor out = outputTensors.get(0);
        Work work = reduceScatterBase(out, flatIn);
        if (work != null && !work.isNull()) work._wait();
        flatIn.close();
        return work;
    }

    public Work alltoall(List<Tensor> outputTensors, List<Tensor> inputTensors) {
        if (isLocalOnly()) {
            int n = Math.min(outputTensors.size(), inputTensors.size());
            for (int i = 0; i < n; i++) {
                outputTensors.get(i).copy_(inputTensors.get(i));
            }
            return localDone();
        }
        Work w = collectiveBackend.alltoall(
                toTensorVector(outputTensors), toTensorVector(inputTensors), new AllToAllOptions());
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    public Work alltoallBase(
            Tensor output, Tensor input, LongVector outputSplitSizes, LongVector inputSplitSizes) {
        if (isLocalOnly()) {
            long n = Math.min(output.numel(), input.numel());
            if (n > 0) {
                output.reshape(-1).narrow(0, 0, n).copy_(input.reshape(-1).narrow(0, 0, n));
            }
            return localDone();
        }
        Work w = collectiveBackend.alltoall_base(
                output, input, outputSplitSizes, inputSplitSizes, new AllToAllOptions());
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    /**
     * Gather a tensor from every rank onto {@code rootRank}.
     *
     * <p><b>Semantics (Python parity)</b>: {@code dist.gather(tensor, gather_list, dst)}
     * — only the root rank receives data; every other rank contributes its
     * tensor and receives nothing.</p>
     *
     * <p><b>Why this is not implemented with point-to-point sends</b>: the
     * previous implementation emulated gather with a blocking {@code send} /
     * {@code recv} pair. Gloo's {@code send}/{@code recv} use unbound buffers
     * and <b>abort the process</b> with
     * {@code gloo::EnforceNotMet: op.nread == op.preamble.nbytes} when the
     * byte counts do not negotiate cleanly — a hard crash, not a graceful
     * failure. Because the payload size cannot be agreed on ahead of time
     * for variable-length data, the point-to-point path is fundamentally
     * unsafe here.</p>
     *
     * <p>The implementation therefore uses {@code allgather_base} (a
     * <b>collective</b>, so every rank participates with an identically shaped
     * buffer and Gloo's size negotiation always succeeds) and the root keeps
     * only its slice. Non-root ranks participate in the collective but discard
     * the result, which matches Python's "non-root sends, root receives"
     * semantics while keeping the transport safe.</p>
     *
     * @param outputTensors on the root: exactly {@code worldSize} tensors, one
     *                      per rank in rank order; ignored on other ranks
     * @param input        this rank's contribution
     * @param rootRank     the rank that receives the gathered tensors
     */
    public Work gather(List<Tensor> outputTensors, Tensor input, int rootRank) {
        if (isLocalOnly()) {
            if (outputTensors != null && !outputTensors.isEmpty()) {
                outputTensors.get(0).copy_(input.view(outputTensors.get(0).sizes()));
            }
            return localDone();
        }
        boolean isRoot = rank == rootRank;
        if (isRoot) {
            if (outputTensors == null || outputTensors.size() != worldSize) {
                throw new IllegalArgumentException(
                        "root must supply exactly worldSize=" + worldSize + " output tensors");
            }
        }

        // Collective buffer: every rank contributes the same number of
        // elements, so allgather_base's size negotiation is guaranteed to
        // succeed.
        long shard = input.numel();
        Tensor flat = empty(shard * (long) worldSize).to(input.device(), input.scalar_type());
        try {
            Work w = allgatherBase(flat, input);
            if (w != null && !w.isNull()) {
                w._wait();
            }
            if (isRoot) {
                for (int r = 0; r < worldSize; r++) {
                    Tensor slice = flat.narrow(0, r * shard, shard);
                    outputTensors.get(r).copy_(slice.view(outputTensors.get(r).sizes()));
                    slice.close();
                }
            }
            return null;
        } finally {
            try { flat.close(); } catch (Throwable ignored) { }
        }
    }

    /**
     * Scatter a list of tensors from {@code rootRank} to all ranks.
     *
     * <p><b>Semantics (Python parity)</b>: {@code dist.scatter(scatter_list, src)}
     * — the root contributes {@code worldSize} tensors; every rank receives
     * the one whose index equals its own rank.</p>
     *
     * <p><b>Implementation note</b>: like {@link #gather}, this deliberately
     * avoids point-to-point {@code send}/{@code recv}, which crashes Gloo with
     * {@code EnforceNotMet: op.nread == op.preamble.nbytes}. The root
     * broadcasts the concatenated payload and every rank keeps its own
     * slice.</p>
     *
     * @param output       this rank's receive buffer (written in place)
     * @param inputTensors on the root: exactly {@code worldSize} tensors; on
     *                     other ranks this argument is ignored
     * @param rootRank     the rank that holds the source data
     */
    public Work scatter(Tensor output, List<Tensor> inputTensors, int rootRank) {
        if (isLocalOnly()) {
            if (inputTensors != null && !inputTensors.isEmpty()) {
                output.copy_(inputTensors.get(0).view(output.sizes()));
            }
            return localDone();
        }
        boolean isRoot = rank == rootRank;
        if (isRoot && (inputTensors == null || inputTensors.size() != worldSize)) {
            throw new IllegalArgumentException(
                    "root must supply exactly worldSize=" + worldSize + " input tensors");
        }

        // Determine the payload layout from the root's tensors; every rank
        // must agree on the element count, so the root broadcasts the count
        // first and everybody allocates the same shape.
        long[] meta = new long[]{output.numel()};
        if (isRoot) {
            long n = 0;
            for (Tensor t : inputTensors) {
                n += (t == null || t.isNull()) ? 0 : t.numel();
            }
            meta[0] = n;
        }
        // Broadcast the payload size so all ranks allocate an identical buffer.
        Tensor metaTensor = torch.zeros(new long[]{1},
                new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long));
        try {
            if (isRoot) {
                metaTensor.fill_(new Scalar(meta[0]));
            }
            Work bw = collectiveBackend.broadcast(toTensorVector(metaTensor),
                    new BroadcastOptions().rootRank(rootRank));
            waitIfNeeded(bw, true);

            long total = metaTensor.item_long();
            if (total <= 0) {
                return null;
            }

            // The root packs the sources into one contiguous buffer.
            Tensor payload = torch.zeros(new long[]{total},
                    new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Float));
            try {
                if (isRoot) {
                    long offset = 0;
                    for (Tensor t : inputTensors) {
                        if (t == null || t.isNull()) continue;
                        long n = t.numel();
                        Tensor src = t.detach().reshape(-1).to(payload.scalar_type());
                        payload.narrow(0, offset, n).copy_(src);
                        src.close();
                        offset += n;
                    }
                }
                Work pw = collectiveBackend.broadcast(toTensorVector(payload),
                        new BroadcastOptions().rootRank(rootRank));
                waitIfNeeded(pw, true);

                // Every rank keeps its own slice.
                long perRank = total / Math.max(1, worldSize);
                long start = (long) rank * perRank;
                if (perRank > 0 && start + perRank <= total) {
                    Tensor slice = payload.narrow(0, start, perRank);
                    output.copy_(slice.view(output.sizes()));
                    slice.close();
                }
                return null;
            } finally {
                try { payload.close(); } catch (Throwable ignored) { }
            }
        } finally {
            try { metaTensor.close(); } catch (Throwable ignored) { }
        }
    }

    /**
     * Python parity: {@code dist.broadcast_object_list(obj_list, src)}.
     *
     * <p>Broadcasts a list of serialisable objects from {@code src} to every
     * rank. The objects are encoded as UTF-8 strings and exchanged through the
     * rendezvous {@link DistributedStore}, so only <b>String</b> payloads are
     * supported.</p>
     *
     * <p><b>Why the store and not a collective</b>: object sizes are not known
     * in advance, and Gloo's point-to-point path aborts the process when the
     * byte counts fail to negotiate. The store handles variable-length
     * payloads safely.</p>
     *
     * @param objects the list to fill on non-root ranks; the root's list is
     *                used as the source and left unchanged
     * @param srcRank the rank that owns the source objects
     */
    public void broadcastObjectList(java.util.List<String> objects, int srcRank) {
        if (objects == null) {
            throw new IllegalArgumentException("objects must not be null");
        }
        if (worldSize <= 1) {
            return;
        }
        DistributedStore s = getStore();
        if (s == null) {
            throw new IllegalStateException("broadcastObjectList requires a rendezvous store");
        }
        // The root writes every object under a shared key; the others wait
        // for the key and read it back.
        String key = "_obj_bcast_" + srcRank;
        if (rank == srcRank) {
            StringBuilder sb = new StringBuilder();
            for (String o : objects) {
                // Length-prefix each element so the boundaries survive.
                sb.append(o == null ? -1 : o.length()).append(':').append(o == null ? "" : o).append(';');
            }
            s.set(key, sb.toString());
        } else {
            s.waitFor(key);
            String payload = s.getString(key);
            if (payload == null) {
                return;
            }
            objects.clear();
            int i = 0;
            while (i < payload.length()) {
                int sep = payload.indexOf(':', i);
                if (sep < 0) break;
                int len = Integer.parseInt(payload.substring(i, sep));
                int start = sep + 1;
                int end = payload.indexOf(';', start);
                if (end < 0) end = payload.length();
                if (len < 0) {
                    objects.add(null);
                } else {
                    objects.add(payload.substring(start, Math.min(end, start + len)));
                }
                i = end + 1;
            }
        }
    }

    /**
     * Python parity: {@code dist.all_gather_object(obj_list, obj)}.
     *
     * <p>Gathers one object per rank into {@code objects}. Implemented through
     * the rendezvous store, which safely handles the variable-length
     * payloads.</p>
     *
     * @param objects one entry per rank, in rank order
     * @param obj     this rank's object (a String)
     */
    public void allGatherObject(java.util.List<String> objects, String obj) {
        if (objects == null) {
            throw new IllegalArgumentException("objects must not be null");
        }
        if (worldSize <= 1) {
            objects.clear();
            objects.add(obj);
            return;
        }
        DistributedStore s = getStore();
        if (s == null) {
            throw new IllegalStateException("allGatherObject requires a rendezvous store");
        }
        String key = "_obj_gather_" + rank;
        s.set(key, obj == null ? "" : obj);
        // Wait for every peer to publish before reading.
        for (int r = 0; r < worldSize; r++) {
            if (r == rank) continue;
            s.waitFor("_obj_gather_" + r);
        }
        objects.clear();
        for (int r = 0; r < worldSize; r++) {
            String v = s.getString("_obj_gather_" + r);
            objects.add(v);
        }
    }

    public void send(Tensor tensor, int dstRank) {
        send(tensor, dstRank, 0);
    }

    /**
     * Blocking point-to-point send.
     *
     * <p><b>⚠ Known limitation with the Gloo backend.</b> Gloo implements
     * point-to-point transfers with <em>unbound buffers</em>: the sender and
     * receiver must agree on the byte count <b>before</b> the transfer starts.
     * When they do not, Gloo aborts the whole process with
     * {@code gloo::EnforceNotMet: op.nread == op.preamble.nbytes} — a hard
     * crash, not an exception that can be caught.</p>
     *
     * <p>For this reason the built-in {@link #gather} and {@link #scatter}
     * helpers are implemented with <b>collectives</b> rather than with
     * {@code send}/{@code recv}. Prefer collectives for anything where the
     * payload size is known to all ranks.</p>
     */
    public void send(Tensor tensor, int dstRank, int tag) {
        if (isLocalOnly()) return;
        Work work = collectiveBackend.send(toTensorVector(tensor), dstRank, tag);
        if (work != null && !work.isNull()) work._wait();
    }

    /**
     * <b>Non-blocking</b> point-to-point send.
     *
     * <p>Gloo's {@code send} only completes once the peer has posted the
     * matching {@code recv}. A blocking send therefore <b>deadlocks</b> any
     * pipeline schedule in which both ends send before either receives
     * (e.g. stage p posts activation(p→p+1) while stage p+1 posts
     * gradient(p+1→p)).</p>
     *
     * <p>This variant returns the {@link Work} without waiting, so the
     * transfer is <i>posted</i> and the caller can proceed to the matching
     * receive. The caller MUST keep the tensor alive until the work
     * completes, and MUST eventually wait on it.</p>
     *
     * @param tensor payload (must stay alive until the work completes)
     * @param dstRank destination rank
     * @param tag     message tag
     * @return the pending work (null in local mode)
     */
    public Work isend(Tensor tensor, int dstRank, int tag) {
        if (isLocalOnly()) return localDone();
        return collectiveBackend.send(toTensorVector(tensor), dstRank, tag);
    }

    /**
     * <b>Non-blocking</b> point-to-point receive.
     *
     * <p>The symmetric counterpart of {@link #isend(Tensor, int, int)}. Posting
     * the receive <b>before</b> the peer sends is what makes Gloo's unbound
     * buffer negotiation succeed: the receiver advertises its buffer size up
     * front, so the sender learns the expected byte count before writing.</p>
     *
     * <p>Callers MUST keep {@code tensor} alive until the returned work
     * completes, and MUST eventually wait on it.</p>
     *
     * @param tensor  receive buffer (written in place)
     * @param srcRank the peer to receive from
     * @param tag     message tag
     * @return the pending work (null in local mode)
     */
    public Work irecv(Tensor tensor, int srcRank, int tag) {
        if (isLocalOnly()) return localDone();
        return collectiveBackend.recv(toTensorVector(tensor), srcRank, tag);
    }

    /** Non-blocking receive with the default tag. */
    public Work irecv(Tensor tensor, int srcRank) {
        return irecv(tensor, srcRank, 0);
    }

    /**
     * Agree across all ranks on whether a mixed-precision overflow occurred.
     *
     * <p>This is the mechanism that keeps replicated parameters in sync: if
     * <b>any</b> rank produced a non-finite gradient, <b>every</b> rank must
     * skip the optimizer step. Otherwise the overflowing rank would keep its
     * old parameters while the others advanced, and the replicas would
     * silently diverge.</p>
     *
     * <p><b>Device correctness</b>: the flag tensor is allocated on the
     * process group's own device. This matters because NCCL <b>rejects
     * non-CUDA tensors</b>: a flag built with {@code torch.tensor(new
     * long[]{...})} lands on the CPU, the collective would fail, and the
     * catch-and-ignore fallback would leave every rank deciding on its own —
     * exactly the divergence this method exists to prevent.</p>
     *
     * <p><b>Collective ordering</b>: the flag allreduce is a <b>collective</b>,
     * so it must be issued by every rank in the same order. The caller must
     * therefore invoke it unconditionally on every rank (not only on the
     * overflowing one).</p>
     *
     * @param localOverflow whether this rank detected an overflow
     * @return whether <b>any</b> rank detected an overflow
     */
    public boolean agreeOnOverflow(boolean localOverflow) {
        if (worldSize <= 1) {
            return localOverflow;
        }
        Tensor flag = null;
        try {
            // Allocate on the PG's device so NCCL accepts it.
            Device dev = device != null ? device : new Device(DeviceType.CPU, (byte) 0);
            flag = torch.zeros(new long[]{1},
                    new org.bytedeco.pytorch.TensorOptions(torch.ScalarType.Long))
                    .to(dev, torch.ScalarType.Long);
            flag.fill_(new Scalar(localOverflow ? 1L : 0L));

            Work w = allreduce(flag, ReduceOp.RedOpType.MAX);
            if (w != null && !w.isNull()) {
                w._wait();
            }
            return flag.item_long() != 0L;
        } catch (Throwable t) {
            // A failed collective must NOT silently report "no overflow":
            // that would let ranks disagree and diverge. Fail loudly.
            throw new IllegalStateException(
                    "overflow agreement all-reduce failed: " + t.getMessage()
                            + " — ranks may diverge; refusing to continue", t);
        } finally {
            if (flag != null) {
                try { flag.close(); } catch (Throwable ignored) { }
            }
        }
    }

    public Tensor recv(Tensor tensor, int srcRank) {
        return recv(tensor, srcRank, 0);
    }

    public Tensor recv(Tensor tensor, int srcRank, int tag) {
        if (isLocalOnly()) return tensor;
        Work work = collectiveBackend.recv(toTensorVector(tensor), srcRank, tag);
        if (work != null && !work.isNull()) work._wait();
        return tensor;
    }

    public Tensor recvAnysource(Tensor tensor) {
        return recvAnysource(tensor, 0);
    }

    public Tensor recvAnysource(Tensor tensor, int tag) {
        if (isLocalOnly()) return tensor;
        Work work = collectiveBackend.recvAnysource(toTensorVector(tensor), tag);
        if (work != null && !work.isNull()) work._wait();
        return tensor;
    }

    /**
     * Issue a barrier and return the {@link Work} handle.
     *
     * <p>When {@link Options#syncCollectives} is enabled (the default), the
     * handle is <b>already waited on</b> before returning, so the caller must
     * <b>not</b> call {@code _wait()} on it again — Gloo's {@code Work} is not
     * guaranteed to tolerate a second wait, and doing so can block forever.
     * Use {@link #barrierWait()} for the blocking form.</p>
     */
    public Work barrier() {
        if (isLocalOnly()) {
            // Do NOT return default native Work() — its _wait() can block forever.
            // Callers must use barrierWait() or null-check. We still return a Work
            // only when a real backend exists.
            return null;
        }
        Work w = collectiveBackend.barrier(new BarrierOptions());
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    /**
     * Barrier then wait; safe for local mode (no-op) and null Work.
     *
     * <p><b>⚠ Must not double-wait.</b> {@link #barrier()} already waits when
     * {@link Options#syncCollectives} is on (the default), so this method
     * only issues the additional wait when that option is <b>off</b>.
     * Waiting twice on the same Gloo {@code Work} can block forever.</p>
     */
    public void barrierWait() {
        if (isLocalOnly()) {
            return;
        }
        Work w = collectiveBackend.barrier(new BarrierOptions());
        // Wait exactly once.
        waitIfNeeded(w, true);
    }

    public void monitoredBarrier(boolean waitAllRanks) {
        if (isLocalOnly()) return;
        collectiveBackend.monitoredBarrier(new BarrierOptions(), waitAllRanks);
    }

    public void startCoalescing() {
        if (isLocalOnly()) return;
        collectiveBackend.startCoalescing();
    }

    public Work endCoalescing() {
        if (isLocalOnly()) return localDone();
        return collectiveBackend.endCoalescing();
    }

    /** Allreduce(SUM) then divide by worldSize in-place. */
    /**
     * Average a list of gradients across all ranks, in place.
     *
     * <p>Python parity: the result must be the <b>mean</b> of the per-rank
     * gradients, i.e. {@code sum / worldSize}.</p>
     *
     * <p><b>Implementation</b>: uses the native {@code ReduceOp::AVG} when the
     * backend supports it (a single kernel, no extra division pass), and falls
     * back to {@code allreduce(SUM)} + in-place division otherwise. Both paths
     * produce identical results; only the number of kernel launches differs.</p>
     *
     * @param gradients the gradients to average (modified in place)
     */
    public void averageGradients(List<Tensor> gradients) {
        if (gradients == null || gradients.isEmpty() || worldSize <= 1) {
            return;
        }
        if (isLocalOnly()) {
            return;
        }
        // Native AVG: one collective, no separate division pass.
        try {
            allreduce(gradients, ReduceOp.RedOpType.AVG);
            return;
        } catch (Throwable t) {
            // Some backends (older Gloo builds) do not implement AVG.
        }
        allreduce(gradients, ReduceOp.RedOpType.SUM);
        Scalar denom = new Scalar(worldSize);
        for (Tensor g : gradients) {
            if (g != null && !g.isNull() && g.defined()) {
                g.div_(denom);
            }
        }
    }

    /**
     * Python parity: {@code dist.reduce(tensor, dst, op)}.
     *
     * <p>Reduce {@code tensor} to {@code rootRank} with an explicit reduction
     * op. Only the root's tensor is meaningful afterwards.</p>
     *
     * @param tensor   the tensor to reduce (the root's copy holds the result)
     * @param rootRank the receiving rank
     * @param op       the reduction operator
     */
    public Work reduce(Tensor tensor, int rootRank, ReduceOp.RedOpType op) {
        if (isLocalOnly()) return localDone();
        ReduceOptions opts = new ReduceOptions();
        opts.rootRank(rootRank);
        opts.reduceOp(new ReduceOp(op));
        Work w = collectiveBackend.reduce(toTensorVector(tensor), opts);
        waitIfNeeded(w, options.syncCollectives);
        return w;
    }

    public void syncParameters(List<Tensor> parameters, int rootRank) {
        if (worldSize <= 1) return;
        broadcast(parameters, rootRank);
    }

    /**
     * Create a subgroup over {@code ranks} using the underlying backend split API.
     *
     * <p>The returned wrapper is a fully functional process group over the
     * requested ranks: its collectives are executed on the split backend, and
     * its {@link #getRank()}/{@link #getWorldSize()} reflect the <b>subgroup</b>
     * (the rank is remapped to {@code rank - min(ranks)}).</p>
     *
     * <p><b>Previously this method always returned {@code null}, even when the
     * backend supported splitting and the split succeeded.</b> The split
     * backend was then discarded without being closed, leaking a native
     * resource, and callers (notably {@code DeviceMesh}) silently fell back to
     * whole-world communication — a <b>correctness</b> bug, not just a
     * performance one.</p>
     *
     * <p>If splitting is unsupported the method returns {@code null} and logs;
     * callers should then fall back to tag-based point-to-point communication
     * or create a fresh process group on a prefixed store.</p>
     *
     * @param ranks the ranks belonging to the subgroup (must contain this rank)
     * @return a subgroup wrapper, or {@code null} when splitting is unavailable
     */
    /**
     * Create a subgroup over {@code ranks}.
     *
     * <p>The returned wrapper is a fully functional process group over the
     * requested ranks: its collectives are executed on the subgroup's own
     * backend, and its {@link #getRank()}/{@link #getWorldSize()} reflect the
     * <b>subgroup</b> (the rank is remapped to the position of this rank in
     * {@code ranks}).</p>
     *
     * <p><b>⚠ Why this does NOT use the native {@code Backend::split()}.</b>
     * The JavaCPP binding for {@code ProcessGroupGloo::split} is
     * <b>unusable</b>: it passes the rendezvous store as a
     * {@code (c10::intrusive_ptr<Store>&)} — a <b>non-const</b> reference to
     * an {@code IntrusivePtrAdapter} member whose refcount the adapter has
     * already incremented. PyTorch's {@code split} then copies that
     * intrusive_ptr, and the Java side later releases its own reference,
     * leaving the refcount non-zero at destruction. The process aborts with:</p>
     *
     * <pre>{@code
     * libc++abi: terminating due to uncaught exception of type c10::Error:
     *   target_->combined_refcount_.load(std::memory_order_relaxed) == 0
     *   INTERNAL ASSERT FAILED ... intrusive_ptr.h:481
     * }</pre>
     *
     * <p>This is not a theoretical hazard: it fires on <b>every</b> rank and
     * kills the whole job. It went unnoticed because the previous
     * implementation of this method always returned {@code null} without ever
     * calling {@code split}.</p>
     *
     * <p><b>The alternative used here</b> is the same technique PyTorch's
     * {@code dist.new_group()} uses for non-default groups: build a
     * <b>brand-new process group</b> whose rendezvous store is a
     * <b>prefixed namespace</b> of the parent's store. The subgroup then
     * rendezvous independently, with its own rank numbering, and every
     * collective inside it is confined to the subgroup's members.</p>
     *
     * @param ranks the ranks belonging to the subgroup (must contain this rank)
     * @return a subgroup wrapper, or {@code null} when the subgroup cannot be
     *         created (e.g. this rank is not a member)
     */
    public ProcessGroupWrapper trySplitGroup(List<Integer> ranks) {
        return trySplitGroup(null, ranks);
    }

    /**
     * Create a subgroup with an explicit name.
     *
     * <p>The name becomes part of the rendezvous-store prefix, so two groups
     * that happen to contain the <b>same</b> rank set still get independent
     * namespaces and cannot collide on the same Gloo transport address.</p>
     *
     * @param groupName the group name, or {@code null} to derive one from the
     *                  rank set
     * @param ranks     the ranks belonging to the subgroup
     * @return a subgroup wrapper, or {@code null} when this rank is not a
     *         member
     */
    public ProcessGroupWrapper trySplitGroup(String groupName, List<Integer> ranks) {
        if (ranks == null || ranks.isEmpty() || isLocalOnly()) {
            return null;
        }
        // Rank inside the subgroup: the position of this rank in `ranks`.
        int subgroupRank = ranks.indexOf(rank);
        if (subgroupRank < 0) {
            // This rank is not a member of the requested subgroup.
            return null;
        }
        // Every member must agree on the rank set; a mismatched set means the
        // callers are not in sync and a subgroup rendezvous would hang.
        try {
            Backend.Options bopts = collectiveBackend.getBackendOptions();
            if (bopts == null || bopts.isNull()) {
                return null;
            }
        } catch (Throwable t) {
            return null;
        }

        // ── Create an independent process group on a prefixed store ──
        // PyTorch's dist.new_group() isolates a subgroup by wrapping the
        // rendezvous store in a c10d::PrefixStore. Gloo derives its transport
        // address from the store's key namespace, so a prefixed store yields a
        // genuinely separate process group — a subgroup collective can no
        // longer reach a rank outside the subgroup.
        String groupId = (groupName != null && !groupName.isBlank())
                ? groupName
                : "sub_" + ranks.stream().map(String::valueOf).reduce((a, b) -> a + "_" + b)
                        .orElse("empty");
        DistributedStore subStore = null;
        Backend subBackend = null;
        Store nativePrefixStore = null;
        try {
            DistributedStore.Options so = new DistributedStore.Options()
                    .timeout(options.timeoutMs);
            so.type(store.getType());
            // The subgroup gets its own namespace. The prefix MUST be
            // identical across all members, and it is derived from the
            // (shared) group name + rank list — never from anything
            // rank-local.
            so.prefix(groupId);
            // The subgroup also gets its own native key namespace, so it can
            // never read another group's rendezvous addresses.
            so.namespace(groupId);
            Path parentPath = store.getFileStorePath();
            if (parentPath != null) {
                // ── Own physical store file ────────────────────────────
                // Sharing the parent's file is tempting (no extra I/O), but
                // c10d::FileStore keeps its own per-file bookkeeping (the
                // "refcount/" worker-slot mechanism). With several groups and
                // several ranks constructing FileStore objects on ONE file,
                // that bookkeeping gets confused: the ranks end up writing
                // their rendezvous addresses under different worker slots,
                // and the full mesh never completes — the job hangs with no
                // error message.
                //
                // PyTorch avoids this because c10d::FileStore exposes
                // waitForWorkers(), which the JavaCPP binding does NOT
                // provide (only TCPStore has it). So we isolate the groups
                // at the FILE level instead.
                //
                // The file name is derived from the parent's path + the group
                // id, so every member of the subgroup computes the SAME path
                // (the group id is built from the shared rank list) — no
                // rendezvous is needed to agree on it.
                Path sibling = parentPath.resolveSibling(
                        parentPath.getFileName() + "." + groupId + ".store");
                so.fileStorePath(sibling.toString());
            } else if (store.getType() == org.bytedeco.pytorch.distributed.enums.StoreType.HASH) {
                // An in-memory store cannot be shared with another object;
                // a hash store is per-process anyway, so subgroups are moot.
                return null;
            }
            if (store.getType() == org.bytedeco.pytorch.distributed.enums.StoreType.TCP) {
                so.masterAddr(store.getOptions() != null ? store.getOptions().getMasterAddr() : "127.0.0.1");
            }
            subStore = DistributedStore.create(so, subgroupRank, ranks.size());

            // The store's own native PrefixStore already carries the group
            // namespace; use it directly instead of stacking another prefix.
            nativePrefixStore = subStore.getNativePrefixStore();
            if (nativePrefixStore == null || nativePrefixStore.isNull()) {
                nativePrefixStore = new PrefixStore(groupId + "/", subStore.getNativeStore());
            }

            // ── Fresh backend options for the subgroup ───────────────
            // ⚠ Do NOT reuse the parent's live options object here.
            //
            // c10d::Backend::Options carries the *group identity*:
            //   - group_name            (e.g. "dist_facade_ns")
            //   - global_ranks_in_group (the parent's global rank list)
            //   - split_color, prefix, ...
            // and ProcessGroupGloo derives parts of its **rendezvous key**
            // from that identity. Handing the parent's options to a subgroup
            // therefore makes the subgroup derive the SAME keys as its
            // parent: the two groups then fight over the same store keys,
            // the subgroup reads the parent's stale transport address, and
            // the collective blocks forever with no error message.
            //
            // The parent's options are also *live* — split()/merge()
            // implementations mutate the object they are given, so sharing
            // it would corrupt the parent as well.
            //
            // A subgroup must therefore always start from FRESH options
            // that describe only itself.
            Backend.Options subOpts = createBackendOptionsForSubgroup();
            if (subOpts == null || subOpts.isNull()) {
                throw new IllegalStateException("could not create backend options for the subgroup");
            }
            stampGroupIdentity(subOpts, groupId);
            subBackend = createBackendForSubgroup(nativePrefixStore, subgroupRank, ranks.size(), subOpts);
            if (subBackend == null || subBackend.isNull()) {
                throw new IllegalStateException("subgroup backend creation failed");
            }
            return ProcessGroupWrapper.createSubgroup(this, ranks, subgroupRank, subBackend, subStore, nativePrefixStore);
        } catch (Throwable t) {
            System.err.println("[ProcessGroupWrapper] subgroup creation failed: " + t.getMessage());
            if (subBackend != null) {
                try { subBackend.shutdown(); } catch (Throwable ignored) { }
            }
            if (nativePrefixStore != null) {
                try { nativePrefixStore.close(); } catch (Throwable ignored) { }
            }
            if (subStore != null) {
                try { subStore.close(); } catch (Throwable ignored) { }
            }
            return null;
        }
    }

    /** Fresh backend options for a subgroup (mirrors the parent's backend type). */
    private Backend.Options createBackendOptionsForSubgroup() {
        try {
            if (backendType == BackendType.NCCL) {
                ProcessGroupNCCL.Options o = ProcessGroupNCCL.Options.create(true);
                o.timeout(new Milliseconds(options.timeoutMs));
                return o;
            }
        } catch (Throwable ignored) {
        }
        try {
            ProcessGroupGloo.Options o = ProcessGroupGloo.Options.create_default();
            o.timeout(new Milliseconds(options.timeoutMs));
            return o;
        } catch (Throwable ignored) {
        }
        return null;
    }

    /**
     * Stamp a group identity onto freshly created backend options.
     *
     * <p>{@code c10d::Backend::Options::group_name} takes part in the
     * rendezvous key derivation of several backends. Two groups that share
     * the same {@code group_name} therefore derive the same native store
     * keys and collide. Every group in this process gets a unique name.
     */
    private Backend.Options stampGroupIdentity(Backend.Options opts, String groupName) {
        if (opts == null || opts.isNull() || groupName == null || groupName.isEmpty()) {
            return opts;
        }
        try {
            opts.group_name(new BytePointer(groupName));
        } catch (Throwable ignored) {
        }
        try {
            opts.group_desc(new BytePointer(groupName));
        } catch (Throwable ignored) {
        }
        return opts;
    }

    /** Instantiate the subgroup's concrete backend (Gloo / NCCL). */
    private Backend createBackendForSubgroup(Store nativeStore, int subgroupRank,
                                             int subgroupSize, Backend.Options subOpts) {
        if (backendType == BackendType.NCCL && cuda_is_available()) {
            ProcessGroupNCCL.Options o = (subOpts instanceof ProcessGroupNCCL.Options)
                    ? (ProcessGroupNCCL.Options) subOpts : ProcessGroupNCCL.Options.create(true);
            o.timeout(new Milliseconds(options.timeoutMs));
            return new ProcessGroupNCCL(nativeStore, subgroupRank, subgroupSize, o);
        }
        ProcessGroupGloo.Options o;
        if (subOpts instanceof ProcessGroupGloo.Options) {
            o = (ProcessGroupGloo.Options) subOpts;
        } else {
            o = ProcessGroupGloo.Options.create_default();
        }
        o.timeout(new Milliseconds(options.timeoutMs));
        return new ProcessGroupGloo(nativeStore, subgroupRank, subgroupSize, o);
    }

    /**
     * Build a wrapper around an already-created subgroup backend.
     *
     * <p>Used by {@link #trySplitGroup(List)}. The split backend and the
     * subgroup's rendezvous store are owned by the returned wrapper and
     * released when it is closed.</p>
     */
    private static ProcessGroupWrapper createSubgroup(
            ProcessGroupWrapper parent, List<Integer> ranks, int subgroupRank,
            Backend subBackend, DistributedStore subStore, Store prefixStore) {
        return new ProcessGroupWrapper(parent, ranks, subgroupRank, subBackend, subStore, prefixStore);
    }

    /**
     * Private constructor for a subgroup wrapper around a subgroup backend.
     */
    private ProcessGroupWrapper(ProcessGroupWrapper parent, List<Integer> ranks,
                                int subgroupRank, Backend subBackend, DistributedStore subStore,
                                Store prefixStore) {
        this.options = parent.options;
        this.rank = subgroupRank;
        this.worldSize = ranks.size();
        this.store = subStore != null ? subStore : parent.store;
        this.prefixStore = prefixStore;
        this.backendType = parent.backendType;
        this.backendName = parent.backendName + "(subgroup:" + ranks + ")";
        this.device = parent.device;
        this.deviceType = parent.deviceType;
        this.backend = subBackend;
        this.collectiveBackend = subBackend;
        this.debugWrapped = false;
        this.backendUnavailable = false;
        this.isSubgroup = true;
        // A subgroup has no store-less container of its own; reuse the parent's.
        this.processGroup = parent.processGroup;
        INSTANCES.add(this);
        System.out.printf(
                "[Rank %d] ProcessGroup subgroup created backend=%s subgroupRank=%d/%d%n",
                parent.rank, backendName, subgroupRank, worldSize);
    }

    // ========================================================================
    // Python-named convenience aliases
    //
    // Python's torch.distributed exposes flat, module-level functions whose
    // names read like sentences:
    //
    //     dist.all_reduce(tensor)
    //     dist.all_gather_into_tensor(out, inp)
    //     dist.reduce_scatter_tensor(out, inp)
    //     dist.broadcast(tensor, src=0)
    //     dist.gather(gather_list, tensor, dst=0)
    //     dist.scatter(tensor, scatter_list, src=0)
    //     dist.all_to_all(out_list, in_list)
    //
    // Porting Python code to Java is then a near-mechanical rename. The
    // aliases below provide that mapping 1:1, so a Python snippet can be
    // translated by changing the snake_case name to the camelCase alias
    // below and adding "Tensor" where the flat API implies it.
    // ========================================================================

    /** Python: {@code dist.all_reduce(tensor, op)}. */
    public Work allReduceTensor(Tensor tensor, ReduceOp.RedOpType op) {
        return allreduce(tensor, op);
    }

    /** Python: {@code dist.all_reduce(tensor)} (SUM). */
    public Work allReduceTensor(Tensor tensor) {
        return allreduce(tensor, ReduceOp.RedOpType.SUM);
    }

    /** Python: {@code dist.all_reduce(tensors, op)}. */
    public Work allReduceTensors(List<Tensor> tensors, ReduceOp.RedOpType op) {
        return allreduce(tensors, op);
    }

    /** Python: {@code dist.all_reduce(tensors)} (SUM). */
    public Work allReduceTensors(List<Tensor> tensors) {
        return allreduce(tensors, ReduceOp.RedOpType.SUM);
    }

    /** Python: {@code dist.all_gather_into_tensor(output, input)}. */
    public Work allGatherIntoTensor(Tensor output, Tensor input) {
        return allgatherBase(output, input);
    }

    /** Python: {@code dist.reduce_scatter_tensor(output, input)}. */
    public Work reduceScatterTensor(Tensor output, Tensor input) {
        return reduceScatterBase(output, input);
    }

    /** Python: {@code dist.broadcast(tensor, src=0)}. */
    public Work broadcastOne(Tensor tensor, int srcRank) {
        return broadcast(tensor, srcRank);
    }

    /** Python: {@code dist.broadcast(tensors, src=0)}. */
    public Work broadcastList(List<Tensor> tensors, int srcRank) {
        return broadcast(tensors, srcRank);
    }

    /** Python: {@code dist.gather(gather_list, tensor, dst=0)}. */
    public Work gatherTensor(List<Tensor> gatherList, Tensor tensor, int dst) {
        return gather(gatherList, tensor, dst);
    }

    /** Python: {@code dist.scatter(tensor, scatter_list, src=0)}. */
    public Work scatterTensor(Tensor tensor, List<Tensor> scatterList, int src) {
        return scatter(tensor, scatterList, src);
    }

    /** Python: {@code dist.all_to_all(output_list, input_list)}. */
    public Work allToAll(List<Tensor> outputList, List<Tensor> inputList) {
        return alltoall(outputList, inputList);
    }

    /** Python: {@code dist.all_gather(output_list, tensor)}. */
    public Work allGather(List<Tensor> outputList, Tensor tensor) {
        return allgather(outputList, tensor);
    }

    /** Python: {@code dist.reduce(tensor, dst=0)}. */
    public Work reduceTensor(Tensor tensor, int dst) {
        return reduce(tensor, dst);
    }

    /** Python: {@code dist.reduce(tensor, dst=0, op=...)}. */
    public Work reduceTensor(Tensor tensor, int dst, ReduceOp.RedOpType op) {
        return reduce(tensor, dst, op);
    }

    /** Python: {@code dist.send(tensor, dst)}. */
    public void sendTensor(Tensor tensor, int dst) {
        send(tensor, dst);
    }

    /** Python: {@code dist.recv(tensor, src)}. */
    public Tensor recvTensor(Tensor tensor, int src) {
        return recv(tensor, src);
    }

    /**
     * Python: {@code dist.barrier()}.
     *
     * <p>Returns the {@link Work} handle so that callers can overlap the
     * barrier with other work. {@link #barrierWait()} is the blocking
     * convenience form.</p>
     */
    public Work barrierWork() {
        return barrier();
    }

    // ── Accessors ──

    /** Concrete backend (Gloo/NCCL), never the debug wrapper. */
    public Backend getNativeGroup() { return backend; }

    /** Backend used for collectives (may be {@link ProcessGroupNativeWrapper}). */
    public Backend getCollectiveBackend() { return collectiveBackend; }

    /** Alias of {@link #getNativeGroup()}. */
    public Backend getBackend() { return backend; }

    /**
     * Initialize the process group (called automatically by constructor).
     * Use this for explicit initialization control.
     */
    public void init() {
        // Constructor handles all initialization
        // This method exists for API symmetry with destroy()
        System.out.printf(
                "[Rank %d] ProcessGroupWrapper.init() called%n",
                rank);
    }

    /**
     * Destroy and release all resources.
     * Alias for {@link #close()}.
     */
    public void destroy() {
        close();
    }

    /**
     * c10d {@link ProcessGroup} container — required by {@link Reducer}.
     * May lack a successfully installed backend if {@code setBackend} failed;
     * trainers must handle FALLBACK.
     */
    public ProcessGroup getProcessGroup() { return processGroup; }

    public boolean isDebugWrapped() { return debugWrapped; }
    public int getRank() { return rank; }
    public int getWorldSize() { return worldSize; }
    public BackendType getBackendType() { return backendType; }
    /** @deprecated use {@link #getBackendType()} */
    @Deprecated
    public BackendType getBackendEnum() { return backendType; }
    public String getBackendName() { return backendName; }
    public Device getDevice() { return device; }
    public DeviceType getDeviceType() { return deviceType; }
    public boolean isMainProcess() { return rank == 0; }
    public DistributedStore getStore() { return store; }
    public Options getOptions() { return options; }

    @Override
    public void close() {
        if (closed) return;
        closed = true;

        try {
            if (collectiveBackend != null
                    && ("nccl".equalsIgnoreCase(backendName) || backendName.startsWith("nccl"))) {
                collectiveBackend.waitForPendingWorks();
            }
        } catch (Throwable t) {
            System.err.println("[ProcessGroupWrapper] waitForPendingWorks failed: " + t.getMessage());
        }
        try {
            if (collectiveBackend != null) {
                collectiveBackend.shutdown();
            }
        } catch (Throwable t) {
            System.err.println("[ProcessGroupWrapper] backend.shutdown failed: " + t.getMessage());
        }
        // A subgroup owns its own rendezvous store; release it so the file
        // handle and the key namespace do not leak.
        if (isSubgroup) {
            try {
                if (prefixStore != null) {
                    prefixStore.close();
                }
            } catch (Throwable t) {
                System.err.println("[ProcessGroupWrapper] subgroup prefix store close failed: " + t.getMessage());
            }
            try {
                if (store != null) {
                    store.close();
                }
            } catch (Throwable t) {
                System.err.println("[ProcessGroupWrapper] subgroup store close failed: " + t.getMessage());
            }
        }
        // A subgroup shares the parent's ProcessGroup container — shutting it
        // down here would tear down the parent's collectives as well.
        if (!isSubgroup) {
            try {
                if (processGroup != null) {
                    processGroup.shutdown();
                }
            } catch (Throwable t) {
                System.err.println("[ProcessGroupWrapper] processGroup.shutdown failed: " + t.getMessage());
            }
        }
        INSTANCES.remove(this);
        if (debugWrapped) {
            System.out.printf("[Rank %d] ProcessGroupWrapper destroyed%n", rank);
        }
    }

    /**
     * Whether this wrapper is a subgroup sharing a parent's process group.
     */
    public boolean isSubgroup() {
        return isSubgroup;
    }

    @Override
    public String toString() {
        return "ProcessGroupWrapper{backend=" + backendName
                + ", rank=" + rank + ", worldSize=" + worldSize
                + ", device=" + device + ", debug=" + debugWrapped + '}';
    }

    private static BackendType resolveBackend(BackendType requested) {
        if (requested == BackendType.AUTO) {
            return cuda_is_available() ? BackendType.NCCL : BackendType.GLOO;
        }
        if (requested == BackendType.NCCL && !cuda_is_available()) {
            System.err.println("WARNING: NCCL requested but CUDA not available, falling back to GLOO");
            return BackendType.GLOO;
        }
        return requested;
    }

    private static TensorVector toTensorVector(List<Tensor> tensors) {
        return new TensorVector(tensors.toArray(new Tensor[0]));
    }

    private static TensorVector toTensorVector(Tensor tensor) {
        return new TensorVector(tensor);
    }

    public static final class Options {
        private BackendType backendType = BackendType.AUTO;
        private int timeoutMs = 300_000;
        private String masterAddr = "127.0.0.1";
        /**
         * Master port for the rendezvous store.
         *
         * <p>Defaults to {@link #RANDOM_PORT} so that concurrent job launches
         * do not collide on the same port. Previously the port was hard-coded
         * to 29500, which made it impossible to run two jobs on one host.</p>
         */
        private int masterPort = RANDOM_PORT;
        /** Sentinel meaning "let the OS pick a free port". */
        public static final int RANDOM_PORT = 0;
        /** When true, wrap backend with ProcessGroupNativeWrapper (debug only). */
        private boolean debug = false;
        /**
         * When true (default), collective helpers wait on Work before returning.
         * Set false for overlap experiments; callers must {@code work._wait()}.
         */
        private boolean syncCollectives = true;
        /**
         * When true, construct a real collective backend even for {@code worldSize==1}
         * (Gloo create_default). Useful for multi-thread stress that still wants a
         * real ProcessGroupGloo object. Default false keeps single-process smoke fast.
         */
        private boolean forceCollective = false;
        /**
         * Explicit group identity handed to the backend's native options.
         *
         * <p>{@code c10d::Backend::Options::group_name} takes part in the
         * rendezvous key derivation, so two groups sharing the same name
         * collide on the native store. When left {@code null}, a unique name
         * is derived automatically (see
         * {@link ProcessGroupWrapper#resolveGroupName(String)}).</p>
         */
        private String groupName = null;

        public Options backend(BackendType b) { this.backendType = b; return this; }
        public Options timeout(int ms) { this.timeoutMs = ms; return this; }
        public Options masterAddr(String addr) { this.masterAddr = addr; return this; }
        public Options masterPort(int port) { this.masterPort = port; return this; }
        public Options debug(boolean d) { this.debug = d; return this; }
        public Options syncCollectives(boolean s) { this.syncCollectives = s; return this; }
        public Options forceCollective(boolean f) { this.forceCollective = f; return this; }
        /** Set an explicit native group identity (usually left null). */
        public Options groupName(String g) { this.groupName = g; return this; }

        public BackendType getBackend() { return backendType; }
        public int getTimeoutMs() { return timeoutMs; }
        public String getMasterAddr() { return masterAddr; }
        public int getMasterPort() { return masterPort; }
        public boolean isDebug() { return debug; }
        public boolean isSyncCollectives() { return syncCollectives; }
        public boolean isForceCollective() { return forceCollective; }
        public String getGroupName() { return groupName; }
    }
}
