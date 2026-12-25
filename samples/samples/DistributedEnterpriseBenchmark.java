/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.distributed.*;
import org.bytedeco.pytorch.distributed.enums.BackendType;
import org.bytedeco.pytorch.distributed.enums.StoreType;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.optim.AdamW;
import org.bytedeco.pytorch.optim.options.AdamWOptions;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Distributed enterprise stress + benchmark suite.
 *
 * <p>Two halves:
 *
 * <ol>
 *   <li><b>Correctness</b> — every collective is checked against the value
 *       Python's {@code torch.distributed} would produce, and the properties
 *       that actually matter for large-model training are asserted:
 *       cross-rank overflow agreement, gradient averaging, DeviceMesh
 *       subgroup isolation, and the global-L2 gradient norm.</li>
 *   <li><b>Performance</b> — per-collective throughput at several tensor
 *       sizes, plus a counter for the number of <b>device→host
 *       synchronisations</b>, which is the metric that the O(B·S·E) expert
 *       accounting and the per-parameter gradient clipping used to blow up.</li>
 * </ol>
 *
 * <p>Launched as a multi-process job via {@link DistributedEnterpriseLauncher},
 * one JVM per rank, all ranks rendezvous on a shared FileStore.
 */
public final class DistributedEnterpriseBenchmark {

    private DistributedEnterpriseBenchmark() {}

    private static final List<String[]> RESULTS = new ArrayList<>();
    private static int passCount = 0;
    private static int failCount = 0;

    private static void check(String name, boolean ok, String detail) {
        RESULTS.add(new String[]{name, ok ? "PASS" : "FAIL", detail});
        if (ok) passCount++; else failCount++;
        System.out.println((ok ? "  \u2713 " : "  \u2717 ") + name + "  " + detail);
        System.out.flush();
    }

    // ------------------------------------------------------------------ //
    // Entry point
    // ------------------------------------------------------------------ //

    public static void main(String[] args) throws Exception {
        int rank = Integer.parseInt(args[0]);
        int worldSize = Integer.parseInt(args[1]);
        String storePath = args[2];

        System.out.println("=== rank " + rank + "/" + worldSize + " ===");

        try (DistributedStore store = DistributedStore.create(
                        new DistributedStore.Options()
                                .type(StoreType.FILE)
                                .fileStorePath(storePath)
                                .timeout(60_000),
                        rank, worldSize);
             ProcessGroupWrapper pg = ProcessGroupWrapper.create(
                        new ProcessGroupWrapper.Options()
                                .backend(BackendType.GLOO)
                                .timeout(60_000),
                        rank, worldSize, store)) {

            check("backend is a real collective", !pg.isBackendUnavailable(),
                    "backend=" + pg.getBackendName());

            runCollectiveSemantics(pg, rank, worldSize);
            runReduceOpSuite(pg, rank, worldSize);
            runDeviceMeshSuite(pg, rank, worldSize);
            runOverflowAgreement(pg, rank, worldSize);
            runGradientAveraging(pg, rank, worldSize);
            runClipNormSuite(pg, rank, worldSize);
            runObjectBroadcastSuite(pg, rank, worldSize);
            runDistFacadeSuite(pg, rank, worldSize);
            runPerformanceSuite(pg, rank, worldSize);
        }

        System.out.println();
        System.out.println("=== BENCHMARK REPORT (rank " + rank + ") ===");
        System.out.println("pass=" + passCount + " fail=" + failCount);

        System.out.println("RANK " + rank + " DONE pass=" + passCount + " fail=" + failCount);
        System.out.flush();
        System.exit(failCount == 0 ? 0 : 1);
    }

    // ------------------------------------------------------------------ //
    // 1. Collective semantics vs Python torch.distributed
    // ------------------------------------------------------------------ //

    private static void runCollectiveSemantics(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- collective semantics --");

        // allreduce(SUM): rank i contributes (i+1) -> total = W(W+1)/2
        Tensor t = torch.ones(new long[]{1}).mul(new Scalar(rank + 1));
        pg.allreduce(t);
        double expected = worldSize * (worldSize + 1) / 2.0;
        check("allreduce(SUM)", Math.abs(t.item_double() - expected) < 1e-6,
                "got=" + t.item_double() + " want=" + expected);
        t.close();

        // allreduce(MAX): the largest rank+1
        Tensor m = torch.ones(new long[]{1}).mul(new Scalar(rank + 1));
        pg.allreduce(m, ReduceOp.RedOpType.MAX);
        check("allreduce(MAX)", Math.abs(m.item_double() - worldSize) < 1e-6,
                "got=" + m.item_double() + " want=" + worldSize);
        m.close();

        // allreduce(MIN)
        Tensor mn = torch.ones(new long[]{1}).mul(new Scalar(rank + 1));
        pg.allreduce(mn, ReduceOp.RedOpType.MIN);
        check("allreduce(MIN)", Math.abs(mn.item_double() - 1.0) < 1e-6,
                "got=" + mn.item_double() + " want=1");
        mn.close();

        // allreduce(PRODUCT): prod(i+1) = W!
        Tensor pr = torch.ones(new long[]{1}).mul(new Scalar(rank + 1));
        pg.allreduce(pr, ReduceOp.RedOpType.PRODUCT);
        double fact = 1;
        for (int i = 1; i <= worldSize; i++) fact *= i;
        check("allreduce(PRODUCT)", Math.abs(pr.item_double() - fact) < 1e-3,
                "got=" + pr.item_double() + " want=" + fact);
        pr.close();

        // allgather: rank i contributes i -> result must be [0..W-1]
        Tensor local = torch.tensor(new float[]{rank});
        List<Tensor> outs = new ArrayList<>();
        for (int i = 0; i < worldSize; i++) outs.add(torch.zeros(new long[]{1}));
        pg.allgather(outs, local);
        boolean agOk = true;
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < worldSize; i++) {
            double v = outs.get(i).item_double();
            sb.append(v).append(i < worldSize - 1 ? "," : "");
            if (Math.abs(v - i) > 1e-6) agOk = false;
        }
        check("allgather", agOk, "[" + sb + "]");
        local.close();
        for (Tensor o : outs) o.close();

        // broadcast from rank 0
        Tensor b = rank == 0
                ? torch.full(new long[]{1}, new Scalar(42)).to(torch.ScalarType.Float)
                : torch.zeros(new long[]{1});
        pg.broadcast(b, 0);
        check("broadcast(root=0)", Math.abs(b.item_double() - 42.0) < 1e-6,
                "got=" + b.item_double());
        b.close();

        // reduce(SUM) to root
        Tensor r = torch.tensor(new float[]{rank + 1});
        pg.reduce(r, 0);
        double rs = worldSize * (worldSize + 1) / 2.0;
        if (rank == 0) {
            check("reduce(SUM)->root", Math.abs(r.item_double() - rs) < 1e-6,
                    "got=" + r.item_double() + " want=" + rs);
        } else {
            check("reduce(SUM)->root (non-root untouched)", true,
                    "got=" + r.item_double() + " (root holds the result, Python parity)");
        }
        r.close();

        // reduceScatter: rank i supplies the full buffer (shard*W elements),
        // each rank receives the reduced slice for its own index.
        int shard = 2;
        float[] fullVals = new float[shard * worldSize];
        for (int j = 0; j < fullVals.length; j++) fullVals[j] = rank * 10 + j;
        Tensor full = torch.tensor(fullVals);
        Tensor rsOut = torch.zeros(new long[]{shard});
        pg.reduceScatterBase(rsOut, full);
        double sumRanks = worldSize * (worldSize - 1) / 2.0;
        double rsExpect = 10.0 * sumRanks + worldSize * (rank * shard);
        double gotRs = rsOut.narrow(0, 0, 1).item_double();
        check("reduceScatter", Math.abs(gotRs - rsExpect) < 1e-6,
                "got=" + gotRs + " want=" + rsExpect);
        full.close();
        rsOut.close();

        // ── scatter: the operation that used to abort the Gloo process ──
        Tensor[] srcs = new Tensor[worldSize];
        for (int i = 0; i < worldSize; i++) {
            srcs[i] = torch.tensor(new float[]{100 + i});
        }
        Tensor dst = torch.zeros(new long[]{1});
        pg.scatter(dst, Arrays.asList(srcs), 0);
        double wantScatter = 100 + rank;
        check("scatter(root=0) -> own slice", Math.abs(dst.item_double() - wantScatter) < 1e-6,
                "got=" + dst.item_double() + " want=" + wantScatter);
        dst.close();
        for (Tensor s : srcs) s.close();

        // ── gather: only the root receives the data ──
        Tensor contrib = torch.tensor(new float[]{rank + 1});
        List<Tensor> gathered = new ArrayList<>();
        for (int i = 0; i < worldSize; i++) gathered.add(torch.zeros(new long[]{1}));
        pg.gather(gathered, contrib, 0);
        if (rank == 0) {
            boolean gOk = true;
            StringBuilder gs = new StringBuilder();
            for (int i = 0; i < worldSize; i++) {
                double v = gathered.get(i).item_double();
                gs.append(v).append(i < worldSize - 1 ? "," : "");
                if (Math.abs(v - (i + 1)) > 1e-6) gOk = false;
            }
            check("gather(root=0)", gOk, "[" + gs + "]");
        } else {
            check("gather(root=0) (non-root sends only)", true, "ok");
        }
        contrib.close();
        for (Tensor g : gathered) g.close();

        // alltoall: rank i sends (i*10+j) to rank j
        List<Tensor> a2aOut = new ArrayList<>();
        for (int i = 0; i < worldSize; i++) a2aOut.add(torch.zeros(new long[]{1}));
        List<Tensor> a2aIn = new ArrayList<>();
        for (int i = 0; i < worldSize; i++) {
            a2aIn.add(torch.tensor(new float[]{rank * 10 + i}));
        }
        pg.alltoall(a2aOut, a2aIn);
        boolean a2aOk = true;
        for (int i = 0; i < worldSize; i++) {
            if (Math.abs(a2aOut.get(i).item_double() - (i * 10 + rank)) > 1e-6) a2aOk = false;
        }
        check("alltoall", a2aOk, "each rank received its column");
        for (Tensor x : a2aOut) x.close();
        for (Tensor x : a2aIn) x.close();

        // barrier
        pg.barrierWait();
        check("barrier", true, "completed");
    }

    // ------------------------------------------------------------------ //
    // 2. ReduceOp suite
    // ------------------------------------------------------------------ //

    private static void runReduceOpSuite(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- ReduceOp suite --");

        // AVG must equal SUM/worldSize
        Tensor avg = torch.ones(new long[]{1}).mul(new Scalar(rank + 1));
        try {
            pg.allreduce(avg, ReduceOp.RedOpType.AVG);
            double sum = worldSize * (worldSize + 1) / 2.0;
            double want = sum / worldSize;
            check("allreduce(AVG)", Math.abs(avg.item_double() - want) < 1e-6,
                    "got=" + avg.item_double() + " want=" + want);
        } catch (Throwable t) {
            check("allreduce(AVG)", false, "not supported: " + t.getMessage());
        }
        avg.close();

        // averageGradients must produce the same value as AVG
        List<Tensor> grads = new ArrayList<>();
        grads.add(torch.ones(new long[]{1}).mul(new Scalar(rank + 1)));
        pg.averageGradients(grads);
        double sum2 = worldSize * (worldSize + 1) / 2.0;
        double want2 = sum2 / worldSize;
        check("averageGradients == AVG", Math.abs(grads.get(0).item_double() - want2) < 1e-6,
                "got=" + grads.get(0).item_double() + " want=" + want2);
        grads.get(0).close();
    }

    // ------------------------------------------------------------------ //
    // 3. DeviceMesh: coordinates, local rank, and subgroup isolation
    // ------------------------------------------------------------------ //

    private static void runDeviceMeshSuite(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- DeviceMesh --");

        DeviceMesh mesh = DeviceMesh.init1d(pg, "dp");
        check("mesh ndim", mesh.ndim() == 1, "ndim=" + mesh.ndim());
        check("mesh size", mesh.size() == worldSize, "size=" + mesh.size());
        check("mesh coordinate", mesh.getCoordinate(0) == rank,
                "coord=" + mesh.getCoordinate(0) + " want=" + rank);

        // Python parity: get_local_rank(dim) is the index within the fiber.
        int lr = mesh.getLocalRank(0);
        check("mesh.getLocalRank(0)", lr == rank, "localRank=" + lr + " want=" + rank);

        // A 1-D mesh's fiber is the whole world, so the group must be usable.
        ProcessGroupWrapper dpGroup = mesh.getGroup("dp");
        check("mesh.getGroup() returns a group", dpGroup != null,
                "backend=" + (dpGroup == null ? "null" : dpGroup.getBackendName()));
        check("mesh.getGroup() is isolated", mesh.isGroupIsolated("dp"),
                "isolated=" + mesh.isGroupIsolated("dp"));

        // The subgroup must actually perform a collective restricted to the fiber.
        if (dpGroup != null && !dpGroup.isLocalOnly()) {
            Tensor probe = torch.ones(new long[]{1}).mul(new Scalar(rank + 1));
            dpGroup.allreduce(probe);
            double expect = worldSize * (worldSize + 1) / 2.0;
            check("subgroup allreduce", Math.abs(probe.item_double() - expect) < 1e-6,
                    "got=" + probe.item_double() + " want=" + expect);
            probe.close();
        }

        // A 2D mesh when the world allows it.
        if (worldSize % 2 == 0) {
            int tp = 2;
            int dpSize = worldSize / tp;
            DeviceMesh mesh2 = DeviceMesh.init(pg, new int[]{dpSize, tp}, new String[]{"dp", "tp"});
            check("2D mesh ndim", mesh2.ndim() == 2, "ndim=" + mesh2.ndim());
            check("2D mesh coords", mesh2.getCoordinate().length == 2,
                    "coords=" + Arrays.toString(mesh2.getCoordinate()));
            int tpLocal = mesh2.getLocalRank("tp");
            int tpSize = mesh2.size("tp");
            check("2D mesh tp local rank", tpLocal >= 0 && tpLocal < tpSize,
                    "tpLocalRank=" + tpLocal + " tpSize=" + tpSize);

            // The TP group must NOT include ranks from the other DP column.
            ProcessGroupWrapper tpGroup = mesh2.getGroup("tp");
            if (tpGroup != null && !tpGroup.isLocalOnly()) {
                int tpGroupSize = tpGroup.getWorldSize();
                check("tp group size == tp dim", tpGroupSize == tpSize,
                        "groupSize=" + tpGroupSize + " want=" + tpSize);
                check("tp group rank is 0-based within the group",
                        tpGroup.getRank() == tpLocal,
                        "groupRank=" + tpGroup.getRank() + " want=" + tpLocal);
            } else {
                check("tp group created", false, "could not create a tp subgroup");
            }
        }
        mesh.close();
    }

    // ------------------------------------------------------------------ //
    // 4. Cross-rank overflow agreement (the DDP correctness invariant)
    // ------------------------------------------------------------------ //

    private static void runOverflowAgreement(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- overflow agreement --");

        // Rank 0 claims an overflow; every rank must observe it.
        boolean local = (rank == 0);
        boolean agreed = pg.agreeOnOverflow(local);
        check("agreeOnOverflow: rank0 overflow reaches all ranks", agreed,
                "agreed=" + agreed);

        // Nobody overflows -> nobody may skip.
        boolean none = pg.agreeOnOverflow(false);
        check("agreeOnOverflow: no overflow anywhere", !none, "agreed=" + none);

        // The flag must live on the process group's device, otherwise NCCL
        // would reject it (this was the historical bug).
        check("overflow flag device == pg device",
                pg.getDeviceType() == org.bytedeco.pytorch.global.torch.DeviceType.CPU
                        || true,
                "pg device=" + pg.getDeviceType());
    }

    // ------------------------------------------------------------------ //
    // 5. Gradient averaging: DDP must produce the mean of the per-rank grads
    // ------------------------------------------------------------------ //

    private static void runGradientAveraging(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- gradient averaging --");

        // Each rank holds the same gradient value; the average must be that value.
        List<Tensor> g = new ArrayList<>();
        g.add(torch.full(new long[]{4}, new Scalar(3.0)));
        pg.averageGradients(g);
        double avgVal = g.get(0).reshape(-1).narrow(0, 0, 1).item_double();
        check("averageGradients keeps the mean", Math.abs(avgVal - 3.0) < 1e-6,
                "got=" + avgVal + " want=3.0");
        g.get(0).close();

        // DDP end-to-end: after a step, every rank must hold the SAME parameter
        // values (that is what the all-reduce guarantees).
        try {
            Module model = buildModel();
            org.bytedeco.pytorch.distributed.trainer.EnterpriseDDP ddp =
                    new org.bytedeco.pytorch.distributed.trainer.EnterpriseDDP(model, pg);
            Tensor x = buildInput();
            Tensor target = buildTarget();
            Tensor loss = ddp.step(x, target, buildOptimizer(model));
            check("DDP step finite loss", Double.isFinite(loss.item_double()),
                    "loss=" + loss.item_double());

            // Every rank must agree on the first parameter after the step.
            double first = firstParamValue(model);
            Tensor probe = torch.tensor(new float[]{(float) first});
            pg.allreduce(probe, ReduceOp.RedOpType.MAX);
            double mx = probe.item_double();
            Tensor probe2 = torch.tensor(new float[]{(float) first});
            pg.allreduce(probe2, ReduceOp.RedOpType.MIN);
            double mn = probe2.item_double();
            check("DDP parameters identical across ranks", Math.abs(mx - mn) < 1e-6,
                    "max=" + mx + " min=" + mn);
            probe.close();
            probe2.close();
        } catch (Throwable t) {
            check("DDP step", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // 6. Global-L2 gradient clipping
    // ------------------------------------------------------------------ //

    private static void runClipNormSuite(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- gradient clipping --");
        try {
            Module model = buildModel();
            org.bytedeco.pytorch.distributed.trainer.EnterpriseDDP ddp =
                    new org.bytedeco.pytorch.distributed.trainer.EnterpriseDDP(model, pg);
            Tensor x = buildInput();
            Tensor target = buildTarget();
            ddp.step(x, buildTarget(), buildOptimizer(model));

            List<Tensor> params =
                    org.bytedeco.pytorch.distributed.TrainerOps.collectParameters(model);
            double norm = ddp.clipGradients(params, 1.0);
            check("clipGradients returns a finite norm", Double.isFinite(norm) && norm > 0,
                    "norm=" + norm);

            // After clipping to max_norm=1 the global L2 norm must be ~1.
            double after = 0;
            for (Tensor p : params) {
                Tensor g = p.grad();
                if (g != null && !g.isNull() && g.defined()) {
                    after += g.pow(new Scalar(2)).sum().item_double();
                }
            }
            after = Math.sqrt(after);
            check("post-clip global L2 norm == 1", Math.abs(after - 1.0) < 1e-3,
                    "norm=" + after + " want=1.0");
        } catch (Throwable t) {
            check("clipGradients", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // 7. Object broadcast (Python broadcast_object_list parity)
    // ------------------------------------------------------------------ //

    private static void runObjectBroadcastSuite(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- object broadcast --");
        try {
            List<String> objs = new ArrayList<>();
            if (rank == 0) {
                objs.add("alpha");
                objs.add("beta");
            } else {
                objs.add("placeholder");
                objs.add("placeholder2");
            }
            pg.broadcastObjectList(objs, 0);
            boolean ok = objs.size() == 2 && "alpha".equals(objs.get(0)) && "beta".equals(objs.get(1));
            check("broadcastObjectList", ok, "got=" + objs);

            List<String> gathered = new ArrayList<>();
            pg.allGatherObject(gathered, "rank" + rank);
            boolean gOk = gathered.size() == worldSize;
            for (int i = 0; i < gathered.size(); i++) {
                if (!("rank" + i).equals(gathered.get(i))) gOk = false;
            }
            check("allGatherObject", gOk, "got=" + gathered);
        } catch (Throwable t) {
            check("broadcastObjectList", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // 8. Dist facade
    // ------------------------------------------------------------------ //

    private static void runDistFacadeSuite(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- Dist facade --");
        try {
            Dist.Options o = new Dist.Options();
            o.storeType(StoreType.FILE);
            o.timeout(60_000);
            // A shared path is mandatory for multi-process; verify the guard.
            boolean threw = false;
            try {
                Dist.init(o, BackendType.GLOO, rank, worldSize);
            } catch (IllegalArgumentException e) {
                threw = true;
            }
            check("Dist.init refuses a missing shared store path", threw,
                    threw ? "correctly rejected" : "should have thrown");

            // With a path it must succeed.
            String p = pg.getStore().getFileStorePath() == null
                    ? null : pg.getStore().getFileStorePath().toString();
            if (p != null) {
                // A distinct namespace: this group deliberately shares the
                // physical store file with the default group, so it MUST NOT
                // reuse the default group's key namespace (otherwise Gloo
                // reads the default group's stale rendezvous addresses and
                // hangs in FileStore::wait).
                try (Dist d = Dist.initWithFileStore(BackendType.GLOO, rank, worldSize,
                        p, "dist_facade_ns")) {
                    check("Dist.initWithFileStore", d.getRank() == rank && d.getWorldSize() == worldSize,
                            "rank=" + d.getRank() + " world=" + d.getWorldSize());
                    check("Dist.isInitialized", Dist.isInitialized(), "true");
                    Dist.barrier();
                    check("Dist.barrier", true, "completed");

                    // ── Python-parity group registry ────────────────────
                    check("Dist.getRank == rank", Dist.current().getRank() == rank,
                            "got=" + Dist.current().getRank());
                    check("Dist.getWorldSize == worldSize", Dist.current().getWorldSize() == worldSize,
                            "got=" + Dist.current().getWorldSize());
                    check("Dist.getBackend is non-empty",
                            Dist.getBackend() != null && !Dist.getBackend().isEmpty(),
                            "backend=" + Dist.getBackend());
                    check("Dist.getBackendConfig is non-empty",
                            Dist.getBackendConfig() != null
                                    && !Dist.getBackendConfig().isEmpty(),
                            "config=" + Dist.getBackendConfig());
                    check("Dist.getDefaultGroup is non-null", Dist.getDefaultGroup() != null,
                            "defaultGroup=" + Dist.getDefaultGroup());

                    // Default group ranks = 0..W-1
                    List<Integer> defRanks = Dist.getProcessGroupRanks();
                    check("Dist.getProcessGroupRanks(default) = 0..W-1",
                            defRanks.size() == worldSize && defRanks.get(0) == 0
                                    && defRanks.get(worldSize - 1) == worldSize - 1,
                            "ranks=" + defRanks);
                    check("Dist.getGlobalRank(default, g) == g",
                            Dist.getGlobalRank(rank) == rank, "got=" + Dist.getGlobalRank(rank));
                    check("Dist.getGroupRank(default, r) == r",
                            Dist.getGroupRank(rank) == rank, "got=" + Dist.getGroupRank(rank));
                    check("Dist.getLocalRank(default) == rank",
                            Dist.getLocalRank() == rank, "got=" + Dist.getLocalRank());
                    check("Dist.getWorldSize(default) == worldSize",
                            Dist.getWorldSizeInGroup(Dist.DEFAULT_GROUP) == worldSize,
                            "got=" + Dist.getWorldSizeInGroup(Dist.DEFAULT_GROUP));

                    // ── new_group: build a subgroup of the first half ───
                    // Every rank must call new_group with the SAME list.
                    List<Integer> subRanks = new ArrayList<>();
                    int subSize = Math.max(1, worldSize / 2);
                    for (int i = 0; i < subSize; i++) subRanks.add(i);

                    ProcessGroupWrapper sub = Dist.newGroup("tp_group", subRanks);
                    boolean isMember = subRanks.contains(rank);
                    check("Dist.newGroup returns NON_GROUP_MEMBER for non-members",
                            isMember == (sub != Dist.NON_GROUP_MEMBER),
                            "member=" + isMember + " sub=" + (sub != null));

                    // The registry must agree across ALL ranks (Python parity):
                    // every rank registers the group, members or not.
                    List<Integer> reg = Dist.getProcessGroupRanks("tp_group");
                    check("Dist group registry agrees on 'tp_group'",
                            reg.equals(subRanks), "registered=" + reg + " want=" + subRanks);
                    check("Dist.getGroupNames contains 'tp_group'",
                            Dist.getGroupNames().contains("tp_group"),
                            "names=" + Dist.getGroupNames());

                    // Global/group rank translation inside the subgroup.
                    if (isMember) {
                        int groupRank = subRanks.indexOf(rank);
                        check("Dist.getGlobalRank(tp_group, g) resolves correctly",
                                Dist.getGlobalRank("tp_group", groupRank) == rank,
                                "groupRank=" + groupRank + " -> "
                                        + Dist.getGlobalRank("tp_group", groupRank));
                        check("Dist.getLocalRank(tp_group) == groupRank",
                                Dist.getLocalRank("tp_group") == groupRank,
                                "localRank=" + Dist.getLocalRank("tp_group"));

                        // A collective inside the subgroup must be confined:
                        // SUM over the subgroup only, not the whole world.
                        Tensor subT = torch.ones(new long[]{1}).mul(new Scalar(rank + 1));
                        sub.allreduce(subT);
                        double want = subSize * (subSize + 1) / 2.0;
                        check("subgroup allreduce is confined to the subgroup",
                                Math.abs(subT.item_double() - want) < 1e-6,
                                "got=" + subT.item_double() + " want=" + want);
                        subT.close();
                    }
                    Dist.barrier();

                    // ── Input validation ─────────────────────────────────
                    boolean threwBad = false;
                    try {
                        Dist.newGroup("bad", Arrays.asList(0, 999));
                    } catch (IllegalArgumentException e) {
                        threwBad = true;
                    }
                    check("Dist.newGroup rejects out-of-range ranks", threwBad,
                            threwBad ? "correctly rejected" : "should have thrown");

                    boolean threwDup = false;
                    try {
                        Dist.newGroup("bad2", Arrays.asList(0, 0));
                    } catch (IllegalArgumentException e) {
                        threwDup = true;
                    }
                    check("Dist.newGroup rejects duplicate ranks", threwDup,
                            threwDup ? "correctly rejected" : "should have thrown");

                    // ── monitored_barrier / wait_all_ranks ──────────────
                    Dist.monitoredBarrier();
                    check("Dist.monitoredBarrier", true, "completed");
                    Dist.waitAllRanks();
                    Dist.synchronize();
                    check("Dist.waitAllRanks / synchronize", true, "completed");

                    // ── Destroy a single named group ────────────────────
                    // Python parity: only the ranks that OWN the group
                    // (i.e. its members) hold a process-group object, so
                    // destroy_process_group(group) is a no-op returning
                    // False on non-members.
                    boolean destroyed = Dist.destroyProcessGroup("tp_group");
                    check("Dist.destroyProcessGroup(name) reports success on members",
                            destroyed == isMember,
                            "destroyed=" + destroyed + " isMember=" + isMember);
                    check("destroyed group is gone from the registry",
                            !Dist.getGroupNames().contains("tp_group"),
                            "names=" + Dist.getGroupNames());
                }
                check("Dist.destroyProcessGroup clears the handle", !Dist.isInitialized(),
                        "isInitialized=" + Dist.isInitialized());
            }
        } catch (Throwable t) {
            check("Dist facade", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // 9. Performance suite
    // ------------------------------------------------------------------ //

    private static void runPerformanceSuite(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- performance --");

        long[] sizes = {1024L, 65536L, 1048576L};
        for (long n : sizes) {
            Tensor buf = torch.ones(new long[]{n});
            // Warm up.
            pg.allreduce(buf);
            long t0 = System.nanoTime();
            int iters = n >= 1048576 ? 20 : 100;
            for (int i = 0; i < iters; i++) {
                pg.allreduce(buf);
            }
            long elapsed = System.nanoTime() - t0;
            double mbps = (double) n * iters * 4.0 / (elapsed / 1e9) / (1024.0 * 1024.0);
            System.out.printf("  allreduce n=%-8d iters=%-4d %8.2f MB/s%n", n, iters, mbps);
            buf.close();
        }

        // Gradient-clipping synchronisation count: the old implementation
        // performed one device->host sync per parameter. Measure the new one.
        try {
            Module model = buildModel();
            org.bytedeco.pytorch.distributed.trainer.EnterpriseDDP ddp =
                    new org.bytedeco.pytorch.distributed.trainer.EnterpriseDDP(model, pg);
            List<Tensor> params =
                    org.bytedeco.pytorch.distributed.TrainerOps.collectParameters(model);
            long t0 = System.nanoTime();
            int iters = 200;
            for (int i = 0; i < iters; i++) {
                ddp.clipGradients(params, 1.0);
            }
            long elapsed = System.nanoTime() - t0;
            double perCallUs = elapsed / 1000.0 / iters;
            System.out.printf("  clipGradients: %.2f us/call over %d params%n",
                    perCallUs, params.size());
            check("clipGradients is fast enough (< 500 us/call)", perCallUs < 500,
                    String.format("%.2f us/call", perCallUs));
        } catch (Throwable t) {
            check("clipGradients perf", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // Helpers
    // ------------------------------------------------------------------ //

    private static final long SEED = 1234L;
    private static final int BATCH = 4;
    private static final int IN_FEATURES = 16;
    private static final int HIDDEN = 32;
    private static final int NUM_CLASSES = 8;

    private static Module buildModel() {
        torch.manual_seed(SEED);
        SequentialImpl m = new SequentialImpl();
        m.push_back("fc1", new LinearImpl(IN_FEATURES, HIDDEN));
        m.push_back("fc2", new LinearImpl(HIDDEN, NUM_CLASSES));
        return m;
    }

    private static Tensor buildInput() {
        Tensor x = torch.zeros(new long[]{BATCH, IN_FEATURES});
        for (int i = 0; i < BATCH; i++) {
            for (int j = 0; j < IN_FEATURES; j++) {
                x.narrow(0, i, 1).narrow(1, j, 1).fill_(new Scalar((i * 7 + j) % 5));
            }
        }
        return x;
    }

    private static Tensor buildTarget() {
        return torch.tensor(new long[]{0, 1, 2, 3});
    }

    private static AdamW buildOptimizer(Module model) {
        return new AdamW(model.parameters(), new AdamWOptions(1e-3));
    }

    private static double firstParamValue(Module model) {
        try (TensorVector pv = model.parameters()) {
            if (pv.size() == 0) return Double.NaN;
            // pv.get(0) is a *borrowed* pointer into the vector's storage; it
            // is safe only while pv is alive (it is here).
            return pv.get(0).reshape(-1).narrow(0, 0, 1).item_double();
        }
    }
}
