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

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Multi-dimensional device mesh (Java topology layer).
 *
 * <p>Not a binding of PyTorch 2.x C++ {@code DeviceMesh} — rank coordinates and
 * named dimensions over an existing {@link ProcessGroupWrapper}. Sub-meshes
 * share the parent process group; dimension-local collectives use the full
 * group with rank filtering helpers, or callers may construct dedicated
 * subgroups externally.
 *
 * <pre>{@code
 * // 1D DP mesh over all ranks
 * DeviceMesh mesh = DeviceMesh.init(pg, new int[]{worldSize}, new String[]{"dp"});
 *
 * // 2D: dp * tp == worldSize
 * DeviceMesh mesh2 = DeviceMesh.init(pg, new int[]{dp, tp}, new String[]{"dp", "tp"});
 * DeviceMesh tpMesh = mesh2.get("tp");
 * }</pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class DeviceMesh implements AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private final ProcessGroupWrapper processGroup;
    private final int[] meshShape;
    private final String[] dimNames;
    private final int[] coords;          // this rank's coordinate per dim
    private final int ndim;
    private final Map<String, Integer> nameToDim = new HashMap<>();
    /** Optional parent mesh when this is a sliced view. */
    private final DeviceMesh parent;
    private final int sliceDim;          // -1 if root
    private final int[] globalRanks;     // ranks belonging to this (sub)mesh
    /** Cached real subgroups per mesh dimension (lazily created by getGroup). */
    private final ProcessGroupWrapper[] groups;
    /** Whether the group for a dimension is a real subgroup (not a fallback). */
    private final boolean[] isolated;
    private final Object groupLock = new Object();

    protected DeviceMesh(
            ProcessGroupWrapper processGroup,
            int[] meshShape,
            String[] dimNames,
            DeviceMesh parent,
            int sliceDim,
            int[] globalRanks) {
        this.processGroup = Objects.requireNonNull(processGroup, "processGroup");
        this.meshShape = meshShape.clone();
        this.dimNames = dimNames.clone();
        this.ndim = meshShape.length;
        this.parent = parent;
        this.sliceDim = sliceDim;
        this.globalRanks = globalRanks.clone();
        this.groups = new ProcessGroupWrapper[meshShape.length];
        this.isolated = new boolean[meshShape.length];

        if (dimNames.length != meshShape.length) {
            throw new IllegalArgumentException("meshShape and dimNames length mismatch");
        }
        long product = 1;
        for (int s : meshShape) {
            if (s <= 0) throw new IllegalArgumentException("mesh dim must be > 0");
            product *= s;
        }
        if (parent == null && product != processGroup.getWorldSize()) {
            throw new IllegalArgumentException(
                    "product(meshShape)=" + product + " != worldSize=" + processGroup.getWorldSize());
        }
        for (int i = 0; i < dimNames.length; i++) {
            if (dimNames[i] == null || dimNames[i].isEmpty()) {
                throw new IllegalArgumentException("dim name empty at " + i);
            }
            if (nameToDim.put(dimNames[i], i) != null) {
                throw new IllegalArgumentException("duplicate dim name: " + dimNames[i]);
            }
        }
        int rank = processGroup.getRank();
        this.coords = rankToCoords(indexOfRank(rank), meshShape);
    }

    /**
     * Initialize a root mesh spanning the entire process group.
     *
     * @param pg        process group (world)
     * @param meshShape sizes per dimension; product must equal {@code pg.getWorldSize()}
     * @param dimNames  names aligned with {@code meshShape} (e.g. {@code "dp"}, {@code "tp"})
     */
    public static DeviceMesh init(ProcessGroupWrapper pg, int[] meshShape, String[] dimNames) {
        int[] ranks = new int[pg.getWorldSize()];
        for (int i = 0; i < ranks.length; i++) ranks[i] = i;
        return new DeviceMesh(pg, meshShape, dimNames, null, -1, ranks);
    }

    /** 1D mesh named {@code "dp"} over all ranks. */
    public static DeviceMesh init1d(ProcessGroupWrapper pg) {
        return init(pg, new int[]{pg.getWorldSize()}, new String[]{"dp"});
    }

    /** 1D mesh with custom dim name. */
    public static DeviceMesh init1d(ProcessGroupWrapper pg, String dimName) {
        return init(pg, new int[]{pg.getWorldSize()}, new String[]{dimName});
    }

    /**
     * 2D mesh for DP×TP hybrid: {@code dpSize * tpSize == worldSize}.
     */
    public static DeviceMesh initDpTp(ProcessGroupWrapper pg, int tpSize) {
        int world = pg.getWorldSize();
        if (tpSize <= 0 || world % tpSize != 0) {
            throw new IllegalArgumentException(
                    "worldSize=" + world + " not divisible by tpSize=" + tpSize);
        }
        int dpSize = world / tpSize;
        return init(pg, new int[]{dpSize, tpSize}, new String[]{"dp", "tp"});
    }

    /** Sub-mesh along a named dimension (logical view; shares parent PG). */
    public DeviceMesh get(String dimName) {
        Integer d = nameToDim.get(dimName);
        if (d == null) {
            throw new IllegalArgumentException("unknown dim: " + dimName + " in " + Arrays.toString(dimNames));
        }
        return get(d);
    }

    /**
     * Sub-mesh for dimension {@code dim}: all ranks that share this rank's
     * coordinates on every other dimension (the fiber along {@code dim}).
     *
     * <p><b>⚠ The returned sub-mesh shares the parent's process group.</b> Its
     * collectives therefore run over the <b>whole world</b>, not over the
     * fiber. For a 2D DP×TP mesh this means a collective issued "on the tp
     * dimension" would actually cross the DP boundary — a correctness bug.
     * Use {@link #getGroup(String)} / {@link #getGroup(int)} to obtain a
     * <b>real</b> subgroup when that matters.</p>
     */
    public DeviceMesh get(int dim) {
        if (dim < 0 || dim >= ndim) {
            throw new IllegalArgumentException("dim out of range: " + dim);
        }
        // Collect global ranks in the same fiber
        int[] my = coords;
        java.util.ArrayList<Integer> fiber = new java.util.ArrayList<>();
        for (int gr : globalRanks) {
            int localIdx = indexOfRank(gr);
            if (localIdx < 0) continue;
            int[] c = rankToCoords(localIdx, meshShape);
            boolean same = true;
            for (int d = 0; d < ndim; d++) {
                if (d == dim) continue;
                if (c[d] != my[d]) {
                    same = false;
                    break;
                }
            }
            if (same) fiber.add(gr);
        }
        int[] subRanks = fiber.stream().mapToInt(Integer::intValue).toArray();
        int[] subShape = new int[]{meshShape[dim]};
        String[] subNames = new String[]{dimNames[dim]};
        return new DeviceMesh(processGroup, subShape, subNames, this, dim, subRanks);
    }

    /**
     * The <b>real</b> process group for a mesh dimension.
     *
     * <p>Python parity: {@code mesh.get_group("dp")} — this is the API every
     * 2D-parallel (DP×TP / DP×PP) implementation depends on. Without a genuine
     * subgroup, a tensor-parallel collective would silently cross the
     * data-parallel boundary and corrupt the reduction.</p>
     *
     * <p>The subgroup is created by splitting the parent's backend
     * ({@link ProcessGroupWrapper#trySplitGroup(java.util.List)}). When the
     * backend cannot split, this method falls back to the parent group and
     * reports that fact through {@link #isGroupIsolated(int)} — callers that
     * need strict isolation should assert it.</p>
     *
     * <p>The returned group is <b>cached</b>: calling this twice for the same
     * dimension returns the same object, so it is safe to use in a hot loop.
     * The caller owns the lifecycle of the returned wrapper
     * (see {@link #closeGroups()}).</p>
     *
     * @param dimName the dimension name, e.g. {@code "tp"}
     * @return the process group covering this rank's fiber along the dimension
     */
    public ProcessGroupWrapper getGroup(String dimName) {
        Integer d = nameToDim.get(dimName);
        if (d == null) {
            throw new IllegalArgumentException(
                    "unknown dim: " + dimName + " in " + Arrays.toString(dimNames));
        }
        return getGroup(d);
    }

    /** The real process group for a mesh dimension (by index). */
    public ProcessGroupWrapper getGroup(int dim) {
        if (dim < 0 || dim >= ndim) {
            throw new IllegalArgumentException("dim out of range: " + dim);
        }
        ProcessGroupWrapper cached = groups[dim];
        if (cached != null) {
            return cached;
        }
        synchronized (groupLock) {
            if (groups[dim] != null) {
                return groups[dim];
            }
            // The ranks of this rank's fiber along `dim`.
            java.util.List<Integer> fiber = new java.util.ArrayList<>();
            DeviceMesh fiberMesh = get(dim);
            for (int r : fiberMesh.globalRanks()) {
                fiber.add(r);
            }
            ProcessGroupWrapper sub = processGroup.trySplitGroup(fiber);
            if (sub == null) {
                // Splitting unsupported: fall back to the parent group. The
                // dimension is then NOT isolated — record that fact.
                sub = processGroup;
                isolated[dim] = false;
            } else {
                isolated[dim] = true;
            }
            groups[dim] = sub;
            return sub;
        }
    }

    /**
     * Whether the group for {@code dim} is a <b>real</b> subgroup rather than a
     * fallback to the parent world group.
     *
     * <p>{@code false} means collectives on this dimension would cross the
     * mesh boundary — a correctness hazard for 2D parallelism.</p>
     */
    public boolean isGroupIsolated(int dim) {
        if (dim < 0 || dim >= ndim) {
            throw new IllegalArgumentException("dim out of range: " + dim);
        }
        return isolated[dim];
    }

    /** Whether the group for {@code dimName} is a real subgroup. */
    public boolean isGroupIsolated(String dimName) {
        Integer d = nameToDim.get(dimName);
        if (d == null) {
            throw new IllegalArgumentException("unknown dim: " + dimName);
        }
        return isGroupIsolated(d);
    }

    /**
     * Python parity: {@code mesh.get_all_groups()}.
     *
     * <p>Returns one process group per mesh dimension (this rank's fiber
     * along each dimension).</p>
     */
    public java.util.List<ProcessGroupWrapper> getAllGroups() {
        java.util.List<ProcessGroupWrapper> out = new java.util.ArrayList<>(ndim);
        for (int d = 0; d < ndim; d++) {
            out.add(getGroup(d));
        }
        return out;
    }

    /**
     * Python parity: {@code mesh.get_local_rank(mesh_dim)}.
     *
     * <p>The index of this rank <b>within its fiber</b> along the given
     * dimension. This differs from {@link #localRank()}, which is the index
     * within the whole mesh.</p>
     *
     * @param dim the mesh dimension
     * @return the rank's position inside the fiber, or -1 if it is not a member
     */
    public int getLocalRank(int dim) {
        if (dim < 0 || dim >= ndim) {
            throw new IllegalArgumentException("dim out of range: " + dim);
        }
        DeviceMesh fiber = get(dim);
        int[] ranks = fiber.globalRanks();
        for (int i = 0; i < ranks.length; i++) {
            if (ranks[i] == processGroup.getRank()) {
                return i;
            }
        }
        return -1;
    }

    /** Python parity: {@code mesh.get_local_rank("tp")}. */
    public int getLocalRank(String dimName) {
        Integer d = nameToDim.get(dimName);
        if (d == null) {
            throw new IllegalArgumentException("unknown dim: " + dimName);
        }
        return getLocalRank(d);
    }

    /**
     * Close the subgroups created by {@link #getGroup(String)}.
     *
     * <p>Only the groups this mesh actually created are closed; a fallback to
     * the parent group is left alone.</p>
     */
    public void closeGroups() {
        synchronized (groupLock) {
            for (int d = 0; d < ndim; d++) {
                ProcessGroupWrapper g = groups[d];
                if (g != null && g != processGroup && g.isSubgroup()) {
                    try { g.close(); } catch (Throwable ignored) { }
                }
                groups[d] = null;
            }
        }
    }

    public ProcessGroupWrapper processGroup() { return processGroup; }
    public int[] meshShape() { return meshShape.clone(); }
    public String[] dimNames() { return dimNames.clone(); }
    public int ndim() { return ndim; }
    public int size() { return globalRanks.length; }
    public int size(int dim) { return meshShape[dim]; }
    public int size(String dimName) { return meshShape[nameToDim.get(dimName)]; }
    public int[] getCoordinate() { return coords.clone(); }
    public int getCoordinate(int dim) { return coords[dim]; }
    public int getCoordinate(String dimName) { return coords[nameToDim.get(dimName)]; }
    public int[] globalRanks() { return globalRanks.clone(); }
    public boolean containsRank(int rank) {
        for (int r : globalRanks) if (r == rank) return true;
        return false;
    }
    public int getRank() { return processGroup.getRank(); }
    public DeviceMesh parent() { return parent; }
    public int sliceDim() { return sliceDim; }

    /** Local index of this rank inside {@link #globalRanks()}, or -1. */
    public int localRank() {
        return indexOfRank(processGroup.getRank());
    }

    private int indexOfRank(int rank) {
        for (int i = 0; i < globalRanks.length; i++) {
            if (globalRanks[i] == rank) return i;
        }
        // Root mesh: global rank == index when ranks are 0..N-1 identity
        if (parent == null && rank >= 0 && rank < globalRanks.length && globalRanks[rank] == rank) {
            return rank;
        }
        return -1;
    }

    /** Row-major coords from flat local index. */
    static int[] rankToCoords(int flat, int[] shape) {
        if (flat < 0) flat = 0;
        int[] c = new int[shape.length];
        int x = flat;
        for (int d = shape.length - 1; d >= 0; d--) {
            c[d] = x % shape[d];
            x /= shape[d];
        }
        return c;
    }

    static int coordsToRank(int[] coords, int[] shape) {
        int flat = 0;
        for (int d = 0; d < shape.length; d++) {
            flat = flat * shape[d] + coords[d];
        }
        return flat;
    }

    @Override
    public String toString() {
        return "DeviceMesh{shape=" + Arrays.toString(meshShape)
                + ", names=" + Arrays.toString(dimNames)
                + ", coords=" + Arrays.toString(coords)
                + ", ranks=" + Arrays.toString(globalRanks)
                + ", pgRank=" + processGroup.getRank() + '}';
    }

    /**
     * No native resources owned — mesh is a pure topology view over an existing
     * {@link ProcessGroupWrapper}. close() is a no-op so try-with-resources works.
     *
     * <p>Exception: subgroups created by {@link #getGroup(String)} <b>are</b>
     * owned by the mesh and are closed here, because they hold native backend
     * handles that would otherwise leak.</p>
     */
    @Override
    public void close() {
        closeGroups();
    }
}
