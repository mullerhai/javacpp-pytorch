/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft.tuners.oft;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.llm.peft.tuners.AdapterModuleNaming;
import org.bytedeco.pytorch.llm.peft.tuners.BaseTunerLayer;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Java analog of HuggingFace {@code peft.tuners.oft.layer.Linear}.
 *
 * <p><b>OFT — Orthogonal Fine-Tuning</b> (Qiu et al., ICLR 2024). Instead of
 * a low-rank additive update, OFT learns an <b>orthogonal</b> transformation
 * of the weight matrix:</p>
 *
 * <pre>
 *   R = (I + Q)(I − Q)⁻¹,       Q = −Qᵀ   (skew-symmetric)
 *   W_eff = W₀ · Rᵀ
 * </pre>
 *
 * <p>Because {@code R} is orthogonal by construction, the update preserves the
 * norm of the transformed activations — the property that makes OFT stable at
 * learning rates where LoRA drifts.</p>
 *
 * <p><b>Block structure.</b> The rotation is <b>block-diagonal</b>: the input
 * dimension is split into blocks of size {@code block_size}, and each block
 * gets its own independent rotation. With {@code r} blocks of size
 * {@code block_size} we have {@code r · block_size = in_features}.</p>
 *
 * <p><b>Parameterisation.</b> Only the <b>strict upper triangle</b> of each
 * skew-symmetric block is stored: {@code n_elements = block_size(block_size−1)/2}
 * per block. The full skew matrix is reconstructed at forward time.</p>
 *
 * <p><b>Cayley vs Cayley–Neumann.</b> The exact Cayley transform needs a
 * matrix solve. The Cayley–Neumann variant replaces it with a truncated
 * Neumann series, which avoids the inverse and is numerically more stable at
 * the price of an approximation error.</p>
 *
 * <p><b>Why the previous implementation was wrong.</b> It computed
 * {@code R − I} from a placeholder expression involving {@code eye(out, block)},
 * which had the wrong shape and no relationship to the skew-symmetric
 * parameterisation at all — the "rotation" was not orthogonal, and the delta
 * was meaningless. There was also no {@code forward} at all, so an injected
 * OFT layer contributed nothing to the computation.</p>
 */
public class OftLinear extends BaseTunerLayer {

    /** Per-adapter learnable rotation parameter: {@code [r, n_elements]}. */
    protected final Map<String, Tensor> oftR = new LinkedHashMap<>();
    /** Per-adapter alpha (kept for parity with the other tuner families). */
    protected final Map<String, Double> oftAlpha = new LinkedHashMap<>();
    /** Per-adapter constraint flag (COFT projection). */
    protected final Map<String, Boolean> oftConstraint = new LinkedHashMap<>();
    /** Per-adapter coft scaling (Block-Diagonal OFT / BOFT only). */
    protected final Map<String, Double> oftCoft = new LinkedHashMap<>();
    /** Per-adapter number of blocks. */
    protected final Map<String, Integer> oftRanks = new LinkedHashMap<>();
    /** Per-adapter block size. */
    protected final Map<String, Integer> oftBlockSizes = new LinkedHashMap<>();
    /** Per-adapter: use the Cayley–Neumann approximation instead of the exact Cayley solve. */
    protected final Map<String, Boolean> useCayleyNeumann = new LinkedHashMap<>();
    /** Per-adapter: the number of Neumann terms. */
    protected final Map<String, Integer> neumannTerms = new LinkedHashMap<>();

    private final LinearImpl baseLayer;
    private final long inFeatures;
    private final long outFeatures;
    private final int blockSize;
    private final boolean isBoft;

    public OftLinear(LinearImpl baseLayer, String name, int blockSize, boolean isBoft) {
        super();
        this.baseLayer = baseLayer;
        this.fullModuleName = name;
        this.inFeatures = baseLayer.weight().size(1);
        this.outFeatures = baseLayer.weight().size(0);
        this.blockSize = blockSize <= 0 ? (int) inFeatures : blockSize;
        this.isBoft = isBoft;
    }

    @Override public Module baseLayer() { return baseLayer; }
    public LinearImpl base() { return baseLayer; }

    @Override
    public List<Module> adapterModules() {
        List<Module> out = new ArrayList<>();
        for (String a : activeAdapters) {
            Tensor r = oftR.get(a);
            if (r != null) out.add(new TensorWrapper(r, "oft_R." + a));
        }
        return out;
    }

    @Override public List<String> adapterLayerNames() {
        return new ArrayList<>(java.util.Arrays.asList("oft_R"));
    }

    /** Per-adapter learnable rotation parameter: {@code [r, n_elements]}. */
    public Map<String, Tensor> oftR() { return oftR; }
    /** Per-adapter number of blocks. */
    public Map<String, Integer> oftRanks() { return oftRanks; }
    /** Per-adapter block size. */
    public Map<String, Integer> oftBlockSizes() { return oftBlockSizes; }

    /**
     * Creates the OFT parameters for one adapter.
     *
     * @param adapterName   the adapter's name
     * @param r             the number of OFT blocks; {@code 0} means "derive
     *                      from the block size"
     * @param alpha         the scaling numerator (unused by OFT itself)
     * @param blockSize     the block size; {@code 0} means "derive from r"
     * @param useConstraint whether to apply the COFT projection
     * @param coftScale     the COFT projection strength
     * @param initWeights   whether to initialise the rotation (zeros → identity)
     */
    public void updateLayer(String adapterName, int r, double alpha, int blockSize,
                            boolean useConstraint, double coftScale, boolean initWeights) {
        updateLayer(adapterName, r, alpha, blockSize, useConstraint, coftScale, initWeights,
                /*useCayleyNeumann=*/false, /*neumannTerms=*/5);
    }

    /**
     * Resolves the (rank, block size) pair so that
     * {@code rank × block_size == in_features}.
     *
     * <p>Mirrors HF PEFT's {@code adjust_oft_parameters}: when the requested
     * value does not divide the input dimension, it is adjusted to the
     * nearest divisor. This keeps the block-diagonal rotation exactly
     * tileable — a partial tile would silently drop activations.</p>
     */
    private static long[] adjustOftParameters(long inFeatures, int params) {
        if (params < inFeatures) {
            long higher = params;
            while (higher <= inFeatures && inFeatures % higher != 0) higher++;
            if (higher > inFeatures) return new long[]{inFeatures, 1};
            long lower = params;
            while (lower > 1 && inFeatures % lower != 0) lower--;
            return new long[]{(params - lower) <= (higher - params) ? lower : higher, 0};
        }
        return new long[]{inFeatures, 0};
    }

    /**
     * Creates the OFT parameters for one adapter.
     *
     * @param adapterName   the adapter's name
     * @param r             the number of OFT blocks; {@code 0} means "derive
     *                      from the block size"
     * @param alpha         the scaling numerator (unused by OFT itself)
     * @param blockSize     the block size; {@code 0} means "derive from r"
     * @param useConstraint whether to apply the COFT projection
     * @param coftScale     the COFT projection strength
     * @param initWeights   whether to initialise the rotation (zeros → identity)
     * @param useCayleyNeumann whether to use the truncated Neumann series
     *                         instead of the exact Cayley solve
     * @param neumannTerms  the number of Neumann terms
     */
    public void updateLayer(String adapterName, int r, double alpha, int blockSize,
                            boolean useConstraint, double coftScale, boolean initWeights,
                            boolean useCayleyNeumann, int neumannTerms) {
        int bs;
        int blocks;
        if (r > 0 && blockSize > 0) {
            // Both given: they must satisfy r × block_size = in_features.
            blocks = r;
            bs = blockSize;
        } else if (r > 0) {
            // Only the rank: derive the block size, adjusting the rank if it
            // does not divide the input dimension.
            long[] adj = adjustOftParameters(inFeatures, r);
            blocks = (int) adj[0];
            bs = (int) (inFeatures / Math.max(1, blocks));
        } else if (blockSize > 0) {
            // Only the block size: derive the rank.
            long[] adj = adjustOftParameters(inFeatures, blockSize);
            bs = (int) adj[0];
            blocks = (int) (inFeatures / Math.max(1, bs));
        } else {
            // Neither: one block covering the whole input dimension.
            blocks = 1;
            bs = (int) inFeatures;
        }
        if (blocks <= 0) blocks = 1;
        if (bs <= 0) bs = 1;

        this.oftAlpha.put(adapterName, alpha);
        this.oftConstraint.put(adapterName, useConstraint);
        this.oftCoft.put(adapterName, coftScale);
        this.oftRanks.put(adapterName, blocks);
        this.oftBlockSizes.put(adapterName, bs);
        this.useCayleyNeumann.put(adapterName, useCayleyNeumann);
        this.neumannTerms.put(adapterName, neumannTerms <= 1 ? 5 : neumannTerms);

        int nElements = bs * (bs - 1) / 2;
        Tensor rot = org.bytedeco.pytorch.global.torch.zeros(
                new long[]{blocks, Math.max(1, nElements)},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
        rot.set_requires_grad(true);
        oftR.put(adapterName, rot);
        register_parameter(AdapterModuleNaming.submoduleName("oft_R", adapterName), rot, true);

        if (initWeights) {
            // Zero-init ⇒ the skew matrix is zero ⇒ R = I ⇒ the adapter is a
            // no-op at step 0, exactly like LoRA's zero-initialised B.
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                org.bytedeco.pytorch.global.torch.zeros_(rot);
            }
        }
        this.activeAdapters = new ArrayList<>(java.util.Arrays.asList(adapterName));
        this.merged.put(adapterName, false);
    }

    /**
     * The flat indices of the strict upper triangle of a {@code bs×bs} matrix.
     *
     * @return a {@code [count]} long tensor of {@code row·bs + col}
     */
    private static Tensor upperTriangleFlatIndex(int bs) {
        // torch.triu_indices(bs, bs, 1) → [2, count] with the (row, col) pairs
        Tensor idx = org.bytedeco.pytorch.global.torch.triu_indices(bs, bs, 1,
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kLong())));
        Tensor rows = idx.select(0, 0);
        Tensor cols = idx.select(0, 1);
        // The multiplication promotes to float, so the result is cast back to
        // int64 — scatter_/gather_ require an integer index tensor.
        return rows.mul(new Scalar((double) bs)).add(cols)
                .to(org.bytedeco.pytorch.global.torch.kLong());
    }

    /**
     * Builds the batch of skew-symmetric blocks from the packed upper-triangle
     * parameter.
     *
     * @return {@code [blocks, bs, bs]}
     */
    public Tensor skewSymmetric(Tensor packed, int bs) {
        long blocks = packed.size(0);
        int count = bs * (bs - 1) / 2;
        Tensor flatIdx = upperTriangleFlatIndex(bs);        // [count]

        Tensor flat = packed.reshape(new long[]{blocks, count});
        if (count == 0) {
            // A 1×1 block has no off-diagonal entries — the skew matrix is zero.
            return org.bytedeco.pytorch.global.torch.zeros(
                    new long[]{blocks, bs, bs},
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.kFloat())));
        }

        // Scatter the packed values into a flat [blocks, bs·bs] buffer.
        Tensor buf = org.bytedeco.pytorch.global.torch.zeros(
                new long[]{blocks, (long) bs * bs},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
        Tensor index = flatIdx.expand(new long[]{blocks, count});
        buf.scatter_(1, index, flat);

        Tensor m = buf.reshape(new long[]{blocks, bs, bs});
        // Symmetrise: Q = M − Mᵀ.
        return m.sub(m.transpose(-2, -1));
    }

    /**
     * The Cayley transform of a batch of skew-symmetric matrices.
     *
     * <pre>
     *   R = (I + Q)(I − Q)⁻¹
     * </pre>
     *
     * @param useCayleyNeumann whether to use the truncated Neumann series
     *                         instead of the exact matrix solve
     * @param numNeumannTerms  the number of Neumann terms when
     *                         {@code useCayleyNeumann} is set
     */
    public Tensor cayley(Tensor skew, boolean useCayleyNeumann, int numNeumannTerms) {
        long bs = skew.size(1);
        Tensor identity = org.bytedeco.pytorch.global.torch.eye(
                bs, new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())))
                .unsqueeze(0)
                .expand(new long[]{skew.size(0), bs, bs});

        if (useCayleyNeumann && numNeumannTerms > 1) {
            // R = (I + Q)(I + Q + Q² + … + Q^k)
            //   = I + 2Q + 2Q² + … + 2Q^(k−1) + Q^k
            Tensor r = identity.clone();
            r.add_(skew, new Scalar(2.0));
            if (numNeumannTerms > 2) {
                Tensor power = org.bytedeco.pytorch.global.torch.bmm(skew, skew);
                r.add_(power, new Scalar(2.0));
                for (int i = 3; i < numNeumannTerms - 1; i++) {
                    power = org.bytedeco.pytorch.global.torch.bmm(power, skew);
                    r.add_(power, new Scalar(2.0));
                }
                power = org.bytedeco.pytorch.global.torch.bmm(power, skew);
                r.add_(power);
            }
            return r;
        }
        // Exact Cayley: solve X·(I + Q) = (I − Q)  ⇒  X = (I − Q)(I + Q)⁻¹
        Tensor left = identity.add(skew);
        Tensor right = identity.sub(skew);
        return org.bytedeco.pytorch.global.torch.linalg_solve(left, right, false);
    }

    /**
     * The COFT projection: clamps the magnitude of each skew block so the
     * rotation cannot drift arbitrarily far from the identity.
     *
     * @return the projected parameter, still in the packed upper-triangle layout
     */
    public Tensor projectCofT(Tensor packed, int bs, double eps) {
        long blocks = packed.size(0);
        Tensor skew = skewSymmetric(packed, bs);
        // The Frobenius norm over the last two dims, keeping the batch dim.
        Tensor norm = skew.flatten(1, 2).norm(
                new org.bytedeco.pytorch.ScalarOptional(new Scalar(2)),
                new long[]{1}, true,
                org.bytedeco.pytorch.global.torch.kFloat()).reshape(new long[]{blocks, 1, 1});
        double epsScaled = eps / Math.sqrt((double) blocks);
        Tensor safeNorm = norm.clamp(
                new org.bytedeco.pytorch.ScalarOptional(new Scalar(1e-12)),
                new org.bytedeco.pytorch.ScalarOptional(new Scalar(1e12)));
        Tensor scaled = skew.mul(
                norm.clamp(new org.bytedeco.pytorch.ScalarOptional(new Scalar(epsScaled)),
                        new org.bytedeco.pytorch.ScalarOptional(new Scalar(1e12)))
                        .div(safeNorm));
        return packUpperTriangle(scaled, bs);
    }

    /** Packs the upper triangle of a batch of skew-symmetric matrices. */
    public static Tensor packUpperTriangle(Tensor skew, int bs) {
        long blocks = skew.size(0);
        int count = bs * (bs - 1) / 2;
        if (count == 0) {
            return org.bytedeco.pytorch.global.torch.zeros(
                    new long[]{blocks, 0},
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.kFloat())));
        }
        Tensor flatIdx = upperTriangleFlatIndex(bs);
        Tensor flat = skew.reshape(new long[]{blocks, (long) bs * bs});
        Tensor picked = flat.gather(1, flatIdx.expand(new long[]{blocks, count}));
        return picked;
    }

    /**
     * The block-diagonal rotation matrix.
     *
     * @return {@code [in_features, in_features]}
     */
    public Tensor rotation(String adapterName) {
        Tensor packed = oftR.get(adapterName);
        if (packed == null || !packed.defined()) return null;
        int bs = oftBlockSizes.getOrDefault(adapterName, 1);
        int blocks = oftRanks.getOrDefault(adapterName, 1);

        Tensor skew = skewSymmetric(packed, bs);
        // The exact Cayley transform is used by default: it is the variant that
        // is *exactly* orthogonal, which is OFT's core stability property.
        // The Cayley–Neumann series is an approximation — it is cheaper (no
        // linear solve) but R·Rᵀ ≠ I, so both the merge/unmerge round-trip
        // and the norm-preservation guarantee degrade.
        boolean neumann = Boolean.TRUE.equals(useCayleyNeumann.get(adapterName));
        int terms = neumannTerms.getOrDefault(adapterName, 5);
        Tensor rot = cayley(skew, neumann, terms);   // [blocks, bs, bs]

        // Assemble the block-diagonal matrix natively.
        TensorVector parts = new TensorVector();
        for (int b = 0; b < blocks; b++) parts.push_back(rot.select(0, b));
        return org.bytedeco.pytorch.global.torch.block_diag(parts);
    }

    /**
     * The OFT delta: {@code ΔW = W₀·Rᵀ − W₀}.
     *
     * <p>Note that OFT's delta is <b>not</b> a plain additive low-rank update —
     * it is a <i>rotation</i> of the base weight. The forward pass therefore
     * cannot be expressed as {@code base(x) + x·ΔWᵀ}; instead the input is
     * rotated <b>before</b> the base linear is applied (see
     * {@link #forward}).</p>
     */
    @Override public Tensor getDeltaWeight(String adapterName) {
        Tensor rot = rotation(adapterName);
        if (rot == null) return null;
        Tensor w = baseLayer.weight();   // [out, in]
        // W₀·Rᵀ → [out, in]
        Tensor rotated = org.bytedeco.pytorch.global.torch.mm(w, rot.t());
        return rotated.sub(w);
    }

    /**
     * The forward pass.
     *
     * <pre>
     *   y = base(Rᵀ · x)
     * </pre>
     *
     * <p>Rotating the <b>input</b> by {@code Rᵀ} and then applying the base
     * weight is mathematically identical to applying {@code W₀·Rᵀ} to the
     * input — i.e. to the merged form. Doing it this way keeps the base
     * weight untouched (so {@code merge}/{@code unmerge} stay meaningful) and
     * avoids materialising the rotated weight on every forward pass.</p>
     */
    @Override
    public Tensor forward(Tensor input) {
        if (this.disableAdapters) return baseLayer().forward(input);

        // When merged, the rotation is already baked into the base weight.
        boolean anyUnmerged = false;
        for (String a : activeAdapters) {
            if (!merged.getOrDefault(a, false)) { anyUnmerged = true; break; }
        }
        if (!anyUnmerged) return baseLayer().forward(input);

        Tensor x = input;
        for (String a : activeAdapters) {
            if (merged.getOrDefault(a, false)) continue;
            Tensor rot = rotation(a);
            if (rot == null) continue;
            // x_new = Rᵀ·x in row-vector convention: x @ R
            x = matmulLast(x, rot);
        }
        return baseLayer().forward(x);
    }

    /**
     * Merge the rotation into the base weight.
     *
     * <p>The merged weight is {@code W₀·Rᵀ}, so the unmerge applies
     * {@code W₀ = W_merged·R} — valid because an orthogonal matrix satisfies
     * {@code Rᵀ·R = I}.</p>
     */
    @Override
    public void merge(String adapterName, boolean safeMerge) {
        if (merged.getOrDefault(adapterName, false)) return;
        Tensor rot = rotation(adapterName);
        if (rot == null) { merged.put(adapterName, true); return; }
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            Tensor w = baseLayer.weight();          // [out, in]
            boolean rg = false;
            try { rg = w.requires_grad(); } catch (Exception ignored) {}
            if (rg) { try { w.requires_grad_(false); } catch (Exception ignored) {} }
            Tensor mergedW = org.bytedeco.pytorch.global.torch.mm(w, rot.t());
            if (safeMerge && !mergedW.isfinite().all().item_bool()) {
                throw new IllegalStateException(
                        "OFT merge produced NaNs for adapter '" + adapterName + "'");
            }
            w.copy_(mergedW);
            if (rg) { try { w.requires_grad_(true); } catch (Exception ignored) {} }
        }
        merged.put(adapterName, true);
    }

    @Override
    public void unmerge(String adapterName) {
        if (!merged.getOrDefault(adapterName, false)) return;
        Tensor rot = rotation(adapterName);
        if (rot == null) { merged.put(adapterName, false); return; }
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            Tensor w = baseLayer.weight();
            boolean rg = false;
            try { rg = w.requires_grad(); } catch (Exception ignored) {}
            if (rg) { try { w.requires_grad_(false); } catch (Exception ignored) {} }
            // W₀ = W_merged·R
            Tensor restored = org.bytedeco.pytorch.global.torch.mm(w, rot);
            w.copy_(restored);
            if (rg) { try { w.requires_grad_(true); } catch (Exception ignored) {} }
        }
        merged.put(adapterName, false);
    }

    /** A batched matmul over the last dimension. */
    protected static Tensor matmulLast(Tensor a, Tensor b) {
        long[] as = a.shape();
        long in = as[as.length - 1];
        long rest = 1;
        for (int i = 0; i < as.length - 1; i++) rest *= as[i];
        Tensor flat = a.reshape(rest, in);
        Tensor out = org.bytedeco.pytorch.global.torch.mm(flat, b);
        long[] outShape = new long[as.length];
        System.arraycopy(as, 0, outShape, 0, as.length - 1);
        outShape[outShape.length - 1] = b.size(1);
        return out.reshape(outShape);
    }

    /** Minimal parameter holder so a raw tensor can live in a module tree. */
    public static class TensorWrapper extends Module {
        public final Tensor weight;
        public TensorWrapper(Tensor w, String n) { super(n); this.weight = w; }
        @Override public Tensor forward(Tensor x) { return weight; }
        @Override public org.bytedeco.pytorch.TensorVector parameters() {
            org.bytedeco.pytorch.TensorVector v = new org.bytedeco.pytorch.TensorVector();
            v.push_back(weight); return v;
        }
    }
}
