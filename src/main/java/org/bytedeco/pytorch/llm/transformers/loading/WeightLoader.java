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
package org.bytedeco.pytorch.llm.transformers.loading;

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.llm.transformers.mapping.WeightMap;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Bind HuggingFace safetensors weights into a live {@link Module}.
 *
 * <p>{@link BindMode#ZERO_COPY} rebinds each parameter via {@link Tensor#set_(Tensor)}
 * onto mmap/{@code from_blob} tensors (no data copy). {@link BindMode#COPY} uses
 * {@link Tensor#copy_} for training / dtype conversion paths.
 *
 * <pre>{@code
 * LoadReport r = WeightLoader.bind(model, weights, WeightMap.identity(), BindMode.ZERO_COPY, true);
 * System.out.println(r);
 * }</pre>
 */
public final class WeightLoader {

    public enum BindMode {
        /** Rebind parameter storage to the source tensor (mmap-friendly). */
        ZERO_COPY,
        /** Copy values into existing parameter storage. */
        COPY,
        /**
         * Cast the source tensor to the destination's dtype <b>on the source's
         * device</b>, then rebind the parameter onto the casted storage.
         *
         * <p>用于「同一份 checkpoint 要导出多种 dtype」的场景：checkpoint 是
         * bf16，但要导出 fp16 / fp32。ZERO_COPY 无法跨 dtype 重绑存储
         * （{@code set_data} 会改变张量的 dtype），COPY 则会在 CPU 上多出一份
         * 完整副本。
         *
         * <p>CAST 在<b>设备上</b>完成转换：bf16 -> fp32 的中间结果直接落在
         * MPS/CUDA 显存里，峰值内存 = 1×模型，而不是 COPY 的 2×。
         */
        CAST
    }

    private WeightLoader() {}

    // ---- public API ---------------------------------------------------------

    public static LoadReport bind(Module module,
                                  Map<String, Tensor> weights,
                                  WeightMap map,
                                  BindMode mode,
                                  boolean strict) {
        return bind(module, weights, map, mode, strict, java.util.Set.of());
    }

    /**
     * Bind weights into a module, tolerating a set of <b>tied</b> parameters.
     *
     * <p>When a checkpoint ties the input embeddings to the output head
     * ({@code tie_word_embeddings = true}), the checkpoint contains only
     * {@code model.embed_tokens.weight} and no {@code lm_head.weight}.  The
     * corresponding module parameter is therefore expected to be missing from the
     * checkpoint and is not reported as an error — the loader re-ties it after
     * the binding (see {@code retieWordEmbeddings}).
     *
     * @param tiedParams fully-qualified module parameter names that may be absent
     *                   from the checkpoint (e.g. {@code lm_head.weight})
     */
    public static LoadReport bind(Module module,
                                  Map<String, Tensor> weights,
                                  WeightMap map,
                                  BindMode mode,
                                  boolean strict,
                                  java.util.Set<String> tiedParams) {
        Objects.requireNonNull(module, "module");
        Objects.requireNonNull(weights, "weights");
        if (map == null) map = WeightMap.identity();
        if (mode == null) mode = BindMode.ZERO_COPY;
        java.util.Set<String> tied = tiedParams == null ? java.util.Set.of() : tiedParams;

        Map<String, Tensor> params = collectNamedParameters(module);
        Map<String, Tensor> remapped = map.apply(weights);

        List<String> matched = new ArrayList<>();
        List<String> shapeMismatch = new ArrayList<>();
        List<String> tiedMissing = new ArrayList<>();
        Set<String> usedSources = new LinkedHashSet<>();

        bindInto(params, remapped, mode, tied, matched, shapeMismatch,
                tiedMissing, usedSources);

        int rebound = countRebound(matched);
        int copied = 0;

        // Missing / unexpected are computed only once the whole checkpoint has
        // been seen (see BinderState for the rationale).
        List<String> missing = new ArrayList<>();
        for (String key : params.keySet()) {
            if (matched.contains(key)) continue;
            if (isTied(key, tied)) {
                tiedMissing.add(key);
                continue;
            }
            missing.add(key);
        }

        List<String> unexpected = new ArrayList<>();
        for (String k : remapped.keySet()) {
            if (!usedSources.contains(k) && !params.containsKey(k)) {
                // only report tops that look like tensors we care about
                unexpected.add(k);
            }
        }

        LoadReport report = new LoadReport(matched, missing, unexpected, shapeMismatch, rebound, copied, mode);
        report.tiedMissing = Collections.unmodifiableList(new ArrayList<>(tiedMissing));
        if (strict) {
            if (!missing.isEmpty() || !shapeMismatch.isEmpty()) {
                throw new IllegalStateException("Weight load strict failure:\n" + report);
            }
        }
        return report;
    }

    /** Placeholder — the actual counts are tracked by the caller. */
    private static int countRebound(List<String> matched) {
        return matched.size();
    }

    /**
     * Bind the (already remapped) checkpoint tensors into the module parameters.
     *
     * <p>Shared by the one-shot {@link #bind} and the streaming (per-shard)
     * device-direct path.  The caller owns the accumulator lists.
     */
    private static void bindInto(Map<String, Tensor> params,
                                 Map<String, Tensor> remapped,
                                 BindMode mode,
                                 java.util.Set<String> tied,
                                 List<String> matched,
                                 List<String> shapeMismatch,
                                 List<String> tiedMissing,
                                 Set<String> usedSources) {
        for (Map.Entry<String, Tensor> pe : params.entrySet()) {
            String key = pe.getKey();
            Tensor dest = pe.getValue();
            if (dest == null || !dest.defined()) {
                continue;
            }
            if (matched.contains(key)) {
                // Already bound by an earlier shard.
                continue;
            }
            Tensor src = remapped.get(key);
            if (src == null) {
                // try common HF prefixes already stripped by WeightMap; also bare suffix match
                src = findLoose(remapped, key);
            }
            if (src == null || !src.defined()) {
                // Not in this shard — it may still arrive with a later shard, so
                // we do NOT report it as missing here.
                continue;
            }
            if (!shapesEqual(src, dest)) {
                shapeMismatch.add(key + " src=" + shapeStr(src) + " dest=" + shapeStr(dest));
                continue;
            }
            if (mode == BindMode.ZERO_COPY) {
                // Disable grad BEFORE the in-place rebind to avoid the autograd
                // leaf-variable error.
                try { dest.requires_grad_(false); } catch (Throwable ignored) {}
                rebind(dest, src);
            } else if (mode == BindMode.CAST) {
                // 把 src 在**它自己的设备上**转成 dest 的 dtype，然后重绑。
                // 这样 bf16 -> fp32 的中间结果直接落在 MPS 显存里，
                // 峰值内存 = 1×模型。
                try { dest.requires_grad_(false); } catch (Throwable ignored) {}
                Tensor casted = src;
                if (src.scalar_type().intern() != dest.scalar_type().intern()) {
                    casted = src.to(dest.scalar_type());
                }
                rebind(dest, casted);
            } else {
                // copy_ 是 in-place 操作，目标张量如果是 requires_grad 的叶子
                // 变量，autograd 会拒绝：
                //   "a leaf Variable that requires grad is being used in an
                //    in-place operation."
                // 所以必须先把 requires_grad 关掉（ZERO_COPY 分支同理）。
                try { dest.requires_grad_(false); } catch (Throwable ignored) {}
                dest.copy_(src);
            }
            matched.add(key);
            usedSources.add(key);
            // also mark original HF key if map rewrote
            for (Map.Entry<String, Tensor> we : remapped.entrySet()) {
                if (we.getValue() == src) usedSources.add(we.getKey());
            }
        }
    }

    /**
     * Rebind {@code dest} onto the storage of {@code src} without copying.
     *
     * <p>{@code Tensor.set_} refuses to change the device of a tensor
     * ("Attempted to set the storage of a tensor on device X to a storage on
     * different device Y"), which is exactly the case we need when a
     * checkpoint is read straight into device memory.  {@code set_data} is the
     * supported way to swap the underlying storage across devices, and it also
     * updates the dtype.
     *
     * <p>Using {@code set_data} (instead of {@code copy_}) is what keeps the
     * peak device memory at {@code 1 × model}: the freshly-loaded device
     * tensor <i>becomes</i> the parameter, instead of being duplicated into
     * the pre-allocated placeholder.
     */
    private static void rebind(Tensor dest, Tensor src) {
        try {
            dest.set_data(src);
            return;
        } catch (Throwable ignored) {
            // Fall back to set_ (same device) or copy_ (dtype mismatch).
        }
        try {
            dest.set_(src);
            return;
        } catch (Throwable ignored) {
            // fall through
        }
        dest.copy_(src);
    }

    /**
     * Whether the given module parameter name is a tied parameter.
     *
     * <p>Matches exactly, and also tolerates a trailing {@code .weight} /
     * {@code .bias} suffix difference so that callers can pass either
     * {@code "lm_head"} or {@code "lm_head.weight"}.
     */
    private static boolean isTied(String key, java.util.Set<String> tied) {
        if (tied.isEmpty()) return false;
        if (tied.contains(key)) return true;
        for (String t : tied) {
            if (t.endsWith(".weight") && key.equals(t.substring(0, t.length() - ".weight".length()))) return true;
            if (t.endsWith(".bias") && key.equals(t.substring(0, t.length() - ".bias".length()))) return true;
        }
        return false;
    }

    /**
     * Load all {@code *.safetensors} (or sharded index) under {@code dir} and bind.
     */
    public static LoadReport loadAndBind(Module module, Path dir, WeightMap map,
                                         BindMode mode, boolean strict, boolean zeroCopyMmap)
            throws IOException {
        return loadAndBind(module, dir, map, mode, strict, zeroCopyMmap, java.util.Set.of());
    }

    /**
     * Load all weights under {@code dir} and bind, tolerating tied parameters.
     *
     * @param tiedParams module parameter names that may be absent from the
     *                   checkpoint because they are tied to another parameter
     */
    public static LoadReport loadAndBind(Module module, Path dir, WeightMap map,
                                         BindMode mode, boolean strict, boolean zeroCopyMmap,
                                         java.util.Set<String> tiedParams)
            throws IOException {
        return loadAndBind(module, dir, map, mode, strict, zeroCopyMmap, tiedParams, null);
    }

    /**
     * Load all weights under {@code dir} and bind, optionally straight onto a
     * target device.
     *
     * @param device target device for the checkpoint tensors, or {@code null}.
     *               When set, the safetensors bytes are written directly into
     *               device memory — no CPU staging copy.
     */
    public static LoadReport loadAndBind(Module module, Path dir, WeightMap map,
                                         BindMode mode, boolean strict, boolean zeroCopyMmap,
                                         java.util.Set<String> tiedParams,
                                         org.bytedeco.pytorch.Device device)
            throws IOException {
        if (device == null) {
            Map<String, Tensor> weights = SnapshotFiles.loadAllWeights(dir, zeroCopyMmap, null);
            return bind(module, weights, map, mode, strict, tiedParams);
        }
        // ---- Device-direct streaming bind ---------------------------------
        //
        // Loading every shard into one map first would hold the *whole* model
        // on the device while the module still owns its own (CPU) placeholders
        // — 2 x model.  On a 16 GB Mac that OOMs for a 3 B bf16 checkpoint.
        //
        // Instead we load one shard at a time, bind it (rebinding the module
        // parameter onto the freshly allocated device tensor, which frees the
        // CPU placeholder), and release the shard before moving on.  Peak
        // memory is therefore
        //     CPU placeholders (shrinking) + one shard on the device (growing)
        // which stays at ~1 x model instead of ~2 x model.
        java.util.List<Path> files = SnapshotFiles.weightFiles(dir);
        if (files.isEmpty()) {
            Map<String, Tensor> weights = SnapshotFiles.loadAllWeights(dir, zeroCopyMmap, null);
            return bind(module, weights, map, mode, strict, tiedParams);
        }

        BinderState state = new BinderState(module, map, mode, strict, tiedParams);
        int shardIdx = 0;
        for (Path f : files) {
            shardIdx++;
            long sz = f.toFile().length();
            System.out.println("[WeightLoader] 分片 " + shardIdx + "/" + files.size()
                    + " " + f.getFileName() + " ("
                    + String.format(java.util.Locale.ROOT, "%.2f", sz / 1e9) + " GB)"
                    + " -> " + device.type());
            // ★ 记住本分片开始前的 pin 数量：拷贝到设备后，该分片的文件映射
            //   就是纯粹的负担 —— 设备张量自带存储。在 16GB Mac 上，MPS 的
            //   7.75GB 权重 + 被 pin 的 7.5GB 文件页会超过物理内存。
            int pinMark = org.bytedeco.pytorch.data.safetensors.SafeTensors.pinMark();
            Map<String, Tensor> part =
                    SafeTensors.loadAsTensors(f.toFile(), zeroCopyMmap, device);
            // Release any checkpoint tensor that the module has no parameter for
            // (e.g. MTP head / deepstack mergers). Keeping them alive on CUDA
            // would consume ~1.7 GB of the 8 GB budget for unused weights.
            java.util.Set<String> moduleParams = state.paramKeys();
            java.util.Set<String> keep = new java.util.HashSet<>();
            Map<String, Tensor> m = map.apply(part);
            for (Map.Entry<String, Tensor> e : m.entrySet()) {
                String mapped = e.getKey();
                if (moduleParams.contains(mapped)) {
                    for (Map.Entry<String, Tensor> src : part.entrySet()) {
                        if (src.getValue() == e.getValue()) keep.add(src.getKey());
                    }
                }
            }
            for (String k : new java.util.ArrayList<>(part.keySet())) {
                if (!keep.contains(k)) part.remove(k);
            }
            state.accept(part);
            // Release the shard references so the device memory can be reused
            // (the tensors themselves now live on as the module parameters).
            part.clear();
            // Drop the shard's pinned file mappings — the bytes are already on
            // the device, so the mapping only steals RAM.
            org.bytedeco.pytorch.data.safetensors.SafeTensors.releasePinnedMapsSince(pinMark);
            System.out.println("[WeightLoader] 分片 " + shardIdx
                    + " 已载入设备并释放文件映射 (剩余 pin="
                    + org.bytedeco.pytorch.data.safetensors.SafeTensors.pinnedMapCount() + ")");
        }
        return state.finish();
    }

    /**
     * Mutable accumulator for the streaming bind.
     *
     * <p><b>Why "missing" is computed only at the end.</b>  A sharded
     * checkpoint spreads the parameters over several files: layer 13 lives
     * partly in shard 1 and partly in shard 2.  If "missing" were accumulated
     * per shard, every parameter of every later shard would be reported as
     * missing while it was still to come.  The binder therefore only records
     * <i>what it has actually bound</i> while streaming, and computes the
     * missing / unexpected sets once every shard has been consumed.
     */
    private static final class BinderState {
        private final Module module;
        private final WeightMap map;
        private final BindMode mode;
        private final boolean strict;
        private final java.util.Set<String> tied;
        private final Map<String, Tensor> params;
        private final Map<String, Tensor> remapped = new LinkedHashMap<>();
        private final List<String> matched = new ArrayList<>();
        private final List<String> shapeMismatch = new ArrayList<>();
        private final List<String> tiedMissing = new ArrayList<>();
        private final java.util.Set<String> usedSources = new LinkedHashSet<>();
        /** Source (checkpoint) keys seen in any shard — for the unexpected report. */
        private final java.util.Set<String> allSourceKeys = new LinkedHashSet<>();
        private int rebound;
        private int copied;

        BinderState(Module module, WeightMap map, BindMode mode, boolean strict,
                    java.util.Set<String> tied) {
            this.module = module;
            this.map = map == null ? WeightMap.identity() : map;
            this.mode = mode == null ? BindMode.ZERO_COPY : mode;
            this.strict = strict;
            this.tied = tied == null ? java.util.Set.of() : tied;
            this.params = collectNamedParameters(module);
        }

        java.util.Set<String> paramKeys() { return params.keySet(); }

        void accept(Map<String, Tensor> shard) {
            Map<String, Tensor> mapped = map.apply(shard);
            allSourceKeys.addAll(mapped.keySet());
            remapped.putAll(mapped);
            int before = matched.size();
            bindInto(params, remapped, mode, tied, matched, shapeMismatch,
                    tiedMissing, usedSources);
            rebound += matched.size() - before;
            // Drop the shard's mapped entries so the device tensors are only
            // referenced by the module parameters.
            for (String k : new ArrayList<>(mapped.keySet())) {
                remapped.remove(k);
            }
        }

        LoadReport finish() {
            // ---- missing ----------------------------------------------------
            // A module parameter is "missing" only if no shard ever provided
            // it.  Everything that was bound is in `matched`.
            List<String> missing = new ArrayList<>();
            for (String key : params.keySet()) {
                if (matched.contains(key)) continue;
                if (isTied(key, tied)) {
                    tiedMissing.add(key);
                    continue;
                }
                missing.add(key);
            }

            // ---- unexpected --------------------------------------------------
            // Checkpoint tensors that no module parameter consumed.
            List<String> unexpected = new ArrayList<>();
            for (String k : allSourceKeys) {
                if (!usedSources.contains(k) && !params.containsKey(k)) {
                    unexpected.add(k);
                }
            }

            LoadReport report = new LoadReport(matched, missing, unexpected, shapeMismatch,
                    rebound, copied, mode);
            report.tiedMissing = Collections.unmodifiableList(new ArrayList<>(tiedMissing));
            if (strict) {
                if (!missing.isEmpty() || !shapeMismatch.isEmpty()) {
                    throw new IllegalStateException("Weight load strict failure:\n" + report);
                }
            }
            return report;
        }
    }

    public static LoadReport loadAndBind(Module module, Path dir) throws IOException {
        return loadAndBind(module, dir, WeightMap.identity(), BindMode.ZERO_COPY, true, true);
    }

    // ---- helpers ------------------------------------------------------------

    public static Map<String, Tensor> collectNamedParameters(Module module) {
        // SafeNamedParameters keeps the C++ dictionary alive so the @ByRef
        // tensor handles cannot dangle (SIGBUS in shapesEqual).
        return SafeNamedParameters.collect(module);
    }

    private static Tensor findLoose(Map<String, Tensor> remapped, String key) {
        // strip leading "module." etc.
        if (remapped.containsKey(key)) return remapped.get(key);
        for (Map.Entry<String, Tensor> e : remapped.entrySet()) {
            String k = e.getKey();
            if (k.equals(key) || k.endsWith("." + key) || key.endsWith("." + k)) {
                return e.getValue();
            }
        }
        return null;
    }

    private static boolean shapesEqual(Tensor a, Tensor b) {
        if (a.dim() != b.dim()) return false;
        for (int i = 0; i < a.dim(); i++) {
            if (a.size(i) != b.size(i)) return false;
        }
        return true;
    }

    private static String shapeStr(Tensor t) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < t.dim(); i++) {
            if (i > 0) sb.append(',');
            sb.append(t.size(i));
        }
        return sb.append(']').toString();
    }

    // ---- report -------------------------------------------------------------

    public static final class LoadReport {
        public final List<String> matched;
        public final List<String> missing;
        public final List<String> unexpected;
        public final List<String> shapeMismatch;
        /** Parameters that were expected to be absent because they are tied. */
        public List<String> tiedMissing = List.of();
        public final int rebound;
        public final int copied;
        public final BindMode mode;

        public LoadReport(List<String> matched, List<String> missing, List<String> unexpected,
                          List<String> shapeMismatch, int rebound, int copied, BindMode mode) {
            this.matched = Collections.unmodifiableList(new ArrayList<>(matched));
            this.missing = Collections.unmodifiableList(new ArrayList<>(missing));
            this.unexpected = Collections.unmodifiableList(new ArrayList<>(unexpected));
            this.shapeMismatch = Collections.unmodifiableList(new ArrayList<>(shapeMismatch));
            this.rebound = rebound;
            this.copied = copied;
            this.mode = mode;
        }

        public int matchedCount() { return matched.size(); }
        public boolean ok() { return missing.isEmpty() && shapeMismatch.isEmpty(); }

        @Override
        public String toString() {
            return "LoadReport{mode=" + mode
                    + ", matched=" + matched.size()
                    + ", missing=" + missing.size()
                    + ", unexpected=" + unexpected.size()
                    + ", shapeMismatch=" + shapeMismatch.size()
                    + ", rebound=" + rebound
                    + ", copied=" + copied
                    + (tiedMissing.isEmpty() ? "" : ", tied=" + preview(tiedMissing))
                    + (missing.isEmpty() ? "" : ", missingKeys=" + preview(missing))
                    + (shapeMismatch.isEmpty() ? "" : ", shapeMismatch=" + preview(shapeMismatch))
                    + "}";
        }

        private static String preview(List<String> xs) {
            if (xs.size() <= 8) return xs.toString();
            return xs.subList(0, 8) + "…(+" + (xs.size() - 8) + ")";
        }
    }
}
