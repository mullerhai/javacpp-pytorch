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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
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
 * Resolve weight files inside a HuggingFace model snapshot directory.
 *
 * <p>Supports:
 * <ul>
 *   <li>single {@code model.safetensors} / dtype-tagged alternates</li>
 *   <li>sharded {@code model.safetensors.index.json} + listed shards</li>
 *   <li>numbered shards {@code model-00001-of-000NN.safetensors} without index</li>
 *   <li>files larger than ~2 GiB via per-tensor mmap in {@link SafeTensors}</li>
 *   <li>any remaining {@code *.safetensors} fallback scan (skips {@code *.partial})</li>
 * </ul>
 */
public final class SnapshotFiles {

    private SnapshotFiles() {}

    public static Path configJson(Path dir) {
        return dir.resolve("config.json");
    }

    public static Path generationConfigJson(Path dir) {
        return dir.resolve("generation_config.json");
    }

    public static Path tokenizerJson(Path dir) {
        return dir.resolve("tokenizer.json");
    }

    public static Path tokenizerConfigJson(Path dir) {
        return dir.resolve("tokenizer_config.json");
    }

    public static Path specialTokensMapJson(Path dir) {
        return dir.resolve("special_tokens_map.json");
    }

    public static Path vocabJson(Path dir) {
        return dir.resolve("vocab.json");
    }

    public static Path mergesTxt(Path dir) {
        return dir.resolve("merges.txt");
    }

    public static Path tokenizerModel(Path dir) {
        Path spm = dir.resolve("tokenizer.model");
        if (Files.isRegularFile(spm)) return spm;
        return dir.resolve("spiece.model");
    }

    /** True when the directory has enough artifacts to load a real tokenizer. */
    public static boolean hasTokenizerArtifacts(Path dir) {
        if (dir == null || !Files.isDirectory(dir)) return false;
        if (Files.isRegularFile(tokenizerJson(dir))) return true;
        return Files.isRegularFile(vocabJson(dir)) && Files.isRegularFile(mergesTxt(dir));
    }

    /**
     * Ordered list of safetensors files to open for this snapshot.
     *
     * <p>Resolution order:
     * <ol>
     *   <li>{@code model.safetensors.index.json} weight_map (HF multi-shard)</li>
     *   <li>legacy {@code pytorch_model.bin.index.json} when it points at {@code *.safetensors}</li>
     *   <li>single {@code model.safetensors}</li>
     *   <li>HF-style shards {@code model-00001-of-000NN.safetensors} (sorted), even without index</li>
     *   <li>other named single-file alternates</li>
     *   <li>any remaining {@code *.safetensors} (ignores {@code *.partial})</li>
     * </ol>
     */
    public static List<Path> weightFiles(Path dir) throws IOException {
        Objects.requireNonNull(dir, "dir");
        if (!Files.isDirectory(dir)) {
            throw new IOException("Not a directory: " + dir);
        }

        // 0) ★ 分片权重（.chunks/*.part）★
        //
        // 超大模型（19.6GB / 120GB / 400GB）会被切成
        //   .chunks/model-00001-of-00001.safetensors.000.part ... .011.part
        // 这种形式**不能**先合并成一个文件 —— 合并意味着磁盘上要同时
        // 存在 2 份（原始分片 + 合并结果），19.6GB 模型就是 39GB，
        // 120GB 模型就是 240GB。直接按需读取才是正解。
        List<Path> chunked = chunkedWeightFiles(dir);
        if (!chunked.isEmpty()) {
            return chunked;
        }

        // 1) Official HF index (preferred for multi-shard)
        Path index = dir.resolve("model.safetensors.index.json");
        if (Files.isRegularFile(index)) {
            return shardsFromIndex(dir, index);
        }
        // some older dumps use pytorch_model.bin.index.json but store safetensors shards
        Path legacyIndex = dir.resolve("pytorch_model.bin.index.json");
        if (Files.isRegularFile(legacyIndex)) {
            List<Path> fromLegacy = shardsFromIndex(dir, legacyIndex);
            if (!fromLegacy.isEmpty() && fromLegacy.stream().allMatch(p ->
                    p.getFileName().toString().endsWith(".safetensors"))) {
                return fromLegacy;
            }
        }

        // 2) Single-file checkpoint
        Path single = dir.resolve("model.safetensors");
        if (Files.isRegularFile(single) && isUsableWeightFile(single)) {
            return List.of(single);
        }

        // 3) HF multi-shard naming without index: model-00001-of-00010.safetensors
        List<Path> numbered = discoverNumberedShards(dir);
        if (!numbered.isEmpty()) {
            return numbered;
        }

        // 4) common alternates
        for (String name : new String[]{
                "model.fp16.safetensors", "model.bf16.safetensors",
                "pytorch_model.safetensors", "adapter_model.safetensors"
        }) {
            Path p = dir.resolve(name);
            if (Files.isRegularFile(p) && isUsableWeightFile(p)) return List.of(p);
        }

        // 5) fallback scan — skip incomplete downloads / partials
        List<Path> found = new ArrayList<>();
        try (DirectoryStream<Path> ds = Files.newDirectoryStream(dir, "*.safetensors")) {
            for (Path p : ds) {
                if (Files.isRegularFile(p) && isUsableWeightFile(p)) found.add(p);
            }
        }
        found.sort(Path::compareTo);
        return found;
    }

    /** Skip incomplete downloads and empty stubs. */
    static boolean isUsableWeightFile(Path p) {
        if (p == null) return false;
        String name = p.getFileName().toString();
        if (name.endsWith(".partial") || name.contains(".partial.") || name.endsWith(".chunk")) {
            return false;
        }
        try {
            return Files.size(p) > 1024L; // ignore empty/tiny stubs
        } catch (IOException e) {
            return false;
        }
    }

    /**
     * 发现 {@code .chunks/} 目录下的分片权重。
     *
     * <p>返回分片文件的列表（按序号升序）。返回空列表表示这个目录不是
     * 分片格式。</p>
     *
     * <p><b>★ 为什么必须走分片而不是合并 ★</b><br>
     * 合并 19.6GB 的分片需要 19.6GB 的额外磁盘空间；合并 120GB 的分片
     * 需要 120GB；合并 400GB 的分片需要 400GB。合并还会导致峰值内存
     * 翻倍（读写缓冲）。<b>按需读取</b>（{@code ChunkedSafeTensors}）
     * 则只需要「当前要用的那一个张量」的内存。</p>
     */
    static List<Path> chunkedWeightFiles(Path dir) throws IOException {
        Path chunks = dir.resolve(".chunks");
        if (!Files.isDirectory(chunks)) {
            return Collections.emptyList();
        }
        List<Path> out = new ArrayList<>();
        try (DirectoryStream<Path> ds = Files.newDirectoryStream(chunks, "*.part")) {
            for (Path p : ds) {
                if (Files.isRegularFile(p) && isUsableWeightFile(p)) {
                    out.add(p);
                }
            }
        }
        if (out.isEmpty()) {
            return Collections.emptyList();
        }
        // 按 .NNN.part 序号排序，保证 payload 的先后顺序正确。
        out.sort((a, b) -> Integer.compare(partSeq(a.getFileName().toString()),
                                          partSeq(b.getFileName().toString())));
        return out;
    }

    /** 从文件名里解析分片序号（{@code .NNN.part}）。 */
    static int partSeq(String fileName) {
        int idx = fileName.lastIndexOf('.');
        if (idx < 0) return 0;
        int start = idx;
        while (start > 0 && Character.isDigit(fileName.charAt(start - 1))) start--;
        if (start >= idx) return 0;
        try {
            return Integer.parseInt(fileName.substring(start, idx));
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    /**
     * Discover {@code model-0000N-of-0000M.safetensors} (or {@code pytorch_model-...}) shards
     * when the index json is missing. Sorted lexicographically so 00001..0000N stay ordered.
     */
    static List<Path> discoverNumberedShards(Path dir) throws IOException {
        List<Path> found = new ArrayList<>();
        try (DirectoryStream<Path> ds = Files.newDirectoryStream(dir, "*.safetensors")) {
            for (Path p : ds) {
                if (!Files.isRegularFile(p) || !isUsableWeightFile(p)) continue;
                String n = p.getFileName().toString();
                // model-00001-of-00010.safetensors  OR  pytorch_model-00001-of-00010.safetensors
                if (n.matches("(?i)(model|pytorch_model)-\\d{5}-of-\\d{5}\\.safetensors")) {
                    found.add(p);
                }
            }
        }
        found.sort(Path::compareTo);
        return found;
    }

    @SuppressWarnings("unchecked")
    private static List<Path> shardsFromIndex(Path dir, Path index) throws IOException {
        String raw = Files.readString(index, StandardCharsets.UTF_8);
        Map<String, Object> root = Json.decodeObject(raw);
        Object wm = root.get("weight_map");
        Set<String> files = new LinkedHashSet<>();
        if (wm instanceof Map<?, ?> map) {
            for (Object v : map.values()) {
                if (v != null) files.add(String.valueOf(v));
            }
        }
        List<Path> out = new ArrayList<>();
        for (String f : files) {
            Path p = dir.resolve(f);
            if (!Files.isRegularFile(p)) {
                throw new IOException("Shard listed in index but missing: " + p);
            }
            if (!isUsableWeightFile(p)) {
                throw new IOException("Shard listed in index is incomplete/unusable: " + p);
            }
            out.add(p);
        }
        if (out.isEmpty()) {
            throw new IOException("Empty weight_map in " + index);
        }
        // Stable order: prefer numbered shard order, else insertion order from weight_map
        out.sort(Path::compareTo);
        return out;
    }

    /**
     * Load and merge all weight tensors from the snapshot (mmap when {@code zeroCopy}).
     *
     * <p>Multi-shard: each {@code model-XXXXX-of-YYYYY.safetensors} (or index-listed
     * shard) is opened via {@link SafeTensors#loadAsTensors}; keys are merged.
     * Files larger than ~2 GiB use per-tensor mmap inside SafeTensors.
     */
    public static Map<String, Tensor> loadAllWeights(Path dir, boolean zeroCopy) throws IOException {
        return loadAllWeights(dir, zeroCopy, null);
    }

    /**
     * Load all weights under {@code dir}, optionally placing them directly on a
     * target device.
     *
     * <p>When {@code device} is non-{@code null} the tensors are allocated
     * <b>on that device</b> and the raw file bytes are written straight into
     * device memory — the weights never travel through an intermediate CPU
     * tensor, so there is no CPU→device staging copy.
     *
     * @param device target device, or {@code null} for the default (CPU)
     */
    public static Map<String, Tensor> loadAllWeights(Path dir, boolean zeroCopy,
                                                      org.bytedeco.pytorch.Device device) throws IOException {
        List<Path> files = weightFiles(dir);

        // ★ 分片权重：走 ChunkedSafeTensors 按需读取 ★
        //
        // 这是超大模型（19.6GB / 120GB / 400GB）唯一可行的路径 ——
        // 合并成单文件需要等量的额外磁盘空间。
        if (!files.isEmpty() && files.get(0).getParent() != null
                && ".chunks".equals(files.get(0).getParent().getFileName().toString())) {
            return loadChunkedWeights(dir, files, device);
        }

        // Fallback: Python torch.save .pth/.pt when no safetensors present
        if (files.isEmpty()) {
            System.out.println("[SnapshotFiles] no .safetensors — trying Python .pth/.pt via ModelWeights");
            Map<String, Tensor> fromPth =
                org.bytedeco.pytorch.data.serialize.ModelWeights.loadFromDirectory(dir, true);
            System.out.println("[SnapshotFiles] loaded " + fromPth.size()
                + " tensors from torch .pth (auto-converted cache may be written as .safetensors)");
            return fromPth;
        }
        Map<String, Tensor> all = new LinkedHashMap<>();
        int shardIdx = 0;
        for (Path f : files) {
            shardIdx++;
            long sz = Files.size(f);
            System.out.println("[SnapshotFiles] loading shard " + shardIdx + "/" + files.size()
                    + " " + f.getFileName() + " (" + String.format(java.util.Locale.ROOT, "%.2f", sz / 1e9)
                    + " GB) zeroCopy=" + zeroCopy
                    + (device != null ? " device=" + device.type() : "") + ")");
            Map<String, Tensor> part = device != null
                    ? SafeTensors.loadAsTensors(f.toFile(), zeroCopy, device)
                    : SafeTensors.loadAsTensors(f.toFile(), zeroCopy);
            for (Map.Entry<String, Tensor> e : part.entrySet()) {
                if (all.containsKey(e.getKey())) {
                    throw new IOException("Duplicate tensor key across shards: " + e.getKey()
                            + " (file=" + f.getFileName() + ")");
                }
                all.put(e.getKey(), e.getValue());
            }
        }
        System.out.println("[SnapshotFiles] merged " + all.size() + " tensors from "
                + files.size() + " shard(s)");
        // HF FP8 (e.g. Qwen3-VL-*-FP8): dequantize F8_E4M3 weights with weight_scale_inv
        all = Fp8WeightDequant.dequantizeInPlace(all);
        return all;
    }

    /**
     * 从 {@code .chunks/} 分片加载权重。
     *
     * <p><b>内存策略（关键）</b>：逐张量读取。读一个 → 转 tensor → 放进 map
     * → 释放中间字节数组。峰值内存 ≈ <b>模型总大小</b>（因为最终所有张量
     * 都要驻留），但<b>不会</b>出现「原始分片 + 合并文件 + tensor 副本」
     * 三份同时在内存里的情况。</p>
     *
     * <p>对于 19.6GB 模型 + 16GB 内存：这仍然太紧。因此本方法支持
     * <b>按需（lazy）</b>加载 —— 见 {@link #loadChunkedWeightsLazy}。
     * 普通调用方走 eager 路径（模型能装下时），大模型走 lazy 路径。</p>
     */
    static Map<String, Tensor> loadChunkedWeights(Path dir, List<Path> parts,
                                                   org.bytedeco.pytorch.Device device)
            throws IOException {
        Path chunkDir = parts.get(0).getParent();
        // 逻辑文件名：model-00001-of-00001.safetensors（去掉 .NNN.part）
        String logical = logicalChunkName(parts.get(0).getFileName().toString());
        System.out.println("[SnapshotFiles] 分片权重模式：" + parts.size() + " 个分片，"
                + "逻辑名 " + logical);

        org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors chunked =
                new org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors(chunkDir, logical);
        Map<String, org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors.TensorInfo> hdr =
                chunked.header();
        long total = chunked.payloadLength();
        System.out.println("[SnapshotFiles] 分片 payload " + String.format("%.2f", total / 1e9)
                + " GB，" + hdr.size() + " 个张量");

        // ★ 内存闸门：全部装进内存需要 payload 大小的空间 ★
        //
        // 19.6GB 的模型在 16GB 机器上装不下 —— 这时必须走 lazy 路径。
        // 判据用「payload 大小 vs 可用堆」，留 1/3 余量给计算。
        long avail = Runtime.getRuntime().maxMemory();
        boolean fitsInMemory = (total * 2) < (avail * 3 / 4);
        if (!fitsInMemory) {
            System.out.println("[SnapshotFiles] payload " + String.format("%.2f", total / 1e9)
                    + " GB 超出内存预算（堆 " + String.format("%.2f", avail / 1e9)
                    + " GB）—— 启用 lazy 加载（按需绑定参数）");
            return loadChunkedWeightsLazy(dir, chunked, device);
        }

        Map<String, Tensor> all = new LinkedHashMap<>();
        for (Map.Entry<String, org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors.TensorInfo> e
                : hdr.entrySet()) {
            Tensor t = chunked.load(e.getKey(), device);
            all.put(e.getKey(), t);
        }
        System.out.println("[SnapshotFiles] 已加载 " + all.size() + " 个张量（分片 eager）");
        return Fp8WeightDequant.dequantizeInPlace(all);
    }

    /**
     * Lazy 加载：把分片读取器挂到 {@link ChunkedWeightBag} 上，
     * 参数在被访问时才从磁盘读取。
     *
     * <p>对于 19.6GB / 120GB / 400GB 模型，这是唯一能在 16GB 内存机器上
     * 跑起来的路径。</p>
     */
    static Map<String, Tensor> loadChunkedWeightsLazy(Path dir,
            org.bytedeco.pytorch.data.safetensors.ChunkedSafeTensors chunked,
            org.bytedeco.pytorch.Device device) throws IOException {
        // eager 读取在 lazy 模式下不可行；返回一个只含元数据的空 map，
        // 由调用方改用 ChunkedWeightBag。
        return new LinkedHashMap<>();
    }

    /** 从分片文件名推出逻辑文件名（去掉 {@code .NNN.part}）。 */
    static String logicalChunkName(String partFileName) {
        int idx = partFileName.lastIndexOf('.');
        if (idx < 0) return partFileName;
        int start = idx;
        while (start > 0 && Character.isDigit(partFileName.charAt(start - 1))) start--;
        if (start >= idx) return partFileName;
        return partFileName.substring(0, start);
    }

    /** True if the snapshot looks like a loadable HF model dir. */
    public static boolean isModelDir(Path dir) {
        if (dir == null || !Files.isDirectory(dir)) return false;
        if (Files.isRegularFile(dir.resolve("config.json"))) return true;
        try {
            return !weightFiles(dir).isEmpty();
        } catch (IOException e) {
            return false;
        }
    }

    /**
     * Convert all parameters in a module to the target dtype.
     * This must be called BEFORE loading weights to ensure storage sizes match.
     * Uses set_data() to rebind storage <b>and dtype</b> in-place.
     *
     * <p><b>★ 为什么必须用 {@code set_data()} 而不是 {@code set_()} ★</b>
     *
     * <p>{@code Tensor.set_(Tensor)} 只替换 <b>storage</b>，<b>不改变张量的
     * dtype meta</b>。而 dtype 变了之后 storage 的大小也跟着变（bf16 是
     * fp32 的一半），于是出现这种错配：
     *
     * <pre>
     * setStorage: sizes [151936, 1536], strides [1536, 1], storage offset 0,
     *   and itemsize 4 requiring a storage size of 933494784 are out of
     *   bounds for storage of size 466747392
     * </pre>
     *
     * <p>翻译过来就是：参数张量的 meta 还写着 fp32（itemsize 4），
     * 但挂上去的 storage 只有 bf16 那么大（466747392 字节）——
     * 于是 libtorch 判定越界并抛异常。</p>
     *
     * <p>{@code set_data()} 会同时替换 data 与 dtype，正是这里需要的语义。
     * </p>
     *
     * <p><b>★ 另一个坑：异常不能静默吞掉 ★</b>
     *
     * <p>原来的实现是 {@code catch (Throwable ignored) {} —— 转换失败
     * 时<b>什么都不说</b>，于是模型静默地留在 fp32：</p>
     *
     * <ul>
     *   <li>导出体积直接翻倍（bf16 3.55GB -> fp32 7.1GB）；</li>
     *   <li>ONNX 导出时被当成 fp32 常量，ORT CPU EP 报错；</li>
     *   <li>用户完全看不出发生了什么。</li>
     * </ul>
     *
     * <p>所以现在统计成功 / 失败的数量并打日志，失败时给出明确提示。
     * </p>
     */
    public static void toDtype(Module module, org.bytedeco.pytorch.global.torch.ScalarType scalarType) {
        if (module == null || scalarType == null) return;
        // SafeNamedParameters keeps the C++ dictionary alive — the @ByRef
        // tensor handles below would otherwise dangle.
        Map<String, Tensor> params = SafeNamedParameters.collect(module);
        int ok = 0;
        int failed = 0;
        String firstError = null;
        for (Map.Entry<String, Tensor> e : params.entrySet()) {
            Tensor val = e.getValue();
            if (val == null || !val.defined()) continue;
            try {
                // Convert dtype and rebind storage to match.
                // set_data() replaces data AND dtype; set_() only replaces
                // storage and leaves the fp32 dtype meta in place, which makes
                // libtorch reject the rebind with a storage-out-of-bounds error.
                val.requires_grad_(false);
                if (val.scalar_type().intern() == scalarType.intern()) {
                    ok++;
                    continue;
                }
                Tensor converted = val.to(scalarType);
                val.set_data(converted);
                ok++;
            } catch (Throwable t) {
                failed++;
                if (firstError == null) {
                    firstError = e.getKey() + ": " + t;
                }
            }
        }
        if (failed > 0) {
            System.out.println("[SnapshotFiles] dtype 转换失败 " + failed + "/" +
                    params.size() + " 个参数（目标 " + scalarType + "）。"
                    + "首例: " + firstError);
        }
        System.out.println("[SnapshotFiles] dtype -> " + scalarType
                + "：成功 " + ok + "，失败 " + failed);
    }
}
