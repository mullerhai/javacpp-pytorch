package org.bytedeco.pytorch.recommend;

import org.bytedeco.pytorch.export.ConstructorArgs;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;

/**
 * 把「特征字典输入」的推荐模型包装成「单张量输入」的模型。
 *
 * <h2>为什么需要它</h2>
 *
 * <p>推荐模型的 forward 签名普遍是 {@code forward(Map<String, Tensor>)}——
 * 一堆稀疏特征索引（形状 {@code [batch]}）加若干序列特征索引
 * （形状 {@code [batch, seq_len]}）。但 ONNX 导出 / TorchScript trace
 * 只能接受<b>位置化的张量参数</b>，没法直接表达「按名字取特征」的字典语义。</p>
 *
 * <p>本适配器把字典输入压平成一个张量：</p>
 *
 * <pre>
 *   输入： input  形状 [batch, total]
 *          total = Σ 每个特征的每样本元素个数
 *          （稀疏特征算 1 个，序列特征算 seq_len 个）
 *
 *   内部：  沿最后一维切片 → 还原成 [batch, 1] / [batch, seq_len]
 *          → 组装回 Map&lt;String, Tensor&gt;
 *          → 调用被包装模型的 forward(map)
 * </pre>
 *
 * <p>这样 trace 出来的图是纯张量运算，可以正常导出 ONNX / TorchScript / AOT，
 * 并且能被官方 ONNX Runtime 直接加载推理。</p>
 *
 * <h2>用法</h2>
 *
 * <pre>{@code
 * FeatureMapAdapter adapter = new FeatureMapAdapter(model, "f0", "f1", "seq0");
 * Tensor flat = adapter.flatten(Map.of("f0", idx0, "f1", idx1, "seq0", seq));
 * Tensor out  = adapter.forward(flat);
 * }</pre>
 *
 * <p>被包装的模型会被注册成子模块（名字 {@code inner}），
 * 因此它的参数会随导出一起保存。</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class FeatureMapAdapter extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final Module inner;
    /** 特征名 -> 该特征每个样本占用的元素个数（稀疏=1，序列=seq_len）。 */
    private final Map<String, Integer> featureWidths = new LinkedHashMap<>();
    private final List<String> featureNames = new ArrayList<>();
    /** 每个特征在展平张量里的起始列。 */
    private final List<Integer> featureOffsets = new ArrayList<>();
    private int totalWidth;

    /**
     * 附加特征（不是「特征字典」的一部分，而是模型的<b>额外输入</b>）。
     *
     * <p>典型例子是 DIN：它需要三份输入 —— 稀疏特征 map、序列特征 map，
     * 以及「目标物品」map（每个序列字段一个目标 id）。目标物品不属于
     * 普通特征，但必须能被展平成张量的一部分，否则 ONNX 导出时
     * 图里就没有这个输入，回读时无从喂入。</p>
     *
     * <p>附加特征排在展平张量的主特征之后，偏移在 {@link #flatten} 时计算。</p>
     */
    private final Map<String, Tensor> extraTensors = new LinkedHashMap<>();
    private final Map<String, Integer> extraWidths = new LinkedHashMap<>();
    /**
     * 附加特征原本的 rank（1 或 2）。
     *
     * <p>展平时统一成 {@code [batch, width]}，但回读时必须<b>还原成原 rank</b>：
     * 例如 MultiDomainCTR 的 {@code domainIds} 在 eager 路径是一维
     * {@code [batch]}，若回读成 {@code [batch, 1]}，
     * {@code domainEmbedding(domainIds)} 会得到 {@code [batch, 1, 16]}，
     * 与 {@code adapted}（{@code [batch, 32]}）做 cat 时就会报
     * "Sizes of tensors must match except in dimension 1"。</p>
     */
    private final Map<String, Integer> extraRanks = new LinkedHashMap<>();
    /** 附加特征在展平张量里的起始列。 */
    private final List<Integer> extraOffsets = new ArrayList<>();

    /**
     * 构造适配器。
     *
     * @param inner    被包装的推荐模型
     * @param features 特征名列表（顺序决定展平后的列顺序）
     */
    public FeatureMapAdapter(Module inner, String... features) {
        super("FeatureMapAdapter");
        this.inner = inner;
        register_module("inner", inner);
        for (String f : features) {
            featureNames.add(f);
            featureOffsets.add(totalWidth);
            // 默认宽度 1（稀疏特征）；序列特征在 bindInputs 时修正。
            featureWidths.put(f, 1);
            totalWidth += 1;
        }
    
        ConstructorArgs.record(this, "inner", inner, "features", features);
}

    /**
     * 绑定实际输入，从而确定每个特征的宽度（稀疏=1，序列=seq_len）。
     *
     * <p>必须在导出 / 前向之前调用一次。</p>
     *
     * @param inputs 特征字典
     */
    public void bindInputs(Map<String, Tensor> inputs) {
        featureWidths.clear();
        featureNames.clear();
        featureOffsets.clear();
        totalWidth = 0;
        for (Map.Entry<String, Tensor> e : inputs.entrySet()) {
            Tensor t = e.getValue();
            if (t == null || t.isNull()) continue;
            featureNames.add(e.getKey());
            featureOffsets.add(totalWidth);
            // 形状 [batch, seq] 或 [batch, 1] → 每样本宽度 = t.size(1)
            long width = t.dim() >= 2L ? t.size(1) : 1L;
            featureWidths.put(e.getKey(), (int) width);
            totalWidth += (int) width;
        }
        recomputeExtraOffsets();
    }

    /** 展平后的总宽度（含附加特征）。 */
    public int totalWidth() { return totalWidth; }

    /**
     * 绑定附加输入（不属于特征字典的额外张量，如 DIN 的目标物品 id）。
     *
     * <p>附加特征会被展平到张量的末尾，并按 {@link #extraNames()} 的顺序排列。
     * 必须在 {@link #flatten} 之前调用。</p>
     *
     * @param extras 附加特征字典（键名保持稳定，建议用 {@code 特征名 + "@target"}）
     */
    public void bindExtras(Map<String, Tensor> extras) {
        extraTensors.clear();
        extraWidths.clear();
        extraRanks.clear();
        if (extras == null) return;
        for (Map.Entry<String, Tensor> e : extras.entrySet()) {
            Tensor t = e.getValue();
            if (t == null || t.isNull()) continue;
            extraTensors.put(e.getKey(), t);
            long width = t.dim() >= 2L ? t.size(1) : 1L;
            extraWidths.put(e.getKey(), (int) width);
            // 记录原 rank（1 = 一维 [batch]，2 = 二维 [batch, width]）。
            extraRanks.put(e.getKey(), (int) t.dim());
        }
        recomputeExtraOffsets();
    }

    /** 附加特征的键名列表（展平顺序）。 */
    public List<String> extraNames() { return new ArrayList<>(extraTensors.keySet()); }

    /** 计算附加特征在展平张量里的起始偏移。 */
    private void recomputeExtraOffsets() {
        int off = 0;
        for (String f : featureNames) {
            off += featureWidths.getOrDefault(f, 1);
        }
        extraOffsets.clear();
        for (String k : extraTensors.keySet()) {
            extraOffsets.add(off);
            off += extraWidths.getOrDefault(k, 1);
        }
    }

    /** 特征名列表（与列顺序一致）。 */
    public List<String> featureNames() { return featureNames; }

    /**
     * 把特征字典展平成单个张量 {@code [batch, totalWidth]}。
     *
     * @param inputs 特征字典
     * @return 展平后的张量
     */
    public Tensor flatten(Map<String, Tensor> inputs) {
        if (featureNames.isEmpty()) {
            bindInputs(inputs);
        }
        int batch = 0;
        for (Map.Entry<String, Tensor> e : inputs.entrySet()) {
            Tensor t = e.getValue();
            if (t != null && !t.isNull()) { batch = (int) t.size(0); break; }
        }
        List<Tensor> cols = new ArrayList<>();
        for (String name : featureNames) {
            Tensor t = inputs.get(name);
            if (t == null || t.isNull()) continue;
            int width = featureWidths.getOrDefault(name, 1);
            // 统一成 [batch, width]
            Tensor flat = t.dim() >= 2L ? t.reshape(new long[]{t.size(0), t.size(1)})
                    : t.reshape(new long[]{t.size(0), 1L});
            if (flat.size(1) != width) {
                // 宽度不匹配时截断/补齐，保证列数与布局一致。
                long actual = flat.size(1);
                if (actual > width) {
                    flat = flat.narrow(1L, 0L, width);
                } else {
                    flat = torch.constant_pad_nd(flat, new long[]{0L, width - actual},
                            new org.bytedeco.pytorch.Scalar(0L));
                }
            }
            cols.add(flat.contiguous());
        }
        if (cols.isEmpty()) {
            throw new IllegalArgumentException("FeatureMapAdapter: 没有可用的输入特征");
        }
        // 附加特征（如 DIN 的目标物品 id）接在主特征之后。
        for (int i = 0; i < extraTensors.size(); i++) {
            String key = new ArrayList<>(extraTensors.keySet()).get(i);
            Tensor t = extraTensors.get(key);
            if (t == null || t.isNull()) continue;
            // ★ 设备对齐 ★
            // extras（如 DIN 的目标物品 id）通常由用例现场用 torch.tensor 创建，
            // 默认落在 CPU 上；主特征在 MPS 上。torch.cat 混合设备会报
            // "Expected all tensors to be on the same device"。
            // 这里按第一列主特征所在的设备把 extras 搬过去。
            if (!cols.isEmpty()) {
                try {
                    org.bytedeco.pytorch.Device ref = cols.get(0).device();
                    org.bytedeco.pytorch.Device td = t.device();
                    if (ref != null && td != null && ref.is_mps() != td.is_mps()) {
                        t = t.to(ref, t.scalar_type());
                    }
                } catch (Throwable ignored) {
                    // 搬不动就保持原样，让后续算子自然报出真实错误
                }
            }
            int width = extraWidths.getOrDefault(key, 1);
            Tensor flat = t.dim() >= 2L ? t.reshape(new long[]{t.size(0), t.size(1)})
                    : t.reshape(new long[]{t.size(0), 1L});
            // ★ 附加特征必须与主特征同设备 ★
            // 附加特征往往是用 torch.tensor(...) 直接构造的（默认 CPU），
            // 而主特征已经被搬到 MPS，cat 时会报
            //   "Passed CPU tensor to MPS op"
            flat = DevConst.align(cols.get(0), flat);
            if (flat.size(1) != width) {
                long actual = flat.size(1);
                if (actual > width) {
                    flat = flat.narrow(1L, 0L, width);
                } else {
                    flat = torch.constant_pad_nd(flat, new long[]{0L, width - actual},
                            new org.bytedeco.pytorch.Scalar(0L));
                }
            }
            cols.add(flat.contiguous());
        }
        org.bytedeco.pytorch.TensorVector vec = new org.bytedeco.pytorch.TensorVector();
        for (Tensor c : cols) vec.push_back(c);
        return torch.cat(vec, 1L);
    }

    /**
     * 把展平张量还原成特征字典。
     *
     * @param flat 形状 [batch, totalWidth] 的张量
     * @return 特征字典
     */
    public Map<String, Tensor> unflatten(Tensor flat) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        for (int i = 0; i < featureNames.size(); i++) {
            String name = featureNames.get(i);
            int offset = featureOffsets.get(i);
            int width = featureWidths.getOrDefault(name, 1);
            long start = offset;
            long len = width;
            if (start + len > flat.size(1)) {
                // 宽度对不上（模型被重新构造过）：尽量取到末尾。
                len = Math.max(1L, flat.size(1) - start);
            }
            Tensor slice = flat.narrow(1L, start, len).contiguous();
            if (width == 1 && slice.dim() == 2L) {
                slice = slice.squeeze(1L);
            }
            out.put(name, slice);
        }
        return out;
    }

    /**
     * 从展平张量里切出附加特征（如 DIN 的目标物品 id）。
     *
     * @param flat 形状 [batch, totalWidth] 的张量
     * @return 附加特征字典（键为 {@link #bindExtras} 时用的键）
     */
    public Map<String, Tensor> unflattenExtras(Tensor flat) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        List<String> keys = new ArrayList<>(extraTensors.keySet());
        for (int i = 0; i < keys.size(); i++) {
            String key = keys.get(i);
            if (i >= extraOffsets.size()) break;
            int offset = extraOffsets.get(i);
            int width = extraWidths.getOrDefault(key, 1);
            long start = offset;
            long len = width;
            if (start + len > flat.size(1)) {
                len = Math.max(1L, flat.size(1) - start);
            }
            Tensor slice = flat.narrow(1L, start, len).contiguous();
            // 按**绑定时的原 rank** 还原：
            //   rank 1 → [batch]        （MultiDomainCTR 的 domainIds 等）
            //   rank 2 → [batch, width] （DIN 的目标物品 id）
            //
            // 注意：DIN 的目标物品 id 原本是 [batch, 1]，绝不能压成 [batch]，
            // 否则模型侧的形状推导出错。
            int rank = extraRanks.getOrDefault(key, 2);
            if (rank == 1) {
                slice = slice.squeeze(1L);
            }
            out.put(key, slice);
        }
        return out;
    }

    /**
     * 单张量前向：切片 → 还原特征字典 → 调用被包装模型。
     *
     * @param input 形状 [batch, totalWidth]
     * @return 被包装模型的输出
     */
    @Override
    public Tensor forward(Tensor input) {
        Map<String, Tensor> feats = unflatten(input);
        return callInner(feats, unflattenExtras(input));
    }

    /**
     * 调用被包装模型的 forward(Map)。
     *
     * <p>被包装模型的 forward 签名因模型而异（有的拆成 sparse/seq 两张 map，
     * 有的带额外的 target index），这里按常见形态依次尝试。</p>
     */
    private Tensor callInner(Map<String, Tensor> feats, Map<String, Tensor> extras) {
        Map<String, Tensor> sparse = new LinkedHashMap<>();
        Map<String, Tensor> seq = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : feats.entrySet()) {
            Tensor t = e.getValue();
            if (t != null && t.dim() >= 2L) seq.put(e.getKey(), t);
            else sparse.put(e.getKey(), t);
        }
        // 0) 三张 map：sparse + seq + target（DIN 这类带目标物品的模型）
        //    必须放在最前面：DIN 同时有 forward(Map,Map) 和 forward(Map,Map,Map)，
        //    若先试两 map 形态会拿到语义错误的结果。
        if (extras != null && !extras.isEmpty()) {
            try {
                Tensor r = invokeThreeMaps(sparse, seq, extras);
                if (r != null) {
                    return r;
                }
            } catch (NoSuchMethodError | IllegalArgumentException ignored) {
                // 继续尝试
            }
            // 0b) 五张 map：sparse + seq + cate + time + target（SIM 这类模型）
            //     特征按「稀疏 / 序列 / 类目 / 时间」四类拆开，
            //     再加上「目标物品」第五张 map。
            try {
                Tensor r = invokeFiveMaps(sparse, seq, extras);
                if (r != null) {
                    return r;
                }
            } catch (NoSuchMethodError | IllegalArgumentException ignored) {
                // 继续尝试
            }
            // 0c) 两张 map + 一个张量：sparse + seq + targetIdx（MEMBA 这类模型）
            //     第三个参数是**单个张量**（目标物品 id），不是 map。
            try {
                Tensor extra = pickExtraTensor(extras, seq);
                if (extra != null) {
                    Tensor r = FeatureMapInvoker.forwardTwoMapsTensor(inner, sparse, seq, extra);
                    if (r != null) {
                        return r;
                    }
                }
            } catch (NoSuchMethodError | IllegalArgumentException ignored) {
                // 继续尝试
            }
        }
        // 0d) forwardPair(Map) —— FaceBookDSSM 这类双塔模型。
        //     它的 forward 方法名不是 "forward"，所以前面的分支全都匹配不上，
        //     必须显式支持。返回 Tensor[]，取第 0 个。
        try {
            Tensor r = FeatureMapInvoker.forwardPair(inner, feats);
            if (r != null) {
                return r;
            }
        } catch (NoSuchMethodError | IllegalArgumentException ignored) {
            // 继续尝试
        }
        // 0e) forward(Map, Tensor) —— MetaHeac 这类「稀疏特征 + 任务索引」模型。
        //     第二个参数是「任务下标」，不是序列特征；
        //     这里的下标取 batch 内第一行（所有样本共享同一个任务）。
        if (extras != null && !extras.isEmpty()) {
            try {
                Tensor extra = pickExtraTensor(extras, seq);
                if (extra != null) {
                    Tensor r = FeatureMapInvoker.forwardMapTensorIndex(inner, feats, extra);
                    if (r != null) {
                        return r;
                    }
                }
            } catch (NoSuchMethodError | IllegalArgumentException ignored) {
                // 继续尝试
            }
        }
        // 1) 单一 map
        try {
            return invokeSingleMap(feats);
        } catch (NoSuchMethodError | IllegalArgumentException ignored) {
            // 继续尝试其它形态
        }
        // 1b) 一个张量 + 一张 map（SearchConversion 这类模型）
        //     forward(Tensor queryTokenIds, Map itemFeatures)：
        //     第一个参数是查询词 id 张量，第二个是物品特征 map。
        if (extras != null && !extras.isEmpty()) {
            try {
                Tensor extra = pickExtraTensor(extras, seq);
                if (extra != null) {
                    Tensor r = FeatureMapInvoker.forwardTensorMap(inner, extra, sparse);
                    if (r != null) {
                        return r;
                    }
                }
            } catch (NoSuchMethodError | IllegalArgumentException ignored) {
                // 继续尝试
            }
        }
        // 3) 一张 map + 一个张量（MIND / SINE / MultiDomainCTR / D2Q / PEPNet）
        //    这类模型的 forward(Map, Tensor) 里，第二个参数是「额外的单个张量」
        //    （序列索引 / 场景 id / 时长桶）。它必须放在 prefix 拆分之前：
        //    MIND 这类模型没有 forward(Map,Map)，但如果先试 prefix 拆分，
        //    会把「特征 map + 序列」误当成两张 map 而拿到错误语义。
        //
        //    额外张量的来源有两种：
        //      * extras 里恰好只有一个张量（用 @extra 后缀标记）；
        //      * 特征字典里的序列特征（唯一的那个）。
        if (extras != null && !extras.isEmpty()) {
            try {
                Tensor extra = pickExtraTensor(extras, seq);
                if (extra != null) {
                    Tensor r = FeatureMapInvoker.forwardMapTensor(inner, sparse, seq, extra);
                    if (r != null) {
                        return r;
                    }
                }
            } catch (NoSuchMethodError | IllegalArgumentException ignored) {
                // 继续尝试
            }
        }
        // 2) 按前缀拆两张 map（DSSM 双塔：user 侧 u* / item 侧 i*）
        //    注意要在 sparse/seq 形态之前试，因为像 DSSM 这种模型
        //    forward(userMap, itemMap) 的两个参数都是「稀疏特征 map」，
        //    按 sparse/seq 拆会得到错误的结果。
        try {
            Tensor r = invokeTwoMapsByPrefix(feats);
            if (r != null) {
                return r;
            }
        } catch (NoSuchMethodError | IllegalArgumentException ignored) {
            // 继续尝试
        }
        // 3) sparse + seq 两张 map
        try {
            return invokeTwoMaps(sparse, seq);
        } catch (NoSuchMethodError | IllegalArgumentException ignored) {
            // 继续尝试
        }
        throw new IllegalStateException(
                "FeatureMapAdapter: 无法调用被包装模型 " + inner.getClass().getSimpleName()
                + " 的 forward，特征 = " + feats.keySet());
    }

    private Tensor invokeSingleMap(Map<String, Tensor> feats) {
        return FeatureMapInvoker.forwardSingle(inner, feats);
    }

    private Tensor invokeTwoMapsByPrefix(Map<String, Tensor> feats) {
        return FeatureMapInvoker.forwardTwoByPrefix(inner, feats);
    }

    private Tensor invokeTwoMaps(Map<String, Tensor> sparse, Map<String, Tensor> seq) {
        return FeatureMapInvoker.forwardTwo(inner, sparse, seq);
    }

    /**
     * 从附加特征 / 序列特征里挑出「Map + 单张量」形态要用的那个额外张量。
     *
     * <p>优先用 {@code @extra} 后缀显式标记的附加张量（语义最明确）；
     * 否则退而用序列特征字典里唯一的那一个（序列索引），
     * 再否则用附加特征字典里唯一的那一个（场景 id / 时长桶）。</p>
     *
     * @param extras 附加特征字典
     * @param seq    序列特征字典
     * @return 额外张量；找不到返回 {@code null}
     */
    private static Tensor pickExtraTensor(Map<String, Tensor> extras,
                                           Map<String, Tensor> seq) {
        // 1) 显式 @extra 标记
        for (Map.Entry<String, Tensor> e : extras.entrySet()) {
            if (e.getKey().endsWith("@extra")) {
                Tensor t = e.getValue();
                if (t != null && !t.isNull()) return t;
            }
        }
        // 2) 唯一的序列特征（MIND / SINE 的序列索引）
        if (seq.size() == 1) {
            Tensor t = seq.values().iterator().next();
            if (t != null && !t.isNull()) return t;
        }
        // 3) 唯一的附加特征（MultiDomainCTR 的 domainIds 等）
        if (extras.size() == 1) {
            Tensor t = extras.values().iterator().next();
            if (t != null && !t.isNull()) return t;
        }
        return null;
    }

    /**
     * 调用 {@code forward(Map, Map, Map, Map, Map)} 形态（SIM 这类模型）。
     *
     * <p>五张 map 的顺序是：稀疏特征、序列特征、类目特征、时间特征、目标物品。
     * 类目 / 时间特征靠<b>特征名前缀</b>区分（{@code cate*} / {@code time*}），
     * 剩下的序列特征归入第二张 map。</p>
     */
    private Tensor invokeFiveMaps(Map<String, Tensor> sparse, Map<String, Tensor> seq,
                                   Map<String, Tensor> extras) {
        Method fwd = null;
        try {
            fwd = inner.getClass().getMethod("forward", Map.class, Map.class, Map.class,
                    Map.class, Map.class);
        } catch (NoSuchMethodException e) {
            return null;
        }
        if (fwd.getDeclaringClass() == Module.class) return null;

        Map<String, Tensor> cate = new LinkedHashMap<>();
        Map<String, Tensor> time = new LinkedHashMap<>();
        Map<String, Tensor> seqOnly = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : seq.entrySet()) {
            String k = e.getKey();
            if (k.startsWith("cate")) cate.put(k, e.getValue());
            else if (k.startsWith("time")) time.put(k, e.getValue());
            else seqOnly.put(k, e.getValue());
        }
        Map<String, Tensor> tgt = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : extras.entrySet()) {
            String k = e.getKey();
            int at = k.indexOf("@");
            tgt.put(at >= 0 ? k.substring(0, at) : k, e.getValue());
        }
        @SuppressWarnings("unchecked")
        Map<String, Tensor>[] maps = new Map[]{
                sparse, seqOnly, cate, time, tgt};
        return FeatureMapInvoker.forwardFiveMaps(inner, maps);
    }

    /** 调用 {@code forward(Map, Map, Map)} 形态（稀疏 + 序列 + 目标物品）。 */    private Tensor invokeThreeMaps(Map<String, Tensor> sparse, Map<String, Tensor> seq,
                                    Map<String, Tensor> target) {
        // 适配器里的附加特征键名带 "@target" 后缀（用来和普通特征区分），
        // 而 DIN 的目标 map 的键是「序列字段名」，所以这里去掉后缀。
        Map<String, Tensor> tgt = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : target.entrySet()) {
            String k = e.getKey();
            int at = k.indexOf("@");
            tgt.put(at >= 0 ? k.substring(0, at) : k, e.getValue());
        }
        return FeatureMapInvoker.forwardThree(inner, sparse, seq, tgt);
    }
}
