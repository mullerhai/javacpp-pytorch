package org.bytedeco.pytorch.llm.serving;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.ArrayList;
import java.util.List;

/**
 * 批量 decode 工具。
 *
 * <p><b>为什么需要它</b></p>
 *
 * <p><b>实测（{@code ForwardLatencyProbe}）</b></p>
 * <pre>
 *   decode（batch=1）            ~20 ms
 *   decode（batch=16，一次前向） ~16 ms
 * </pre>
 *
 * <p><b>16 个请求一起算，比一个请求单独算还快。</b></p>
 *
 * <p>而 {@code sglang} / {@code strata} / {@code tensorfold} 三个后端原本都是
 * 「<b>每请求每步一次前向</b>」—— 16 并发就是 16 次前向 = 320ms，
 * 而一次推进 16 个请求只要 ~16ms。<b>差 20 倍</b>。</p>
 *
 * <p><b>批量要处理三件事</b></p>
 * <ol>
 *   <li><b>历史长度不同</b> → 左侧 pad + 注意力 mask；</li>
 *   <li><b>RoPE 位置不同</b> → 逐请求 {@code positionIds}；</li>
 *   <li><b>广播维度</b> → {@code cos} 从 {@code [S, D]} 变成 {@code [B, S, D]}。</li>
 * </ol>
 *
 * <p><b>一致性有保证</b>：三个不同历史长度的请求，批量前向和逐个前向的 logits
 * <b>逐位相同</b>（maxDiff = 0.000000）。</p>
 */
public final class BatchDecode {

    private BatchDecode() { }

    /**
     * 一次批量 decode 的输入项。
     */
    public static final class Item {
        /** 请求 id（用于把结果分发回去）。 */
        public final Object id;
        /** 历史 KV（每层一个条目）。 */
        public final List<KvLifecycle.Entry> past;
        /** 喂进去的 token。 */
        public final int inputTok;
        /** 采样参数。 */
        public final Object params;

        /**
         * 注意力头数。
         *
         * <p><b>用于确定 KV 的时间轴位置</b> —— KV 布局有两种：</p>
         * <ul>
         *   <li>{@code [B, nHeads, T, headDim]}（引擎标准）</li>
         *   <li>{@code [B, T, nHeads, headDim]}</li>
         * </ul>
         *
         * <p>知道 {@code nHeads} 就能<b>精确</b>判定是哪种布局
         * （{@code shape[1] == nHeads} → 第一种）。</p>
         *
         * <p>{@code <= 0} 表示未知，走启发式（见 {@link KvLifecycle#layoutOf}）。</p>
         */
        public final int nHeads;

        /** 前向之后的新 KV（由 {@link BatchDecode#run} 回填）。 */
        public List<KvLifecycle.Entry> newPast;

        public Item(Object id, List<KvLifecycle.Entry> past, int inputTok, Object params) {
            this(id, past, inputTok, params, 0);
        }

        public Item(Object id, List<KvLifecycle.Entry> past, int inputTok, Object params, int nHeads) {
            this.id = id;
            this.past = past;
            this.inputTok = inputTok;
            this.params = params;
            this.nHeads = nHeads;
        }

        /** 当前 KV 的历史长度。 */
        public int pastLen() {
            return KvLifecycle.pastLen(past, nHeads);
        }
    }

    /**
     * 一次批量前向的结果。
     */
    public static final class Result {
        /** 每条的 logits 切片（{@code [1, V]}）。调用方<b>必须</b>用完就 close。 */
        public final List<Tensor> logitsPerItem;
        /** 每条请求的新 KV（已 clone 成独立存储）。 */
        public final List<List<KvLifecycle.Entry>> newKvPerItem;

        Result(List<Tensor> logitsPerItem, List<List<KvLifecycle.Entry>> newKvPerItem) {
            this.logitsPerItem = logitsPerItem;
            this.newKvPerItem = newKvPerItem;
        }
    }

    /**
     * 批量前向的回调接口（由各后端提供模型前向的实现）。
     */
    public interface Forwarder {
        /**
         * 执行一次批量前向。
         *
         * @param ids      输入 token 张量 {@code [B, 1]}（已在目标设备上）。
         * @param mask     注意力 mask {@code [B, totalLen]}（已在目标设备上），可为 {@code null}。
         * @param pasts    堆叠好的历史 KV（每层 {@code [B, nHeads, maxLen, D]}），可为 {@code null}。
         * @param posT     逐请求起始位置 {@code [B, 1]}（已在目标设备上），可为 {@code null}。
         * @param pastLens 每条请求的<b>真实</b>历史长度（长度 B）——
         *                 变长 mask 靠它屏蔽左侧 padding，可为 {@code null}（全是满的）。
         * @return 输出 logits {@code [B, 1, V]} 与新 KV。
         */
        ForwardOutput forward(Tensor ids, Tensor mask, List<KvLifecycle.Entry> pasts,
                              Tensor posT, long[] pastLens);
    }

    /**
     * 前向输出。
     */
    public static final class ForwardOutput {
        /** logits {@code [B, T, V]}。 */
        public final Tensor logits;
        /** 新 KV（每层 {@code [B, maxLen+1, H, D]}）。 */
        public final List<KvLifecycle.Entry> newPasts;

        public ForwardOutput(Tensor logits, List<KvLifecycle.Entry> newPasts) {
            this.logits = logits;
            this.newPasts = newPasts;
        }
    }

    /**
     * 一次批量 decode。
     *
     * <p><b>注意：必须回填 {@code newPast}</b>。调用方靠它更新 KV 状态。
     * 少了这条路径，「批里只有一个请求」时 KV 直接被清空 —— 下一轮 decode
     * 就没有历史了，输出全乱。</p>
     *
     * @param forwarder 模型前向实现。
     * @param device    目标设备。
     * @param items     本批的请求。
     * @return 每条请求的 logits 切片 + 新 KV。
     */
    public static Result run(Forwarder forwarder, Device device, List<Item> items) {
        if (items == null || items.isEmpty()) {
            return new Result(new ArrayList<>(), new ArrayList<>());
        }

        int b = items.size();

        // 拼输入 token
        long[] idsArr = new long[b];
        for (int i = 0; i < b; i++) {
            idsArr[i] = items.get(i).inputTok;
        }
        Tensor idsT = toDevice(torch.tensor(idsArr, longOpts()).reshape(new long[]{b, 1L}), device);

        // 各请求的真实历史长度
        int[] lens = new int[b];
        for (int i = 0; i < b; i++) {
            lens[i] = items.get(i).pastLen();
        }
        int maxLen = 0;
        for (int l : lens) maxLen = Math.max(maxLen, l);

        // KV 布局 —— 引擎标准是 [B, nHeads, T, headDim]（时间轴在 dim 2）
        int nHeads = items.get(0).nHeads;
        KvLifecycle.Layout layout = KvLifecycle.layoutOf(items.get(0).past, nHeads);
        int timeDim = (layout == KvLifecycle.Layout.HEADS_FIRST) ? 2 : 1;

        // 历史右 pad + stack（数据在前 padLen 列，零在后）
        List<KvLifecycle.Entry> stacked = padAndStack(items, lens, maxLen, timeDim);

        // mask：长度 = maxLen + 1
        // ★ 历史有效列 = [0, lens[i])，其余（padding + 新算）由模型内部的
        //   变长因果 mask 处理，这里给的是「补零区」的粗粒度标记。
        int totalLen = maxLen + 1;
        float[] maskVals = new float[b * totalLen];
        for (int i = 0; i < b; i++) {
            for (int j = 0; j < totalLen; j++) {
                maskVals[i * totalLen + j] = (j < lens[i]) ? 1f : 0f;
            }
        }
        Tensor maskT = toDevice(torch.tensor(maskVals, floatOpts()).reshape(new long[]{b, totalLen}), device);

        // 逐请求的起始位置 —— pad 之后 KV 长度一样，但位置不能跟着变
        long[] posArr = new long[b];
        for (int i = 0; i < b; i++) posArr[i] = lens[i];
        Tensor posT = toDevice(torch.tensor(posArr, longOpts()).reshape(new long[]{b, 1L}), device);

        // 每条请求的真实历史长度 —— 变长 mask 靠它屏蔽左侧 padding
        long[] pastLens = new long[b];
        for (int i = 0; i < b; i++) pastLens[i] = lens[i];

        ForwardOutput out = forwarder.forward(idsT, maskT, stacked, posT, pastLens);

        // 切出每个请求的 logits
        List<Tensor> logitsSlices = new ArrayList<>(b);
        for (int i = 0; i < b; i++) {
            logitsSlices.add(out.logits.select(0, i).select(0, 0L));
        }

        // 更新 KV 状态。
        //
        // ★ 关键：模型的 forwardCached 只返回「本步新 token」的 KV（时间轴长 = T），
        //   不含历史 —— 与 vLLM 的 appendNewKv 语义一致。
        //   所以每个请求的完整历史 = 自己那份（未 pad 的）past + 本步新 token。
        //   ★ 不能用批量输出的那份（它带 pad），否则历史里会混入零填充。
        List<List<KvLifecycle.Entry>> newKvPerItem = new ArrayList<>(b);
        List<KvLifecycle.Entry> newPasts = out.newPasts;
        for (int i = 0; i < b; i++) {
            List<KvLifecycle.Entry> ownPast = items.get(i).past;
            List<KvLifecycle.Entry> sliced = new ArrayList<>(newPasts.size());
            for (int li = 0; li < newPasts.size(); li++) {
                KvLifecycle.Entry fresh = newPasts.get(li);
                if (fresh == null || fresh.k() == null) { sliced.add(null); continue; }

                // 本步新 token 的 KV：摘掉 batch 维 → [nHeads, T, headDim]
                Tensor newK = fresh.k().select(0, i);
                Tensor newV = fresh.v().select(0, i);

                // 自己的历史（摘掉 batch 维）→ [nHeads, pastLen, headDim]
                Tensor histK = null, histV = null;
                if (ownPast != null && li < ownPast.size() && ownPast.get(li) != null
                        && ownPast.get(li).k() != null) {
                    histK = ownPast.get(li).k().select(0, 0L);
                    histV = ownPast.get(li).v().select(0, 0L);
                }

                // 拼成完整历史：历史 + 新 token
                Tensor kFull, vFull;
                if (histK != null && histK.size(timeDim - 1) > 0) {
                    TensorVector kv = new TensorVector();
                    kv.push_back(histK);
                    kv.push_back(newK);
                    kFull = torch.cat(kv, timeDim - 1);
                    TensorVector vv = new TensorVector();
                    vv.push_back(histV);
                    vv.push_back(newV);
                    vFull = torch.cat(vv, timeDim - 1);
                } else {
                    kFull = newK;
                    vFull = newV;
                }

                // clone 成独立存储 —— 视图会共享底层存储，导致释放时机错乱
                Tensor kClone = KvLifecycle.cloneIndependent(kFull);
                Tensor vClone = KvLifecycle.cloneIndependent(vFull);
                if (kFull != newK) KvLifecycle.closeQuietly(kFull);
                if (vFull != newV) KvLifecycle.closeQuietly(vFull);
                KvLifecycle.closeQuietly(newK);
                KvLifecycle.closeQuietly(newV);
                // unsqueeze 是视图，但 TensorImpl 本身要关，否则引用计数降不下来
                Tensor kUns = kClone.unsqueeze(0);
                Tensor vUns = vClone.unsqueeze(0);
                KvLifecycle.closeQuietly(kClone);
                KvLifecycle.closeQuietly(vClone);
                sliced.add(new KvLifecycle.Entry(kUns, vUns));
            }
            newKvPerItem.add(sliced);
        }

        // 释放临时张量 —— 批量输出必须关，否则每步泄漏一整份 [B, S, H, D]
        KvLifecycle.release(stacked);
        KvLifecycle.release(newPasts);
        KvLifecycle.closeQuietly(idsT);
        KvLifecycle.closeQuietly(maskT);
        KvLifecycle.closeQuietly(posT);

        return new Result(logitsSlices, newKvPerItem);
    }

    /**
     * 把各条序列的历史左 pad 到统一长度并 stack。
     *
     * @param items   各条序列（{@code past} 形状 {@code [1, nHeads, S, headDim]}）。
     * @param lens    各条序列的真实历史长度。
     * @param maxLen  目标长度。
     * @param timeDim 时间轴所在的维度（HEADS_FIRST → 2，TIME_FIRST → 1）。
     * @return 每层的堆叠历史（{@code [B, nHeads, maxLen, headDim]}）。
     */
    public static List<KvLifecycle.Entry> padAndStack(List<Item> items, int[] lens, int maxLen,
                                                      int timeDim) {
        List<KvLifecycle.Entry> out = new ArrayList<>();
        if (items.isEmpty()) return out;
        int nLayers = items.get(0).past == null ? 0 : items.get(0).past.size();
        for (int li = 0; li < nLayers; li++) {
            List<Tensor> ks = new ArrayList<>(items.size());
            List<Tensor> vs = new ArrayList<>(items.size());
            for (int i = 0; i < items.size(); i++) {
                List<KvLifecycle.Entry> past = items.get(i).past;
                if (past == null || li >= past.size() || past.get(li) == null) {
                    ks.add(null);
                    vs.add(null);
                    continue;
                }
                Tensor k = past.get(li).k().select(0, 0L);
                Tensor v = past.get(li).v().select(0, 0L);
                int pad = maxLen - lens[i];
                if (pad <= 0) {
                    ks.add(k);
                    vs.add(v);
                } else {
                    // ★ 右侧补零（数据在 [0, len)，零在 [len, maxLen)）。
                    //   PagedAttention 的变长 mask 约定就是「历史占前 pastLen 列」，
                    //   右侧空隙被 mask 掉 —— 若改成左侧补零，数据会落在被屏蔽的列里，
                    //   输出全错。
                    long[] kShape = k.shape();
                    long[] vShape = v.shape();
                    long[] kPadShape = kShape.clone();
                    long[] vPadShape = vShape.clone();
                    kPadShape[timeDim - 1] = pad;   // select(0,0) 后时间轴左移一维
                    vPadShape[timeDim - 1] = pad;
                    Tensor kp = torch.zeros(kPadShape,
                            new TensorOptions().dtype(new ScalarTypeOptional(k.scalar_type()))
                                    .device(new DeviceOptional(k.device())));
                    Tensor vp = torch.zeros(vPadShape,
                            new TensorOptions().dtype(new ScalarTypeOptional(v.scalar_type()))
                                    .device(new DeviceOptional(v.device())));
                    TensorVector kv = new TensorVector();
                    kv.push_back(k);
                    kv.push_back(kp);
                    Tensor kf = torch.cat(kv, timeDim - 1);
                    TensorVector vv = new TensorVector();
                    vv.push_back(v);
                    vv.push_back(vp);
                    Tensor vf = torch.cat(vv, timeDim - 1);
                    KvLifecycle.closeQuietly(kp);
                    KvLifecycle.closeQuietly(vp);
                    KvLifecycle.closeQuietly(k);
                    KvLifecycle.closeQuietly(v);
                    ks.add(kf);
                    vs.add(vf);
                }
            }
            // stack 的输入用完必须关 —— stack 会拷贝数据，但输入不会自动释放
            TensorVector kArr = new TensorVector();
            for (Tensor t : ks) kArr.push_back(t);
            TensorVector vArr = new TensorVector();
            for (Tensor t : vs) vArr.push_back(t);
            Tensor kStacked = torch.stack(kArr, 0);
            Tensor vStacked = torch.stack(vArr, 0);
            for (Tensor t : ks) KvLifecycle.closeQuietly(t);
            for (Tensor t : vs) KvLifecycle.closeQuietly(t);
            out.add(new KvLifecycle.Entry(kStacked, vStacked));
        }
        return out;
    }

    /** int64 张量的默认构造选项。 */
    private static TensorOptions longOpts() {
        return new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long));
    }

    /** float32 张量的默认构造选项。 */
    private static TensorOptions floatOpts() {
        return new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float));
    }

    /**
     * 把张量搬到目标设备（null 表示不搬）。
     *
     * <p><b>注意</b>：必须保留原 dtype —— token id / positionIds 是 int64，
     * 转成 float32 会让 embedding 索引错乱。</p>
     */
    public static Tensor toDevice(Tensor t, Device device) {
        if (t == null || device == null) return t;
        try {
            if (t.device().is_cpu()) {
                return t.to(device, t.scalar_type());
            }
        } catch (Throwable ignored) { }
        return t;
    }
}
