package org.bytedeco.pytorch.llm.llamacpp.model;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.llamacpp.LlamaArchitecture;
import org.bytedeco.pytorch.llm.llamacpp.LlamaHParams;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * ★ MPS / CUDA 加速的 GGUF 推理引擎 ★
 *
 * <p>{@link LlamaTransformer} 是纯 Java 的 float[] 实现（mmap + 手写
 * matvec），它<b>只能在 CPU 上跑</b>。本类把同样的 GGUF 权重搬到
 * libtorch 的设备内存里，用 {@code torch.mm} / {@code torch.matmul}
 * 在 GPU（Apple MPS）上做矩阵乘。</p>
 *
 * <p><b>精度说明（踩过的坑）</b>：</p>
 * <ul>
 *   <li><b>权重必须用 float32</b>。Qwen3 的残差流激活值能到 ~7000，
 *       用 float16 做 matmul 会因为溢出/精度丢失把 logits 变成 NaN
 *       或全零。GGUF 解量化出来本来就是 float32，直接用 float32 即可。</li>
 *   <li><b>SwiGLU 顺序</b>：{@code silu(gate) * up}，silu 作用在 gate 上
 *       （与 {@link MlpOp#forward} 一致）。</li>
 *   <li><b>GQA 展开</b>：必须 repeat_interleave（{@code [k0,k0,k1,k1]}），
 *       不能用 torch.repeat 的 tile。</li>
 *   <li><b>RoPE 用 half-split</b>（rotate_half），与 {@link RopeCache#apply} 一致。</li>
 * </ul>
 */
public final class LlamaTorchTransformer {

    private final LlamaModel model;
    private final LlamaHParams hp;
    private final Device device;
    private final TensorOptions f32;

    /** layer → 权重张量。 */
    private final Map<Integer, Layer> layers = new HashMap<>();
    /** embedding 表 [nVocab, nEmbd]。 */
    private Tensor embed;
    /** lm_head [nVocab, nEmbd]。 */
    private Tensor lmHead;
    /** ★ 模型末尾的 final RMSNorm（model.norm.weight）★ */
    private Tensor finalNorm;

    /** 每一层的 KV cache：[nLayer][nHeadKv][T, headDim]。 */
    private final List<Tensor> pastK = new ArrayList<>();
    private final List<Tensor> pastV = new ArrayList<>();
    private int pastLen = 0;

    public static boolean DEBUG = false;

    private static final class Layer {
        Tensor q, k, v, o;
        Tensor qn, kn;      // Qwen3 per-head RMSNorm（可能为 null）
        Tensor qb, kb, vb;  // Qwen2 bias（可能为 null）
        Tensor inNorm, postNorm;
        Tensor gate, up, down;
        boolean gptStyle;
    }

    public LlamaTorchTransformer(LlamaModel model, int nCtx, Device device) {
        this.model = model;
        this.hp = model.hparams();
        this.device = device;
        this.f32 = new TensorOptions(torch.kFloat())
                .device(new org.bytedeco.pytorch.DeviceOptional(device));
    }

    /** 把 GGUF 权重全部搬到 GPU（float32）。 */
    public void load() throws Exception {
        // ★ 直接用 GGUFReader 反量化成 torch::Tensor ★
        //   走 model.floats() 会在堆里 materialize 一个 float[]
        //   （embedding 表 151936×1024 = 622MB），堆不够就 OOM。
        try (org.bytedeco.pytorch.data.gguf.GGUFReader reader =
                     new org.bytedeco.pytorch.data.gguf.GGUFReader(model.path().toFile())) {
            int nLayer = hp.nLayer();
            int nEmbd = hp.nEmbd();
            int nVocab = hp.nVocab();
            int headDim = hp.headDim();
            int nHead = hp.nHead();
            int nHeadKv = hp.nHeadKv();

            embed = toDevice2D(reader, "model.embed_tokens.weight", "token_embd.weight", nVocab, nEmbd);
            lmHead = toDevice2D(reader, "lm_head.weight", "output.weight", nVocab, nEmbd);
            if (lmHead == null) lmHead = embed;
            finalNorm = toDevice1D(reader, "output_norm.weight", "model.norm.weight", nEmbd);

            for (int l = 0; l < nLayer; l++) {
                Layer L = new Layer();
                L.gptStyle = hp.architecture() == LlamaArchitecture.GPT2
                        || hp.architecture() == LlamaArchitecture.GPTNEOX;
                L.inNorm = toDevice1D(reader, "blk." + l + ".attn_norm.weight",
                        "model.layers." + l + ".input_layernorm.weight", nEmbd);
                L.postNorm = toDevice1D(reader, "blk." + l + ".ffn_norm.weight",
                        "model.layers." + l + ".post_attention_layernorm.weight", nEmbd);
                L.q = toDevice2D(reader, "blk." + l + ".attn_q.weight",
                        "model.layers." + l + ".self_attn.q_proj.weight", nHead * headDim, nEmbd);
                L.k = toDevice2D(reader, "blk." + l + ".attn_k.weight",
                        "model.layers." + l + ".self_attn.k_proj.weight", nHeadKv * headDim, nEmbd);
                L.v = toDevice2D(reader, "blk." + l + ".attn_v.weight",
                        "model.layers." + l + ".self_attn.v_proj.weight", nHeadKv * headDim, nEmbd);
                L.o = toDevice2D(reader, "blk." + l + ".attn_output.weight",
                        "model.layers." + l + ".self_attn.o_proj.weight", nEmbd, nHead * headDim);
                L.qb = toDevice1D(reader, "blk." + l + ".attn_q.bias",
                        "model.layers." + l + ".self_attn.q_proj.bias", nHead * headDim);
                L.kb = toDevice1D(reader, "blk." + l + ".attn_k.bias",
                        "model.layers." + l + ".self_attn.k_proj.bias", nHeadKv * headDim);
                L.vb = toDevice1D(reader, "blk." + l + ".attn_v.bias",
                        "model.layers." + l + ".self_attn.v_proj.bias", nHeadKv * headDim);
                L.qn = toDevice1D(reader, "blk." + l + ".attn_q_norm.weight",
                        "model.layers." + l + ".self_attn.q_norm.weight", headDim);
                L.kn = toDevice1D(reader, "blk." + l + ".attn_k_norm.weight",
                        "model.layers." + l + ".self_attn.k_norm.weight", headDim);
                if (L.gptStyle) {
                    L.gate = toDevice2D(reader, "blk." + l + ".ffn_up.weight",
                            "model.layers." + l + ".mlp.c_fc.weight", hp.nFF(), nEmbd);
                    L.down = toDevice2D(reader, "blk." + l + ".ffn_down.weight",
                            "model.layers." + l + ".mlp.c_proj.weight", nEmbd, hp.nFF());
                    L.up = null;
                } else {
                    L.gate = toDevice2D(reader, "blk." + l + ".ffn_gate.weight",
                            "model.layers." + l + ".mlp.gate_proj.weight", hp.nFF(), nEmbd);
                    L.up = toDevice2D(reader, "blk." + l + ".ffn_up.weight",
                            "model.layers." + l + ".mlp.up_proj.weight", hp.nFF(), nEmbd);
                    L.down = toDevice2D(reader, "blk." + l + ".ffn_down.weight",
                            "model.layers." + l + ".mlp.down_proj.weight", nEmbd, hp.nFF());
                }
                layers.put(l, L);
            }

            // KV cache 预分配（空的 past）
            for (int l = 0; l < nLayer; l++) {
                pastK.add(torch.zeros(new long[]{nHeadKv, 0, headDim}, f32));
                pastV.add(torch.zeros(new long[]{nHeadKv, 0, headDim}, f32));
            }
        }
    }

    // ------------------------------------------------------------------
    // 权重加载
    // ------------------------------------------------------------------

    private Tensor toDevice2D(org.bytedeco.pytorch.data.gguf.GGUFReader reader,
                              String p1, String p2, int rows, int cols) throws Exception {
        String name = resolve(p1, p2);
        if (name == null) return null;
        try {
            Tensor t = reader.loadTensor(name);
            if (t.numel() < (long) rows * cols) return null;
            return t.reshape(new long[]{rows, cols}).to(device, torch.kFloat());
        } catch (Throwable e) {
            float[] w = model.floats(name);
            if (w == null || w.length < rows * cols) return null;
            return torch.tensor(w, f32).reshape(new long[]{rows, cols});
        }
    }

    private Tensor toDevice1D(org.bytedeco.pytorch.data.gguf.GGUFReader reader,
                              String p1, String p2, int len) throws Exception {
        String name = resolve(p1, p2);
        if (name == null) return null;
        try {
            Tensor t = reader.loadTensor(name);
            if (t.numel() < len) return null;
            return t.reshape(new long[]{len}).to(device, torch.kFloat());
        } catch (Throwable e) {
            float[] w = model.floats(name);
            if (w == null || w.length < len) return null;
            return torch.tensor(w, f32).reshape(new long[]{len});
        }
    }

    private String resolve(String p1, String p2) {
        for (String n : new String[]{p1, p2}) {
            if (n == null) continue;
            if (model.tensor(n).isPresent()) return n;
            for (String k : model.tensors().keySet()) {
                if (k.equals(n) || k.endsWith("." + n)) return k;
            }
        }
        return null;
    }

    // ------------------------------------------------------------------
    // 推理
    // ------------------------------------------------------------------

    /** 清空 KV cache（换一道题时调用）。 */
    public void reset() {
        int nLayer = hp.nLayer();
        int nHeadKv = hp.nHeadKv();
        int headDim = hp.headDim();
        for (int l = 0; l < nLayer; l++) {
            pastK.set(l, torch.zeros(new long[]{nHeadKv, 0, headDim}, f32));
            pastV.set(l, torch.zeros(new long[]{nHeadKv, 0, headDim}, f32));
        }
        pastLen = 0;
    }

    /**
     * 前进一步（单 token）。
     *
     * @param tokenId 当前 token
     * @param pos     位置（从 0 开始）
     * @return logits（长度 nVocab，在 CPU 上）
     */
    public float[] logits(int tokenId, int pos) {
        int nEmbd = hp.nEmbd();
        int nVocab = hp.nVocab();
        int headDim = hp.headDim();
        int nHead = hp.nHead();
        int nHeadKv = hp.nHeadKv();
        float eps = hp.rmsNormEps();

        // ---- embedding ----
        Tensor x = embed.select(0, Math.floorMod(tokenId, nVocab)).clone();

        for (int l = 0; l < hp.nLayer(); l++) {
            Layer L = layers.get(l);

            // ---- attn ----
            Tensor xn = rmsNorm(x, L.inNorm, eps);
            if (DEBUG) {
                float[] xv = toFloat(x);
                double mx = 0;
                for (float vv : xv) mx = Math.max(mx, Math.abs(vv));
                System.out.println("  L" + l + " max|x|=" + mx);
            }
            Tensor xCol = xn.reshape(new long[]{nEmbd, 1});
            Tensor q = torch.mm(L.q, xCol).reshape(new long[]{nHead * headDim});
            Tensor k = torch.mm(L.k, xCol).reshape(new long[]{nHeadKv * headDim});
            Tensor v = torch.mm(L.v, xCol).reshape(new long[]{nHeadKv * headDim});
            if (L.qb != null) q = torch.add(q, L.qb);
            if (L.kb != null) k = torch.add(k, L.kb);
            if (L.vb != null) v = torch.add(v, L.vb);

            // per-head RMSNorm（Qwen3）
            if (L.qn != null) q = perHeadNorm(q, L.qn, nHead, headDim, eps);
            if (L.kn != null) k = perHeadNorm(k, L.kn, nHeadKv, headDim, eps);

            // RoPE（half-split）
            q = rope(q, nHead, headDim, pos);
            k = rope(k, nHeadKv, headDim, pos);

            // KV cache：拼到历史后面
            Tensor kCur = k.reshape(new long[]{nHeadKv, 1, headDim});
            Tensor vCur = v.reshape(new long[]{nHeadKv, 1, headDim});
            pastK.set(l, torch.cat(new TensorVector(pastK.get(l), kCur), 1));
            pastV.set(l, torch.cat(new TensorVector(pastV.get(l), vCur), 1));

            Tensor kAll = pastK.get(l);   // [nHeadKv, T, headDim]
            Tensor vAll = pastV.get(l);
            int T = (int) kAll.size(1);

            // ★ GQA：repeat_interleave（[k0,k0,k1,k1,…]）★
            int rep = Math.max(1, nHead / Math.max(1, nHeadKv));
            Tensor kR = repeatInterleave(kAll, rep);
            Tensor vR = repeatInterleave(vAll, rep);

            // q: [nHead, headDim] → [nHead, 1, headDim]
            Tensor q3 = q.reshape(new long[]{nHead, 1, headDim});
            Tensor kRt = kR.transpose(1, 2);   // [nHead, headDim, T]
            Tensor scores = torch.matmul(q3, kRt);
            float scale = (float) (1.0 / Math.sqrt(headDim));
            scores = torch.mul(scores, new org.bytedeco.pytorch.Scalar(scale));
            // 只取最后一个位置的分数（增量解码）
            Tensor lastScores = scores.select(1, 0).reshape(new long[]{nHead, T});
            Tensor w = torch.softmax(lastScores, 1);   // [nHead, T]
            // ctx[nHead, headDim] = Σ_t w[h,t] * vR[h,t,:]
            Tensor ctx = torch.matmul(w.unsqueeze(1), vR).reshape(new long[]{nHead * headDim});

            Tensor attnOut = torch.mm(L.o, ctx.reshape(new long[]{nHead * headDim, 1}))
                    .reshape(new long[]{nEmbd});
            x = torch.add(x, attnOut);

            // ---- ffn ----
            Tensor xn2 = rmsNorm(x, L.postNorm, eps);
            Tensor xn2Col = xn2.reshape(new long[]{nEmbd, 1});
            if (L.gptStyle) {
                Tensor h = torch.mm(L.gate, xn2Col).reshape(new long[]{hp.nFF()});
                h = torch.gelu(h);
                Tensor d = torch.mm(L.down, h.reshape(new long[]{hp.nFF(), 1}))
                        .reshape(new long[]{nEmbd});
                x = torch.add(x, d);
            } else {
                // ★ SwiGLU：silu(gate) * up ★（silu 作用在 gate 上）
                Tensor g = torch.mm(L.gate, xn2Col).reshape(new long[]{hp.nFF()});
                Tensor u = torch.mm(L.up, xn2Col).reshape(new long[]{hp.nFF()});
                Tensor h = torch.mul(torch.silu(g), u);
                Tensor d = torch.mm(L.down, h.reshape(new long[]{hp.nFF(), 1}))
                        .reshape(new long[]{nEmbd});
                x = torch.add(x, d);
            }
        }

        // ---- final norm ----
        //
        // ★ 少了这一步 logits 会完全错 ★
        //   模型末尾有一层 RMSNorm（model.norm.weight），
        //   CPU 路径在输出前会做（RmsNormOp.forward(x, output_norm...)）。
        if (finalNorm != null) {
            x = rmsNorm(x, finalNorm, eps);
        }

        // ---- lm_head ----
        Tensor logits = torch.mm(lmHead, x.reshape(new long[]{nEmbd, 1}))
                .reshape(new long[]{nVocab});
        pastLen++;
        return toFloat(logits);
    }

    /**
     * 前进一步并直接返回**下一个 token id**（不回传整行 logits）。
     *
     * <p>★ 为什么需要这个 ★</p>
     *
     * <p>{@link #logits(int, int)} 会把整行 logits（vocab=151669 → 600KB）
     * 拷回 CPU，调用方再在 Java 里扫一遍求 argmax。
     * 每个 token 一次 600KB 的 GPU→CPU 拷贝 + 15 万次比较，
     * 在 MPS 上这段开销比 28 层的 transformer 计算还大。</p>
     *
     * <p>这里把 argmax 放到设备上做（{@code torch.argmax}），
     * 只把 1 个 int 搬回 CPU。</p>
     *
     * @param tokenId 当前 token
     * @param pos     位置（从 0 开始）
     * @return 下一个 token id
     */
    public int nextToken(int tokenId, int pos) {
        Tensor logits = logitsTensor(tokenId, pos);
        Tensor am = torch.argmax(logits);
        return (int) am.item().toLong();
    }

    /**
     * 只推进 KV cache，<b>不算 lm_head</b>。
     *
     * <p>★ 为什么需要 ★</p>
     *
     * <p>prompt 有几十个 token，而每一步的 lm_head 是一次
     * {@code [nVocab × nEmbd] @ [nEmbd × 1]} 的矩阵乘 ——
     * nVocab=151669、nEmbd=1024 时是 1.55 亿次乘加，
     * 和 transformer 本体一个量级。</p>
     *
     * <p>但 prompt 的前 N-1 个 token 的 logits 根本用不到
     * （只有最后一个 token 的 logits 用来产出第一个生成 token）。
     * 所以走这条只做 KV 推进的路径，省掉 prompt 长度 × lm_head 的开销。</p>
     */
    public void advance(int tokenId, int pos) {
        hiddenState(tokenId, pos);
    }

    /** 只算 logits 张量（留在设备上）。 */
    private Tensor logitsTensor(int tokenId, int pos) {
        Tensor x = hiddenState(tokenId, pos);
        return torch.mm(lmHead, x.reshape(new long[]{hp.nEmbd(), 1}))
                .reshape(new long[]{hp.nVocab()});
    }

    /** 跑完 transformer（含 final norm），返回 final hidden state。 */
    private Tensor hiddenState(int tokenId, int pos) {
        int nEmbd = hp.nEmbd();
        int nVocab = hp.nVocab();
        int headDim = hp.headDim();
        int nHead = hp.nHead();
        int nHeadKv = hp.nHeadKv();
        float eps = hp.rmsNormEps();

        Tensor x = embed.select(0, Math.floorMod(tokenId, nVocab)).clone();

        for (int l = 0; l < hp.nLayer(); l++) {
            Layer L = layers.get(l);
            Tensor xn = rmsNorm(x, L.inNorm, eps);
            Tensor xCol = xn.reshape(new long[]{nEmbd, 1});
            Tensor q = torch.mm(L.q, xCol).reshape(new long[]{nHead * headDim});
            Tensor k = torch.mm(L.k, xCol).reshape(new long[]{nHeadKv * headDim});
            Tensor v = torch.mm(L.v, xCol).reshape(new long[]{nHeadKv * headDim});
            if (L.qb != null) q = torch.add(q, L.qb);
            if (L.kb != null) k = torch.add(k, L.kb);
            if (L.vb != null) v = torch.add(v, L.vb);
            if (L.qn != null) q = perHeadNorm(q, L.qn, nHead, headDim, eps);
            if (L.kn != null) k = perHeadNorm(k, L.kn, nHeadKv, headDim, eps);
            q = rope(q, nHead, headDim, pos);
            k = rope(k, nHeadKv, headDim, pos);

            Tensor kCur = k.reshape(new long[]{nHeadKv, 1, headDim});
            Tensor vCur = v.reshape(new long[]{nHeadKv, 1, headDim});
            pastK.set(l, torch.cat(new TensorVector(pastK.get(l), kCur), 1));
            pastV.set(l, torch.cat(new TensorVector(pastV.get(l), vCur), 1));

            Tensor kAll = pastK.get(l);
            Tensor vAll = pastV.get(l);
            int T = (int) kAll.size(1);
            int rep = Math.max(1, nHead / Math.max(1, nHeadKv));
            Tensor kR = repeatInterleave(kAll, rep);
            Tensor vR = repeatInterleave(vAll, rep);

            Tensor q3 = q.reshape(new long[]{nHead, 1, headDim});
            Tensor kRt = kR.transpose(1, 2);
            Tensor scores = torch.matmul(q3, kRt);
            float scale = (float) (1.0 / Math.sqrt(headDim));
            scores = torch.mul(scores, new org.bytedeco.pytorch.Scalar(scale));
            Tensor lastScores = scores.select(1, 0).reshape(new long[]{nHead, T});
            Tensor w = torch.softmax(lastScores, 1);
            Tensor ctx = torch.matmul(w.unsqueeze(1), vR).reshape(new long[]{nHead * headDim});

            Tensor attnOut = torch.mm(L.o, ctx.reshape(new long[]{nHead * headDim, 1}))
                    .reshape(new long[]{nEmbd});
            x = torch.add(x, attnOut);

            Tensor xn2 = rmsNorm(x, L.postNorm, eps);
            Tensor xn2Col = xn2.reshape(new long[]{nEmbd, 1});
            if (L.gptStyle) {
                Tensor h = torch.mm(L.gate, xn2Col).reshape(new long[]{hp.nFF()});
                h = torch.gelu(h);
                Tensor d = torch.mm(L.down, h.reshape(new long[]{hp.nFF(), 1}))
                        .reshape(new long[]{nEmbd});
                x = torch.add(x, d);
            } else {
                Tensor g = torch.mm(L.gate, xn2Col).reshape(new long[]{hp.nFF()});
                Tensor u = torch.mm(L.up, xn2Col).reshape(new long[]{hp.nFF()});
                Tensor h = torch.mul(torch.silu(g), u);
                Tensor d = torch.mm(L.down, h.reshape(new long[]{hp.nFF(), 1}))
                        .reshape(new long[]{nEmbd});
                x = torch.add(x, d);
            }
        }

        if (finalNorm != null) x = rmsNorm(x, finalNorm, eps);
        pastLen++;
        // ★ 返回 final hidden state（不是 logits）★
        //   logits 由调用方（logitsTensor）自己乘 lm_head 得到，
        //   这样 advance() 就能完全跳过 lm_head。
        return x;
    }

    // ------------------------------------------------------------------
    // 算子
    // ------------------------------------------------------------------

    private static Tensor rmsNorm(Tensor x, Tensor w, float eps) {
        if (w == null) return x;
        int n = (int) x.numel();
        Tensor xf = x.reshape(new long[]{n});
        // ★ 向量化 RMSNorm：全程留在 MPS 上算，不做 GPU→CPU 同步 ★
        //
        // 原来写法是 `sq.item().toFloat()` —— 每调用一次 item() 就是一次
        // GPU→CPU 同步点，llamacpp 后端每层要同步 nHead 次，
        // 在 MPS 上直接把吞吐打到个位数 tok/s。
        // 改成 `rsqrt(mean + eps)` 全程留在设备上。
        Tensor sq = torch.sum(torch.mul(xf, xf));
        Tensor inv = torch.rsqrt(torch.add(sq.div(new org.bytedeco.pytorch.Scalar(n)),
                new org.bytedeco.pytorch.Scalar(eps)));
        Tensor out = torch.mul(xf, inv);
        return torch.mul(out, w).reshape(x.sizes());
    }

    private Tensor perHeadNorm(Tensor x, Tensor w, int nHead, int headDim, float eps) {
        int n = nHead * headDim;
        Tensor xf = x.reshape(new long[]{n});
        // ★ 向量化 per-head RMSNorm（每个 head 独立归一化）★
        //
        // 每个 head 独立算 mean(x²)，再乘 rsqrt(mean+eps)。
        //
        // ★ 为什么用 matmul(ones) 而不是 torch.sum(x, dim=1) ★
        //   torch.sum(Tensor, LongArrayRefOptional) 在 JavaCPP 里传的是
        //   `std::optional<int64_t>`，参数布局不稳 —— 实测传出
        //   "Dimension out of range (expected to be in range of [-2, 1],
        //    but got -1070638284923997860)"，dim 变成了垃圾值。
        //   改用 matmul([headDim,1] ones, x²) 来求每列和：
        //     x2     = [nHead, headDim]
        //     sq     = ones([1, headDim]) @ x2   → [nHead, 1]
        //   这条路径全部是张量运算，不涉及 optional 传参，稳定。
        Tensor x2 = xf.reshape(new long[]{nHead, headDim});
        Tensor onesCol = torch.ones(new long[]{headDim, 1}, f32);
        Tensor sq = torch.matmul(torch.mul(x2, x2), onesCol);    // [nHead, 1]
        Tensor inv = torch.rsqrt(torch.add(sq.div(new org.bytedeco.pytorch.Scalar(headDim)),
                new org.bytedeco.pytorch.Scalar(eps)));             // [nHead, 1]
        Tensor hn = torch.mul(x2, inv);                            // [nHead, headDim]
        // ★ w 的形状是 [headDim]（Qwen3 的 q_norm/k_norm 是**所有 head 共享**的）★
        //   所以要按最后一维广播： [nHead, headDim] × [headDim]
        //   不能先 flatten 成 [nHead*headDim] 再乘 —— 那样会变成
        //   "size of tensor a (2048) must match the size of tensor b (128)"。
        return torch.mul(hn, w).reshape(x.sizes());
    }

    /**
     * 某个 position 的 RoPE cos/sin 表（缓存）。
     *
     * <p>返回长度 {@code 2*half}：前 {@code half} 个是 cos，后 {@code half} 个是 sin。</p>
     */
    private float[] ropeCache(int pos, int half, float base, int nRot) {
        Integer key = pos;
        float[] hit = ropeCacheMap.get(key);
        if (hit != null) return hit;
        float[] cs = new float[2 * half];
        for (int i = 0; i < half; i++) {
            float freq = (float) (1.0 / Math.pow(base, (2.0 * i) / nRot));
            float a = pos * freq;
            cs[i] = (float) Math.cos(a);
            cs[half + i] = (float) Math.sin(a);
        }
        ropeCacheMap.put(key, cs);
        return cs;
    }

    /** RoPE cos/sin 缓存（key = position）。 */
    private final Map<Integer, float[]> ropeCacheMap = new HashMap<>();

    /**
     * RoPE（<b>half-split</b> / {@code rotate_half} 风格）。
     *
     * <p>★ 必须与 {@link RopeCache#apply} 完全一致 ★</p>
     *
     * <pre>
     *   freq(i)     = 1 / base^(2i/nRot)
     *   out[i]      = x[i]*cos      - x[i+half]*sin     (i &lt; half)
     *   out[i+half] = x[i]*sin      + x[i+half]*cos
     * </pre>
     */
    private Tensor rope(Tensor x, int nHead, int headDim, int pos) {
        float base = hp.ropeFreqBase();
        int nRot = hp.nRot() > 0 ? hp.nRot() : headDim;
        int half = nRot / 2;
        if (half < 1) return x;
        // ★ cos/sin 缓存 ★
        //
        // 每个 position 只算一次，缓存起来给所有层复用。
        // 原实现每层每 token 都重算 cos/sin 并**上传到 GPU**，
        // 28 层 × 48 token = 1300+ 次小张量上传，纯粹是调度开销。
        //
        // 缓存里存的是 [cos(half) | sin(half)] 共 2*half 个 float，
        // 这里切成两半分别用。
        float[] cs = ropeCache(pos, half, base, nRot);
        float[] cos = java.util.Arrays.copyOf(cs, half);
        float[] sin = java.util.Arrays.copyOfRange(cs, half, 2 * half);

        // ★ 向量化 RoPE：全程留在 MPS 上，不再 GPU→CPU→GPU 往返 ★
        //
        // 原实现把 x 拷回 CPU 手算再上传，每次 decode 要做 2 次
        // 设备同步 / 层，在 MPS 上直接吃掉大部分吞吐。
        // 改成：x 拆成前后两半，用 cat/stack 拼出 rotate_half 的结果。
        Tensor xf = x.reshape(new long[]{nHead * headDim});
        int rot = nRot;

        // cos/sin 广播成 [nHead, half]
        Tensor cosT = torch.tensor(cos, f32).reshape(new long[]{1, half})
                .expand(new long[]{nHead, half});
        Tensor sinT = torch.tensor(sin, f32).reshape(new long[]{1, half})
                .expand(new long[]{nHead, half});
        // x 按 head 切成 [nHead, headDim]
        Tensor xh = xf.reshape(new long[]{nHead, headDim});

        // 前半部分 [nHead, half]，后半部分 [nHead, half]
        Tensor x1 = xh.narrow(1, 0, half);
        Tensor x2 = xh.narrow(1, half, half);

        // out1 = x1*cos - x2*sin
        Tensor out1 = torch.sub(torch.mul(x1, cosT), torch.mul(x2, sinT));
        // out2 = x1*sin + x2*cos
        Tensor out2 = torch.add(torch.mul(x1, sinT), torch.mul(x2, cosT));

        Tensor rotOut = torch.cat(new TensorVector(out1, out2), 1);   // [nHead, nRot]
        if (rot == headDim) {
            return rotOut.reshape(x.sizes());
        }
        // nRot < headDim：保留未旋转的尾部
        Tensor tail = xh.narrow(1, nRot, headDim - nRot);
        Tensor full = torch.cat(new TensorVector(rotOut, tail), 1);
        return full.reshape(x.sizes());
    }

    /**
     * 沿 dim=0 做 <b>repeat_interleave</b>（[k0,k1] → [k0,k0,k1,k1]）。
     *
     * <p>★ 用 expand+reshape 代替逐个 select ★</p>
     *
     * <p>原来的实现对每个 kv head 调一次 {@code select(0,i).unsqueeze(0)}，
     * 再全部 cat 起来 —— nHeadKv=8 时每层要 16 次 kernel launch，
     * 28 层 × 每 token = 几百次极小的 GPU 操作，调度开销远超计算本身。</p>
     *
     * <p>现在：{@code t.unsqueeze(1).expand([nKv, rep, T, D]).reshape([nKv*rep, T, D])}
     * 一次到位，结果与逐个 select 完全一致。</p>
     */
    private static Tensor repeatInterleave(Tensor t, int rep) {
        if (rep <= 1) return t;
        int n = (int) t.size(0);
        int nd = (int) t.dim();
        // t: [n, d1, d2, ...]
        // → unsqueeze(1): [n, 1, d1, d2, ...]
        // → expand:     [n, rep, d1, d2, ...]
        // → reshape:    [n*rep, d1, d2, ...]
        long[] exp = new long[nd + 1];
        exp[0] = n;
        exp[1] = rep;
        for (int i = 1; i < nd; i++) exp[i + 1] = t.size(i);
        Tensor e = t.unsqueeze(1).expand(exp);

        long[] res = new long[nd];
        res[0] = n * rep;
        for (int i = 1; i < nd; i++) res[i] = t.size(i);
        return e.reshape(res);
    }

    /** GPU → CPU 的 float[] 拷贝。 */
    private static float[] toFloat(Tensor t) {
        Tensor cpu = t.cpu();
        int n = (int) cpu.numel();
        float[] r = new float[n];
        try (org.bytedeco.javacpp.FloatPointer fp = cpu.data_ptr_float()) {
            fp.get(r);
        }
        return r;
    }

    /** 当前 KV cache 长度。 */
    public int pastLen() { return pastLen; }
}
