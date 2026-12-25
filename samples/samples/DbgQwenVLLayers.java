package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/**
 * 逐层数值对照：Java (MPS) vs Python (MPS)。
 *
 * <p>把 embedding / layer0 输出 / 最终 hidden 写成 npy，和 Python 对照。</p>
 */
public class DbgQwenVLLayers {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen_Qwen2.5-VL-3B-Instruct");
        String device = args.length > 1 ? args[1] : "mps";
        String prompt = "用一句话介绍一下你自己，然后说明你能做什么。";

        AutoModelForMultimodalLM.LoadOptions opts = new AutoModelForMultimodalLM.LoadOptions();
        opts.strict = false;
        opts.device = device;
        opts.bindMode = org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.BindMode.ZERO_COPY;
        AutoModelForMultimodalLM.Bundle bundle = AutoModelForMultimodalLM.fromDirectory(dir, opts);
        FastTokenizer tok = bundle.tokenizer();

        String text = bundle.chatTemplate().applyMultimodal(
                List.of(Map.of("role", "user", "content", prompt)), true);
        int[] ids = tok.encode(text, false).ids();
        System.out.println("ids len=" + ids.length);

        QwenVLForConditionalGeneration vl = (QwenVLForConditionalGeneration) bundle.model();
        var lm = vl.model().languageModel();

        // ---- 权重抽查 ----
        dump("w_embed_151644", lm.embed_tokens.weight().select(0, 151644).contiguous().cpu());
        dump("w_q_proj_l0", lm.layers.get(0).self_attn.q_proj.weight().select(0, 0)
                .narrow(0, 0, 8).contiguous().cpu());
        dump("w_norm", lm.norm.weight().contiguous().cpu());

        // ---- embedding ----
        org.bytedeco.pytorch.Device dev = lm.embed_tokens.weight().device();
        Tensor idsT = org.bytedeco.pytorch.global.torch.tensor(toLong(ids))
                .reshape(new long[]{1, ids.length});
        idsT = org.bytedeco.pytorch.llm.transformers.utils.T.to(idsT, dev);
        Tensor emb = lm.embed_tokens.forward(idsT);
        System.out.println("emb dtype=" + emb.scalar_type() + " dev=" + emb.device());
        dump("emb_row0", emb.select(1, 0).select(0, 0));

        // ---- 逐层（走模型真正的 mRoPE 路径）----
        java.lang.reflect.Method m = QwenVLForConditionalGeneration.class
                .getDeclaredMethod("computeCosSin", Tensor.class, Tensor.class, Tensor.class);
        m.setAccessible(true);
        Tensor[] cs = (Tensor[]) m.invoke(vl, idsT, null, emb);
        System.out.println("cos shape=" + java.util.Arrays.toString(cs[0].shape())
                + " dev=" + cs[0].device() + " dtype=" + cs[0].scalar_type());
        dump("cos_row0", cs[0].select(1, 0).select(2, 0).select(0, 0));

        Tensor x = emb;
        for (int i = 0; i < lm.layers.size(); i++) {
            x = lm.layers.get(i).forwardWithRope(x, cs[0], cs[1]);
            if (i == 0 || i == 1 || i == 35) {
                dump("hidden_after_layer" + i, x.select(1, 0).select(0, 0));
            }
        }
        Tensor hidden = lm.norm.forward(x);
        dump("hidden_row0", hidden.select(1, 0).select(0, 0));

        // ---- 完整 forward logits ----
        Tensor logits = vl.forward(idsT, null, null, null);
        Tensor last = logits.select(1, ids.length - 1).select(0, 0)
                .to(org.bytedeco.pytorch.global.torch.ScalarType.Float).cpu().contiguous();
        float[] v = new float[(int) last.numel()];
        last.data_ptr_float().get(v);
        System.out.println("LOGITS max=" + v[argmax(v)] + " at " + argmax(v));
    }

    static int argmax(float[] v) {
        int bi = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[bi]) bi = i;
        return bi;
    }

    static void dump(String name, Tensor t) {
        Tensor f = t.to(org.bytedeco.pytorch.global.torch.ScalarType.Float).contiguous().cpu();
        float[] v = new float[(int) f.numel()];
        f.data_ptr_float().get(v);
        StringBuilder sb = new StringBuilder();
        int n = Math.min(12, v.length);
        for (int i = 0; i < n; i++) sb.append(String.format("%.6f ", v[i]));
        System.out.println("DUMP " + name + " n=" + v.length + " : " + sb);
    }

    static long[] toLong(int[] a) {
        long[] r = new long[a.length];
        for (int i = 0; i < a.length; i++) r[i] = a[i];
        return r;
    }
}
