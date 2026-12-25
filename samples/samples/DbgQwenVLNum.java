package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/**
 * 数值对照：Java (MPS) vs Python (MPS)。
 *
 * <p>把 Java 侧最后一个位置的 logits 存成 npy，和 Python 的对照文件比较。</p>
 */
public class DbgQwenVLNum {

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

        // 用 chat 模板渲染（与 Python apply_chat_template 一致）
        String text = bundle.chatTemplate().applyMultimodal(
                List.of(Map.of("role", "user", "content", prompt)), true);
        System.out.println("RENDERED:\n" + text);
        int[] ids = tok.encode(text, false).ids();
        System.out.println("JAVA ids len=" + ids.length + " " + java.util.Arrays.toString(ids));

        QwenVLForConditionalGeneration vl = (QwenVLForConditionalGeneration) bundle.model();
        Tensor idsT = org.bytedeco.pytorch.global.torch.tensor(toLong(ids))
                .reshape(new long[]{1, ids.length});
        long t0 = System.currentTimeMillis();
        Tensor logits = vl.forward(idsT, null, null, null);
        System.out.println("forward " + (System.currentTimeMillis() - t0) + " ms shape="
                + java.util.Arrays.toString(logits.shape()));

        Tensor last = logits.select(1, ids.length - 1).select(0, 0)
                .to(org.bytedeco.pytorch.global.torch.ScalarType.Float).cpu().contiguous();
        float[] v = new float[(int) last.numel()];
        last.data_ptr_float().get(v);

        // top-10
        Integer[] idx = new Integer[v.length];
        for (int i = 0; i < v.length; i++) idx[i] = i;
        java.util.Arrays.sort(idx, (a, b) -> Float.compare(v[b], v[a]));
        System.out.println("JAVA TOP10 ids: " + java.util.Arrays.toString(java.util.Arrays.copyOf(idx, 10)));
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 10; i++) sb.append(String.format("%.4f ", v[idx[i]]));
        System.out.println("JAVA TOP10 vals: " + sb);
        System.out.println("JAVA argmax: " + idx[0] + " '" + tok.decode(new int[]{idx[0]}, false) + "'");
        StringBuilder fb = new StringBuilder();
        for (int i = 0; i < 20; i++) fb.append(String.format("%.4f ", v[i]));
        System.out.println("JAVA first 20 logits: " + fb);

        // 写 npy 供 Python 比较
        java.nio.file.Files.write(Path.of("/tmp/java_text_last.npy"), toNpy(v));
        System.out.println("wrote /tmp/java_text_last.npy");

        // 贪心解码 24 步
        int[] seq = ids;
        StringBuilder gen = new StringBuilder();
        for (int step = 0; step < 24; step++) {
            Tensor lg = vl.forward(org.bytedeco.pytorch.global.torch.tensor(toLong(seq))
                    .reshape(new long[]{1, seq.length}), null, null, null);
            Tensor row = lg.select(1, seq.length - 1).select(0, 0);
            int best = (int) org.bytedeco.pytorch.global.torch.argmax(row).item_long();
            gen.append(tok.idToToken(best)).append("|");
            int[] next = new int[seq.length + 1];
            System.arraycopy(seq, 0, next, 0, seq.length);
            next[seq.length] = best;
            seq = next;
            if (best == 151645) break;
        }
        System.out.println("JAVA GREEDY TOKENS: " + gen);
        System.out.println("JAVA DECODED: " + tok.decode(
                java.util.Arrays.copyOfRange(seq, ids.length, seq.length), false));
    }

    static byte[] toNpy(float[] v) throws java.io.IOException {
        java.io.ByteArrayOutputStream bo = new java.io.ByteArrayOutputStream();
        java.nio.ByteBuffer hdr = java.nio.ByteBuffer.allocate(128);
        byte[] magic = new byte[]{'N', 'U', 'M', 'P', 'Y', 1, 0};
        bo.write(magic);
        bo.write(new byte[]{0, 0});   // header len placeholder (2 bytes LE)
        bo.write(new byte[]{0x78, 0x10}); // dtype float32
        // header: "{'descr': '<f4', 'fortran_order': False, 'shape': (N,), }"
        String shape = "{" + "'descr': '<f4', 'fortran_order': False, 'shape': (" + v.length + "), }";
        int hlen = 10 + shape.length() + 1;
        int pad = (16 - (10 + hlen) % 16) % 16;
        hlen += pad;
        // rewrite
        java.io.ByteArrayOutputStream o2 = new java.io.ByteArrayOutputStream();
        o2.write(magic);
        o2.write(new byte[]{(byte) (hlen & 0xff), (byte) ((hlen >> 8) & 0xff)});
        o2.write(new byte[]{0x78, 0x10});
        byte[] sb = shape.getBytes("UTF-8");
        o2.write(sb);
        for (int i = 0; i < pad; i++) o2.write(' ');
        o2.write('\n');
        java.nio.ByteBuffer bb = java.nio.ByteBuffer.allocate(v.length * 4)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (float x : v) bb.putFloat(x);
        o2.write(bb.array());
        return o2.toByteArray();
    }

    static long[] toLong(int[] a) {
        long[] r = new long[a.length];
        for (int i = 0; i < a.length; i++) r[i] = a[i];
        return r;
    }
}
