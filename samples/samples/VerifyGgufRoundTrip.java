package samples;

import org.bytedeco.pytorch.data.gguf.GGUFConstants;
import org.bytedeco.pytorch.data.gguf.GGUFReader;
import org.bytedeco.pytorch.data.gguf.GGUFWriter;

import java.io.File;
import java.util.Arrays;
import java.util.Map;

/**
 * GGUF 读写强化后的回归验证：
 * <ul>
 *   <li>读取外部 GGUF，校验元数据精确类型被保留</li>
 *   <li>无损回写（读 → 写 → 再读），比对元数据与张量</li>
 *   <li>校验张量 offset 的 alignment 对齐</li>
 *   <li>校验类型化数组（tokens / token_type）被正确还原</li>
 * </ul>
 */
public class VerifyGgufRoundTrip {

    public static void main(String[] args) throws Exception {
        File src = new File(args.length > 0 ? args[0]
                : System.getProperty("user.home") + "/.ollama/models/blobs/sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515");

        if (!src.exists()) {
            System.out.println("[跳过] 外部 GGUF 不存在: " + src);
            return;
        }

        System.out.println("=== 1. 读取外部 GGUF ===");
        System.out.println("文件: " + src + " (" + src.length() / 1024 / 1024 + " MB)");

        GGUFReader reader = new GGUFReader(src);
        System.out.println("版本: " + reader.version());
        System.out.println("对齐: " + reader.alignment());
        System.out.println("张量数: " + reader.tensorInfos().size());
        System.out.println("元数据数: " + reader.metadata().size());

        Map<String, Integer> types = reader.metadataTypes();
        System.out.println("--- 关键元数据类型校验 ---");
        checkType(types, "general.file_type", GGUFConstants.VALUE_UINT32);
        checkTypeOptional(types, "general.alignment", GGUFConstants.VALUE_UINT32);
        checkType(types, "qwen2.block_count", GGUFConstants.VALUE_UINT32);
        checkType(types, "qwen2.attention.layer_norm_rms_epsilon", GGUFConstants.VALUE_FLOAT32);
        checkType(types, "qwen2.rope.freq_base", GGUFConstants.VALUE_FLOAT32);
        checkType(types, "tokenizer.ggml.model", GGUFConstants.VALUE_STRING);
        checkType(types, "tokenizer.ggml.tokens", GGUFConstants.VALUE_ARRAY);
        checkType(types, "tokenizer.ggml.token_type", GGUFConstants.VALUE_ARRAY);

        // 数组元素类型
        Integer tokElem = reader.metadataArrayElemTypes().get("tokenizer.ggml.tokens");
        Integer ttElem = reader.metadataArrayElemTypes().get("tokenizer.ggml.token_type");
        System.out.println("tokens 元素类型 = " + tokElem + " (期望 " + GGUFConstants.VALUE_STRING + ")");
        System.out.println("token_type 元素类型 = " + ttElem + " (期望 " + GGUFConstants.VALUE_INT32 + ")");
        if (tokElem == null || tokElem != GGUFConstants.VALUE_STRING) {
            throw new AssertionError("tokens 数组元素类型错误");
        }
        if (ttElem == null || ttElem != GGUFConstants.VALUE_INT32) {
            throw new AssertionError("token_type 数组元素类型错误");
        }

        // 类型化数组还原检查
        Object tokens = reader.metadata().get("tokenizer.ggml.tokens");
        Object ttypes = reader.metadata().get("tokenizer.ggml.token_type");
        if (!(tokens instanceof String[])) {
            throw new AssertionError("tokens 应为 String[]，实际 " + tokens.getClass());
        }
        if (!(ttypes instanceof int[])) {
            throw new AssertionError("token_type 应为 int[]，实际 " + ttypes.getClass());
        }
        String[] tk = (String[]) tokens;
        int[] tt = (int[]) ttypes;
        System.out.println("tokens 数量: " + tk.length + ", token_type 数量: " + tt.length);
        System.out.println("特殊 token 检查:");
        System.out.println("  [151643] " + tk[151643] + " type=" + tt[151643]);
        System.out.println("  [151644] " + tk[151644] + " type=" + tt[151644]);
        System.out.println("  [151645] " + tk[151645] + " type=" + tt[151645]);
        if (!"<|im_end|>".equals(tk[151645])) {
            throw new AssertionError("第 151645 号 token 应为 <|im_end|>，实际 " + tk[151645]);
        }
        if (tt[151645] != 3) {
            throw new AssertionError("<|im_end|> 应标记为 CONTROL(3)，实际 " + tt[151645]);
        }

        // 张量 offset 对齐校验
        System.out.println("--- 张量 offset 对齐校验 ---");
        int bad = 0;
        for (Map.Entry<String, org.bytedeco.pytorch.data.gguf.GGUFReader.TensorInfo> e
                : reader.tensorInfos().entrySet()) {
            if (e.getValue().offset % reader.alignment() != 0) {
                bad++;
                if (bad <= 5) {
                    System.out.println("  [不对齐] " + e.getKey() + " offset=" + e.getValue().offset);
                }
            }
        }
        System.out.println("不对齐张量数: " + bad);
        if (bad != 0) {
            throw new AssertionError("存在未按 alignment 对齐的张量 offset");
        }

        System.out.println("=== 2. 无损回写测试 ===");
        File out = new File(System.getProperty("java.io.tmpdir"), "gguf_roundtrip.gguf");
        if (out.exists() && !out.delete()) {
            throw new java.io.IOException("无法删除旧文件");
        }

        GGUFWriter w = new GGUFWriter(out);
        w.addAllFrom(reader);
        for (Map.Entry<String, org.bytedeco.pytorch.data.gguf.GGUFReader.TensorInfo> e
                : reader.tensorInfos().entrySet()) {
            org.bytedeco.pytorch.data.gguf.GGUFReader.TensorInfo ti = e.getValue();
            w.addRawTensor(e.getKey(),
                    readPayload(reader, ti),
                    ti.shape,
                    ti.ggmlType);
        }
        w.write();

        System.out.println("回写完成: " + out + " (" + out.length() / 1024 / 1024 + " MB)");

        System.out.println("=== 3. 回读校验 ===");
        try (GGUFReader r2 = new GGUFReader(out)) {
            if (r2.metadata().size() != reader.metadata().size()) {
                throw new AssertionError("元数据数量不一致");
            }
            Map<String, Integer> t2 = r2.metadataTypes();
            for (Map.Entry<String, Integer> e : types.entrySet()) {
                Integer got = t2.get(e.getKey());
                if (got == null || got != e.getValue()) {
                    throw new AssertionError("元数据类型丢失: " + e.getKey()
                            + " 期望=" + e.getValue() + " 实际=" + got);
                }
            }
            System.out.println("元数据类型全部保持一致 (" + types.size() + " 项)");

            Object tk2 = r2.metadata().get("tokenizer.ggml.tokens");
            Object tt2 = r2.metadata().get("tokenizer.ggml.token_type");
            if (!(tk2 instanceof String[]) || !(tt2 instanceof int[])) {
                throw new AssertionError("回写后数组类型退化");
            }
            if (!Arrays.equals((String[]) tokens, (String[]) tk2)) {
                throw new AssertionError("tokens 内容不一致");
            }
            if (!Arrays.equals((int[]) ttypes, (int[]) tt2)) {
                throw new AssertionError("token_type 内容不一致");
            }
            System.out.println("tokens / token_type 内容逐字节一致");

            if (r2.tensorInfos().size() != reader.tensorInfos().size()) {
                throw new AssertionError("张量数量不一致");
            }
            System.out.println("张量数量一致: " + r2.tensorInfos().size());
        }

        System.out.println();
        System.out.println("=== GGUF 读写强化回归验证全部通过 ===");
    }

    private static byte[] readPayload(GGUFReader reader,
            GGUFReader.TensorInfo ti) throws java.io.IOException {
        long nbytes = ti.nBytes();
        if (nbytes > Integer.MAX_VALUE) {
            throw new java.io.IOException("张量过大");
        }
        java.nio.ByteBuffer buf = java.nio.ByteBuffer
                .allocate((int) nbytes)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        java.io.RandomAccessFile raf = new java.io.RandomAccessFile(reader.file(), "r");
        try {
            raf.seek(reader.tensorDataOffset() + ti.offset);
            raf.readFully(buf.array());
        } finally {
            raf.close();
        }
        return buf.array();
    }

    private static long[] reverseIfNeeded(long[] shape) {
        long[] r = shape.clone();
        for (int i = 0, j = r.length - 1; i < j; i++, j--) {
            long t = r[i];
            r[i] = r[j];
            r[j] = t;
        }
        return r;
    }

    private static void checkType(Map<String, Integer> types, String key, int expected) {
        Integer got = types.get(key);
        String status = (got != null && got == expected) ? "[通过]" : "[失败]";
        System.out.println("  " + status + " " + key + " = " + got + " (期望 " + expected + ")");
        if (got == null || got != expected) {
            throw new AssertionError("元数据类型错误: " + key);
        }
    }

    /** 可选 key：存在时类型必须匹配，不存在则跳过。 */
    private static void checkTypeOptional(Map<String, Integer> types, String key, int expected) {
        Integer got = types.get(key);
        if (got == null) {
            System.out.println("  [跳过] " + key + " 不存在（可选 key）");
            return;
        }
        checkType(types, key, expected);
    }
}
