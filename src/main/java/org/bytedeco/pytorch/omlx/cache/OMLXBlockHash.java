/*
 * oMLX 1:1 企业级复刻 —— 内容寻址的块哈希。
 *
 * 1:1 对齐上游 omlx/cache/paged_cache.py::compute_block_hash。
 *
 * <p>上游用 SHA-256 构造「链式内容哈希」：每个块的哈希 = f(父块哈希, 本块 token, 附加键, 模型名)。
 * 链式结构保证：只有前缀完全相同的两个序列才会产生相同的块哈希序列，
 * 从而实现安全的前缀复用（不会出现「KV 被错误共享」导致输出污染）。</p>
 */
package org.bytedeco.pytorch.omlx.cache;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.List;

/**
 * 内容寻址的块哈希（1:1 对齐上游 {@code compute_block_hash}）。
 *
 * <p>上游签名：</p>
 * <pre>{@code
 * def compute_block_hash(parent_hash, token_ids, extra_keys=None, model_name=None) -> BlockHash:
 *     hasher = hashlib.sha256()
 *     if model_name: hasher.update(model_name.encode("utf-8"))
 *     if parent_hash: hasher.update(parent_hash)
 *     else:           hasher.update(b"omlx-root")
 *     hasher.update(bytes(str(tuple(token_ids)), "utf-8"))
 *     if extra_keys: hasher.update(bytes(str(extra_keys), "utf-8"))
 *     return BlockHash(hasher.digest())
 * }</pre>
 *
 * <p><b>注意</b>：上游把 token 元组转成 Python 字符串 {@code str(tuple(token_ids))}
 * 再编码为 UTF-8。这会产生 {@code "(1, 2, 3)"} 这样的字面量。
 * Java 侧必须<b>逐字节复刻</b>这个格式，否则哈希值与上游不一致，
 * 跨语言缓存无法互通。</p>
 */
public final class OMLXBlockHash {

    /** 根节点的父哈希种子（上游 {@code b"omlx-root"}）。 */
    private static final byte[] ROOT_SEED = "omlx-root".getBytes(StandardCharsets.UTF_8);

    private final byte[] digest;

    private OMLXBlockHash(byte[] digest) {
        this.digest = digest;
    }

    /** 从已有的摘要字节构造。 */
    public static OMLXBlockHash of(byte[] digest) {
        return new OMLXBlockHash(digest.clone());
    }

    /**
     * 计算块哈希（1:1 对齐上游 {@code compute_block_hash}）。
     *
     * @param parentHash 父块哈希；{@code null} 表示根块
     * @param tokenIds   本块持有的 token
     * @param extraKeys  附加键（LoRA、多模态等）；{@code null} 表示无
     * @param modelName  模型名 —— 用于隔离不同模型的缓存；{@code null}/空 表示无
     */
    public static OMLXBlockHash compute(OMLXBlockHash parentHash,
                                         int[] tokenIds,
                                         Object[] extraKeys,
                                         String modelName) {
        MessageDigest md;
        try {
            md = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 不可用", e);
        }
        // 1) 模型名（隔离不同模型）
        if (modelName != null && !modelName.isEmpty()) {
            md.update(modelName.getBytes(StandardCharsets.UTF_8));
        }
        // 2) 父哈希（链式结构）
        if (parentHash != null) {
            md.update(parentHash.digest);
        } else {
            md.update(ROOT_SEED);
        }
        // 3) token 内容 —— 必须与上游 Python 的 str(tuple(...)) 逐字节一致
        md.update(pythonTupleBytes(tokenIds));
        // 4) 附加键
        if (extraKeys != null && extraKeys.length > 0) {
            md.update(pythonTupleBytes(extraKeys));
        }
        return new OMLXBlockHash(md.digest());
    }

    /** 便捷重载：无附加键。 */
    public static OMLXBlockHash compute(OMLXBlockHash parentHash, int[] tokenIds, String modelName) {
        return compute(parentHash, tokenIds, null, modelName);
    }

    /**
     * 逐字节复刻 Python 的 {@code str(tuple(x)).encode("utf-8")}。
     *
     * <p>Python 的元组字符串格式：{@code "(" + ", ".join(repr(v) for v in x) + ")"}。
     * 对 int 数组：{@code "(1, 2, 3)"}（单元素也是 {@code "(1,)"}）。
     * 对任意对象元组：{@code "(" + ", ".join(repr(v)) + ")"}。</p>
     */
    static byte[] pythonTupleBytes(int[] values) {
        StringBuilder sb = new StringBuilder(values.length * 4 + 2);
        sb.append('(');
        for (int i = 0; i < values.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(values[i]);
        }
        // Python 的空元组是 "()"，单元素元组是 "(x,)"
        if (values.length == 1) sb.append(',');
        sb.append(')');
        return sb.toString().getBytes(StandardCharsets.UTF_8);
    }

    /** 逐字节复刻 Python 的 {@code str(tuple(obj...))}（使用 {@code repr} 语义）。 */
    static byte[] pythonTupleBytes(Object[] values) {
        StringBuilder sb = new StringBuilder(values.length * 8 + 2);
        sb.append('(');
        for (int i = 0; i < values.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(pythonRepr(values[i]));
        }
        if (values.length == 1) sb.append(',');
        sb.append(')');
        return sb.toString().getBytes(StandardCharsets.UTF_8);
    }

    /** Python {@code repr()} 的常见类型近似实现。 */
    private static String pythonRepr(Object o) {
        if (o == null) return "None";
        if (o instanceof String) {
            // Python 字符串 repr：单引号包裹，内部单引号转义，双引号保留
            String s = (String) o;
            StringBuilder sb = new StringBuilder(s.length() + 2);
            sb.append('\'');
            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                if (c == '\'') sb.append("\\'");
                else if (c == '\\') sb.append("\\\\");
                else sb.append(c);
            }
            sb.append('\'');
            return sb.toString();
        }
        if (o instanceof Boolean) return ((Boolean) o) ? "True" : "False";
        if (o instanceof Integer || o instanceof Long || o instanceof Short || o instanceof Byte) {
            return String.valueOf(o);
        }
        if (o instanceof Float || o instanceof Double) {
            double d = ((Number) o).doubleValue();
            if (d == Math.rint(d) && !Double.isInfinite(d)) {
                return String.valueOf((long) d) + ".0";
            }
            return String.valueOf(d);
        }
        if (o instanceof List) {
            StringBuilder sb = new StringBuilder("[");
            List<?> l = (List<?>) o;
            for (int i = 0; i < l.size(); i++) {
                if (i > 0) sb.append(", ");
                sb.append(pythonRepr(l.get(i)));
            }
            sb.append(']');
            return sb.toString();
        }
        return String.valueOf(o);
    }

    /** 摘要字节（副本）。 */
    public byte[] digest() { return digest.clone(); }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof OMLXBlockHash)) return false;
        return Arrays.equals(digest, ((OMLXBlockHash) o).digest);
    }

    @Override
    public int hashCode() { return Arrays.hashCode(digest); }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder(digest.length * 2);
        for (byte b : digest) sb.append(String.format("%02x", b));
        return sb.toString();
    }
}
