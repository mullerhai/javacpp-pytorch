/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;

/**
 * 策略权重的存取。
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/policies.py:136-166}
 * （{@code BaseModel.save} / {@code BaseModel.load}）以及
 * {@code common/save_util.py:57-125}。</b></p>
 *
 * <p><b>Python 语义。</b>
 * {@code BaseModel.save} 写的是：</p>
 * <pre>{@code
 * th.save({"state_dict": self.state_dict(),
 *          "data": self._get_constructor_parameters()}, path)
 * }</pre>
 * <p>{@code BaseModel.load} 读回来后：先用 {@code data} 重建对象，
 * 再 {@code load_state_dict}，最后 {@code .to(device)}。</p>
 *
 * <p><b>Java 实现说明。</b>
 * Python 用 {@code torch.save}（zip + pickle）。Java 侧没有 pickle，
 * 这里用 Java 序列化存 {@code Map<String, Object>}；
 * {@code state_dict} 里的 {@code Tensor} 不是 {@link java.io.Serializable}，
 * 所以统一转成 {@code {shape, data}} 的纯数组再存，读回时重建。</p>
 */
public final class StateDictIO {

    private StateDictIO() {}

    // ──────────────────────────────────────────────────────────
    // 保存
    // ──────────────────────────────────────────────────────────

    /**
     * 保存 {@code {"state_dict": ..., "data": ...}} 结构。
     *
     * @param path    目标路径
     * @param payload 载荷
     */
    public static void save(String path, Map<String, Object> payload) {
        Map<String, Object> serializable = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : payload.entrySet()) {
            serializable.put(e.getKey(), encode(e.getValue()));
        }
        File f = new File(path);
        File dir = f.getParentFile();
        if (dir != null && !dir.exists() && !dir.mkdirs()) {
            throw new IllegalStateException("Cannot create directory: " + dir);
        }
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(f))) {
            oos.writeObject(serializable);
            oos.flush();
        } catch (IOException e) {
            throw new IllegalStateException("Failed to save checkpoint to " + path + ": " + e.getMessage(), e);
        }
    }

    // ──────────────────────────────────────────────────────────
    // 加载
    // ──────────────────────────────────────────────────────────

    /**
     * 读取 {@code {"state_dict": ..., "data": ...}} 结构。
     *
     * @param path 源路径
     * @return 载荷（{@code state_dict} 已重建为 {@code Map<String, Tensor>}）
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> load(String path) {
        File f = new File(path);
        if (!f.exists()) {
            throw new IllegalArgumentException("File not found: " + path);
        }
        Object obj;
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(f))) {
            obj = ois.readObject();
        } catch (IOException | ClassNotFoundException e) {
            throw new IllegalStateException("Failed to load checkpoint from " + path + ": " + e.getMessage(), e);
        }
        if (!(obj instanceof Map)) {
            throw new IllegalStateException("Malformed checkpoint (not a map): " + path);
        }
        Map<String, Object> raw = (Map<String, Object>) obj;
        Map<String, Object> out = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : raw.entrySet()) {
            out.put(e.getKey(), decode(e.getValue()));
        }
        return out;
    }

    // ──────────────────────────────────────────────────────────
    // 编解码
    // ──────────────────────────────────────────────────────────

    /** Tensor → {@code {shape: long[], data: float[]}}；其余原样。 */
    @SuppressWarnings("unchecked")
    private static Object encode(Object value) {
        if (value instanceof Map) {
            Map<String, Object> in = (Map<String, Object>) value;
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<String, Object> e : in.entrySet()) {
                out.put(e.getKey(), encode(e.getValue()));
            }
            return out;
        }
        if (value instanceof Tensor) {
            Tensor tensor = (Tensor) value;
            try {
                Map<String, Object> m = new LinkedHashMap<>();
                m.put("__tensor__", Boolean.TRUE);
                m.put("shape", tensor.sizes().vec().get());
                m.put("data", org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils
                        .tensorToFloatArray(tensor.detach().reshape(new long[]{-1})));
                return m;
            } catch (Throwable e) {
                throw new IllegalStateException("Failed to encode tensor: " + e.getMessage(), e);
            }
        }
        return value;
    }

    /** {@code {shape, data}} → Tensor；其余原样。 */
    @SuppressWarnings("unchecked")
    private static Object decode(Object value) {
        if (value instanceof Map) {
            Map<String, Object> in = (Map<String, Object>) value;
            if (Boolean.TRUE.equals(in.get("__tensor__"))) {
                long[] shape = (long[]) in.get("shape");
                float[] data = (float[]) in.get("data");
                if (shape == null || data == null) {
                    throw new IllegalStateException("Malformed tensor entry in checkpoint");
                }
                return org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils
                        .fromArray(data, shape);
            }
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<String, Object> e : in.entrySet()) {
                out.put(e.getKey(), decode(e.getValue()));
            }
            return out;
        }
        return value;
    }
}
