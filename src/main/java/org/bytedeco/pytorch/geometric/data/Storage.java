package org.bytedeco.pytorch.geometric.data;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;// 通用存储基类，支持 dynamic attributes
public abstract class Storage {
    protected final Map<String, Object> _data = new ConcurrentHashMap<>();

    public void put(String key, Object value) { _data.put(key, value); }
    public Object get(String key) { return _data.get(key); }

    /**
     * Move every tensor in this storage to {@code device}.
     *
     * <p><b>Bug fix</b>: the previous implementation hard-coded
     * {@code torch.ScalarType.Float} as the target dtype, silently converting
     * {@code edge_index} (Long) into Float and destroying integer indices.
     * The original dtype is now preserved.
     */
    public void to(String device) {
        _data.forEach((k, v) -> {
            if (v instanceof Tensor t) {
                put(k, t.to(new Device(device), t.scalar_type()));
            }
        });
    }
}


