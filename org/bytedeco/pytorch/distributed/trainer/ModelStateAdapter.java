/*
 * Decompiled with CFR 0.152.
 */
package org.bytedeco.pytorch.distributed.trainer;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

public final class ModelStateAdapter {
    private ModelStateAdapter() {
    }

    public static Map<String, Tensor> namedParameters(Module module) {
        Objects.requireNonNull(module, "module");
        LinkedHashMap<String, Tensor> linkedHashMap = new LinkedHashMap<String, Tensor>();
        try {
            StringTensorDict stringTensorDict = module.named_parameters(true);
            if (stringTensorDict == null || stringTensorDict.isNull()) {
                return linkedHashMap;
            }
            for (long i = 0L; i < stringTensorDict.size(); ++i) {
                StringTensorDictItem stringTensorDictItem = stringTensorDict.get(i);
                if (stringTensorDictItem == null || stringTensorDictItem.isNull()) continue;
                String string = stringTensorDictItem.key() != null ? stringTensorDictItem.key().getString() : null;
                Tensor tensor = stringTensorDictItem.value();
                if (string == null || tensor == null || tensor.isNull()) continue;
                linkedHashMap.put(string, tensor);
            }
        }
        catch (Throwable throwable) {
            // empty catch block
        }
        return linkedHashMap;
    }

    public static Map<String, Tensor> namedBuffers(Module module) {
        Objects.requireNonNull(module, "module");
        LinkedHashMap<String, Tensor> linkedHashMap = new LinkedHashMap<String, Tensor>();
        try {
            StringTensorDict stringTensorDict = module.named_buffers(true);
            if (stringTensorDict == null || stringTensorDict.isNull()) {
                return linkedHashMap;
            }
            for (long i = 0L; i < stringTensorDict.size(); ++i) {
                StringTensorDictItem stringTensorDictItem = stringTensorDict.get(i);
                if (stringTensorDictItem == null || stringTensorDictItem.isNull()) continue;
                String string = stringTensorDictItem.key() != null ? stringTensorDictItem.key().getString() : null;
                Tensor tensor = stringTensorDictItem.value();
                if (string == null || tensor == null || tensor.isNull()) continue;
                linkedHashMap.put(string, tensor);
            }
        }
        catch (Throwable throwable) {
            // empty catch block
        }
        return linkedHashMap;
    }

    public static int loadNamedParameters(Module module, Map<String, Tensor> map) {
        if (module == null || map == null || map.isEmpty()) {
            return 0;
        }
        Map<String, Tensor> map2 = ModelStateAdapter.namedParameters(module);
        if (map2.isEmpty()) {
            return 0;
        }
        int n = 0;
        for (Map.Entry<String, Tensor> entry : map.entrySet()) {
            Tensor tensor = map2.get(entry.getKey());
            Tensor tensor2 = entry.getValue();
            if (tensor == null || tensor2 == null || tensor2.isNull()) continue;
            try {
                long[] lArray = tensor.sizes().vec().get();
                long[] lArray2 = tensor2.sizes().vec().get();
                if (lArray.length != lArray2.length) continue;
                boolean bl = true;
                for (int i = 0; i < lArray.length; ++i) {
                    if (lArray[i] == lArray2[i]) continue;
                    bl = false;
                    break;
                }
                if (!bl) continue;
                tensor.copy_(tensor2);
                ++n;
            }
            catch (Throwable throwable) {}
        }
        return n;
    }

    public static Map<String, Tensor> snapshotParameters(Module module) {
        LinkedHashMap<String, Tensor> linkedHashMap = new LinkedHashMap<String, Tensor>();
        for (Map.Entry<String, Tensor> entry : ModelStateAdapter.namedParameters(module).entrySet()) {
            try {
                linkedHashMap.put(entry.getKey(), entry.getValue().clone().detach());
            }
            catch (Throwable throwable) {}
        }
        return linkedHashMap;
    }
}
