package org.bytedeco.pytorch.recommend.benchmarks;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;

/** 检查适配器的 named_parameters 键前缀，以及回填是否真的写进去了。 */
public final class AdapterKeysProbe {

    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.recommend.DeviceSupport.setDevice(
                org.bytedeco.pytorch.recommend.DeviceSupport.parseDeviceType("cpu"));
        org.bytedeco.pytorch.global.torch.manual_seed(20261106L);

        List<Feature> feats = new ArrayList<>();
        for (int i = 0; i < 4; i++) feats.add(new SparseFeature("f" + i, 64, 8));

        org.bytedeco.pytorch.recommend.models.multi_task.MMOE model =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
        model.eval();

        Map<String, Tensor> inputs = new LinkedHashMap<>();
        for (Feature f : feats) {
            inputs.put(f.name(), org.bytedeco.pytorch.global.torch.randint(
                    64L, new long[]{4},
                    new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long))));
        }

        org.bytedeco.pytorch.recommend.FeatureMapAdapter adapter =
                new org.bytedeco.pytorch.recommend.FeatureMapAdapter(model);
        adapter.bindInputs(inputs);

        System.out.println("=== 适配器的 named_parameters ===");
        dumpParams(adapter, "adapter");

        System.out.println("\n=== 原模型的 named_parameters ===");
        dumpParams(model, "model");

        File dir = new File("/tmp/adapter_keys_st");
        dir.mkdirs();
        org.bytedeco.pytorch.export.SafeTensorsExporter.export(adapter, dir, "mmoe", null);

        System.out.println("\n=== 文件里的键 ===");
        Map<String, Tensor> w = org.bytedeco.pytorch.data.safetensors.SafeTensors
                .loadAsTensors(new File(dir, "model.safetensors"), false);
        for (String k : w.keySet()) System.out.println("  " + k);

        // 新实例回填
        org.bytedeco.pytorch.recommend.models.multi_task.MMOE model2 =
                new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        feats, List.of("classification", "classification"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), "cpu");
        model2.eval();
        org.bytedeco.pytorch.recommend.FeatureMapAdapter adapter2 =
                new org.bytedeco.pytorch.recommend.FeatureMapAdapter(model2);
        adapter2.bindInputs(inputs);

        Map<String, Tensor> params2 = org.bytedeco.pytorch.data.safetensors.SafeTensors
                .collectNamedParameters(adapter2);
        System.out.println("\n=== 新实例适配器的 named_parameters（回填前）===");
        for (String k : params2.keySet()) System.out.println("  " + k);

        int n = org.bytedeco.pytorch.loader.ModelLoader.loadModule(dir, adapter2);
        System.out.println("\n回填张量数 = " + n);
    }

    static void dumpParams(Module m, String tag) {
        StringTensorDict d = m.named_parameters(true);
        System.out.println("  " + tag + " 参数数 = " + d.size());
        for (long i = 0; i < Math.min(d.size(), 30); i++) {
            StringTensorDictItem it = d.get(i);
            System.out.println("    " + it.key().getString()
                    + " shape=" + Arrays.toString(it.value().shape()));
        }
    }
}
