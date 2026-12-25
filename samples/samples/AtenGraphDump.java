package org.bytedeco.pytorch.recommend.benchmarks;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.models.matching.Dssm;
import org.bytedeco.pytorch.recommend.models.ranking.DeepFm;

/**
 * 诊断工具：打印模型的 ATen 图（节点 + 输入输出类型 + rank），
 * 用来对照 ONNX 导出时的 rank / dim 归一化。
 */
public final class AtenGraphDump {

    private AtenGraphDump() { }

    public static void main(String[] args) throws Exception {
        org.bytedeco.javacpp.Loader.load(org.bytedeco.pytorch.presets.torch.class);
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType("cpu"));
        org.bytedeco.pytorch.global.torch.manual_seed(20261106L);

        String which = args.length > 0 ? args[0] : "dssm";
        org.bytedeco.pytorch.nn.Module model;
        if (which.equals("dssm")) {
            model = new Dssm(8);
        } else {
            model = new DeepFm(8, 4);
        }
        model.eval();

        Tensor ids = org.bytedeco.pytorch.global.torch.randint(
                0L, 6L, new long[]{2L, 3L},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Long)));

        org.bytedeco.pytorch.jit.ScriptModule sm =
                org.bytedeco.pytorch.jit.jit.trace(model, ids);
        System.out.println(sm.graph().toString());
    }
}
