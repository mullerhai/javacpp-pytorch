package org.bytedeco.pytorch.recommend.benchmarks;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.models.bio.DnaSeqCnn;

/**
 * 诊断探针：打印 DnaSeqCnn 的 ATen 图与转换后的 ONNX 图。
 *
 * <p>用途：定位 ONNX 图里出现的非法节点
 * （例如带 {@code axis} 属性的 {@code Identity}，ORT 直接拒绝加载）。</p>
 */
public final class OnnxGraphDumpProbe {

    private OnnxGraphDumpProbe() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType(
                System.getProperty("mf.device", "mps")));
        DeviceSupport.warmupDeviceProbes();
        org.bytedeco.pytorch.global.torch.manual_seed(20261106L);

        Module model = new DnaSeqCnn(2);

        Tensor ids = org.bytedeco.pytorch.global.torch.randint(
                0L, 6L, new long[]{2L, 12L},
                new TensorOptions().dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                        org.bytedeco.pytorch.global.torch.ScalarType.Long)));

        System.out.println("========== 转换后的 ONNX 图 ==========");
        ExportOptions opts = new ExportOptions()
                .inputNames(new String[]{"input_0"})
                .outputNames("output");
        System.out.println(ONNXExporter.graphString(model, new Tensor[]{ids}, opts));
    }
}
