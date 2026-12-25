package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.onnx.ONNXProtoEncoder;

import java.io.FileOutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * 诊断工具：造一个最小的 GRU ONNX 图，观察 ORT 对各输入槽位的形状推断。
 *
 * <p>用途：确认 ORT 的 GRU 各输入槽位顺序与形状要求
 * （X, W, R, B, sequence_lens, initial_h）。</p>
 */
public final class MinimalGruProbe {

    private MinimalGruProbe() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.onnx.presets.onnx.class);
        int seq = 20;
        int batch = 4;
        int hidden = 8;
        int gates = 3;

        List<byte[]> nodes = new ArrayList<>();
        List<byte[]> inits = new ArrayList<>();
        List<byte[]> inputs = new ArrayList<>();
        List<byte[]> outputs = new ArrayList<>();

        // X: [seq, batch, input] 动态
        inputs.add(ONNXProtoEncoder.encodeValueInfo("X",
                org.bytedeco.onnx.TensorProto.FLOAT, new long[]{-1, -1, hidden}));

        // W: [1, 3*hidden, input]
        inits.add(ONNXProtoEncoder.encodeTensor("W", org.bytedeco.onnx.TensorProto.FLOAT,
                new long[]{1, gates * hidden, hidden},
                new byte[gates * hidden * hidden * 4]));
        // R: [1, 3*hidden, hidden]
        inits.add(ONNXProtoEncoder.encodeTensor("R", org.bytedeco.onnx.TensorProto.FLOAT,
                new long[]{1, gates * hidden, hidden},
                new byte[gates * hidden * hidden * 4]));
        // initial_h: [1, batch, hidden]
        inits.add(ONNXProtoEncoder.encodeTensor("h0", org.bytedeco.onnx.TensorProto.FLOAT,
                new long[]{1, batch, hidden}, new byte[batch * hidden * 4]));

        List<byte[]> attrs = new ArrayList<>();
        attrs.add(ONNXProtoEncoder.encodeIntAttribute("hidden_size", hidden));
        attrs.add(ONNXProtoEncoder.encodeStringAttribute("direction", "forward"));
        attrs.add(ONNXProtoEncoder.encodeIntAttribute("linear_before_reset", 1));

        nodes.add(ONNXProtoEncoder.encodeNode("GRU", "gru0", null,
                Arrays.asList("X", "W", "R", "", "", "h0"),
                Arrays.asList("Y", "Y_h"), attrs));

        outputs.add(ONNXProtoEncoder.encodeValueInfo("Y",
                org.bytedeco.onnx.TensorProto.FLOAT, new long[]{-1, -1, hidden}));
        outputs.add(ONNXProtoEncoder.encodeValueInfo("Y_h",
                org.bytedeco.onnx.TensorProto.FLOAT, new long[]{1, -1, hidden}));

        byte[] graph = ONNXProtoEncoder.encodeGraph("g", nodes, inits, inputs, outputs, null);
        byte[] model = ONNXProtoEncoder.encodeModel(graph,
                java.util.Arrays.asList(new int[]{0, 17}), "probe", "1.0", 8L);
        try (FileOutputStream fos = new FileOutputStream("/tmp/min_gru.onnx")) {
            fos.write(model);
        }
        System.out.println("已写出 /tmp/min_gru.onnx");

        // 再来一个：X 固定形状
        List<byte[]> nodes2 = new ArrayList<>(nodes);
        List<byte[]> inputs2 = new ArrayList<>();
        inputs2.add(ONNXProtoEncoder.encodeValueInfo("X",
                org.bytedeco.onnx.TensorProto.FLOAT, new long[]{seq, batch, hidden}));
        byte[] graph2 = ONNXProtoEncoder.encodeGraph("g", nodes2, inits, inputs2, outputs, null);
        byte[] model2 = ONNXProtoEncoder.encodeModel(graph2,
                java.util.Arrays.asList(new int[]{0, 17}), "probe", "1.0", 8L);
        try (FileOutputStream fos = new FileOutputStream("/tmp/min_gru_static.onnx")) {
            fos.write(model2);
        }
        System.out.println("已写出 /tmp/min_gru_static.onnx");
    }
}
