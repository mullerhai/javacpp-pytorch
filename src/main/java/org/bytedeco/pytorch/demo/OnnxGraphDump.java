package org.bytedeco.pytorch.demo;

import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.javacpp.BytePointer;

import java.nio.file.Files;
import java.nio.file.Path;

/** 打印 ONNX 图的节点序列，用来定位 attention 子图。 */
public final class OnnxGraphDump {

    public static void main(String[] args) throws Exception {
        Path p = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/genonnx/Qwen__Qwen3-0.6B/Qwen__Qwen3-0.6B.onnx");
        int from = args.length > 1 ? Integer.parseInt(args[1]) : 0;
        int to = args.length > 2 ? Integer.parseInt(args[2]) : 120;

        byte[] bytes = Files.readAllBytes(p);
        ModelProto model = new ModelProto();
        try (BytePointer bp = new BytePointer(bytes)) {
            model.ParseFromArray(bp, bytes.length);
        }
        GraphProto g = model.graph();
        System.out.println("节点总数 = " + g.node_size());
        System.out.println();
        for (int i = from; i < Math.min(to, g.node_size()); i++) {
            NodeProto n = g.node(i);
            StringBuilder sb = new StringBuilder();
            sb.append(String.format("#%-5d %-14s", i, n.op_type().getString()));
            sb.append(" in=[");
            for (int k = 0; k < n.input_size(); k++) {
                if (k > 0) sb.append(", ");
                sb.append(n.input(k).getString());
            }
            sb.append("] out=[");
            for (int k = 0; k < n.output_size(); k++) {
                if (k > 0) sb.append(", ");
                sb.append(n.output(k).getString());
            }
            sb.append("]");
            System.out.println(sb);
        }
    }
}
