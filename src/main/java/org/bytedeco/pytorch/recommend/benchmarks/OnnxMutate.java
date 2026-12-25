package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;

import java.nio.file.Files;
import java.nio.file.Paths;

/**
 * 诊断工具：读入 .onnx，按指令做局部改写后另存，用于二分定位 ORT 报错原因。
 *
 * <p>用法：{@code OnnxMutate <in.onnx> <out.onnx> <指令...>}</p>
 *
 * <p>支持的指令：</p>
 * <ul>
 *   <li>{@code novalueinfo} —— 删掉所有 value_info</li>
 *   <li>{@code rnn:noseqlens} —— GRU/LSTM/RNN 的第 5 个输入（sequence_lens）置空</li>
 *   <li>{@code rnn:noinit} —— GRU/LSTM/RNN 的第 6 个输入（initial_h）置空</li>
 *   <li>{@code rnn:nob} —— GRU/LSTM/RNN 的第 4 个输入（B）置空</li>
 *   <li>{@code rnn:list} —— 列出所有 RNN 节点的输入</li>
 * </ul>
 */
public final class OnnxMutate {

    private OnnxMutate() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.onnx.presets.onnx.class);
        String in = args[0];
        String out = args[1];
        byte[] bytes = Files.readAllBytes(Paths.get(in));
        BytePointer buf = new BytePointer(bytes.length);
        buf.put(bytes, 0, bytes.length);
        ModelProto model = new ModelProto();
        model.ParseFromArray(buf, bytes.length);

        for (int a = 2; a < args.length; a++) {
            String cmd = args[a];
            if (cmd.startsWith("rnn:")) {
                String[] parts = cmd.split(":");
                String what = parts[1];
                for (int i = 0; i < model.graph().node_size(); i++) {
                    NodeProto n = model.graph().mutable_node(i);
                    String op = n.op_type().getString();
                    if (!op.equals("GRU") && !op.equals("LSTM") && !op.equals("RNN")) {
                        continue;
                    }
                    if (what.equals("list")) {
                        StringBuilder sb = new StringBuilder(op + " #" + i + " in=");
                        for (int k = 0; k < n.input_size(); k++) {
                            BytePointer bp = n.input(k);
                            sb.append(k).append(":")
                              .append(bp == null ? "<null>" : ("[" + bp.getString() + "]"))
                              .append(" ");
                        }
                        System.out.println(sb);
                    } else {
                        int slot = what.equals("noseqlens") ? 4
                                 : what.equals("noinit") ? 5
                                 : what.equals("nob") ? 3 : -1;
                        if (slot < 0 || slot >= n.input_size()) {
                            continue;
                        }
                        n.set_input(slot, "");
                        System.out.println(op + " #" + i + " 输入 " + slot + " 置空");
                    }
                }
            }
        }

        int size = (int) model.ByteSizeLong();
        BytePointer ob = new BytePointer(size);
        model.SerializeToArray(ob, size);
        byte[] outBytes = new byte[size];
        ob.get(outBytes);
        try (java.io.FileOutputStream fos = new java.io.FileOutputStream(out)) {
            fos.write(outBytes);
        }
        System.out.println("已写出 " + out);
    }
}
