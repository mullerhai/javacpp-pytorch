package org.bytedeco.pytorch.recommend.benchmarks;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.util.HashMap;
import java.util.Map;

/**
 * 诊断工具：跑一个 ONNX 模型并打印各输入 / 输出的实际形状。
 *
 * <p>用途：确认 ORT 的 GRU 在 opset 14+ 下 Y 到底是 3 维还是 4 维。</p>
 */
public final class OnnxRunProbe {

    private OnnxRunProbe() { }

    public static void main(String[] args) throws Exception {
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        for (String path : args) {
            System.out.println("---- " + path);
            try {
                OrtSession s = env.createSession(path);
                Map<String, OnnxTensor> feeds = new HashMap<>();
                for (Map.Entry<String, ai.onnxruntime.NodeInfo> e
                        : s.getInputInfo().entrySet()) {
                    ai.onnxruntime.NodeInfo ni = e.getValue();
                    ai.onnxruntime.TensorInfo ti = (ai.onnxruntime.TensorInfo) ni.getInfo();
                    long[] shape = ti.getShape();
                    shape = shape.clone();
                    for (int i = 0; i < shape.length; i++) {
                        if (shape[i] <= 0) shape[i] = 1;
                    }
                    java.nio.FloatBuffer buf = java.nio.FloatBuffer.allocate(
                            (int) (shape[0] * shape[1] * shape[2]));
                    for (int i = 0; i < buf.capacity(); i++) {
                        buf.put(i, 0.1f * (i % 7));
                    }
                    feeds.put(e.getKey(), OnnxTensor.createTensor(env, buf, shape));
                    System.out.println("  输入 " + e.getKey() + " shape="
                            + java.util.Arrays.toString(shape));
                }
                try (ai.onnxruntime.OrtSession.Result r = s.run(feeds)) {
                    for (Map.Entry<String, ai.onnxruntime.OnnxValue> e : r) {
                        OnnxTensor ot = (OnnxTensor) e.getValue();
                        System.out.println("  输出 " + e.getKey() + " shape="
                                + java.util.Arrays.toString(ot.getInfo().getShape()));
                    }
                }
            } catch (Throwable t) {
                System.out.println("  FAIL: " + t.getMessage());
            }
        }
    }
}
