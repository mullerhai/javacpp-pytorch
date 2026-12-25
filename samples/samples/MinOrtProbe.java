package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXModelInfo;
import org.bytedeco.pytorch.Tensor;

import java.util.Collections;
import java.util.Map;

/**
 * 最小复现：单独加载 ONNX 模型并推理，用来定位
 * "bad err=11 in Xbyak::Error" 到底发生在加载阶段还是推理阶段。
 */
public class MinOrtProbe {
    public static void main(String[] args) throws Exception {
        String path = args[0];
        System.out.println("[1] 加载模型: " + path);
        long t0 = System.currentTimeMillis();
        ONNXSession s = ONNXSession.load(path);
        System.out.println("[2] 加载完成，耗时 " + (System.currentTimeMillis() - t0) + " ms");
        ONNXModelInfo info = s.getModelInfo();
        System.out.println("[3] inputs  = " + info.getInputNames());
        System.out.println("[4] outputs = " + info.getOutputNames());

        System.out.println("[5] 构造输入 [1,5] int64");
        long[] ids = {1, 1000, 1001, 1002, 1003};
        org.bytedeco.javacpp.LongPointer lp = new org.bytedeco.javacpp.LongPointer(ids);
        Tensor t = org.bytedeco.pytorch.global.torch.from_blob(
                lp, new long[]{1, 5}).to(
                        org.bytedeco.pytorch.global.torch.ScalarType.Long).clone();

        System.out.println("[6] 开始推理...");
        t0 = System.currentTimeMillis();
        Map<String, Tensor> out = s.run(
                Collections.singletonMap(info.getInputNames().get(0), t));
        System.out.println("[7] 推理完成，耗时 " + (System.currentTimeMillis() - t0) + " ms");
        for (Map.Entry<String, Tensor> e : out.entrySet()) {
            System.out.println("    " + e.getKey() + " shape=" + java.util.Arrays.toString(shapeOf(e.getValue()))
                    + " dtype=" + e.getValue().scalar_type());
        }
        s.close();
        System.out.println("[8] 全部成功");
    }

    private static long[] shapeOf(Tensor t) {
        long[] s = new long[(int) t.dim()];
        for (int i = 0; i < s.length; i++) s[i] = t.size(i);
        return s;
    }
}
