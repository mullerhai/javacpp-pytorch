package org.bytedeco.pytorch.recommend.benchmarks;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * 诊断工具：只做 ONNX Runtime 加载，把完整错误打出来。
 *
 * <p>用途：定位 {@code RecommendOnnxDualPathVerify} 里被截断的
 * ORT 加载错误信息（ShapeInferenceError 等）。</p>
 */
public final class OnnxOrtLoadProbe {

    private OnnxOrtLoadProbe() { }

    public static void main(String[] args) throws Exception {
        for (String path : args) {
            System.out.println("---- " + path);
            try {
                OrtEnvironment env = OrtEnvironment.getEnvironment();
                OrtSession s = env.createSession(path);
                System.out.println("  OK  输入=" + s.getInputInfo().size()
                        + " 输出=" + s.getOutputInfo().size());
            } catch (Throwable t) {
                System.out.println("  FAIL: " + t.getMessage());
            }
        }
    }
}
