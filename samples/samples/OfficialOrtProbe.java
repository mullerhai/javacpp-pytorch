package org.bytedeco.pytorch.samples;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtSession.Result;

import java.nio.LongBuffer;
import java.util.HashMap;
import java.util.Map;

/**
 * 用<b>官方</b> ONNX Runtime Java 包（com.microsoft.onnxruntime 1.31.1）
 * 验证导出的 ONNX 模型在 Java 侧能真实推理。
 *
 * <p>背景：JavaCPP preset（org.bytedeco:onnxruntime 1.28）在 macOS ARM64 上
 * 会因为强依赖 oneDNN 而在加载阶段直接 SIGABRT（"bad err=11 in Xbyak::Error"）。
 * 官方包没有这个依赖链，在同一台机器上可以正常跑。</p>
 */
public class OfficialOrtProbe {
    public static void main(String[] args) throws OrtException {
        String path = args[0];
        long t0 = System.currentTimeMillis();
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        System.out.println("[1] 环境就绪 " + (System.currentTimeMillis() - t0) + " ms");

        t0 = System.currentTimeMillis();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(1);
        opts.setInterOpNumThreads(1);
        OrtSession session = env.createSession(path, opts);
        System.out.println("[2] 模型加载成功 " + (System.currentTimeMillis() - t0) + " ms");
        System.out.println("[3] inputs  = " + session.getInputNames());
        System.out.println("[4] outputs = " + session.getOutputNames());

        // 构造 [1, T] int64 输入
        int T = args.length > 1 ? Integer.parseInt(args[1]) : 5;
        long[] ids = new long[T];
        for (int i = 0; i < T; i++) ids[i] = 1000 + i;
        Map<String, OnnxTensor> feeds = new HashMap<>();
        String inName = session.getInputNames().iterator().next();
        feeds.put(inName, OnnxTensor.createTensor(env,
                LongBuffer.wrap(ids), new long[]{1, T}));

        t0 = System.currentTimeMillis();
        try (Result r = session.run(feeds)) {
            System.out.println("[5] 推理成功 " + (System.currentTimeMillis() - t0) + " ms");
            for (Map.Entry<String, ai.onnxruntime.OnnxValue> e : r) {
                Object v = e.getValue().getValue();
                if (v instanceof float[]) {
                    float[] f = (float[]) v;
                    System.out.println("    " + e.getKey() + " float[" + f.length + "]"
                            + " first5=" + f[0] + "," + f[1] + "," + f[2] + "," + f[3] + "," + f[4]);
                } else {
                    System.out.println("    " + e.getKey() + " " + v.getClass().getSimpleName());
                }
            }
        }
        session.close();
        System.out.println("[6] 全部成功");
    }
}
