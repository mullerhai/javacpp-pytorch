package samples;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.DictRolloutBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.DictRolloutBufferSamples;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActivationFn;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.dqn.MultiInputDQNPolicy;

/**
 * Verifies the dict-observation path:
 *   - DictRolloutBuffer stores one tensor per observation key, with the
 *     same shapes as Python's {@code np.zeros((buffer_size, n_envs, *key_shape))}
 *   - add() → get() preserves the per-key data
 *   - reset() re-allocates (Python re-creates the arrays) so the second
 *     rollout does not write into an already-flattened buffer
 *   - MultiInputDQNPolicy can be instantiated and does a real forward pass
 */
public class SB3DictObsSmokeTest {

    private static final Device CPU = new Device(torch.DeviceType.CPU);

    private static int pass = 0;
    private static int fail = 0;

    public static void main(String[] args) {
        System.out.println("=========================================");
        System.out.println(" SB3 dict-observation smoke test");
        System.out.println("=========================================");

        testDictRolloutBufferLayout();
        testDictRolloutBufferRoundTrip();
        testMultiInputDQNPolicy();

        System.out.println();
        System.out.println("通过: " + pass + "   失败: " + fail);
        if (fail == 0) {
            System.out.println("✅ dict 观测链路全通");
        } else {
            System.out.println("❌ 存在失败项");
            System.exit(1);
        }
    }

    /** The buffer must store one tensor per observation key. */
    private static void testDictRolloutBufferLayout() {
        Map<String, Space<?>> spaces = new LinkedHashMap<>();
        spaces.put("img", new Box(-1f, 1f, new long[]{4, 4, 1}));
        spaces.put("vec", new Box(-1f, 1f, new long[]{3}));
        Dict obsSpace = new Dict(spaces);

        DictRolloutBuffer buf = new DictRolloutBuffer(
                8, obsSpace, new Box(-1f, 1f, new long[]{2}), CPU, 0.95f, 0.99f, 1);

        boolean layoutOk = buf.getObservationMap().size() == 2
                && buf.getObservationMap().containsKey("img")
                && buf.getObservationMap().containsKey("vec");

        // Python: observations[key].shape == (buffer_size, n_envs, *key_shape)
        boolean shapeOk = false;
        try {
            long[] imgShape = buf.getObservationMap().get("img").sizes().vec().get();
            long[] vecShape = buf.getObservationMap().get("vec").sizes().vec().get();
            shapeOk = imgShape.length == 5 && imgShape[0] == 8 && imgShape[1] == 1
                    && imgShape[2] == 4 && imgShape[3] == 4 && imgShape[4] == 1
                    && vecShape.length == 3 && vecShape[0] == 8 && vecShape[1] == 1 && vecShape[2] == 3;
        } catch (Throwable ignored) {
        }

        check("DictRolloutBuffer 每个 key 一个张量", layoutOk,
                "keys=" + buf.getObservationMap().keySet());
        check("DictRolloutBuffer per-key 形状与 Python 一致", shapeOk,
                "img=" + shapeOf(buf.getObservationMap().get("img"))
                + " vec=" + shapeOf(buf.getObservationMap().get("vec")));
    }

    /** add() → get() must preserve the per-key data. */
    private static void testDictRolloutBufferRoundTrip() {
        Map<String, Space<?>> spaces = new LinkedHashMap<>();
        spaces.put("a", new Box(-1f, 1f, new long[]{2}));
        spaces.put("b", new Box(-1f, 1f, new long[]{1}));
        Dict obsSpace = new Dict(spaces);

        DictRolloutBuffer buf = new DictRolloutBuffer(
                4, obsSpace, new Box(-1f, 1f, new long[]{2}), CPU, 0.95f, 0.99f, 1);

        for (int i = 0; i < 4; i++) {
            Map<String, Tensor> obs = new LinkedHashMap<>();
            obs.put("a", torch.tensor(new float[]{i + 0.5f, i + 0.25f}));
            obs.put("b", torch.tensor(new float[]{i * 2.0f}));
            buf.add(obs,
                    torch.tensor(new float[]{0.1f * i, 0.2f * i}),
                    1.0f + i,
                    torch.tensor(new float[]{i == 0 ? 1f : 0f}),
                    torch.tensor(new float[]{0.5f * i}),
                    torch.tensor(new float[]{-0.1f * i}));
        }

        boolean nonZero = false;
        try {
            Tensor a = buf.getObservationMap().get("a");
            float max = 0f;
            for (long i = 0; i < a.size(0); i++) {
                max = Math.max(max, a.select(0, i).select(0, 0).select(0, 0).item_float());
            }
            nonZero = max > 0f;
        } catch (Throwable ignored) {
        }
        check("DictRolloutBuffer.add() 真的写入了 per-key 数据", nonZero, "");

        List<?> batches = buf.get(2);
        boolean batchOk = batches.size() == 2;
        boolean perKeyOk = false;
        try {
            DictRolloutBufferSamples s = (DictRolloutBufferSamples) batches.get(0);
            perKeyOk = s.getObservations().size() == 2
                    && s.getObservations().get("a") != null
                    && s.getObservations().get("b") != null
                    && s.getObservations().get("a").size(0) == 2;
        } catch (Throwable t) {
            perKeyOk = false;
        }
        check("DictRolloutBuffer.get() 返回 per-key 批次", batchOk && perKeyOk,
                "batches=" + batches.size());

        // reset() must re-allocate (Python re-creates the arrays) so that the
        // second rollout does not write into a flattened buffer.
        buf.reset();
        boolean reshaped = false;
        try {
            long[] s = buf.getObservationMap().get("a").sizes().vec().get();
            reshaped = s.length == 3 && s[0] == 4 && s[1] == 1 && s[2] == 2;
        } catch (Throwable ignored) {
        }
        check("DictRolloutBuffer.reset() 重新分配（不是清零展平后的数组）", reshaped,
                "shape=" + shapeOf(buf.getObservationMap().get("a")));
    }

    /** MultiInputDQNPolicy must be constructible and do a real forward pass. */
    private static void testMultiInputDQNPolicy() {
        Map<String, Space<?>> spaces = new LinkedHashMap<>();
        // Python is_image_space() is channels-first: shape[0] must be in [3, 256].
        // NatureCNN's conv stack (k8/s4 → k4/s2 → k3/s1) needs ≥ 36 pixels,
        // which is why Atari frames are 84x84.
        spaces.put("img", new Box(0f, 255f, new long[]{3, 84, 84}));
        spaces.put("vec", new Box(-1f, 1f, new long[]{3}));
        Dict obsSpace = new Dict(spaces);

        MultiInputDQNPolicy policy = new MultiInputDQNPolicy(
                obsSpace, new Discrete(2),
                Schedule.constant(1e-4f),
                new long[]{64, 64},
                ActivationFn.RELU);

        boolean ok = policy != null
                && policy.getQNet() != null
                && policy.getQNetTarget() != null
                && policy.getFeaturesDim() > 0;

        // A forward pass on a flattened tensor must not throw.
        boolean forwardOk = false;
        try {
            Tensor obs = torch.zeros(new long[]{1, policy.getFeaturesDim()});
            Tensor q = policy.getQNet().forward(obs);
            forwardOk = q != null && !q.isNull();
        } catch (Throwable t) {
            forwardOk = false;
        }
        check("MultiInputDQNPolicy 可构造且有 Q 网络", ok, "featuresDim=" + policy.getFeaturesDim());
        check("MultiInputDQNPolicy 前向传播不抛异常", forwardOk, "");

        // The combined extractor must encode each key and concatenate.
        boolean combinedOk = false;
        try {
            MultiInputDQNPolicy.CombinedExtractor ce =
                    (MultiInputDQNPolicy.CombinedExtractor) policy.getFeaturesExtractor();
            Map<String, Tensor> obs = new LinkedHashMap<>();
            obs.put("img", torch.zeros(new long[]{1, 3, 84, 84}));
            obs.put("vec", torch.zeros(new long[]{1, 3}));
            Tensor feat = ce.forwardDict(obs);
            combinedOk = feat != null && feat.size(1) == ce.featuresDim();
        } catch (Throwable t) {
            combinedOk = false;
        }
        check("CombinedExtractor 按 key 编码并拼接", combinedOk, "");
    }

    // ── helpers ────────────────────────────────────────────────────

    private static String shapeOf(Tensor t) {
        try {
            return java.util.Arrays.toString(t.sizes().vec().get());
        } catch (Throwable e) {
            return "?";
        }
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            pass++;
            System.out.println("  ✓ " + name + (detail.isEmpty() ? "" : "  (" + detail + ")"));
        } else {
            fail++;
            System.out.println("  ✗ " + name + (detail.isEmpty() ? "" : "  (" + detail + ")"));
        }
    }
}
