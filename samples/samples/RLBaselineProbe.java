package samples;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.rl.ReplayBuffer;
import org.bytedeco.pytorch.rl.agent.GRPOAgent;
import org.bytedeco.pytorch.rl.critic.AbstractActorCritic;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * Baseline probe: exercises the exact defects the enterprise enhancement
 * fixed. Run against the OLD rl classes to see the failures, then against
 * the NEW ones to see them resolved.
 *
 * <p>Only uses APIs that exist in BOTH versions, so the same source compiles
 * against the old and the new module.</p>
 */
public class RLBaselineProbe {

    public static void main(String[] args) {
        System.out.println("=== BUG 1: ReplayBuffer.getRewards() after push() ===");
        ReplayBuffer b1 = new ReplayBuffer();
        b1.push(zeros(new long[]{1, 2}), zeros(new long[]{1}), zeros(new long[]{1}),
                tensor(new float[]{2.0f}), tensor(new float[]{3.0f}));
        Tensor rew = b1.getRewards();
        System.out.println("  getRewards() = " + (rew == null || rew.isNull() ? "null  ← BUG" : "ok"));
        System.out.println("  getValues()  = "
                + (b1.getValues() == null || b1.getValues().isNull()
                   ? "null (returns written into the value slot)  ← BUG" : "ok"));

        System.out.println();
        System.out.println("=== BUG 2: ReplayBuffer.build() GAE on a push()-style buffer ===");
        // push() writes advantage into rewards and return into values.
        // build() then computes delta = adv + gamma*ret*mask - ret  → wrong.
        ReplayBuffer b2 = new ReplayBuffer();
        for (int i = 0; i < 3; i++) {
            b2.push(zeros(new long[]{1, 2}), zeros(new long[]{1}), zeros(new long[]{1}),
                    tensor(new float[]{1.0f}), tensor(new float[]{0.5f}));
        }
        try {
            b2.build(0.0f, 0.99f, 0.95f);
            System.out.println("  advantages = " + b2.getAdvantages());
            System.out.println("  (a correct GAE on r=[1,1,1], v=0.5 would be [2.3731, 1.4653, 0.5])");
        } catch (Throwable t) {
            System.out.println("  build() FAILED: " + t.getMessage());
        }

        System.out.println();
        System.out.println("=== BUG 3: single-sample advantage normalization → NaN ===");
        try {
            GRPOAgent agent = GRPOAgent.create(4, 2, AbstractActorCritic.ActionSpaceType.DISCRETE);
            Tensor s = zeros(new long[]{1, 4});
            Tensor a = zeros(new long[]{1}, new TensorOptions().dtype(new ScalarTypeOptional(kLong())));
            Tensor lp = zeros(new long[]{1});
            Tensor envR = tensor(new float[]{1.0f});
            Tensor guideR = tensor(new float[]{0.5f});
            Tensor done = tensor(new float[]{0.0f});
            Tensor val = tensor(new float[]{0.5f});
            agent.getReplayBuffer().addGRPO(s, a, lp, envR, guideR, done, val);
            Tensor loss = agent.trainStep();
            double v = loss.item().toDouble();
            System.out.println("  loss = " + v + (Double.isNaN(v) ? "  ← NaN, BUG" : "  (finite)"));
        } catch (Throwable t) {
            System.out.println("  trainStep FAILED: " + t.getMessage());
        }

        System.out.println();
        System.out.println("=== BUG 4: GAE.compute with a [T,1] value head ===");
        try {
            Tensor rewards = tensor(new float[]{1f, 1f, 1f});
            Tensor values = zeros(new long[]{3, 1, 1});      // value head stacked over a rollout
            Tensor masks = tensor(new float[]{1f, 1f, 0f});
            org.bytedeco.pytorch.rl.GAE.compute(rewards, values, masks, 0.99f, 0.95f);
            System.out.println("  GAE.compute succeeded");
        } catch (Throwable t) {
            System.out.println("  GAE.compute FAILED: " + t.getMessage()
                    + "  ← shape bug");
        }
    }
}
