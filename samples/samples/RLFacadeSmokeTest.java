package samples;

import org.bytedeco.pytorch.rl.RL;
import org.bytedeco.pytorch.rl.RLMetrics;
import org.bytedeco.pytorch.rl.ReplayBuffer;
import org.bytedeco.pytorch.rl.agent.PPOAgent;
import org.bytedeco.pytorch.rl.critic.AbstractActorCritic;
import org.bytedeco.pytorch.rl.env.CartPoleEnv;

/** Smoke test for the new torchrl-style RL facade. */
public class RLFacadeSmokeTest {
    public static void main(String[] args) {
        RL.seed(42);
        CartPoleEnv env = new CartPoleEnv();
        PPOAgent agent = PPOAgent.create(4, 2, AbstractActorCritic.ActionSpaceType.DISCRETE);
        ReplayBuffer buffer = agent.getReplayBuffer();

        RL rl = new RL(agent, env, 64);

        System.out.println("collecting 300 steps...");
        int n = rl.collect(300);
        System.out.println("  collected " + n + " steps, buffer size = " + buffer.size());

        rl.buildReturns(0.0f, 0.99f, 0.95f);
        System.out.println("  advantages = " + buffer.getAdvantages());

        org.bytedeco.pytorch.rl.OnPolicyUpdate.Result r = rl.train();
        System.out.println("  train() → loss = " + r.getLoss().item().toDouble());
        System.out.println("  train() → KL = " + r.getApproxKL()
                + ", clip = " + r.getClipFraction() + ", entropy = " + r.getEntropy());

        RLMetrics m = rl.getMetrics();
        System.out.println("  metrics: " + m.summary());

        // The full on-policy loop.
        System.out.println("running the on-policy loop (10 iterations x 100 steps)...");
        rl.train(10, 100);
        System.out.println("  after the loop: " + rl.getMetrics().summary());

        rl.close();
        agent.close();
        System.out.println("✓ RL facade smoke test passed");
    }
}
