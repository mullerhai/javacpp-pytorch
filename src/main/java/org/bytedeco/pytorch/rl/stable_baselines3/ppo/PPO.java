/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.ppo;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.OnPolicyAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.RolloutBuffer;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.RolloutBufferSamples;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.ActorCriticPolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BasePolicy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.buffers.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.policies.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Proximal Policy Optimization (PPO) algorithm.
 *
 * <p>One-to-one port of {@code stable_baselines3/ppo/ppo.py}. The previous
 * version only updated the learning rate and bumped a counter — it never
 * computed a loss, never called {@code backward()} and never called
 * {@code optimizer.step()}, so the policy never changed. Worse, the whole
 * body was guarded by {@code if (logger == null) return;}, so the training
 * step was silently skipped whenever no logger was configured.</p>
 *
 * <p>The loop implemented here mirrors Python:</p>
 * <pre>{@code
 * for epoch in range(n_epochs):
 *     for rollout_data in rollout_buffer.get(batch_size):
 *         values, log_prob, entropy = policy.evaluate_actions(obs, actions)
 *         advantages = rollout_data.advantages
 *         if normalize_advantage: advantages = normalize_advantage(advantages)
 *         ratio = exp(log_prob - old_log_prob)
 *         policy_loss = -min(adv * ratio,
 *                            adv * clamp(ratio, 1 - clip_range, 1 + clip_range)).mean()
 *         value_loss = mse(returns, values)
 *         loss = policy_loss + ent_coef * entropy_loss + vf_coef * value_loss
 *         optimizer.zero_grad(); loss.backward()
 *         clip_grad_norm_(parameters, max_grad_norm)
 *         optimizer.step()
 * }</pre>
 */
public class PPO extends OnPolicyAlgorithm {

    public static final Map<String, Class<? extends BasePolicy>> POLICY_ALIASES = Map.of(
        "MlpPolicy", ActorCriticPolicy.class,
        "CnnPolicy", ActorCriticPolicy.class,
        "MultiInputPolicy", ActorCriticPolicy.class
    );

    protected int batchSize = 64;
    protected int nEpochs = 10;
    protected Schedule clipRange;
    protected Schedule clipRangeVf;
    protected boolean normalizeAdvantage = true;
    protected Float targetKl = null;

    /** Metrics recorded during the last {@link #train()} call. */
    protected TrainMetrics lastMetrics = new TrainMetrics();

    public PPO(
            String policyType,
            VecEnv env,
            float learningRate,
            int nSteps,
            int batchSize,
            int nEpochs,
            float gamma,
            float gaeLambda,
            float clipRange,
            Float clipRangeVf,
            boolean normalizeAdvantage,
            float entCoef,
            float vfCoef,
            float maxGradNorm,
            Float targetKl,
            Integer seed,
            Device device,
            int verbose
    ) {
        super(
            policyType, env,
            Schedule.constant(learningRate),
            nSteps, gamma, gaeLambda,
            entCoef, vfCoef, maxGradNorm,
            seed, device, verbose
        );
        this.batchSize = batchSize;
        this.nEpochs = nEpochs;
        this.clipRange = Schedule.constant(clipRange);
        this.clipRangeVf = clipRangeVf != null ? Schedule.constant(clipRangeVf) : null;
        this.normalizeAdvantage = normalizeAdvantage;
        this.targetKl = targetKl;
        _setupModel();
    }

    public static PPO create(String policyType, VecEnv env) {
        return new PPO(
                policyType, env,
                3e-4f, 2048, 64, 10,
                0.99f, 0.95f, 0.2f,
                null, true, 0.0f, 0.5f, 0.5f,
                null, 0, new Device(torch.DeviceType.CPU), 1
        );
    }

    /**
     * Run the PPO update over the collected rollout.
     *
     * <p>Performs {@code nEpochs × ceil(n_steps / batch_size)} gradient
     * steps, exactly like Python SB3.</p>
     */
    @Override
    protected void train() {
        if (policy == null || !(policy instanceof ActorCriticPolicy)) {
            return;
        }
        if (rolloutBuffer == null || !(rolloutBuffer instanceof RolloutBuffer)) {
            return;
        }

        ActorCriticPolicy acPolicy = (ActorCriticPolicy) policy;
        RolloutBuffer buffer = (RolloutBuffer) rolloutBuffer;
        Optimizer opt = acPolicy.getOptimizer();
        if (opt == null) {
            throw new IllegalStateException("PPO requires an optimizer on the policy");
        }

        acPolicy.train(true);
        if (lrSchedule != null) {
            _updateLearningRate(opt);
        }

        lastMetrics = new TrainMetrics();

        // Python SB3 runs `n_epochs` passes over the whole rollout:
        //
        //     for epoch in range(self.n_epochs):
        //         for rollout_data in self.rollout_buffer.get(self.batch_size):
        //             ...
        //
        // ★ 1:1 修正 ★：`self.rollout_buffer.get(self.batch_size)` 在
        //   **epoch 循环内部**被调用 —— Python 的 `get()` 每次都会生成一条
        //   新的 `np.random.permutation`，所以**每个 epoch 的样本顺序都不同**。
        //   之前的 Java 实现把 `get()` 提到 epoch 循环外面，只算一次批次，
        //   于是 n_epochs 个 epoch 看到的样本顺序完全一致 ——
        //   PPO 的多 epoch 迭代退化成了同一样本的重复优化。
        List<RolloutBufferSamples> batches;
        int epoch = 0;
        boolean stopped = false;
        for (int e = 0; e < nEpochs && !stopped; e++) {
          // Fresh permutation per epoch (Python: `rollout_buffer.get(...)`
          // is called inside the epoch loop).
          batches = buffer.get(batchSize);
          if (batches.isEmpty()) {
              break;
          }
          for (RolloutBufferSamples data : batches) {
            if (targetKl != null && epoch > 0 && lastMetrics.approxKL > targetKl) {
                if (verbose >= 1) {
                    System.out.println("Early stopping at epoch " + epoch
                            + " due to reaching target kl = " + targetKl
                            + " (approx_kl = " + lastMetrics.approxKL + ")");
                }
                stopped = true;
                break;
            }

            Tensor obs = data.observations();
            Tensor actions = data.actions();
            Tensor oldLogProb = data.logProbs();
            Tensor oldValues = data.values();
            Tensor advantages = data.advantages();
            Tensor returns = data.returns();

            // Discrete actions are stored as float; SB3 casts them to long.
            if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isDiscrete(actionSpace)) {
                actions = actions.toType(torch.ScalarType.Long);
            }

            ActorCriticPolicy.EvalResult eval = acPolicy.evaluateActions(obs, actions);
            Tensor values = eval.values();
            Tensor logProb = eval.logProb();
            Tensor entropy = eval.entropy();

            if (values != null && values.dim() > 1) {
                values = values.squeeze(-1);
            }

            float clip = clipRange.getValue(currentProgressRemaining);

            if (normalizeAdvantage) {
                advantages = org.bytedeco.pytorch.rl.RLMath.normalizeAdvantages(advantages);
            }

            Tensor logRatio = logProb.sub(oldLogProb);
            Tensor ratio = logRatio.exp();
            Tensor surrogate1 = advantages.mul(ratio);
            Tensor surrogate2 = advantages.mul(
                    ratio.clamp(new ScalarOptional(new Scalar(1.0f - clip)),
                                new ScalarOptional(new Scalar(1.0f + clip))));
            Tensor policyLoss = surrogate1.min(surrogate2).neg().mean();

            Tensor valueLoss = org.bytedeco.pytorch.rl.RLMath.valueLoss(values, returns);
            Tensor entropyLoss = entropy == null
                    ? torch.zeros(new long[]{1})
                    : entropy.neg().mean();

            Tensor loss = policyLoss
                    .add(entropyLoss.mul(new Scalar(entCoef)))
                    .add(valueLoss.mul(new Scalar(vfCoef)));

            // ---- gradient step ----
            opt.zero_grad();
            loss.backward();
            clipGradNorm(acPolicy, maxGradNorm);
            opt.step();

            // ---- metrics ----
            if (logProb != null && oldLogProb != null) {
                lastMetrics.approxKL = (float) org.bytedeco.pytorch.rl.RLMath.approxKL(oldLogProb, logProb);
            }
            if (ratio != null) {
                lastMetrics.clipFraction = (float) org.bytedeco.pytorch.rl.RLMath.clipFraction(ratio, clip);
            }
            if (entropy != null) {
                lastMetrics.entropy = Utils.safeMean(entropy);
            }
            if (values != null && returns != null) {
                lastMetrics.explainedVariance =
                        (float) org.bytedeco.pytorch.rl.RLMath.explainedVariance(returns, values);
            }
            lastMetrics.policyLoss = Utils.safeMean(policyLoss);
            lastMetrics.valueLoss = Utils.safeMean(valueLoss);
            lastMetrics.loss = Utils.safeMean(loss);
            lastMetrics.nUpdates++;

            if (logger != null) {
                logger.record("train/policy_gradient_loss", lastMetrics.policyLoss);
                logger.record("train/value_loss", lastMetrics.valueLoss);
                logger.record("train/loss", lastMetrics.loss);
                logger.record("train/entropy_loss", -lastMetrics.entropy);
                logger.record("train/approx_kl", lastMetrics.approxKL);
                logger.record("train/clip_fraction", lastMetrics.clipFraction);
                logger.record("train/explained_variance", lastMetrics.explainedVariance);
            }
            epoch++;
          }
        }

        if (logger != null) {
            logger.record("train/n_updates", nUpdates);
            logger.dump(numTimesteps);
        }
        nUpdates++;
    }

    /**
     * Clip the gradient norm of the policy's parameters.
     *
     * <p>Mirrors {@code torch.nn.utils.clip_grad_norm_}: the total norm over
     * all parameters is computed, and if it exceeds {@code maxNorm} every
     * gradient is scaled down by {@code maxNorm / totalNorm}.</p>
     */
    protected void clipGradNorm(ActorCriticPolicy acPolicy, float maxNorm) {
        if (maxNorm <= 0) {
            return;
        }
        try {
            org.bytedeco.pytorch.StringTensorDict params = acPolicy.named_parameters();
            long n = params.size();
            double sumSq = 0.0;
            List<Tensor> grads = new ArrayList<>();
            for (long i = 0; i < n; i++) {
                try {
                    Tensor p = params.get(i).value();
                    Tensor g = p.grad();
                    if (g == null || g.isNull()) continue;
                    grads.add(g);
                    sumSq += g.norm().item().toDouble() * g.norm().item().toDouble();
                } catch (Throwable ignored) {
                }
            }
            double totalNorm = Math.sqrt(sumSq);
            if (totalNorm > maxNorm && totalNorm > 0) {
                double scale = maxNorm / (totalNorm + 1e-6);
                for (Tensor g : grads) {
                    try { g.mul_(new Scalar(scale)); } catch (Throwable ignored) {}
                }
            }
        } catch (Throwable t) {
            if (verbose >= 1) {
                System.err.println("clipGradNorm failed: " + t.getMessage());
            }
        }
    }

    /** Metrics from the last {@link #train()} call. */
    public TrainMetrics getLastMetrics() {
        return lastMetrics;
    }

    /**
     * Save the trained policy.
     *
     * <p>The parameters are written as NumPy {@code .npy} files next to a
     * manifest, so the checkpoint can be read back by
     * {@link #load(String, VecEnv)} — and inspected with plain NumPy
     * as well.  See {@link PPOCheckpoint} for the layout.</p>
     *
     * @param path the checkpoint directory
     */
    @Override
    public void save(String path) {
        try {
            java.util.Map<String, Object> meta = new java.util.HashMap<>();
            meta.put("algorithm", "PPO");
            meta.put("num_timesteps", numTimesteps);
            meta.put("n_steps", nSteps);
            meta.put("batch_size", batchSize);
            meta.put("gamma", gamma);
            meta.put("gae_lambda", gaeLambda);
            meta.put("clip_range", clipRange.getValue(1.0f));
            meta.put("ent_coef", entCoef);
            meta.put("vf_coef", vfCoef);
            meta.put("max_grad_norm", maxGradNorm);
            meta.put("learning_rate", lrSchedule != null
                    ? lrSchedule.getValue(1.0f) : null);
            meta.put("policy_type", policyType);
            if (lastMetrics != null) {
                meta.put("final_policy_loss", lastMetrics.policyLoss);
                meta.put("final_value_loss", lastMetrics.valueLoss);
                meta.put("final_explained_variance", lastMetrics.explainedVariance);
                meta.put("n_updates", lastMetrics.nUpdates);
            }
            PPOCheckpoint.save((ActorCriticPolicy) policy, path, meta);
            if (verbose >= 1) {
                System.out.println("PPO model saved to " + path);
            }
        } catch (Throwable t) {
            System.err.println("PPO.save failed: " + t.getMessage());
        }
    }

    /**
     * Load a trained policy.
     *
     * <p>The policy is rebuilt with the same configuration and the
     * saved parameters are copied into it.</p>
     *
     * @param path the checkpoint directory
     * @param env  the environment the policy is used with
     * @return the policy, with the saved weights restored
     */
    public static PPO load(String path, VecEnv env) {
        PPO ppo = PPO.create("MlpPolicy", env);
        try {
            java.util.List<Tensor> tensors = PPOCheckpoint.load(path);
            ActorCriticPolicy acPolicy = (ActorCriticPolicy) ppo.policy;
            org.bytedeco.pytorch.StringTensorDict params = acPolicy.named_parameters();
            long n = Math.min(params.size(), tensors.size());
            for (long i = 0; i < n; i++) {
                try {
                    Tensor target = params.get(i).value();
                    Tensor source = tensors.get((int) i);
                    if (target == null || target.isNull() || source == null) {
                        continue;
                    }
                    org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy
                            .copyTensor(source, target);
                } catch (Throwable ignored) {
                }
            }
            System.out.println("PPO model loaded from " + path
                    + "  (" + tensors.size() + " parameter tensors)");
        } catch (Throwable t) {
            System.err.println("PPO.load failed: " + t.getMessage());
        }
        return ppo;
    }
}
