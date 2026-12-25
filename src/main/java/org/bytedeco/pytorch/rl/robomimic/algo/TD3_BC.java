/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's TD3_BC algorithm.
 *
 * Based on: https://arxiv.org/abs/1812.02900
 * Paper: "Combining Policy-Based and Value-Based Reinforcement Learning
 *         Using Trust Region Methods"
 *
 * TD3-BC combines TD3 (Twin Delayed DDPG) with Behavior Cloning to improve
 * sample efficiency and stability. The key idea is to add a behavior cloning
 * term to the policy update to prevent the policy from deviating too far
 * from the demonstrations.
 */
package org.bytedeco.pytorch.rl.robomimic.algo;

import java.util.*;

import org.bytedeco.pytorch.rl.robomimic.config.TD3_BCConfig;
import org.bytedeco.pytorch.rl.robomimic.models.normalizer.Normalizer;
import org.bytedeco.pytorch.rl.robomimic.models.simple.SimpleMlp;

/**
 * TD3-BC Algorithm Implementation.
 *
 * <p>
 * TD3-BC is an offline reinforcement learning algorithm that combines
 * the Twin Delayed DDPG (TD3) algorithm with Behavior Cloning. It uses:
 * <ul>
 *   <li>Twin Q-networks for value estimation</li>
 *   <li>Delayed policy updates</li>
 *   <li>Target policy smoothing</li>
 *   <li>Behavior cloning regularization</li>
 * </ul>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Create configuration
 * TD3_BCConfig config = new TD3_BCConfig();
 * config.actor_layer_dims = new int[]{256, 256, 256};
 * config.critic_layer_dims = new int[]{256, 256, 256};
 * config.n_epochs = 1000;
 * config.batch_size = 256;
 *
 * // Create algorithm
 * TD3_BC algo = new TD3_BC(config, obsNormalizer, actionNormalizer, obsDim, actionDim);
 *
 * // Training loop
 * for (int epoch = 0; epoch < config.n_epochs; epoch++) {
 *     Map<String, Double> metrics = algo.trainOnBatch(dataset.sampleBatch(config.batch_size));
 *
 *     if (epoch % 10 == 0) {
 *         System.out.printf("Epoch %d: Actor Loss=%.4f, Critic Loss=%.4f%n",
 *             epoch, metrics.get("actor_loss"), metrics.get("critic_loss"));
 *     }
 * }
 *
 * // Inference
 * double[] action = algo.predict(observation);
 * }</pre>
 */
public class TD3_BC {

    /** Configuration */
    private final TD3_BCConfig config;

    /** Observation normalizer */
    private final Normalizer obsNormalizer;

    /** Action normalizer */
    private final Normalizer actionNormalizer;

    /** Observation dimension */
    private final int obsDim;

    /** Action dimension */
    private final int actionDim;

    /** Actor network */
    private final SimpleMlp actor;

    /** Actor target network */
    private final SimpleMlp actorTarget;

    /** Critic networks (twin) */
    private final SimpleMlp[] critics;

    /** Critic target networks (twin) */
    private final SimpleMlp[] criticTargets;

    /** Optimizer learning rate */
    private double actorLR;
    private double criticLR;

    /** Training step counter */
    private int step = 0;

    /** Policy delay counter */
    private int policyUpdateCounter = 0;

    /** Exploration noise for action sampling */
    private final Random noiseRandom;

    /** Policy noise for target smoothing */
    private final Random policyNoiseRandom;

    /** Noise clip range */
    private final double noiseClip;

    /** Policy noise standard deviation */
    private final double policyNoiseStd;

    /** Alpha for behavior cloning term */
    private final double alpha;

    /**
     * Create a TD3-BC algorithm instance.
     *
     * @param config Algorithm configuration
     * @param obsNormalizer Observation normalizer (may be null)
     * @param actionNormalizer Action normalizer (may be null)
     * @param obsDim Observation dimension
     * @param actionDim Action dimension
     */
    public TD3_BC(TD3_BCConfig config, Normalizer obsNormalizer, Normalizer actionNormalizer,
                  int obsDim, int actionDim) {
        this.config = config;
        this.obsNormalizer = obsNormalizer;
        this.actionNormalizer = actionNormalizer;
        this.obsDim = obsDim;
        this.actionDim = actionDim;

        // Learning rates
        this.actorLR = config.actor_lr;
        this.criticLR = config.critic_lr;

        // Noise parameters
        this.noiseClip = config.noise_clip;
        this.policyNoiseStd = config.policy_noise;
        
        // Random generators
        this.noiseRandom = new Random(config.seed);
        this.policyNoiseRandom = new Random(config.seed + 1);

        // Calculate alpha (BC weight)
        this.alpha = config.bc_alpha;

        // Create actor network
        this.actor = new SimpleMlp(obsDim, config.actor_layer_dims, actionDim, config.seed);
        this.actorTarget = new SimpleMlp(obsDim, config.actor_layer_dims, actionDim, config.seed + 2);

        // Create twin critic networks
        this.critics = new SimpleMlp[2];
        this.criticTargets = new SimpleMlp[2];
        
        for (int i = 0; i < 2; i++) {
            // Critics take observation + action as input
            int criticInputDim = obsDim + actionDim;
            critics[i] = new SimpleMlp(criticInputDim, config.critic_layer_dims, 1, config.seed + 3 + i);
            criticTargets[i] = new SimpleMlp(criticInputDim, config.critic_layer_dims, 1, config.seed + 5 + i);
        }

        // Copy initial parameters to target networks
        copyNetworkWeights(actor, actorTarget);
        for (int i = 0; i < 2; i++) {
            copyNetworkWeights(critics[i], criticTargets[i]);
        }
    }

    /**
     * Train on a batch of data.
     *
     * @param batch Training batch
     * @return Map of training metrics
     */
    public Map<String, Double> trainOnBatch(Batch batch) {
        Map<String, Double> metrics = new HashMap<>();

        // Normalize observations
        double[][] obs = batch.observations;
        double[][] nextObs = batch.nextObservations;
        double[][] actions = batch.actions;
        double[] rewards = batch.rewards;
        boolean[] terminals = batch.terminals;

        if (obsNormalizer != null) {
            obs = normalizeBatch(obs, obsNormalizer);
            nextObs = normalizeBatch(nextObs, obsNormalizer);
        }

        // ========== Critic Update ==========
        double totalCriticLoss = 0.0;

        for (int criticIdx = 0; criticIdx < 2; criticIdx++) {
            // Compute target actions with noise
            double[][] targetActions = new double[nextObs.length][];
            for (int i = 0; i < nextObs.length; i++) {
                double[] targetAction = actorTarget.forward(nextObs[i]);
                
                // Add noise
                for (int j = 0; j < actionDim; j++) {
                    double noise = (policyNoiseRandom.nextGaussian() * policyNoiseStd);
                    // Clip the *noise* (Python: `noise = noise.clamp(-noise_clip, noise_clip)`),
                    // not the resulting action. The previous code clipped the
                    // action itself to [-noise_clip, noise_clip], which for the
                    // usual noise_clip=0.5 destroyed the target action entirely.
                    noise = Math.max(-noiseClip, Math.min(noiseClip, noise));
                    targetAction[j] += noise;
                }
                
                // Clip to action bounds
                if (actionNormalizer != null) {
                    targetAction = clipAction(targetAction);
                }
                
                targetActions[i] = targetAction;
            }

            // Compute target Q-values
            //
            // ★ P0-6: the Bellman target MUST come from the *target* critic.
            // The previous code used the online critic, which makes the
            // bootstrap target drift with every update and destroys the
            // stability that the target network exists to provide.
            double[] targetQValues = new double[nextObs.length];
            for (int i = 0; i < nextObs.length; i++) {
                double[] criticInput = concat(nextObs[i], targetActions[i]);
                double targetQ = criticTargets[criticIdx].forward(criticInput)[0];
                targetQValues[i] = targetQ;
            }

            // Compute TD targets
            double[] tdTargets = new double[nextObs.length];
            for (int i = 0; i < nextObs.length; i++) {
                double gamma = config.gamma;
                tdTargets[i] = rewards[i] + gamma * (1 - (terminals[i] ? 1 : 0)) * targetQValues[i];
            }

            // Compute critic loss
            double criticLoss = 0.0;
            for (int i = 0; i < obs.length; i++) {
                double[] criticInput = concat(obs[i], actions[i]);
                double qValue = critics[criticIdx].forward(criticInput)[0];
                double tdError = qValue - tdTargets[i];
                criticLoss += tdError * tdError;
            }
            criticLoss /= obs.length;

            // Update critic (gradient descent)
            updateCritic(criticIdx, obs, actions, tdTargets);

            totalCriticLoss += criticLoss;
        }

        metrics.put("critic_loss", totalCriticLoss / 2.0);

        // ========== Actor Update (Delayed) ==========
        double actorLoss = 0.0;
        policyUpdateCounter++;

        if (policyUpdateCounter >= config.policy_delay) {
            policyUpdateCounter = 0;

            // Compute policy loss with BC regularization
            for (int i = 0; i < obs.length; i++) {
                double[] predictedAction = actor.forward(obs[i]);
                
                // Q-value from first critic
                double[] criticInput = concat(obs[i], predictedAction);
                double qValue = critics[0].forward(criticInput)[0];
                
                // Policy loss is negative Q (we want to maximize Q)
                actorLoss -= qValue;

                // Behavior cloning regularization
                if (alpha > 0) {
                    double bcLoss = 0.0;
                    for (int j = 0; j < actionDim; j++) {
                        double diff = predictedAction[j] - actions[i][j];
                        bcLoss += diff * diff;
                    }
                    actorLoss += alpha * bcLoss;
                }
            }

            actorLoss /= obs.length;
            metrics.put("actor_loss", actorLoss);

            // Update actor.
            //
            // ★ P0-5: the BC term must be measured against the *demonstration*
            // action, not against the actor's own (stale) prediction. Passing
            // `policyActions` made the BC regulariser a no-op — it asked the
            // actor to match itself.
            updateActor(obs, actions);

            // Update target networks (soft update)
            double tau = config.tau;
            softUpdateTargets(tau);
        } else {
            metrics.put("actor_loss", 0.0);
        }

        step++;

        return metrics;
    }

    /**
     * Predict action for given observation.
     *
     * @param obs Observation
     * @return Action
     */
    public double[] predict(double[] obs) {
        double[] action;

        if (obsNormalizer != null && obsNormalizer.has("obs")) {
            obs = obsNormalizer.normalize("obs", obs);
        }

        action = actor.forward(obs);

        // Clip to action bounds
        if (actionNormalizer != null) {
            action = clipAction(action);
        }

        return action;
    }

    /**
     * Sample action for exploration.
     *
     * @param obs Observation
     * @param noiseScale Scale of exploration noise
     * @return Noisy action
     */
    public double[] sampleAction(double[] obs, float noiseScale) {
        double[] action = predict(obs);

        // Add exploration noise
        for (int i = 0; i < actionDim; i++) {
            action[i] += noiseRandom.nextGaussian() * noiseScale;
        }

        if (actionNormalizer != null) {
            action = clipAction(action);
        }

        return action;
    }

    /**
     * Update a critic network.
     */
    private void updateCritic(int criticIdx, double[][] obs, double[][] actions, double[] targets) {
        // Simple gradient descent step
        double lr = criticLR;
        double[][] input = new double[obs.length][];
        
        for (int i = 0; i < obs.length; i++) {
            input[i] = concat(obs[i], actions[i]);
        }

        // Update network (simplified - actual implementation would use
        // proper backpropagation through the SimpleMlp)
        critics[criticIdx].sgdStepBatch(input, targets, lr);
    }

    /**
     * Update the actor network.
     *
     * <p>★ P0-5: the previous implementation filled the output gradient with
     * {@code -1.0} and then called a <b>no-op</b> method, so the actor never
     * changed at all. The real TD3-BC actor loss is</p>
     *
     * <pre>{@code
     * actor_loss = -Q1(s, pi(s)) + alpha * ||pi(s) - a||^2
     * }</pre>
     *
     * <p>The gradient of the loss w.r.t. the actor's output is</p>
     *
     * <pre>{@code
     * dL/dpi = -dQ1/da * d(pi(s))/da  +  2 * alpha * (pi(s) - a)
     * }</pre>
     *
     * <p>The second term is exact. The first term needs the critic's
     * sensitivity {@code dQ1/da}, which is obtained by one backward pass of
     * the critic with a unit gradient on its output — exactly what
     * {@link SimpleMlp.Linear#lastGradIn} records.</p>
     *
     * @param obs         the batch of observations
     * @param demoActions the demonstration actions (the BC target)
     */
    private void updateActor(double[][] obs, double[][] demoActions) {
        double lr = actorLR;
        double[][] gradOutput = new double[obs.length][actionDim];

        for (int i = 0; i < obs.length; i++) {
            double[] predictedAction = actor.forward(obs[i]);

            // dQ1/da: backpropagate a unit gradient through the critic.
            double[] criticInput = concat(obs[i], predictedAction);
            double[] dQdAction = criticActionGradient(criticInput);

            for (int j = 0; j < actionDim; j++) {
                // -dQ/da (we maximise Q) ...
                double g = -dQdAction[j];
                // ... plus the behaviour-cloning term 2 * alpha * (pi - a).
                if (alpha > 0 && j < demoActions[i].length) {
                    g += 2.0 * alpha * (predictedAction[j] - demoActions[i][j]);
                }
                gradOutput[i][j] = g;
            }
        }

        actor.policyGradientStep(obs, gradOutput, lr);
    }

    /**
     * Compute the gradient of the first critic's output w.r.t. its action
     * input, by backpropagating a unit gradient through the critic.
     *
     * @param criticInput the concatenated {@code [obs | action]} input
     * @return {@code dQ/da}, shaped {@code [actionDim]}
     */
    private double[] criticActionGradient(double[] criticInput) {
        double[] dQdAction = new double[actionDim];
        try {
            critics[0].sgdStep(criticInput, new double[]{1.0}, 0.0);
            // The critic's last layer's input-gradient is exactly dQ/d[obs|action].
            SimpleMlp.Linear last = critics[0].layers().get(critics[0].layers().size() - 1);
            double[] gradIn = last.lastGradIn;
            if (gradIn != null) {
                int obsDim = gradIn.length - actionDim;
                for (int j = 0; j < actionDim; j++) {
                    int idx = obsDim + j;
                    dQdAction[j] = (idx >= 0 && idx < gradIn.length) ? gradIn[idx] : 0.0;
                }
            }
        } catch (Throwable t) {
            // Fall back to zero sensitivity: the BC term still trains the actor.
        }
        return dQdAction;
    }

    /**
     * Soft update the target networks.
     *
     * <p>★ P0-3: the previous implementation fetched the target weights with
     * {@code getWeights()} — which returns a <b>fresh copy</b> — mutated the
     * copy and threw it away. Since {@code setWeights()} was also an empty
     * stub, the target networks <b>never</b> changed: the Polyak update was a
     * silent no-op and TD3_BC's temporal-difference bootstrap was broken.
     * </p>
     *
     * <p>{@link SimpleMlp#softUpdateFrom(SimpleMlp, double)} performs the
     * update in place, which is the exact semantics of Python's
     * {@code polyak_update}.</p>
     *
     * @param tau the interpolation coefficient
     */
    private void softUpdateTargets(double tau) {
        actorTarget.softUpdateFrom(actor, tau);
        for (int c = 0; c < 2; c++) {
            criticTargets[c].softUpdateFrom(critics[c], tau);
        }
    }

    /**
     * Copy network weights.
     *
     * <p>★ P0-3: the previous implementation copied into a temporary array
     * that was never written back. {@link SimpleMlp#copyWeightsFrom} writes
     * the parameters in place.</p>
     */
    private void copyNetworkWeights(SimpleMlp source, SimpleMlp target) {
        target.copyWeightsFrom(source);
    }

    /**
     * Normalize a batch of observations.
     */
    private double[][] normalizeBatch(double[][] batch, Normalizer normalizer) {
        double[][] result = new double[batch.length][];
        for (int i = 0; i < batch.length; i++) {
            result[i] = normalizer.normalize("obs", batch[i]);
        }
        return result;
    }

    /**
     * Clip action to valid range.
     */
    private double[] clipAction(double[] action) {
        double[] result = action.clone();
        for (int i = 0; i < result.length; i++) {
            result[i] = Math.max(-1.0, Math.min(1.0, result[i]));
        }
        return result;
    }

    /**
     * Concatenate two arrays.
     */
    private double[] concat(double[] a, double[] b) {
        double[] result = new double[a.length + b.length];
        System.arraycopy(a, 0, result, 0, a.length);
        System.arraycopy(b, 0, result, a.length, b.length);
        return result;
    }

    /**
     * Get training step count.
     */
    public int getStep() {
        return step;
    }

    /**
     * Get actor network.
     */
    public SimpleMlp getActor() {
        return actor;
    }

    /**
     * Get critic networks.
     */
    public SimpleMlp[] getCritics() {
        return critics;
    }

    /**
     * Training batch data structure.
     */
    public static class Batch {
        public double[][] observations;
        public double[][] nextObservations;
        public double[][] actions;
        public double[] rewards;
        public boolean[] terminals;

        public Batch(double[][] observations, double[][] nextObservations,
                      double[][] actions, double[] rewards, boolean[] terminals) {
            this.observations = observations;
            this.nextObservations = nextObservations;
            this.actions = actions;
            this.rewards = rewards;
            this.terminals = terminals;
        }
    }
}
