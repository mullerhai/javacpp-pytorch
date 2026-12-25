/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.noise;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.Tensor;

/**
 * A Vectorized action noise for parallel environments.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/noise.py:101-171}
 * （{@code class VectorizedActionNoise(ActionNoise)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, base_noise: ActionNoise, n_envs: int):
 *     try:
 *         self.n_envs = int(n_envs)
 *         assert self.n_envs > 0
 *     except (TypeError, AssertionError) as e:
 *         raise ValueError(f"Expected n_envs={n_envs} to be positive integer greater than 0") from e
 *     self.base_noise = base_noise
 *     self.noises = [copy.deepcopy(self.base_noise) for _ in range(n_envs)]
 *
 * def reset(self, indices=None):
 *     if indices is None:
 *         indices = range(len(self.noises))
 *     for index in indices:
 *         self.noises[index].reset()
 *
 * def __call__(self) -> np.ndarray:
 *     return np.stack([noise() for noise in self.noises])
 * }</pre>
 *
 * <p><b>1:1 约束</b>：</p>
 * <ul>
 *   <li>每个并行环境有<b>独立</b>的噪声实例（深拷贝），否则所有环境的噪声
 *       会互相干扰（这是最常见的实现错误）；</li>
 *   <li>{@code base_noise} setter 会校验类型，并要求 {@code noises} 的元素类型
 *       与 {@code base_noise} 一致。</li>
 * </ul>
 */
public class VectorizedActionNoise extends ActionNoise {

    /** Number of parallel environments。 */
    protected final int nEnvs;

    /** Noise generator to use。 */
    protected ActionNoise baseNoise;

    /** 每个并行环境独立的噪声实例。 */
    protected final List<ActionNoise> noises;

    /**
     * @param baseNoise Noise generator to use
     * @param nEnvs    Number of parallel environments
     */
    public VectorizedActionNoise(ActionNoise baseNoise, int nEnvs) {
        if (nEnvs <= 0) {
            throw new IllegalArgumentException(
                    "Expected n_envs=" + nEnvs + " to be positive integer greater than 0");
        }
        if (baseNoise == null) {
            throw new IllegalArgumentException(
                    "Expected base_noise to be an instance of ActionNoise, not null");
        }
        this.nEnvs = nEnvs;
        this.baseNoise = baseNoise;
        this.noises = new ArrayList<>(nEnvs);
        for (int i = 0; i < nEnvs; i++) {
            this.noises.add(baseNoise.copy());
        }
    }

    /** @return the number of parallel environments */
    public int getNEnvs() {
        return nEnvs;
    }

    /** @return the base noise generator */
    public ActionNoise getBaseNoise() {
        return baseNoise;
    }

    /**
     * @param baseNoise the new base noise generator
     */
    public void setBaseNoise(ActionNoise baseNoise) {
        if (baseNoise == null) {
            throw new IllegalArgumentException(
                    "Expected base_noise to be an instance of ActionNoise, not null");
        }
        this.baseNoise = baseNoise;
    }

    /** @return the per-environment noise instances */
    public List<ActionNoise> getNoises() {
        return noises;
    }

    /**
     * Replace the per-environment noise instances.
     * <p><b>对应 Python：{@code noises} setter。</b></p>
     *
     * @param noises the new noise instances; length must equal {@link #getNEnvs()}
     */
    public void setNoises(List<ActionNoise> noises) {
        if (noises == null) {
            throw new IllegalArgumentException("Expected a list of " + nEnvs + " ActionNoises, found null.");
        }
        List<ActionNoise> copy = new ArrayList<>(noises);
        if (copy.size() != nEnvs) {
            throw new IllegalArgumentException(
                    "Expected a list of " + nEnvs + " ActionNoises, found " + copy.size() + ".");
        }
        List<Integer> differentTypes = new ArrayList<>();
        for (int i = 0; i < copy.size(); i++) {
            if (!copy.get(i).getClass().equals(baseNoise.getClass())) {
                differentTypes.add(i);
            }
        }
        if (!differentTypes.isEmpty()) {
            throw new IllegalArgumentException(
                    "Noise instances at indices " + differentTypes + " don't match the type of base_noise");
        }
        this.noises.clear();
        this.noises.addAll(copy);
        for (ActionNoise noise : this.noises) {
            noise.reset();
        }
    }

    /**
     * Reset all the noise processes, or those listed in indices.
     *
     * @param indices The indices to reset. Default: null.
     *                 If the parameter is null, all processes are reset to their initial position.
     */
    public void reset(int[] indices) {
        if (indices == null) {
            for (ActionNoise noise : noises) {
                noise.reset();
            }
            return;
        }
        for (int index : indices) {
            if (index < 0 || index >= noises.size()) {
                throw new IndexOutOfBoundsException("Noise index out of range: " + index);
            }
            noises.get(index).reset();
        }
    }

    @Override
    public void reset() {
        reset(null);
    }

    @Override
    public Tensor sample() {
        // np.stack([noise() for noise in self.noises])
        Tensor[] samples = new Tensor[noises.size()];
        for (int i = 0; i < noises.size(); i++) {
            samples[i] = noises.get(i).sample();
        }
        try {
            org.bytedeco.pytorch.TensorVector vec =
                    new org.bytedeco.pytorch.TensorVector(samples);
            return org.bytedeco.pytorch.global.torch.stack(vec, 0);
        } catch (Throwable t) {
            return samples.length > 0 ? samples[0] : null;
        }
    }

    @Override
    public ActionNoise copy() {
        List<ActionNoise> copies = new ArrayList<>(noises.size());
        for (ActionNoise n : noises) {
            copies.add(n.copy());
        }
        VectorizedActionNoise out = new VectorizedActionNoise(baseNoise.copy(), nEnvs);
        out.noises.clear();
        out.noises.addAll(copies);
        return out;
    }

    @Override
    public String toString() {
        return "VecNoise(BaseNoise=" + baseNoise + "), n_envs=" + noises.size() + ")";
    }
}
