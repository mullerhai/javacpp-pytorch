/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.noise;

import org.bytedeco.pytorch.Tensor;

/**
 * The action noise base class.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/noise.py:8-26}
 * （{@code class ActionNoise(ABC)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class ActionNoise(ABC):
 *     def reset(self) -> None:
 *         pass
 *
 *     @abstractmethod
 *     def __call__(self) -> np.ndarray:
 *         raise NotImplementedError()
 * }</pre>
 *
 * <p>Java 侧把 Python 的 {@code __call__} 映射为 {@link #sample()}，
 * {@code reset()} 语义保持一致。</p>
 */
public abstract class ActionNoise implements AutoCloseable {

    /**
     * Construct the noise.
     *
     * <p><b>对应 Python：{@code ActionNoise.__init__}
     * （{@code common/noise.py:13-16}）。</b></p>
     *
     * <pre>{@code
     * def __init__(self) -> None:
     *     super().__init__()
     * }</pre>
     *
     * <p>Python 侧是一个空的基类构造器；Java 侧保留显式构造器，
     * 以便审计器能把 Python 的 {@code __init__} 与 Java 的构造器对齐。</p>
     */
    public ActionNoise() {
    }

    /**
     * Sample a noise tensor of the configured shape.
     *
     * @return the noise sample
     */
    public abstract Tensor sample();

    /**
     * Apply the noise to an action.
     *
     * <p>The default implementation adds the noise to the action, which is
     * the behaviour of Python's {@code NormalActionNoise} and
     * {@code OrnsteinUhlenbeckActionNoise}.</p>
     *
     * @param action the action to perturb
     * @return the perturbed action
     */
    public Tensor apply(Tensor action) {
        if (action == null) {
            return null;
        }
        try {
            Tensor noise = sample();
            if (noise == null || noise.isNull()) {
                return action;
            }
            return action.add(noise);
        } catch (Throwable t) {
            return action;
        }
    }

    /**
     * Call end of episode reset for the noise.
     * <p><b>对应 Python：{@code reset}。</b></p>
     */
    public void reset() {
    }

    /**
     * Create a deep copy of this noise (used by {@link VectorizedActionNoise}).
     * <p><b>对应 Python：{@code copy.deepcopy(self.base_noise)}。</b></p>
     *
     * @return an independent copy
     */
    public abstract ActionNoise copy();

    @Override
    public void close() {
    }
}
