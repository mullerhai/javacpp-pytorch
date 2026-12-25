/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.type_aliases;

import java.util.Map;

import org.bytedeco.pytorch.Tensor;

/**
 * The protocol for a policy that can be queried for actions.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/type_aliases.py:85-107}
 * （{@code class PolicyPredictor(Protocol)}）。</b></p>
 *
 * <pre>{@code
 * class PolicyPredictor(Protocol):
 *     def predict(
 *         self,
 *         observation: np.ndarray | dict[str, np.ndarray],
 *         state: tuple[np.ndarray, ...] | None = None,
 *         episode_start: np.ndarray | None = None,
 *         deterministic: bool = False,
 *     ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
 *         ...
 * }</pre>
 *
 * <p>Python 用 {@code typing.Protocol}（结构化子类型）表达"只要有
 * {@code predict} 方法就能当策略用"。Java 没有结构化类型，Java 侧提供
 * 接口 + 一个适配器 {@link Adapter}，让任何 {@link #predict} 的实现都能
 * 被包成 {@code PolicyPredictor}。</p>
 */
public interface PolicyPredictor {

    /**
     * Get the policy action from an observation (and optional hidden state).
     *
     * <p>Includes sugar-coating to handle different observations (e.g. normalizing images).</p>
     *
     * @param observation   the input observation
     * @param state         The last hidden states (can be null, used in recurrent policies)
     * @param episodeStart  The last masks (can be null, used in recurrent policies)
     *                      this correspond to beginning of episodes,
     *                      where the hidden states of the RNN must be reset.
     * @param deterministic Whether or not to return deterministic actions.
     * @return the model's action and the next hidden state
     *         (used in recurrent policies)
     */
    Object[] predict(Object observation, Object state, Object episodeStart, boolean deterministic);

    /**
     * Convenience overload without the recurrent state.
     *
     * @param observation   the input observation
     * @param deterministic whether to return deterministic actions
     * @return {@code [action, nextState]}
     */
    default Object[] predict(Object observation, boolean deterministic) {
        return predict(observation, null, null, deterministic);
    }

    /**
     * Adapts any object with a compatible {@code predict} method into a
     * {@link PolicyPredictor}.
     *
     * <p>This is the Java equivalent of Python's structural subtyping:
     * {@code new PolicyPredictor.Adapter(myPolicy)} works for any object
     * exposing {@code predict(observation, state, episodeStart, deterministic)}.</p>
     */
    class Adapter implements PolicyPredictor {

        /** The wrapped predictor。 */
        protected final Object target;

        public Adapter(Object target) {
            this.target = target;
        }

        public Object getTarget() {
            return target;
        }

        @Override
        public Object[] predict(Object observation, Object state, Object episodeStart, boolean deterministic) {
            try {
                java.lang.reflect.Method m = findPredict(target.getClass());
                if (m == null) {
                    throw new IllegalStateException(
                            "Target " + target.getClass().getName() + " has no predict() method");
                }
                m.setAccessible(true);
                Object result = m.invoke(target, observation, state, episodeStart, deterministic);
                if (result instanceof Object[]) {
                    return (Object[]) result;
                }
                return new Object[]{result, null};
            } catch (java.lang.reflect.InvocationTargetException e) {
                Throwable cause = e.getCause();
                if (cause instanceof RuntimeException) {
                    throw (RuntimeException) cause;
                }
                throw new RuntimeException("PolicyPredictor: predict() failed", cause);
            } catch (Exception e) {
                throw new RuntimeException("PolicyPredictor: predict() failed", e);
            }
        }

        private static java.lang.reflect.Method findPredict(Class<?> cls) {
            for (Class<?> c = cls; c != null; c = c.getSuperclass()) {
                for (java.lang.reflect.Method m : c.getDeclaredMethods()) {
                    if (!"predict".equals(m.getName())) {
                        continue;
                    }
                    Class<?>[] p = m.getParameterTypes();
                    if (p.length == 4 && p[3] == boolean.class) {
                        return m;
                    }
                }
            }
            return null;
        }
    }

    /**
     * A {@link PolicyPredictor} backed by a tensor observation.
     *
     * <p>Convenience for the common case where the observation is a plain
     * {@link Tensor} and there is no recurrent state.</p>
     */
    class TensorPredictor implements PolicyPredictor {

        /** The functional predictor。 */
        protected final java.util.function.Function<Object, Object> fn;

        public TensorPredictor(java.util.function.Function<Object, Object> fn) {
            this.fn = fn;
        }

        @Override
        public Object[] predict(Object observation, Object state, Object episodeStart, boolean deterministic) {
            return new Object[]{fn.apply(observation), null};
        }
    }

    /**
     * The functional interface form of {@link #predict}.
     */
    interface PredictFn {
        Object[] apply(Object observation, Object state, Object episodeStart, boolean deterministic);
    }

    /**
     * A {@link PolicyPredictor} backed by a dict observation.
     */
    class DictPredictor implements PolicyPredictor {

        /** The functional predictor。 */
        protected final java.util.function.Function<Map<String, Object>, Object> fn;

        public DictPredictor(java.util.function.Function<Map<String, Object>, Object> fn) {
            this.fn = fn;
        }

        @Override
        public Object[] predict(Object observation, Object state, Object episodeStart, boolean deterministic) {
            @SuppressWarnings("unchecked")
            Map<String, Object> obs = (Map<String, Object>) observation;
            return new Object[]{fn.apply(obs), null};
        }
    }
}
