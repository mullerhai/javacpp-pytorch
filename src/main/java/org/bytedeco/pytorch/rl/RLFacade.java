/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.adapters.GymnasiumAdapter;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.DummyVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.SubprocVecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

/**
 * Bridges the {@code gymnasium} subtree and the {@code stable_baselines3}
 * subtree.
 *
 * <h2>★ Why this exists ★ (P2)</h2>
 *
 * <p>The two subtrees were completely disconnected:</p>
 *
 * <ul>
 *   <li>{@code gymnasium} environments are generic over the element type —
 *       {@code Env<float[], Integer>} with {@code Box extends Space<float[]>}
 *       and {@code Discrete extends Space<Integer>};</li>
 *   <li>{@code stable_baselines3} is hard-wired to tensors — its buffers
 *       allocate {@code Tensor} storage, its policies index tensors
 *       directly, and its {@code VecEnv} implementations declare
 *       {@code Env<Tensor, Tensor>}.</li>
 * </ul>
 *
 * <p>Java's generics forbid the obvious fix: {@code TensorBox} cannot extend
 * {@code Box}, because {@code Space<Tensor>} does not inherit
 * {@code Space<float[]>}. Every {@code instanceof Box} check in the SB3
 * subtree therefore silently failed for tensor-backed spaces.</p>
 *
 * <p>This class is the single place where the two worlds meet:</p>
 *
 * <pre>{@code
 * // One native Gymnasium environment, driven by SB3's PPO:
 * VecEnv env = RLFacade.vecEnv(() -> new CartPoleEnv(500));
 * PPO ppo = new PPO("MlpPolicy", env, ...);
 *
 * // N native Gymnasium environments, vectorized:
 * VecEnv env = RLFacade.vecEnv(8, () -> new CartPoleEnv(500));
 *
 * // N native Gymnasium environments in separate processes:
 * VecEnv env = RLFacade.subprocVecEnv(4, () -> new CartPoleEnv(500));
 * }</pre>
 *
 * @see org.bytedeco.pytorch.rl.gymnasium.adapters.GymnasiumAdapter
 * @see org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces
 */
public final class RLFacade {

    private RLFacade() {
    }

    /**
     * Wrap a single native Gymnasium environment into a {@link VecEnv}.
     *
     * @param envFactory a factory producing a fresh environment
     * @param <Obs>      the observation element type
     * @param <Act>      the action element type
     * @return the vectorized environment
     */
    public static <Obs, Act> VecEnv vecEnv(Supplier<Env<Obs, Act>> envFactory) {
        if (envFactory == null) {
            throw new IllegalArgumentException("envFactory must not be null");
        }
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>> adapted =
                (Supplier<Env<Tensor, Tensor>>) (Supplier<?>) () -> new GymnasiumAdapter<>(envFactory.get());
        return new DummyVecEnv(new Supplier[]{adapted});
    }

    /**
     * Wrap {@code nEnvs} native Gymnasium environments into a {@link VecEnv}.
     *
     * <p>Mirrors Python SB3's {@code make_vec_env(lambda env: CartPoleEnv(),
     * n_envs=8)}.</p>
     *
     * @param nEnvs      the number of parallel environments
     * @param envFactory a factory producing a fresh environment per call
     * @param <Obs>      the observation element type
     * @param <Act>      the action element type
     * @return the vectorized environment
     */
    public static <Obs, Act> VecEnv vecEnv(int nEnvs, Supplier<Env<Obs, Act>> envFactory) {
        if (envFactory == null) {
            throw new IllegalArgumentException("envFactory must not be null");
        }
        int n = Math.max(1, nEnvs);
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>> adapted =
                (Supplier<Env<Tensor, Tensor>>) (Supplier<?>) () -> new GymnasiumAdapter<>(envFactory.get());
        Supplier<Env<Tensor, Tensor>>[] factories = new Supplier[n];
        for (int i = 0; i < n; i++) factories[i] = adapted;
        return new DummyVecEnv(factories);
    }

    /**
     * Wrap {@code nEnvs} native Gymnasium environments running in separate
     * processes.
     *
     * <p>Mirrors Python SB3's {@code SubprocVecEnv}: each environment lives
     * in its own process, so a slow environment cannot block the others.</p>
     *
     * @param nEnvs      the number of parallel environments
     * @param envFactory a factory producing a fresh environment per call
     * @param <Obs>      the observation element type
     * @param <Act>      the action element type
     * @return the vectorized environment
     */
    public static <Obs, Act> VecEnv subprocVecEnv(int nEnvs, Supplier<Env<Obs, Act>> envFactory) {
        if (envFactory == null) {
            throw new IllegalArgumentException("envFactory must not be null");
        }
        int n = Math.max(1, nEnvs);
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>> adapted =
                (Supplier<Env<Tensor, Tensor>>) (Supplier<?>) () -> new GymnasiumAdapter<>(envFactory.get());
        Supplier<Env<Tensor, Tensor>>[] factories = new Supplier[n];
        for (int i = 0; i < n; i++) factories[i] = adapted;
        return new SubprocVecEnv(java.util.Arrays.asList(factories));
    }

    /**
     * Wrap a list of already-constructed environments into a {@link VecEnv}.
     *
     * @param envs the environments
     * @return the vectorized environment
     */
    public static VecEnv vecEnv(List<? extends Env<?, ?>> envs) {
        if (envs == null || envs.isEmpty()) {
            throw new IllegalArgumentException("envs must not be empty");
        }
        @SuppressWarnings("unchecked")
        Supplier<Env<Tensor, Tensor>>[] factories = new Supplier[envs.size()];
        for (int i = 0; i < envs.size(); i++) {
            final Env<?, ?> env = envs.get(i);
            @SuppressWarnings("unchecked")
            Supplier<Env<Tensor, Tensor>> s =
                    (Supplier<Env<Tensor, Tensor>>) (Supplier<?>) () -> new GymnasiumAdapter<>(env);
            factories[i] = s;
        }
        return new DummyVecEnv(factories);
    }

    /**
     * The number of environments a {@link VecEnv} runs.
     *
     * @param env the vectorized environment
     * @return the environment count (0 when {@code env} is null)
     */
    public static int numEnvs(VecEnv env) {
        return env == null ? 0 : env.getNumEnvs();
    }

    /**
     * Stack per-environment observations into a single {@code [N, ...]} tensor.
     *
     * @param env the vectorized environment
     * @return the stacked observations
     */
    public static Tensor stackObservations(VecEnv env) {
        if (env == null) return null;
        Tensor[] obs = env.reset();
        if (obs == null || obs.length == 0) return null;
        List<Tensor> list = new ArrayList<>();
        for (Tensor t : obs) list.add(t);
        return org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnvUtil.stackObs(list);
    }
}
