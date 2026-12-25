/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.gymnasium.adapters;

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.DoubleBox;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox;
import org.bytedeco.pytorch.rl.gymnasium.spaces.TensorDiscrete;

/**
 * Bridges a Gymnasium environment into the tensor-based world the
 * Stable-Baselines3 subtree works in.
 *
 * <p>This is the missing link that made the two vendored subtrees
 * incompatible with each other:</p>
 * <ul>
 *   <li>Gymnasium's {@code Env} is generic over the observation and action
 *       types, and the bundled environments use {@code float[]} observations
 *       and {@code Integer} actions.</li>
 *   <li>Stable-Baselines3 is hard-wired to {@link Tensor} observations and
 *       actions — {@code DummyVecEnv}, {@code RolloutBuffer} and
 *       {@code ActorCriticPolicy} all assume tensors.</li>
 * </ul>
 *
 * <p>Without an adapter, <b>no SB3 algorithm could be pointed at any of the
 * bundled Gymnasium environments</b> (CartPole, Pendulum, LunarLander, …),
 * which is the single most common entry point for an RL user.</p>
 *
 * <p>The adapter converts observations and actions at the boundary and
 * exposes the spaces as {@link TensorBox} / {@link TensorDiscrete} so the
 * policy can size its networks correctly.</p>
 *
 * @param <Obs> the observation type of the wrapped environment
 * @param <Act> the action type of the wrapped environment
 */
public class GymnasiumAdapter<Obs, Act> implements Env<Tensor, Tensor> {

    /** The wrapped Gymnasium environment. */
    private final Env<Obs, Act> env;

    /** Tensor view of the observation space. */
    private final Space<Tensor> tensorObsSpace;

    /** Tensor view of the action space. */
    private final Space<Tensor> tensorActSpace;

    /**
     * Wrap a Gymnasium environment.
     *
     * @param env the environment to adapt
     */
    @SuppressWarnings("unchecked")
    public GymnasiumAdapter(Env<Obs, Act> env) {
        this.env = env;
        this.tensorObsSpace = toTensorSpace(env.getObservationSpace());
        this.tensorActSpace = toTensorSpace(env.getActionSpace());
    }

    /**
     * Convert a Gymnasium space into its tensor equivalent.
     *
     * @param space the space to convert
     * @return the tensor-backed space
     */
    public static Space<Tensor> toTensorSpace(Space<?> space) {
        if (space == null) {
            return null;
        }
        if (space instanceof TensorBox || space instanceof TensorDiscrete) {
            return (Space<Tensor>) space;
        }
        if (space instanceof Box) {
            Box b = (Box) space;
            try {
                float[] lo = b.getLow();
                float[] hi = b.getHigh();
                return new TensorBox(lo, hi, b.getShape());
            } catch (Throwable t) {
                return new TensorBox(-1f, 1f, b.getShape());
            }
        }
        if (space instanceof DoubleBox) {
            // ★ The MuJoCo environments use float64 boxes (Python's
            //   `dtype=np.float64`).  Without this branch they fell through
            //   to the generic fallback below and the action bounds were
            //   lost — and worse, `toNativeAction` handed the raw Tensor
            //   back to the environment, which expects a `double[]`.
            DoubleBox b = (DoubleBox) space;
            try {
                double[] lo = b.getLow();
                double[] hi = b.getHigh();
                float[] lof = new float[lo.length];
                float[] hif = new float[hi.length];
                for (int i = 0; i < lo.length; i++) {
                    lof[i] = (float) lo[i];
                    hif[i] = (float) hi[i];
                }
                return new TensorBox(lof, hif, b.getShape());
            } catch (Throwable t) {
                return new TensorBox(-1f, 1f, b.getShape());
            }
        }
        if (space instanceof Discrete) {
            return new TensorDiscrete(((Discrete) space).getN(), ((Discrete) space).getStart());
        }
        // Fall back to a unit box with the same shape.
        return new TensorBox(-1f, 1f, space.getShape());
    }

    /** The wrapped environment. */
    public Env<Obs, Act> unwrap() {
        return env;
    }

    @Override
    public StepResult<Tensor> step(Tensor action) {
        Act nativeAction = toNativeAction(action);
        StepResult<Obs> r = env.step(nativeAction);
        return new StepResult<>(
                toTensor(r.observation()),
                r.reward(),
                r.terminated(),
                r.truncated(),
                r.info() == null ? new HashMap<>() : r.info());
    }

    @Override
    public ObsResult<Tensor> reset(int seed, Options options) {
        ObsResult<Obs> r = env.reset(seed, options);
        return new ObsResult<>(
                toTensor(r.observation()),
                r.info() == null ? new HashMap<>() : r.info());
    }

    @Override
    public Space<Tensor> getObservationSpace() {
        return tensorObsSpace;
    }

    @Override
    public Space<Tensor> getActionSpace() {
        return tensorActSpace;
    }

    @Override
    public void close() {
        env.close();
    }

    // ---- conversions ----

    /**
     * Convert a native observation into a tensor.
     *
     * <p>Handles the observation types the bundled Gymnasium environments use:
     * {@code float[]}, {@code int[]}, {@code double[]} and tensors.</p>
     */
    @SuppressWarnings("unchecked")
    public static Tensor toTensor(Object obs) {
        if (obs == null) {
            return torch.zeros(new long[]{1});
        }
        if (obs instanceof Tensor) {
            return (Tensor) obs;
        }
        if (obs instanceof float[]) {
            float[] f = (float[]) obs;
            return torch.tensor(f).reshape(new long[]{f.length});
        }
        if (obs instanceof double[]) {
            double[] d = (double[]) obs;
            float[] f = new float[d.length];
            for (int i = 0; i < d.length; i++) {
                f[i] = (float) d[i];
            }
            return torch.tensor(f).reshape(new long[]{f.length});
        }
        if (obs instanceof int[]) {
            int[] n = (int[]) obs;
            return torch.tensor(n).reshape(new long[]{n.length});
        }
        if (obs instanceof long[]) {
            long[] n = (long[]) obs;
            return torch.tensor(n).reshape(new long[]{n.length});
        }
        if (obs instanceof Object[]) {
            Object[] arr = (Object[]) obs;
            float[] f = new float[arr.length];
            for (int i = 0; i < arr.length; i++) {
                f[i] = arr[i] instanceof Number
                        ? ((Number) arr[i]).floatValue() : 0f;
            }
            return torch.tensor(f).reshape(new long[]{f.length});
        }
        return torch.zeros(new long[]{1});
    }

    /**
     * Convert a tensor action back into the native action type.
     *
     * <p>For a discrete space the action is a single scalar, so the value is
     * rounded to the nearest integer; for a box space the flat tensor is
     * returned as a float array.</p>
     */
    @SuppressWarnings("unchecked")
    public Act toNativeAction(Tensor action) {
        if (action == null) {
            return (Act) Integer.valueOf(0);
        }
        Space<?> space = env.getActionSpace();
        if (space instanceof Discrete) {
            // ★ Must use `toFloatArray`, not `toArray`: the action tensor is
            //   a Long tensor, and `toArray` reads raw memory as float32,
            //   which throws for integer dtypes and (silently) yields zeros.
            //   That turned action `1` into action `0` in every discrete
            //   environment — the exact reason PPO could not learn CartPole.
            float v = org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox.toFloatArray(
                    action.reshape(new long[]{-1}))[0];
            return (Act) Integer.valueOf(Math.round(v));
        }
        if (space instanceof Box) {
            int dim = (int) action.numel();
            float[] f = org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox.toFloatArray(
                    action.reshape(new long[]{-1}));
            return (Act) f;
        }
        if (space instanceof DoubleBox) {
            // ★ The MuJoCo environments take a `double[]` action (Python's
            //   float64 action space).  Returning the Tensor here made the
            //   environment fail with a ClassCastException.
            float[] f = org.bytedeco.pytorch.rl.gymnasium.spaces.TensorBox.toFloatArray(
                    action.reshape(new long[]{-1}));
            double[] d = new double[f.length];
            for (int i = 0; i < f.length; i++) {
                d[i] = f[i];
            }
            return (Act) d;
        }
        return (Act) action;
    }
}
