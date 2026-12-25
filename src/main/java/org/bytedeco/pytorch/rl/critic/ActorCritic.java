package org.bytedeco.pytorch.rl.critic;
import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.distribution.Distribution;
import org.bytedeco.pytorch.distribution.Normal;


import static org.bytedeco.pytorch.global.torch.*;

/**
 * Continuous-action Actor-Critic (Normal policy).
 *
 * <p>Previously mislabeled as {@code DISCRETE} while returning {@link Normal} —
 * that broke A2C/GRPO simplified constructors that branch on action space type.
 */
public class ActorCritic extends AbstractActorCritic {
    private final LinearImpl actor;
    private final LinearImpl critic;
    /**
     * Learnable log-standard-deviation.
     *
     * <p><b>Ownership (P0-9).</b> {@code register_parameter} takes the tensor
     * <em>by value</em>: the C++ {@code Module} keeps its own
     * {@code TensorImpl} for the parameter, while the Java handle kept here
     * refers to the <em>original</em> {@code TensorImpl}. Two handles, two
     * implementations, one shared storage — and when the Java handle is
     * released the module still refers to a parameter whose Java-side
     * lifetime has ended.</p>
     *
     * <p>The robust pattern is to keep a <b>copy of the handle</b> (the C++
     * copy constructor {@code new Tensor(p)}) so that the Java-side reference
     * and the module's reference point at the same implementation with
     * independent refcounts.</p>
     */
    private final Tensor logStd;

    public ActorCritic(long stateDim, long actionDim) {
        super(stateDim, actionDim, ActionSpaceType.CONTINUOUS);
        actor = register_module("actor", new LinearImpl(stateDim, actionDim));
        critic = register_module("critic", new LinearImpl(stateDim, 1));
        // Own storage, then register for Module.parameters() discovery only.
        Tensor logStdInit = zeros(new long[]{actionDim},
                new TensorOptions().dtype(new ScalarTypeOptional(kFloat())))
                .contiguous().clone();
        logStdInit.requires_grad_(true);
        // Keep a handle to the SAME TensorImpl the module registered.
        this.logStd = new Tensor(logStdInit);
        register_parameter("log_std", logStdInit, true);
        // The initializer's handle is no longer needed — the module owns the
        // parameter now, and this copy keeps the Java side alive.
        logStdInit.close();
    }

    @Override
    public Distribution getDistribution(Tensor state) {
        Tensor mu = tanh(actor.forward(state)); // mean in [-1, 1]
        Tensor std = exp(logStd);
        return new Normal(mu, std);
    }

    @Override
    public Tensor getValue(Tensor state) {
        return critic.forward(state);
    }

    @Override
    public void close() {
        // Modules/parameters owned by Module graph; no extra native handles to free.
    }
}