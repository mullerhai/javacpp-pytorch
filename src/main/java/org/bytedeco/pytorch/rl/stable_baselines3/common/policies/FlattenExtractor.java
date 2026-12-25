/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Flatten extractor for vector observations.
 *
 * <p>Mirrors Python SB3's {@code FlattenExtractor}, which wraps
 * {@code nn.Flatten(start_dim=1)}: only the dimensions <b>from the batch
 * dimension onwards</b> are flattened, so a batch of observations stays a
 * batch.</p>
 *
 * <p>The previous implementation used {@code reshape(-1)}, which collapses
 * the whole tensor — a {@code [batch, obsDim]} input became a single
 * {@code [batch * obsDim]} vector. The first linear layer then received a
 * {@code [1, batch * obsDim]} matrix instead of {@code [batch, obsDim]}, and
 * every forward pass failed with</p>
 *
 * <pre>
 *   RuntimeException: mm: mat1 and mat2 shapes cannot be multiplied
 *                   (1x32 and 1x64)
 * </pre>
 */
public class FlattenExtractor extends BaseFeaturesExtractor {

    public FlattenExtractor() {
        super();
    }

    public FlattenExtractor(Space<?> observationSpace) {
        super(observationSpace);
        this.featuresDim = computeFeaturesDim(observationSpace);
    }

    /**
     * Compute the flattened feature dimension from the observation space.
     *
     * <p>Mirrors Python SB3's {@code FlattenExtractor.__init__}:</p>
     * <pre>{@code
     * super().__init__(observation_space)
     * self.features_dim = int(np.prod(observation_space.shape))
     * }</pre>
     *
     * <p>The previous implementation left {@code featuresDim} at {@code 0},
     * so the first {@code Linear} layer was allocated with
     * {@code in_features = 0} and every forward pass failed inside
     * {@code kaiming_uniform_} with
     * {@code "from is out of bounds for float"}.</p>
     */
    private static int computeFeaturesDim(Space<?> observationSpace) {
        if (observationSpace == null) {
            return 1;
        }
        long[] shape = observationSpace.getShape();
        if (shape == null || shape.length == 0) {
            return 1;
        }
        int dim = 1;
        for (long d : shape) {
            dim *= (int) d;
        }
        return Math.max(1, dim);
    }

    /**
     * Flatten everything but the batch dimension.
     *
     * @param x the input tensor, shaped {@code [batch, ...]}
     * @return the flattened tensor, shaped {@code [batch, prod(...)]}
     */
    public Tensor forward(Tensor x) {
        try {
            if (x == null) {
                return null;
            }
            if (x.dim() <= 1) {
                // A single observation: flatten to [1, n].
                return x.reshape(new long[]{1, x.numel()});
            }
            // Keep dim 0 (the batch) and flatten the rest, exactly like
            // nn.Flatten(start_dim=1).
            long[] shape = x.sizes().vec().get();
            int trailing = 1;
            for (int i = 1; i < shape.length; i++) {
                trailing *= (int) shape[i];
            }
            return x.reshape(new long[]{shape[0], trailing});
        } catch (Throwable t) {
            return x;
        }
    }
}
