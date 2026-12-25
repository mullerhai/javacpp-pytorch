/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Base class for feature extractors.
 */
public abstract class BaseFeaturesExtractor extends org.bytedeco.pytorch.nn.Module {

    protected Space<?> observationSpace;
    protected int featuresDim;

    protected BaseFeaturesExtractor(Space<?> observationSpace) {
        this.observationSpace = observationSpace;
        // Default to 1 so a Linear layer is never allocated with
        // in_features = 0 (which LibTorch rejects with
        // "from is out of bounds for float").
        this.featuresDim = 1;
    }

    protected BaseFeaturesExtractor() {
        this.observationSpace = null;
        this.featuresDim = 1;
    }

    public int featuresDim() {
        return featuresDim;
    }

    public Space<?> getObservationSpace() {
        return observationSpace;
    }
}
