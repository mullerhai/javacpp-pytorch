/*
 * Decompiled with CFR 0.152.
 */
package org.bytedeco.pytorch.deploy.integrations;

import java.util.List;
import org.bytedeco.pytorch.deploy.integrations.Artifact;
import org.bytedeco.pytorch.deploy.integrations.CanonicalExperiment;
import org.bytedeco.pytorch.deploy.integrations.ExperimentParameter;
import org.bytedeco.pytorch.deploy.integrations.MetricPoint;
import org.bytedeco.pytorch.deploy.integrations.MlopsSink;
import org.bytedeco.pytorch.deploy.integrations.SinkConfig;

final class NoopMlopsSink
implements MlopsSink {
    NoopMlopsSink() {
    }

    @Override
    public void configure(SinkConfig config) {
    }

    @Override
    public String startExperiment(CanonicalExperiment exp) {
        return exp.id;
    }

    @Override
    public void updateExperiment(String experimentId, CanonicalExperiment update) {
    }

    @Override
    public void logMetrics(String experimentId, List<MetricPoint> points) {
    }

    @Override
    public void logParameters(String experimentId, List<ExperimentParameter> params) {
    }

    @Override
    public void logArtifact(String experimentId, Artifact artifact) {
    }

    @Override
    public void completeExperiment(String experimentId) {
    }

    @Override
    public void failExperiment(String experimentId, String reason) {
    }

    @Override
    public String platformName() {
        return "noop";
    }
}
