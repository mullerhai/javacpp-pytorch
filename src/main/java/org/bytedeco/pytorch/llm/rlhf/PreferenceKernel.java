/*
 * Decompiled with CFR 0.152.
 */
package org.bytedeco.pytorch.llm.rlhf;

import java.util.Map;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.trl.LogProbUtils;
import org.bytedeco.pytorch.nn.Module;

public final class PreferenceKernel {
    private PreferenceKernel() {
    }

    public static LogProbPack logProbs(Tensor logits, Tensor labels, Tensor mask, boolean lengthNorm) {
        Tensor seq = LogProbUtils.sequenceLogProbs(logits, labels, mask);
        Tensor mean = lengthNorm ? LogProbUtils.sequenceMeanLogProbs(logits, labels, mask) : null;
        return new LogProbPack(seq, mean, logits, PreferenceKernel.perTokenLogProbs(logits, labels, mask));
    }

    public static Tensor perTokenLogProbs(Tensor logits, Tensor labels, Tensor mask) {
        long t = logits.size(1L);
        Tensor shiftLogits = logits.slice(1L, new LongOptional(0L), new LongOptional(t - 1L), 1L);
        Tensor shiftLabels = labels.slice(1L, new LongOptional(1L), new LongOptional(labels.size(1L)), 1L);
        Tensor logProbs = torch.log_softmax(shiftLogits, -1L);
        Tensor idx = shiftLabels.unsqueeze(-1L);
        Tensor tokenLogp = torch.gather(logProbs, 2L, idx).squeeze(-1L);
        if (mask != null && mask.defined()) {
            Tensor shiftMask = mask.slice(1L, new LongOptional(1L), new LongOptional(mask.size(1L)), 1L);
            tokenLogp = tokenLogp.mul(shiftMask);
        }
        return tokenLogp;
    }

    public static Tensor referenceLogits(Module reference, Tensor inputIds, Tensor attentionMask) {
        try (NoGradGuard guard = new NoGradGuard();){
            Tensor out = reference.forward(inputIds);
            if (out != null && out.defined()) {
                Tensor tensor = out.detach();
                return tensor;
            }
            Tensor tensor = out;
            return tensor;
        }
    }

    public static Tensor[] referenceLogps(Module reference, Tensor chosenIds, Tensor chosenMask, Tensor rejectedIds, Tensor rejectedMask, Tensor chosenLabels, Tensor rejectedLabels, boolean lengthNorm) {
        if (reference == null) {
            return null;
        }
        try (NoGradGuard guard = new NoGradGuard();){
            Tensor cLogits = reference.forward(chosenIds);
            Tensor rLogits = reference.forward(rejectedIds);
            Tensor cLp = lengthNorm ? LogProbUtils.sequenceMeanLogProbs(cLogits, chosenLabels, chosenMask) : LogProbUtils.sequenceLogProbs(cLogits, chosenLabels, chosenMask);
            Tensor rLp = lengthNorm ? LogProbUtils.sequenceMeanLogProbs(rLogits, rejectedLabels, rejectedMask) : LogProbUtils.sequenceLogProbs(rLogits, rejectedLabels, rejectedMask);
            Tensor[] tensorArray = new Tensor[]{cLp.detach(), rLp.detach()};
            return tensorArray;
        }
    }

    public static Tensor logratio(Tensor chosen, Tensor rejected, double margin) {
        Tensor d = chosen.sub(rejected);
        if (margin != 0.0) {
            d = d.sub(new Scalar(margin));
        }
        return d;
    }

    public static Tensor whiten(Tensor t, int dim) {
        if (t == null || !t.defined()) {
            return t;
        }
        Tensor mean = t.mean(dim);
        Tensor centered = t.sub(mean.unsqueeze(dim));
        Tensor var = centered.mul(centered).mean(dim);
        Tensor std = var.sqrt().clamp_min(new Scalar(1.0E-8));
        return centered.div(std.unsqueeze(dim));
    }

    public static double scalar(Tensor t) {
        if (t == null || t.isNull() || !t.defined() || t.numel() == 0L) {
            return Double.NaN;
        }
        try {
            return t.reshape(-1L).narrow(0L, 0L, 1L).item_double();
        }
        catch (Throwable ignored) {
            return Double.NaN;
        }
    }

    public static void closeQuietly(Tensor t) {
        if (t == null || t.isNull()) {
            return;
        }
        try {
            t.close();
        }
        catch (Throwable throwable) {
            // empty catch block
        }
    }

    public static void closeQuietly(TensorVector v) {
        if (v == null || v.isNull()) {
            return;
        }
        try {
            v.close();
        }
        catch (Throwable throwable) {
            // empty catch block
        }
    }

    public static Tensor require(Map<String, Tensor> batch, String key) {
        Tensor t = batch.get(key);
        if (t == null || t.isNull() || !t.defined()) {
            throw new IllegalArgumentException("batch is missing required tensor '" + key + "'");
        }
        return t;
    }

    public static Tensor optional(Map<String, Tensor> batch, String key) {
        Tensor t = batch.get(key);
        if (t == null || t.isNull() || !t.defined()) {
            return null;
        }
        return t;
    }

    public static final class LogProbPack {
        public final Tensor sequenceLogps;
        public final Tensor meanLogps;
        public final Tensor logits;
        public final Tensor tokenLogps;

        LogProbPack(Tensor sequenceLogps, Tensor meanLogps, Tensor logits, Tensor tokenLogps) {
            this.sequenceLogps = sequenceLogps;
            this.meanLogps = meanLogps;
            this.logits = logits;
            this.tokenLogps = tokenLogps;
        }

        public void close() {
            PreferenceKernel.closeQuietly(this.sequenceLogps);
            PreferenceKernel.closeQuietly(this.meanLogps);
            PreferenceKernel.closeQuietly(this.logits);
            PreferenceKernel.closeQuietly(this.tokenLogps);
        }
    }

    @FunctionalInterface
    public static interface Forward {
        public Tensor logits(Tensor var1, Tensor var2);
    }
}
