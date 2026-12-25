package org.bytedeco.pytorch.llm.rlhf;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import static org.bytedeco.pytorch.global.torch.ScalarType;

/** Internal helpers for the PPO algorithm. */
public final class PPOCore {

    public Tensor policyLossTensor(Tensor logits, Tensor inputIds, Tensor oldLogProbs, Tensor advantages, PPOTrainer.Config cfg) {
        Tensor logProbs = computeTokenLogProbs(logits, inputIds);
        Tensor ratio = logProbs.sub(oldLogProbs).exp();
        double lo = 1.0 - cfg.cliprange, hi = 1.0 + cfg.cliprange;
        Tensor clipped = ratio.clamp(new ScalarOptional(new Scalar(lo)), new ScalarOptional(new Scalar(hi)));
        Tensor loss1 = ratio.mul(advantages);
        Tensor loss2 = clipped.mul(advantages);
        Tensor loss = torch.minimum(loss1, loss2).mean().neg();
        return loss;
    }

    public double policyLoss(Tensor logits, PPOTrainer.PPOBatch batch, PPOTrainer.Config cfg) {
        if (logits == null || batch.oldLogProbs == null || batch.advantages == null) return 0.0;
        Tensor loss = policyLossTensor(logits, batch.inputIds, batch.oldLogProbs, batch.advantages, cfg);
        double v = loss.item().toDouble(); loss.close();
        return v;
    }

    public Tensor valueLossTensor(Tensor values, Tensor returns, PPOTrainer.Config cfg) {
        Tensor diff = values.sub(returns);
        double lo = -cfg.cliprangeValue, hi = cfg.cliprangeValue;
        Tensor clipped = diff.clamp(new ScalarOptional(new Scalar(lo)), new ScalarOptional(new Scalar(hi)));
        Tensor loss = diff.mul(diff).mul(new Scalar(0.5));
        Tensor lossC = clipped.mul(clipped).mul(new Scalar(0.5));
        return torch.maximum(loss, lossC).mean();
    }

    public double valueLoss(Tensor values, PPOTrainer.PPOBatch batch, PPOTrainer.Config cfg) {
        if (values == null || batch.returns == null) return 0.0;
        Tensor loss = valueLossTensor(values, batch.returns, cfg);
        double v = loss.item().toDouble(); loss.close();
        return v;
    }

    /** Shifted token log-probs: logits[:, :-1] gathered at labels[:, 1:], returns [B, T-1] fp32. */
    public Tensor computeTokenLogProbs(Tensor logits, Tensor labels) {
        Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(logits.size(1) - 1), 1).contiguous();
        Tensor shiftLabels = labels.slice(1, new LongOptional(1), new LongOptional(labels.size(1)), 1).contiguous();
        Tensor logSoft = torch.log_softmax(shiftLogits.to(ScalarType.Float), -1L);
        Tensor idx = shiftLabels.to(ScalarType.Long).unsqueeze(-1L);
        Tensor gathered = torch.gather(logSoft, -1L, idx);
        return gathered.squeeze(-1L);
    }

    /** Full-sequence (unshifted) log-probs [B,T] for a sequence scored against itself. */
    public Tensor sequenceLogProbs(Tensor logits, Tensor labels) {
        Tensor logSoft = torch.log_softmax(logits.to(ScalarType.Float), -1L);
        Tensor idx = labels.to(ScalarType.Long).unsqueeze(-1L);
        return torch.gather(logSoft, -1L, idx).squeeze(-1L);
    }

    public static Tensor entropy(Tensor logits) {
        Tensor logP = torch.log_softmax(logits.to(ScalarType.Float), -1L);
        Tensor p = logP.exp();
        return p.mul(logP).sum(new long[]{-1L}).neg();
    }
}
