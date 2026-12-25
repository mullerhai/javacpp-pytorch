package org.bytedeco.pytorch.llm.rlhf;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.AdamW;
import org.bytedeco.pytorch.optim.options.AdamWOptions;
import java.util.*;

/** Mirror of TRL RewardTrainer: Bradley-Terry loss on chosen/rejected rewards. */
public final class RewardTrainer {

    public static final class Config {
        public double lr = 1e-5;
        public int batchSize = 2;
        public int evalBatchSize = 4;
        public int numEpochs = 1;
        public double lrSchedulerType = 1.0;
        public int warmupSteps = 0;
        public double weightDecay = 0.0;
        public boolean removeUnusedColumns = false;
        public double gradientAccumulationSteps = 1;
        public int maxSteps = -1;
        public double loggingSteps = 10;
        public double saveSteps = 100;
        public boolean usePeft = false;
    }

    private final Config cfg;
    private final SequenceClassificationHead seqHead;
    private final Module module;
    private final long padTokenId;
    private final AdamW optimizer;

    public RewardTrainer(Config cfg, SequenceClassificationHead model, long padTokenId) {
        this.cfg = cfg; this.seqHead = model; this.module = null; this.padTokenId = padTokenId;
        this.optimizer = new AdamW(model.parameters(), new AdamWOptions(cfg.lr));
    }
    public RewardTrainer(Config cfg, SequenceClassificationHead model) { this(cfg, model, 151643L); }

    public RewardTrainer(Config cfg, Module model) {
        this.cfg = cfg; this.module = model; this.seqHead = null; this.padTokenId = 151643L;
        this.optimizer = new AdamW(model.parameters(), new AdamWOptions(cfg.lr));
    }

    /** Bradley-Terry loss tensor from chosen/rejected id batches [B,T]. */
    public Tensor computeLossTensor(Tensor chosenIds, Tensor rejectedIds) {
        Tensor rc, rr;
        if (seqHead != null) {
            rc = seqHead.score(chosenIds, padTokenId);
            rr = seqHead.score(rejectedIds, padTokenId);
        } else {
            rc = module.forward(chosenIds).squeeze(-1L);
            rr = module.forward(rejectedIds).squeeze(-1L);
        }
        return torch.log_sigmoid(rc.to(torch.ScalarType.Float).sub(rr.to(torch.ScalarType.Float))).neg().mean();
    }

    public double computeLoss(Map<String, Tensor> batch) {
        Tensor j = batch.get("input_ids_j"); if (j==null) j=batch.get("input_ids_chosen");
        Tensor k = batch.get("input_ids_k"); if (k==null) k=batch.get("input_ids_rejected");
        if (j==null||k==null) return 0.0;
        Tensor loss = computeLossTensor(j,k);
        double v = loss.item().toDouble(); loss.close(); return v;
    }

    /** Train for {@code steps} on batches cycling through the rows; returns per-step losses. */
    public List<Double> trainSteps(Tensor chosenIds, Tensor rejectedIds, int steps, int batchSize) {
        List<Double> losses = new ArrayList<>();
        long n = chosenIds.size(0);
        for (int s=0; s<steps; s++) {
            long start = (long)s * batchSize % Math.max(1,n);
            long end = Math.min(n, start+batchSize);
            if (end<=start) { start=0; end=Math.min(n,batchSize); }
            Tensor c = chosenIds.slice(0, new LongOptional(start), new LongOptional(end), 1).contiguous();
            Tensor r = rejectedIds.slice(0, new LongOptional(start), new LongOptional(end), 1).contiguous();
            optimizer.zero_grad();
            Tensor loss = computeLossTensor(c,r);
            losses.add(loss.item().toDouble());
            loss.backward();
            optimizer.step();
        }
        return losses;
    }

    public double train(Tensor chosenIds, Tensor rejectedIds, int steps, int batchSize) {
        List<Double> l = trainSteps(chosenIds,rejectedIds,steps,batchSize);
        return l.isEmpty()?0.0:l.stream().mapToDouble(d->d).average().orElse(0.0);
    }

    public Map<String, Tensor> forwardStep(Tensor input) {
        Map<String,Tensor> out = new LinkedHashMap<>();
        if (seqHead!=null) out.put("logits", seqHead.forward(input, padTokenId));
        else out.put("logits", module.forward(input));
        return out;
    }

    public AdamW optimizer() { return optimizer; }
    public Config config() { return cfg; }
    public SequenceClassificationHead seqHead() { return seqHead; }
}
