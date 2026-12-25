package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.LogProbUtils;
import org.bytedeco.pytorch.llm.trl.config.DPOConfig;
import org.bytedeco.pytorch.llm.trl.trainer.DPOTrainer;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.tokenizers.Tokenizer;

/** 07 — DPO: exact log-prob parity anchor + Java TRL DPOTrainer online loss. */
public class Example07_DPO extends ExampleCommon {
    static final int SEQ = 96;
    static final double BETA = 0.1;

    /** Mirrors python common.prepare_pair: labels mask prompt and padding with -100. */
    static Tensor[] pair(Tokenizer tok, String prompt, String chosen, String rejected) {
        int[] p = tok.encodeFast(prompt, false).getIds();
        int[] c = tok.encodeFast(chosen, false).getIds();
        int[] r = tok.encodeFast(rejected, false).getIds();
        long eos = 151645L, pad = 151643L;
        long[] cInp = new long[SEQ], cLab = new long[SEQ], cMask = new long[SEQ];
        long[] rInp = new long[SEQ], rLab = new long[SEQ], rMask = new long[SEQ];
        Arrays.fill(cInp, pad); Arrays.fill(rInp, pad);
        Arrays.fill(cLab, -100); Arrays.fill(rLab, -100);
        for (int i = 0; i < p.length && i < SEQ; i++) {
            cInp[i] = p[i]; rInp[i] = p[i]; cMask[i] = 1; rMask[i] = 1;
        }
        int[] cAll = Arrays.copyOf(c, c.length + 1); cAll[c.length] = (int) eos;
        int[] rAll = Arrays.copyOf(r, r.length + 1); rAll[r.length] = (int) eos;
        for (int i = 0; i < cAll.length && p.length + i < SEQ; i++) {
            int j = p.length + i;
            cInp[j] = cAll[i]; cLab[j] = cAll[i]; cMask[j] = 1;
        }
        for (int i = 0; i < rAll.length && p.length + i < SEQ; i++) {
            int j = p.length + i;
            rInp[j] = rAll[i]; rLab[j] = rAll[i]; rMask[j] = 1;
        }
        return new Tensor[]{
            tensorLong(new long[]{1, SEQ}, cInp, CUDA),
            tensorLong(new long[]{1, SEQ}, cLab, CUDA),
            tensorLong(new long[]{1, SEQ}, cMask, CUDA),
            tensorLong(new long[]{1, SEQ}, rInp, CUDA),
            tensorLong(new long[]{1, SEQ}, rLab, CUDA),
            tensorLong(new long[]{1, SEQ}, rMask, CUDA)
        };
    }

    /** Exact mask-based sum of completion-token log-probs (matches python logprob_sum). */
    static double logp(org.bytedeco.pytorch.nn.Module m, Tensor inp, Tensor lab) {
        try (AutoGradMode ng = new AutoGradMode(false)) {
            Tensor logits = m.forward(inp).to(ScalarType.Float);
            Tensor shiftLogits = logits.get(":, :-1, :");
            Tensor shiftLabels = lab.get(":, 1:");
            Tensor mask = shiftLabels.ne(new Scalar(-100));
                Tensor safe = shiftLabels.clamp_min(new Scalar(0));
            Tensor lp = torch.log_softmax(shiftLogits, -1)
                    .gather(2, safe.unsqueeze(-1)).squeeze(-1);
            return lp.masked_select(mask).sum().item_double();
        }
    }

    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("07_dpo", QWEN3);
        Tokenizer tok = nativeTokenizer(QWEN3);
        AutoModelForCausalLM.Bundle bPol = loadCausal(QWEN3);
        AutoModelForCausalLM.Bundle bRef = loadCausal(QWEN3);
        org.bytedeco.pytorch.nn.Module policy = bPol.model();
        org.bytedeco.pytorch.nn.Module ref = bRef.model();

        String[] ex = PREFERENCE_PAIRS[0];
        Tensor[] p = pair(tok, ex[0], ex[1], ex[2]);
        double pc = logp(policy, p[0], p[1]);
        double pr = logp(policy, p[3], p[4]);
        double rc = logp(ref, p[0], p[1]);
        double rr = logp(ref, p[3], p[4]);
        res.put("policy_chosen_logp", round6(pc));
        res.put("policy_rejected_logp", round6(pr));
        res.put("ref_chosen_logp", round6(rc));
        res.put("ref_rejected_logp", round6(rr));
        double margin = BETA * ((pc - rc) - (pr - rr));
        res.put("implicit_reward_margin", round6(margin));
        // -logsigmoid(margin) = log(1 + exp(-margin)) (HF F.logsigmoid negation)
        res.put("dpo_loss_exact", round6(Math.log1p(Math.exp(-margin))));

        // LoRA on the policy to fit 8GB VRAM (matches Python peft_config)
        org.bytedeco.pytorch.llm.peft.LoraConfig lora = new org.bytedeco.pytorch.llm.peft.LoraConfig.Builder()
                .r(8).loraAlpha(16).loraDropout(0.0)
                .targetModules("q_proj", "v_proj", "k_proj", "o_proj").build();
        org.bytedeco.pytorch.llm.peft.PeftModel peft =
                org.bytedeco.pytorch.llm.peft.PeftModel.getPeftModel(policy, lora);
        List<Tensor> pList = new ArrayList<>();
        TensorVector all = policy.parameters();
        for (long i = 0; i < all.size(); i++) {
            Tensor t = all.get(i);
            if (t != null && !t.isNull() && t.defined() && t.requires_grad()) pList.add(t);
        }
        Optimizer opt = adamW(pList, 5e-6, 0.0);
        LlmForward fwd = (ids, mask) -> policy.forward(ids, mask);
        LlmForward refFwd = (ids, mask) -> ref.forward(ids, mask);
        DPOConfig cfg = new DPOConfig.Builder().beta(BETA).maxSteps(3)
                .learningRate(5e-6).loggingSteps(1).maxGradNorm(1.0).seed(42).build();
        DPOTrainer trainer = new DPOTrainer(policy, fwd, ref, refFwd, opt, cfg);
        trainer.train();

        List<Double> losses = new ArrayList<>();
        for (int s = 0; s < 2; s++) {
            String[] e = PREFERENCE_PAIRS[s];
            Tensor[] q = pair(tok, e[0], e[1], e[2]);
            Map<String, Tensor> batch = new LinkedHashMap<>();
            batch.put("chosen_input_ids", q[0]); batch.put("chosen_labels", q[1]); batch.put("chosen_attention_mask", q[2]);
            batch.put("rejected_input_ids", q[3]); batch.put("rejected_labels", q[4]); batch.put("rejected_attention_mask", q[5]);
            losses.add(round6(trainer.trainingStep(batch)));
        }
        res.put("trl_dpo_losses", losses);
        res.put("global_step", trainer.globalStep());
        res.finish(resultPath("07_dpo"));
        tok.close();
    }

    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }
}
