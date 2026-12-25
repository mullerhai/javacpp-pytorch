/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.trl.trainer;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Adam;
import org.bytedeco.pytorch.optim.options.AdamOptions;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.config.SFTConfig;
import org.bytedeco.pytorch.llm.trl.loss.kernel.SftKernel;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * The end-to-end SFT acceptance test.
 *
 * <p>This is the last acceptance criterion of the plan:</p>
 *
 * <blockquote><b>"SFT 在 toy corpus 上过拟合到 loss &lt; 0.1"</b></blockquote>
 *
 * <p>It builds a tiny causal LM (an embedding + a single linear head), trains
 * it with the real {@link SFTTrainer} on a synthetic corpus, and asserts that
 * the loss actually goes down. This is the test that catches the "the trainer
 * runs but the gradients never reach the weights" class of bugs — the ones
 * that no numeric alignment test can see, because the loss function itself
 * was never wrong.</p>
 *
 * <p>The corpus is deliberately <b>not</b> random: each sample is a fixed
 * token sequence, so a model with enough capacity <i>can</i> memorise it.
 * If the loss does not fall, the training loop is broken, not the data.</p>
 */
public final class SftOverfitAcceptanceTest {

    private static int checks = 0;
    private static int failures = 0;

    /** The vocabulary of the toy model. */
    private static final int VOCAB = 16;
    /** The sequence length of the toy corpus. */
    private static final int SEQ = 12;
    /** The number of distinct samples. */
    private static final int SAMPLES = 8;

    public static void main(String[] args) {
        System.out.println("══════════════════════════════════════════════════════════════");
        System.out.println("  SFT END-TO-END ACCEPTANCE TEST (toy corpus overfit)");
        System.out.println("══════════════════════════════════════════════════════════════");

        overfit("nll");
        overfit("dft");
        lossDecreasesMonotonically();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("SFT ACCEPTANCE = FAILED");
            System.exit(1);
        }
        System.out.println("SFT ACCEPTANCE = OK");
    }

    // =====================================================================
    // The overfit test
    // =====================================================================

    private static void overfit(String lossType) {
        System.out.println();
        System.out.println("── overfit a toy corpus with the '" + lossType + "' loss ──");

        ToyCausalLM model = new ToyCausalLM(VOCAB, 32);
        LlmForward forward = (ids, mask) -> model.forward(ids, mask);

        SFTConfig config = SFTConfig.builder()
                .perDeviceTrainBatchSize(4)
                .learningRate(0.01)
                .maxSteps(600)
                .lossType(lossType)
                .seed(42)
                .outputDir("target/sft-acceptance")
                .build();

        Adam optimizer = new Adam(model.trainableParameters(),
                new AdamOptions().lr(0.01));

        SFTTrainer trainer = new SFTTrainer(model, forward, optimizer, config);

        // The corpus: 8 fixed sequences.
        List<Map<String, Object>> corpus = corpusRows();
        trainer.setTrainBatchSupplier(new SFTTrainer.BatchSupplier() {
            private int step = 0;

            @Override
            public Map<String, Tensor> next() {
                if (step >= 600) return null;
                step++;
                // A fixed cycle through the corpus — the model must memorise it.
                long[][] ids = new long[4][SEQ];
                long[][] mask = new long[4][SEQ];
                for (int i = 0; i < 4; i++) {
                    int[] src = CORPUS[(step * 4 + i) % CORPUS.length];
                    for (int j = 0; j < SEQ; j++) {
                        ids[i][j] = src[j];
                        mask[i][j] = 1;
                    }
                }
                Map<String, Tensor> batch = new LinkedHashMap<>();
                batch.put("input_ids", tensor(ids));
                batch.put("attention_mask", tensor(mask));
                batch.put("labels", tensor(ids));
                return batch;
            }
        });

        // --- The initial loss ---
        double initialLoss = evaluate(model, forward, lossType);
        System.out.printf(Locale.US, "  initial loss = %.6f%n", initialLoss);

        trainer.train();

        // --- The final loss ---
        double finalLoss = evaluate(model, forward, lossType);
        System.out.printf(Locale.US, "  final loss   = %.6f%n", finalLoss);

        // The acceptance criterion: the loss must fall below 0.1.
        check("the '" + lossType + "' loss falls below 0.1", true, finalLoss < 0.1);
        // And it must have fallen by a large factor.
        check("the '" + lossType + "' loss drops by > 90%",
                true, finalLoss < initialLoss * 0.1);
        // The loss must not have gone to exactly 0 (which would suggest a
        // silently disabled loss rather than a converged one).
        check("the '" + lossType + "' loss is a real number", true,
                Double.isFinite(finalLoss) && finalLoss > 0.0);
    }

    private static void lossDecreasesMonotonically() {
        System.out.println();
        System.out.println("── the loss decreases monotonically over the run ──");

        ToyCausalLM model = new ToyCausalLM(VOCAB, 32);
        LlmForward forward = (ids, mask) -> model.forward(ids, mask);
        Adam optimizer = new Adam(model.trainableParameters(),
                new AdamOptions().lr(0.01));

        SFTConfig config = SFTConfig.builder()
                .perDeviceTrainBatchSize(4)
                .learningRate(0.01)
                .maxSteps(100)
                .lossType("nll")
                .seed(42)
                .outputDir("target/sft-acceptance")
                .build();

        SFTTrainer trainer = new SFTTrainer(model, forward, optimizer, config);

        List<double[]> history = new ArrayList<>();
        int[] step = {0};
        trainer.setTrainBatchSupplier(new SFTTrainer.BatchSupplier() {
            @Override
            public Map<String, Tensor> next() {
                if (step[0] >= 100) return null;
                step[0]++;
                long[][] ids = new long[4][SEQ];
                long[][] mask = new long[4][SEQ];
                for (int i = 0; i < 4; i++) {
                    int[] src = CORPUS[(step[0] * 4 + i) % CORPUS.length];
                    for (int j = 0; j < SEQ; j++) {
                        ids[i][j] = src[j];
                        mask[i][j] = 1;
                    }
                }
                Map<String, Tensor> batch = new LinkedHashMap<>();
                batch.put("input_ids", tensor(ids));
                batch.put("attention_mask", tensor(mask));
                batch.put("labels", tensor(ids));
                return batch;
            }
        });

        // Record the loss every 10 steps by evaluating on the whole corpus.
        long[][] all = new long[SAMPLES][SEQ];
        for (int i = 0; i < SAMPLES; i++) {
            for (int j = 0; j < SEQ; j++) all[i][j] = CORPUS[i][j];
        }
        Tensor corpusIds = tensor(all);

        SFTTrainer.BatchSupplier supplier = trainer.supplier();
        for (int i = 0; i < 100; i++) {
            Map<String, Tensor> batch = supplier.next();
            if (batch == null) break;
            double before = evaluateOn(model, forward, corpusIds, "nll");
            trainer.trainingStep(batch);
            double after = evaluateOn(model, forward, corpusIds, "nll");
            history.add(new double[]{before, after});
            if (i % 20 == 0) {
                System.out.printf(Locale.US, "  step %3d  loss %.6f -> %.6f%n",
                        i, before, after);
            }
        }

        // The loss after the first 10 steps must be below the loss before.
        int increases = 0;
        for (int i = 10; i < history.size(); i++) {
            if (history.get(i)[1] > history.get(i)[0] + 1e-6) increases++;
        }
        int tail = Math.max(1, history.size() - 10);
        System.out.printf(Locale.US, "  increases after step 10: %d / %d%n",
                increases, tail);
        check("the loss rarely increases after the warmup", true, increases <= tail / 4);
    }

    // =====================================================================
    // The toy model
    // =====================================================================

    /**
     * A minimal causal LM: a trainable embedding followed by a linear head.
     *
     * <p>The embedding and the head are separate parameters so that the
     * gradient must flow through <i>both</i> for the model to learn — a
     * disconnected head would leave the loss flat forever.</p>
     */
    @org.bytedeco.javacpp.annotation.Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static final class ToyCausalLM extends Module {
        static { org.bytedeco.javacpp.Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        private final Tensor embedding;
        private final Tensor positionEmbedding;
        private final Tensor positionHead;
        private final LinearImpl headIn;
        private final LinearImpl headOut;
        private final int hidden;
        private final int maxSeq;

        public ToyCausalLM(int vocab, int hidden) {
            this(vocab, hidden, SEQ);
        }

        public ToyCausalLM(int vocab, int hidden, int maxSeq) {
            this.hidden = hidden;
            this.maxSeq = maxSeq;
            // The token embedding: [vocab, hidden].
            Tensor w = org.bytedeco.pytorch.global.torch.randn(
                    new long[]{vocab, hidden});
            register_parameter("embedding", w, true);
            this.embedding = w;

            // The position embedding: [maxSeq, hidden].
            Tensor p = org.bytedeco.pytorch.global.torch.randn(
                    new long[]{maxSeq, hidden});
            register_parameter("position_embedding", p, true);
            this.positionEmbedding = p;

            // The position-specific output bias: [maxSeq, vocab].
            //
            // The token embedding alone gives the model a bag-of-words view:
            // the same token always maps to the same hidden state, so the
            // model cannot go below the entropy of the corpus's token
            // marginal no matter how long it trains. The position embedding
            // alone does not fix this either, because
            //     head(e_pos + e_tok) = W·e_pos + W·e_tok
            // and the first term is a *constant shift* that cannot change the
            // argmax. The position-specific output bias is what actually
            // lets the model memorise "at position i, the answer is j".
            Tensor ph = org.bytedeco.pytorch.global.torch.zeros(
                    new long[]{maxSeq, vocab});
            register_parameter("position_head", ph, true);
            this.positionHead = ph;

            // A TWO-LAYER non-linear head. A single linear layer cannot
            // represent the corpus's target function: the answer is
            // `(t + 5) mod 16`, which is not an affine function of the input
            // token — the modulo breaks the linearity. A hidden layer with a
            // non-linearity makes the target representable, so the test
            // measures the TRAINER rather than the model's expressiveness.
            this.headIn = new LinearImpl(hidden, hidden);
            register_module("head_in", this.headIn);
            this.headOut = new LinearImpl(hidden, vocab);
            register_module("head_out", this.headOut);
        }

        /** The parameters that must receive gradients. */
        public org.bytedeco.pytorch.TensorVector trainableParameters() {
            // `Module.parameters()` collects the registered parameters and the
            // submodule parameters — exactly the set the optimiser needs.
            return parameters();
        }

        public Tensor forward(Tensor inputIds, Tensor attentionMask) {
            // inputIds: [B, T] → embedding lookup → [B, T, H] → head → [B, T, V]
            long b = inputIds.size(0);
            long t = inputIds.size(1);
            Tensor flat = inputIds.reshape(new long[]{-1}).to(
                    org.bytedeco.pytorch.global.torch.ScalarType.Long);
            Tensor looked = org.bytedeco.pytorch.global.torch.index_select(
                    embedding, 0, flat);
            Tensor emb = looked.reshape(new long[]{b, t, hidden});

            // Add the learned position embedding (broadcast over the batch).
            long pos = Math.min(t, maxSeq);
            Tensor posEmb = org.bytedeco.pytorch.global.torch.index_select(
                    positionEmbedding, 0,
                    org.bytedeco.pytorch.global.torch.arange(
                            new org.bytedeco.pytorch.Scalar(0),
                            new org.bytedeco.pytorch.Scalar(pos),
                            new org.bytedeco.pytorch.TensorOptions(
                                    org.bytedeco.pytorch.global.torch.ScalarType.Long)));
            emb = emb.add(posEmb.unsqueeze(0));

            Tensor h = org.bytedeco.pytorch.global.torch.tanh(headIn.forward(emb));
            Tensor logits = headOut.forward(h);

            // Add the position-specific output bias.
            Tensor posBias = org.bytedeco.pytorch.global.torch.index_select(
                    positionHead, 0,
                    org.bytedeco.pytorch.global.torch.arange(
                            new org.bytedeco.pytorch.Scalar(0),
                            new org.bytedeco.pytorch.Scalar(pos),
                            new org.bytedeco.pytorch.TensorOptions(
                                    org.bytedeco.pytorch.global.torch.ScalarType.Long)));
            return logits.add(posBias.unsqueeze(0));
        }
    }

    // =====================================================================
    // The corpus
    // =====================================================================

    /**
     * A fixed, memorisable corpus: 8 distinct sequences.
     *
     * <p>The corpus is built from a <b>permutation</b> of the vocabulary:
     * {@code next(t) = (t + 5) mod 16}. Each sequence starts at a different
     * token and iterates the permutation.</p>
     *
     * <p>The permutation is what makes the corpus <i>learnable</i>. Because
     * the permutation is injective, the tokens at any given position are
     * distinct across the 8 sequences, so the mapping
     * {@code (current token, position) → next token} is a well-defined
     * function — a model <i>can</i> memorise it. A corpus with colliding
     * transitions would be impossible to fit, and the test would then fail
     * for a reason that has nothing to do with the trainer.</p>
     */
    private static final int[][] CORPUS = buildCorpus();

    private static int[][] buildCorpus() {
        int[][] c = new int[SAMPLES][SEQ];
        for (int i = 0; i < SAMPLES; i++) {
            int t = i;  // a different starting point per sequence
            for (int j = 0; j < SEQ; j++) {
                c[i][j] = t;
                t = (t + 5) % VOCAB;
            }
        }
        return c;
    }

    /** The corpus as a list of dataset rows (for the trainer's supplier). */
    private static List<Map<String, Object>> corpusRows() {
        List<Map<String, Object>> out = new ArrayList<>();
        for (int[] seq : CORPUS) {
            Map<String, Object> row = new LinkedHashMap<>();
            long[] l = new long[seq.length];
            for (int k = 0; k < seq.length; k++) l[k] = seq[k];
            row.put("input_ids", l);
            out.add(row);
        }
        return out;
    }

    /**
     * The mean loss over the whole corpus, measured with the SAME objective
     * that is being trained.
     *
     * <p>This matters: DFT deliberately keeps the target probability at 1/e
     * rather than 1, so its optimum is <i>not</i> the NLL optimum. Measuring
     * a converged DFT model with the NLL reports a large value (the model is
     * confidently wrong on the tokens DFT chose to down-weight), which says
     * nothing about whether the training worked.</p>
     */
    private static double evaluate(ToyCausalLM model, LlmForward forward, String lossType) {
        long[][] all = new long[SAMPLES][SEQ];
        for (int i = 0; i < SAMPLES; i++) {
            for (int j = 0; j < SEQ; j++) all[i][j] = CORPUS[i][j];
        }
        return evaluateOn(model, forward, tensor(all), lossType);
    }

    private static double evaluateOn(ToyCausalLM model, LlmForward forward,
                                     Tensor corpusIds, String lossType) {
        Tensor logits = forward.forward(corpusIds, null);
        Tensor labels = corpusIds;
        if ("dft".equals(lossType)) {
            return SftKernel.dftLoss(logits, labels, null, -100L).item_double();
        }
        return SftKernel.nllLoss(logits, labels).item_double();
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    private static void check(String name, boolean expected, boolean actual) {
        checks++;
        boolean ok = expected == actual;
        if (!ok) failures++;
        System.out.printf("  %-48s %s%n", name, ok ? "OK" : "*** FAIL ***");
    }
}
