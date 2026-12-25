package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.tokenizers.Tokenizer;

/** 01 — Large-model inference: greedy + sampled + top-8 logits parity anchor. */
public class Example01_Inference extends ExampleCommon {
    public static void main(String[] args) throws Exception {
        torch.manual_seed(42);
        torch.cuda_manual_seed_all(42);
        Metrics res = new Metrics("01_inference", QWEN3);
        Tokenizer tok = nativeTokenizer(QWEN3);
        AutoModelForCausalLM.Bundle bundle = loadCausal(QWEN3);
        bundle.model().eval();

        int[] prompt = tok.encodeFast(PROMPT, true).getIds();
        res.put("prompt_len", prompt.length);

        Tensor input = tensorInt(new long[]{1, prompt.length}, prompt, CUDA);
        List<Integer> gen = new ArrayList<>();
        Tensor cur = input;
        try (AutoGradMode ignored = new AutoGradMode(false)) {
            for (int step = 0; step < 16; step++) {
                Tensor logits = bundle.model().forward(cur);
                Tensor last = logits.select(1, logits.size(1) - 1).reshape(-1)
                        .to(ScalarType.Float).cpu();
                int next = (int) torch.argmax(last, new LongOptional(0L), false).item_long();
                gen.add(next);
                int[] ids = new int[(int) cur.size(1) + 1];
                LongPointer p = cur.cpu().data_ptr_long();
                for (int i = 0; i < cur.size(1); i++) ids[i] = (int) p.get(i);
                ids[ids.length - 1] = next;
                cur = tensorInt(new long[]{1, ids.length}, ids, CUDA);  // fresh CUDA tensor
            }
            Tensor initLogits = bundle.model().forward(input)
                    .select(1, input.size(1) - 1).reshape(-1);
            res.put("top8_ids", topK(initLogits, 8));
            res.put("top8_logits", topKValues(initLogits, 8));
            res.put("argmax_id", topK(initLogits, 1)[0]);
        }
        res.put("greedy_ids", gen);
        res.put("greedy_text", tok.decode(gen.stream().mapToInt(Integer::intValue).toArray(), gen.size(), true));

        GenerationConfig sampleCfg = GenerationConfig.builder()
                .doSample(true).temperature(0.8).topK(20).topP(0.9)
                .maxNewTokens(8).eosStop(false).build();
        int[] sampled = bundle.generateIds(PROMPT, sampleCfg);
        res.put("sampled_ids", Arrays.copyOfRange(sampled, prompt.length, sampled.length));

        res.finish(resultPath("01_inference"));
        tok.close();
    }
}
