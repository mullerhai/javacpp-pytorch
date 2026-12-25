package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.PeftModel;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.processor.Qwen3VLProcessor;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.tokenizers.Tokenizer;

/** 11 — Image / vision LLM fine-tuning on local Qwen3.5-0.8B with synthetic RGB image + LoRA. */
public class Example11_ImageFinetune extends ExampleCommon {
    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }

    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("11_image_finetune", QWEN35);
        Tokenizer tok = nativeTokenizer(QWEN35);
        Qwen3VLProcessor processor = Qwen3VLProcessor.fromPretrained(java.nio.file.Path.of(QWEN35));
        org.bytedeco.pytorch.llm.transformers.modeling.Qwen3_5ForConditionalGeneration model =
                (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3_5ForConditionalGeneration)
                        loadCausal(QWEN35).model();
        model.train(true);

        // Deterministic 32x32 RGB image with a red 16x16 square (uint8 [0,255] -> float [0,1]).
        float[] rgb = new float[3 * 32 * 32];
        for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) rgb[y * 32 + x] = 1.0f;
        Tensor image = tensorFloat(new long[]{3, 32, 32}, rgb, CPU);

        Qwen3VLProcessor.BatchFeature inputs = processor.processChat(
                List.of(Qwen3VLProcessor.Message.user(image, "What color is the square?"),
                        Qwen3VLProcessor.Message.of("assistant", "The square is red.")),
                List.of(image));
        Tensor inputIds = inputs.inputIds().to(CUDA, ScalarType.Long);
        Tensor gridTHW = inputs.imageGridTHW().to(CUDA, ScalarType.Long);
        Tensor pixelValues = inputs.pixelValues().to(CUDA, ScalarType.Float);
        res.put("image_patch_tokens", pixelValues.size(0));
        res.put("input_ids_len", inputs.seqLen());

        Tensor labels = inputIds.clone();
        labels.masked_fill_(labels.eq(new Scalar(processor.padTokenId())), new Scalar(-100L));

        LoraConfig loraCfg = new LoraConfig.Builder()
                .r(8).loraAlpha(16).loraDropout(0.0)
                .targetModules("q_proj", "v_proj").build();
        PeftModel peft = PeftModel.getPeftModel(model, loraCfg);
        TensorVector trainablePv = peft.trainableParameters();
        List<Tensor> params = new ArrayList<>();
        for (long i = 0; i < trainablePv.size(); i++) {
            Tensor t = trainablePv.get(i);
            if (t != null && !t.isNull() && t.defined()) params.add(t);
        }
        long trainableNumel = 0;
        for (Tensor t : params) trainableNumel += t.numel();
        res.put("trainable_params", trainableNumel);
        Optimizer opt = adamW(params, 1e-5, 0.0);
        Tensor shiftLab = labels.get(":, 1:").contiguous().reshape(-1);
        int padId = processor.padTokenId();

        java.util.function.Supplier<Tensor> lossFn = () -> {
            Tensor logits = model.forward(inputIds, inputs.attentionMask().to(CUDA, ScalarType.Long),
                    pixelValues, gridTHW).get(":, :-1, :").contiguous().to(ScalarType.Float);
            return torch.cross_entropy(logits.reshape(-1, logits.size(-1)), shiftLab,
                    new org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions().ignore_index(-100));
        };
        try (AutoGradMode ng = new AutoGradMode(false)) { res.put("init_loss", round6(lossFn.get().item_double())); }
        List<Double> losses = new ArrayList<>();
        for (int s = 0; s < 2; s++) {
            zeroGrad(opt);
            Tensor loss = lossFn.get();
            loss.backward();
            clipGradNorm(trainablePv, 1.0);
            opt.step();
            losses.add(round6(loss.item_double()));
        }
        res.put("train_losses", losses);
        res.finish(resultPath("11_image_finetune"));
        peft.close();
        processor.close();
        tok.close();
    }
}
