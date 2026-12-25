package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.PeftModel;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.processor.Qwen3VLProcessor;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.tokenizers.Tokenizer;

/** 12 — Multimodal VLM inference + LoRA fine-tuning on local Qwen3-VL-2B-Instruct. */
public class Example12_VLMFinetune extends ExampleCommon {
    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }

    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("12_vlm_finetune", QWEN3_VL);
        Tokenizer tok = nativeTokenizer(QWEN3_VL);
        Qwen3VLProcessor processor = Qwen3VLProcessor.fromPretrained(java.nio.file.Path.of(QWEN3_VL));
        AutoModelForMultimodalLM.Bundle b = AutoModelForMultimodalLM.fromDirectory(
                java.nio.file.Path.of(QWEN3_VL),
                new AutoModelForMultimodalLM.LoadOptions().device("cuda").strict(false));
        org.bytedeco.pytorch.nn.Module model = b.model();
        model.train(true);

        // Deterministic 28x28 RGB image: red 16x16 square in the red channel.
        float[] rgb = new float[3 * 28 * 28];
        for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) rgb[y * 28 + x] = 1.0f;
        Tensor image = tensorFloat(new long[]{3, 28, 28}, rgb, CPU);

        Qwen3VLProcessor.BatchFeature inputs = processor.processChat(
                List.of(Qwen3VLProcessor.Message.user(image, "What color is the square?"),
                        Qwen3VLProcessor.Message.of("assistant", "The square is red.")),
                List.of(image));
        Tensor inputIds = inputs.inputIds().to(CUDA, ScalarType.Long);
        Tensor gridTHW = inputs.imageGridTHW().to(CUDA, ScalarType.Long);
        Tensor pixelValues = inputs.pixelValues().to(CUDA, ScalarType.Long);
        res.put("image_patch_tokens", pixelValues.size(0));
        res.put("input_ids_len", inputs.seqLen());

        Tensor labels = inputIds.clone();
        labels.masked_fill_(labels.eq(new Scalar(processor.padTokenId())), new Scalar(-100L));

        LoraConfig loraCfg = new LoraConfig.Builder()
                .r(8).loraAlpha(16).loraDropout(0.0)
                .targetModules("q_proj", "v_proj").build();
        TensorVector allPv = model.parameters();
        for (long i = 0; i < allPv.size(); i++) {
            Tensor t = allPv.get(i);
            if (t != null && !t.isNull() && t.defined()) t.set_requires_grad(false);
        }
        PeftModel peft = PeftModel.getPeftModel(model, loraCfg);
        org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration vlModel =
                (org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration) model;
        TensorVector trainablePv = vlModel.loraParameters();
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

        java.util.function.Supplier<Tensor> lossFn = () -> {
            Tensor logits = vlModel.forward(inputIds, inputs.attentionMask().to(CUDA, ScalarType.Long),
                    pixelValues, gridTHW).get(":, :-1, :").contiguous().to(ScalarType.Float);
            return torch.cross_entropy(logits.reshape(-1, logits.size(-1)), shiftLab,
                    new org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions().ignore_index(-100));
        };
        try (AutoGradMode ng = new AutoGradMode(false)) { res.put("init_loss", round6(lossFn.get().item_double())); }
        List<Double> losses = new ArrayList<>();
        for (int s = 0; s < 2; s++) {
            zeroGrad(opt);
            for (long j = 0; j < trainablePv.size(); j++) {
                Tensor t = trainablePv.get(j);
                if (t != null && !t.isNull() && t.defined()) {
                    Tensor g = t.mutable_grad();
                    if (g != null && g.defined()) g.set_data(torch.zeros_like(g));
                }
            }
            System.gc();
            Tensor loss = lossFn.get();
            loss.backward();
            clipGradNorm(trainablePv, 1.0);
            opt.step();
            losses.add(round6(loss.item_double()));
        }
        res.put("train_losses", losses);
        res.finish(resultPath("12_vlm_finetune"));
        peft.close();
        processor.close();
        tok.close();
    }
}
