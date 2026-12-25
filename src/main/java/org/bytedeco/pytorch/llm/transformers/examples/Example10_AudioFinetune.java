package org.bytedeco.pytorch.llm.transformers.examples;

import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.PeftModel;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.optim.Optimizer;

/** 10 — Audio LLM fine-tuning on local Qwen3.5-0.8B (WAV -> mel proxy + LoRA). */
public class Example10_AudioFinetune extends ExampleCommon {
    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }

    /** Read 16-bit PCM mono WAV into float samples, resample to 16 kHz, cap at 4 s. */
    static float[] loadPcm(String path, int targetSr, int maxSamples) throws Exception {
        byte[] raw = Files.readAllBytes(Path.of(path));
        int dataOff = 44;
        int channels = raw[22] & 0xff | (raw[23] & 0xff) << 8;
        int sr = raw[24] & 0xff | (raw[25] & 0xff) << 8 | (raw[26] & 0xff) << 16 | (raw[27] & 0xff) << 24;
        for (int i = 12; i + 8 < raw.length; i += 8) {
            String tag = new String(raw, i, 4, StandardCharsets.US_ASCII);
            int sz = raw[i + 4] & 0xff | (raw[i + 5] & 0xff) << 8 | (raw[i + 6] & 0xff) << 16 | (raw[i + 7] & 0xff) << 24;
            if (tag.equals("data")) { dataOff = i + 8; break; }
        }
        int total = (raw.length - dataOff) / 2;
        int frames = total / Math.max(1, channels);
        float[] mono = new float[frames];
        ByteBuffer bb = ByteBuffer.wrap(raw, dataOff, frames * channels * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (int f = 0; f < frames; f++) {
            long sum = 0;
            for (int c = 0; c < channels; c++) sum += bb.getShort();
            mono[f] = (float) (sum / channels) / 32768.0f;
        }
        if (sr != targetSr || mono.length > maxSamples) {
            double ratio = (double) sr / targetSr;
            int outN = Math.min(maxSamples, (int) (mono.length / ratio));
            float[] rs = new float[outN];
            for (int i = 0; i < outN; i++) {
                double pos = i * ratio;
                int j = (int) pos;
                double frac = pos - j;
                float a = mono[Math.min(j, mono.length - 1)];
                float b = mono[Math.min(j + 1, mono.length - 1)];
                rs[i] = (float) (a + (b - a) * frac);
            }
            return rs;
        }
        return mono;
    }

    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("10_audio_finetune", QWEN35);
        AutoModelForCausalLM.Bundle b = loadCausal(QWEN35);
        org.bytedeco.pytorch.nn.Module model = b.model();
        model.train(true);

        float[] pcm = loadPcm(WAV, 16000, 16000 * 4);
        int nSamples = pcm.length;
        long melFrames = Math.min(300, nSamples / 160);
        Tensor wav = tensorFloat(new long[]{1, 1, nSamples}, pcm, CUDA);
        LongVector melSize = new LongVector(1).put(0, melFrames);
        Tensor mel = torch.interpolate(wav, new org.bytedeco.pytorch.nn.options.InterpolateFuncOptions()
                        .size(new LongVectorOptional(melSize))
                        .mode(new org.bytedeco.pytorch.enumtype.InterpolateMode(
                                new org.bytedeco.pytorch.enumtype.kLinear()))
                        .align_corners(new BoolOptional(true)))
                .squeeze().to(ScalarType.BFloat16);
        res.put("audio_wav_samples", nSamples);
        res.put("audio_feature_shape", Arrays.asList(1L, melFrames));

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
        res.put("trainable_params", peft.trainableParameterCount());
        Optimizer opt = adamW(params, 1e-5, 0.0);
        long[] tokenArr = {151644L, 151645L, 100L, 200L, 300L, 400L, 500L, 600L};
        Tensor ids = tensorLong(new long[]{1, 8}, tokenArr, CUDA);
        Tensor labels = ids.clone();
        Tensor shiftLab = labels.get(":, 1:").contiguous();
        Tensor flatLab = shiftLab.reshape(-1);

        java.util.function.Supplier<Tensor> lossFn = () -> {
            Tensor logits = model.forward(ids).get(":, :-1, :").contiguous().to(ScalarType.Float);
            return torch.cross_entropy(logits.reshape(-1, logits.size(-1)), flatLab);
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
        res.finish(resultPath("10_audio_finetune"));
        peft.close();
    }
}
