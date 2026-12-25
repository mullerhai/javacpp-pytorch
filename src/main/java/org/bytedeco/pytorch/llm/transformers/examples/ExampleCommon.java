package org.bytedeco.pytorch.llm.transformers.examples;
import org.bytedeco.pytorch.optim.options.*;

import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import org.bytedeco.javacpp.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.utils.T;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.tokenizers.Tokenizer;
import org.bytedeco.tokenizers.Encoding;

public class ExampleCommon {
    public static final String QWEN3 = "/home/muller/models/Qwen3-0.6B";
    public static final String QWEN35 = "/home/muller/图片/javacpp-mini-torch-aws/grid-sm89-work/models/Qwen3.5-0.8B";
    public static final String QWEN3_VL = "/home/muller/models/Qwen3-VL-2B-Instruct";
    public static final String WAV = "/home/muller/图片/javacpp-mini-torch-aws/javacpp-mini-torch/将进酒-李白朗诵.wav";
    public static final String PROMPT = "The capital of France is";
    public static final String[] PROMPTS = {
        "The capital of France is", "2 + 2 =", "Once upon a time in a small village", "def fibonacci(n):"
    };
    public static final String PRETRAIN_CORPUS = (
        "The quick brown fox jumps over the lazy dog. "
        + "Machine learning models learn patterns from data. "
        + "Transformer architectures use self-attention to model long-range dependencies. "
        + "Gradient descent minimizes a loss function by following the negative gradient. "
        + "Parameter-efficient fine-tuning updates only a small number of trainable weights. "
        + "Reinforcement learning from human feedback aligns language models with preferences. "
    ).repeat(12);
    public static final String[][] SFT_EXAMPLES = {
        {"What is 2+2?", "2 + 2 = 4."},
        {"Capital of France?", "The capital of France is Paris."},
        {"Who wrote Hamlet?", "William Shakespeare wrote Hamlet."},
        {"Give a short greeting.", "Hello, nice to meet you."},
        {"What is the color of the sky?", "The sky is usually blue."},
        {"Name a prime number.", "7 is a prime number."},
        {"What is H2O?", "H2O is water."},
        {"How many days in a week?", "There are 7 days in a week."}
    };
    public static final String[][] PREFERENCE_PAIRS = {
        {"What is 2+2?", "2 + 2 = 4.", "2 + 2 = 5."},
        {"Capital of France?", "The capital of France is Paris.", "The capital of France is London."},
        {"Who wrote Hamlet?", "William Shakespeare wrote Hamlet.", "Mark Twain wrote Hamlet."},
        {"Is water wet?", "Yes, water is wet.", "No, water is dry."}
    };
    public static final com.fasterxml.jackson.databind.ObjectMapper MAPPER =
            new com.fasterxml.jackson.databind.ObjectMapper();
    public static final Device CUDA = new Device(torch.DeviceType.CUDA, (byte) 0);
    public static final Device CPU = new Device(torch.DeviceType.CPU);

    public static final class Metrics {
        public final String scenario;
        public final String model;
        public final Map<String, Object> data = new LinkedHashMap<>();
        public final long t0 = System.nanoTime();
        public Metrics(String scenario, String model) { this.scenario = scenario; this.model = model; }
        public Metrics put(String k, Object v) { data.put(k, v); return this; }
        public void finish(String out) {
            data.put("wall_time_s", (System.nanoTime() - t0) / 1e9);
            data.put("peak_vram_mb", peakVramMB());
            try {
                if (out != null && !out.isEmpty())
                    MAPPER.writerWithDefaultPrettyPrinter().writeValue(new java.io.File(out), this);
                System.out.println("RESULT " + MAPPER.writeValueAsString(data));
            } catch (Exception e) { throw new RuntimeException(e); }
        }
    }

    public static String resultPath(String scenario) {
        return "/home/muller/图片/javacpp-mini-torch-aws/parity-benchmark/results/example_" + scenario + ".json";
    }

    public static void seed(long s) {
        torch.manual_seed(s);
        torch.cuda_manual_seed_all(s);
    }

    public static AutoModelForCausalLM.Bundle loadCausal(String dir) throws Exception {
        return AutoModelForCausalLM.fromLocal(Path.of(dir),
                new AutoModelForCausalLM.LoadOptions().device("cuda").dtype("bfloat16"));
    }

    public static Tokenizer nativeTokenizer(String dir) {
        return Tokenizer.fromFile(dir + "/tokenizer.json");
    }

    public static Tensor tensorInt(long[] shape, int[] values, Device device) {
        long[] lv = new long[values.length];
        for (int i = 0; i < values.length; i++) lv[i] = values[i];
        return torch.tensor(lv, new TensorOptions(ScalarType.Long).device(new DeviceOptional(device)))
                .reshape(shape);
    }

    public static Tensor tensorLong(long[] shape, long[] values, Device device) {
        return torch.tensor(values, new TensorOptions(ScalarType.Long)
                .device(new DeviceOptional(device))).reshape(shape);
    }

    public static Tensor tensorFloat(long[] shape, float[] values, Device device) {
        return torch.tensor(values, new TensorOptions(ScalarType.Float)
                .device(new DeviceOptional(device))).reshape(shape);
    }

    public static Tensor zerosLong(long[] shape, Device device) {
        return torch.zeros(shape, new TensorOptions(ScalarType.Long).device(new DeviceOptional(device)));
    }

    public static Tensor zerosFloat(long[] shape, Device device) {
        return torch.zeros(shape, new TensorOptions(ScalarType.Float).device(new DeviceOptional(device)));
    }

    public static Tensor scalarLong(long v, Device device) {
        return torch.scalar_tensor(new Scalar(v), new TensorOptions(ScalarType.Long)
                .device(new DeviceOptional(device)));
    }

    public static Tensor scalarFloat(float v, Device device) {
        return torch.scalar_tensor(new Scalar(v), new TensorOptions(ScalarType.Float)
                .device(new DeviceOptional(device)));
    }

    /** topk tuple is (values, indices). */
    public static int[] topK(Tensor logits, int k) {
        T_TensorTensor_T tk = torch.topk(logits.to(ScalarType.Float).cpu(), k);
        LongPointer p = tk.get1().to(ScalarType.Long).cpu().data_ptr_long();
        int[] out = new int[k];
        for (int i = 0; i < k; i++) out[i] = (int) p.get(i);
        return out;
    }

    public static double[] topKValues(Tensor logits, int k) {
        T_TensorTensor_T tk = torch.topk(logits.to(ScalarType.Float).cpu(), k);
        FloatPointer p = tk.get0().to(ScalarType.Float).cpu().data_ptr_float();
        double[] out = new double[k];
        for (int i = 0; i < k; i++) out[i] = Math.round(p.get(i) * 10000.0) / 10000.0;
        return out;
    }

    public static Tensor crossEntropy(Tensor logits, Tensor labels) {
        org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions opt =
                new org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions().ignore_index(-100);
        return torch.cross_entropy(
                logits.reshape(-1, logits.size(-1)).to(ScalarType.Float),
                labels.reshape(-1), opt);
    }

    public static double lr(Tensor t) { return t.item_double(); }

    public static void zeroGrad(Optimizer opt) { opt.zero_grad(true); }

    public static double clipGradNorm(TensorVector params, double maxNorm) {
        return torch.clip_grad_norm_(params, maxNorm);
    }

    public static double peakVramMB() {
        try {
            java.lang.Process p = new ProcessBuilder("nvidia-smi",
                    "--query-gpu=memory.used", "--format=csv,noheader,nounits").start();
            String s = new String(p.getInputStream().readAllBytes()).trim();
            p.waitFor();
            return Double.parseDouble(s.split("\n")[0].trim());
        } catch (Throwable t) { return -1.0; }
    }

    /** Enable gradients on all parameters (WeightLoader disables them for zero-copy rebind). */
    public static void enableGrad(Module m, boolean on) {
        TensorVector tv = m.parameters();
        for (long i = 0; i < tv.size(); i++) {
            Tensor p = tv.get(i);
            if (p != null && !p.isNull()) p.requires_grad_(on);
        }
    }

    public static List<Tensor> trainableParams(Module m) {
        List<Tensor> out = new ArrayList<>();
        TensorVector tv = m.parameters();
        for (long i = 0; i < tv.size(); i++) {
            Tensor p = tv.get(i);
            if (p != null && !p.isNull() && p.requires_grad()) out.add(p);
        }
        return out;
    }

    public static long countTrainable(Module m) {
        long n = 0;
        for (Tensor p : trainableParams(m)) n += p.numel();
        return n;
    }

    public static TensorVector paramVector(List<Tensor> params) {
        TensorVector tv = new TensorVector();
        for (Tensor p : params) tv.push_back(p);
        return tv;
    }

    public static double cosineLr(double baseLr, int step, int warmup, int total) {
        if (step < warmup) return baseLr * (step + 1.0) / warmup;
        double progress = (step - warmup) / (double) Math.max(1, total - warmup);
        return baseLr * 0.5 * (1.0 + Math.cos(Math.PI * progress));
    }

    public static double linearLr(double baseLr, int step, int warmup, int total) {
        if (step < warmup) return baseLr * (step + 1.0) / warmup;
        double progress = (step - warmup) / (double) Math.max(1, total - warmup);
        return baseLr * Math.max(0.0, 1.0 - progress);
    }

    public static void setLr(Optimizer opt, double lr) {
        org.bytedeco.pytorch.optim.OptimizerParamGroupVector groups = opt.param_groups();
        for (long i = 0; i < groups.size(); i++) {
            groups.get(i).options().set_lr(lr);
        }
    }

    /** AdamW on trainable params with HF defaults (betas 0.9/0.999, eps 1e-8). */
    public static Optimizer adamW(List<Tensor> params, double lr, double weightDecay) {
        org.bytedeco.pytorch.optim.options.AdamWOptions opts =
                new org.bytedeco.pytorch.optim.options.AdamWOptions(lr)
                        .eps(1e-8).weight_decay(weightDecay);
        return new org.bytedeco.pytorch.optim.AdamW(paramVector(params), opts);
    }

    /** Completion-only labels aligned to Python SFT datasets. */
    public static Tensor[] completionLabels(Tokenizer tok, int seqLen, int padId) {
        int n = SFT_EXAMPLES.length;
        long[] idsBuf = new long[n * seqLen];
        long[] lblBuf = new long[n * seqLen];
        Arrays.fill(lblBuf, -100);
        for (int r = 0; r < n; r++) {
            int[] p = tok.encodeFast(SFT_EXAMPLES[r][0], false).getIds();
            int[] c0 = tok.encodeFast(SFT_EXAMPLES[r][1], false).getIds();
            int[] c = Arrays.copyOf(c0, c0.length + 1);
            c[c0.length] = 151645;
            int off = r * seqLen;
            int len = Math.min(seqLen, p.length + c.length);
            for (int i = 0; i < p.length && off + i < off + seqLen; i++) idsBuf[off + i] = p[i];
            for (int i = 0; i < c.length && p.length + i < len; i++) {
                idsBuf[off + p.length + i] = c[i];
                lblBuf[off + p.length + i] = c[i];
            }
            for (int i = len; i < seqLen; i++) idsBuf[off + i] = padId;
        }
        return new Tensor[]{
            tensorLong(new long[]{n, seqLen}, idsBuf, CUDA),
            tensorLong(new long[]{n, seqLen}, lblBuf, CUDA)
        };
    }
}
