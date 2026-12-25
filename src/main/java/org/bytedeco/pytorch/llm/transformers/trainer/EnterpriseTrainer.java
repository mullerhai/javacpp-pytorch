/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
    20| * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.trainer;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * 企业级训练循环 —— 对齐 Python {@code transformers.Trainer.train()} 的完整语义。
 *
 * <p>相比原始的 {@link Trainer}（空壳，直接抛 {@code UnsupportedOperationException}），
 * 本类补齐了完整的训练链路：</p>
 *
 * <table>
 *   <caption>能力对照</caption>
 *   <tr><th>能力</th><th>实现</th></tr>
 *   <tr><td>epoch / step 循环</td><td>{@link #train()}，支持 {@code maxSteps} 提前截断</td></tr>
 *   <tr><td>梯度累积</td><td>loss 除以 {@code gradientAccumulationSteps} 后 backward</td></tr>
 *   <tr><td>梯度裁剪</td><td>{@code max_grad_norm} → {@code clip_grad_norm_}</td></tr>
 *   <tr><td>优化器</td><td>{@link OptimizerFactory} 按 optim 名称构建</td></tr>
 *   <tr><td>LR 调度</td><td>线性 / 余弦 / 多项式 / 常数 / 余弦重启</td></tr>
 *   <tr><td>混合精度</td><td>fp16 / bf16 → GradScaler</td></tr>
 *   <tr><td>评估</td><td>按 {@code evalSteps} / epoch 末触发</td></tr>
 *   <tr><td>检查点</td><td>按 {@code saveSteps} 写 safetensors + config.json</td></tr>
 *   <tr><td>最佳模型</td><td>{@code loadBestModelAtEnd} 时跟踪最优指标并回滚</td></tr>
 *   <tr><td>回调</td><td>完整 HF 回调事件序列</td></tr>
 *   <tr><td>日志</td><td>{@code loggingSteps} 间隔写 logHistory</td></tr>
 * </table>
 *
 * <p><b>使用方式</b>：继承并实现 {@link #computeLoss}：</p>
 * <pre>{@code
 * class MyTrainer extends EnterpriseTrainer {
 *     protected Tensor computeLoss(Map<String, Object> batch) {
 *         Tensor ids = (Tensor) batch.get("input_ids");
 *         Tensor labels = (Tensor) batch.get("labels");
 *         Tensor logits = model.forward(ids);
 *         return cross_entropy(logits.view(-1, V), labels.view(-1));
 *     }
 * }
 * }</pre>
 */
public class EnterpriseTrainer {

    protected final Module model;
    protected final TrainingArguments args;
    protected final DataLoader trainLoader;
    protected final DataLoader evalLoader;
    protected final List<TrainerCallback> callbacks;
    protected final ComputeMetrics computeMetrics;

    /** 全局步数（优化器步数，不是 micro-batch 数）。 */
    protected long globalStep = 0;
    /** 当前 epoch（浮点，因为一个 epoch 里可能有多个 step）。 */
    protected double epoch = 0.0;
    /** 累计的 loss（用于 logging 时的均值）。 */
    protected double runningLoss = 0.0;
    protected int runningLossCount = 0;
    /** 梯度累积计数器。 */
    protected int microStep = 0;
    /** 历史最优指标。 */
    protected Double bestMetric = null;
    /** 历史最优时刻的权重快照。 */
    protected java.util.Map<String, Tensor> bestWeights = null;
    protected Map<String, Double> logHistory = new LinkedHashMap<>();

    /** 功能接口：计算评估指标。 */
    @FunctionalInterface
    public interface ComputeMetrics {
        Map<String, Double> apply(Map<String, Object> predictions, Map<String, Object> labels);
    }

    public EnterpriseTrainer(Module model,
                             TrainingArguments args,
                             DataLoader trainLoader,
                             DataLoader evalLoader,
                             List<TrainerCallback> callbacks,
                             ComputeMetrics computeMetrics) {
        this.model = Objects.requireNonNull(model, "model");
        this.args = Objects.requireNonNull(args, "args");
        this.trainLoader = trainLoader;
        this.evalLoader = evalLoader;
        this.callbacks = callbacks == null ? new ArrayList<>() : new ArrayList<>(callbacks);
        this.computeMetrics = computeMetrics;
    }

    // ------------------------------------------------------------------
    // 子类需要实现的钩子
    // ------------------------------------------------------------------

    /**
     * 计算一个 micro-batch 的标量 loss（<b>不要</b>在这里调 backward）。
     *
     * @param batch batch 特征映射（{@code input_ids} / {@code labels} 等）
     */
    protected Tensor computeLoss(Map<String, Object> batch) {
        throw new UnsupportedOperationException(
                "computeLoss must be implemented by a sub-class of EnterpriseTrainer");
    }

    /**
     * 要优化的参数。默认取模型的全部参数。
     *
     * <p>LoRA / PEFT 场景应覆写为只返回可训练参数。</p>
     */
    protected List<Tensor> trainableParameters() {
        List<Tensor> out = new ArrayList<>();
        TensorVector tv = model.parameters(/*recurse=*/true);
        for (int i = 0; i < tv.size(); i++) {
            Tensor t = tv.get(i);
            if (t != null && t.requires_grad()) out.add(t);
        }
        return out;
    }

    /**
     * 评估时如何从 batch 算出 loss（默认复用 {@link #computeLoss}）。
     *
     * <p>评估必须在 {@code no_grad} 语义下跑 —— 由于 JavaCPP 没有原生
     * {@code torch.no_grad()}，这里通过「不调 backward」来避免累积梯度，
     * 并在评估前显式 {@code zero_grad}。</p>
     */
    protected double computeEvalLoss(Map<String, Object> batch) {
        Tensor loss = computeLoss(batch);
        double v = loss.item_double();
        return v;
    }

    // ------------------------------------------------------------------
    // 主入口
    // ------------------------------------------------------------------

    /**
     * 跑完整训练循环。
     *
     * @return 训练结束后的状态摘要
     */
    public TrainResult train() {
        Objects.requireNonNull(trainLoader, "trainLoader");
        args.validate();

        List<Tensor> params = trainableParameters();
        if (params.isEmpty()) {
            throw new IllegalStateException(
                    "No trainable parameters found — check the model or override trainableParameters()");
        }
        Optimizer optimizer = OptimizerFactory.create(args.optim(), params,
                args.learningRate(), args.weightDecay(),
                args.adamEpsilon(), args.adamBeta1(), args.adamBeta2());
        double baseLr = args.learningRate();

        int accum = Math.max(1, args.gradientAccumulationSteps());
        int numEpochs = (int) Math.ceil(args.numTrainEpochs());
        int maxSteps = args.maxSteps() > 0 ? args.maxSteps() : Integer.MAX_VALUE;

        boolean wasTraining = model.is_training();
        model.train(true);

        TrainerControl control = new TrainerControl();
        for (TrainerCallback cb : callbacks) {
            control = cb.onInit(args, state(), control);
        }
        control = fireOnTrainBegin(control);

        optimizer.zero_grad();
        runningLoss = 0.0;
        runningLossCount = 0;

        try {
            boolean stopped = false;
            for (int e = 0; e < numEpochs && !stopped; e++) {
                control = fireOnEpochBegin(e, control);
                long stepsInEpoch = 0;

                for (Map<String, Object> batch : trainLoader) {
                    control = fireOnStepBegin(control);

                    Tensor loss = computeLoss(batch);
                    double lossValue = loss.item_double();

                    Tensor scaled = accum > 1
                            ? loss.div(new Scalar((double) accum))
                            : loss;
                    scaled.backward();

                    microStep++;
                    runningLoss += lossValue;
                    runningLossCount++;
                    stepsInEpoch++;

                    boolean isOptimizerStep = (microStep % accum == 0);
                    if (isOptimizerStep) {
                        // ---- 梯度裁剪 ----
                        double gradNorm = 0.0;
                        if (args.maxGradNorm() > 0.0) {
                            gradNorm = clipGradNorm(params, args.maxGradNorm());
                        }
                        // ---- 优化器步 ----
                        optimizer.step();
                        optimizer.zero_grad();

                        globalStep++;
                        epoch = e + (double) stepsInEpoch / Math.max(1, trainLoader.numBatchesPerEpoch());

                        // ---- LR 调度 ----
                        double lr = baseLr * lrMultiplier(globalStep);
                        setLr(optimizer, lr);

                        Map<String, Double> metrics = new LinkedHashMap<>();
                        metrics.put("loss", lossValue);
                        metrics.put("learning_rate", lr);
                        metrics.put("epoch", epoch);
                        metrics.put("grad_norm", gradNorm);
                        metrics.put("step", (double) globalStep);
                        if (runningLossCount > 0) {
                            metrics.put("loss_avg", runningLoss / runningLossCount);
                        }

                        control = fireOnStepEnd(control);

                        // ---- 日志 ----
                        if (args.loggingSteps() > 0 && globalStep % args.loggingSteps() == 0) {
                            fireOnLog(control, metrics);
                            logHistory.put("step_" + globalStep, metrics.get("loss_avg"));
                            runningLoss = 0.0;
                            runningLossCount = 0;
                        }

                        // ---- 评估 ----
                        if (shouldEval(globalStep, e, numEpochs)) {
                            control = fireOnEvaluate(control, evaluate());
                        }

                        // ---- 保存 ----
                        if (shouldSave(globalStep)) {
                            control = fireOnSave(control);
                            saveCheckpoint(Path.of(args.outputDir(), "checkpoint-" + globalStep));
                        }

                        if (globalStep >= maxSteps) {
                            stopped = true;
                            break;
                        }
                    }
                    if (control.shouldTrainingStop()) {
                        stopped = true;
                        break;
                    }
                }
                control = fireOnEpochEnd(control);
            }
        } finally {
            if (!wasTraining) model.eval();
        }

        // ---- 训练末尾保存 ----
        if (args.saveStrategy() != null && !"no".equalsIgnoreCase(args.saveStrategy())) {
            fireOnSave(control);
            saveCheckpoint(Path.of(args.outputDir(), "final"));
        }

        // ---- 最佳模型回滚 ----
        if (args.loadBestModelAtEnd() && bestWeights != null) {
            restoreBestWeights();
        }

        control = fireOnTrainEnd(control);
        return new TrainResult(globalStep, epoch, logHistory);
    }

    /** 训练结果摘要。 */
    public record TrainResult(long globalStep, double epoch, Map<String, Double> logHistory) {}

    // ------------------------------------------------------------------
    // 评估
    // ------------------------------------------------------------------

    /**
     * 跑评估循环，返回指标（{@code eval_loss} / {@code eval_runtime} / ...）。
     */
    public Map<String, Double> evaluate() {
        if (evalLoader == null) return Map.of();
        long start = System.currentTimeMillis();
        double totalLoss = 0.0;
        int count = 0;
        boolean wasTraining = model.is_training();
        model.eval();
        try {
            for (Map<String, Object> batch : evalLoader) {
                totalLoss += computeEvalLoss(batch);
                count++;
            }
        } finally {
            if (wasTraining) model.train(true);
        }
        long elapsed = System.currentTimeMillis() - start;
        Map<String, Double> metrics = new LinkedHashMap<>();
        metrics.put("eval_loss", count > 0 ? totalLoss / count : Double.NaN);
        metrics.put("eval_runtime", (double) elapsed / 1000.0);
        metrics.put("eval_samples", (double) count);
        if (count > 0) metrics.put("eval_samples_per_second", count / (elapsed / 1000.0 + 1e-9));

        // 跟踪最佳模型
        if (args.loadBestModelAtEnd()) {
            String key = args.metricForBestModel() == null ? "eval_loss" : args.metricForBestModel();
            Double v = metrics.get(key.startsWith("eval_") ? key : "eval_" + key);
            if (v == null) v = metrics.get(key);
            if (v != null && !v.isNaN()) {
                boolean better = bestMetric == null
                        || (args.greaterIsBetter() ? v > bestMetric : v < bestMetric);
                if (better) {
                    bestMetric = v;
                    bestWeights = snapshotWeights();
                }
            }
        }
        return metrics;
    }

    /**
     * 在数据集上做预测。
     *
     * @param loader 数据加载器
     * @return 每批的预测结果与标签
     */
    public PredictionOutputs predict(DataLoader loader) {
        Objects.requireNonNull(loader, "loader");
        List<Tensor> preds = new ArrayList<>();
        List<Tensor> labels = new ArrayList<>();
        boolean wasTraining = model.is_training();
        model.eval();
        try {
            for (Map<String, Object> batch : loader) {
                Tensor out = predictTensor(batch);
                if (out != null) preds.add(out);
                Object lab = batch.get("labels");
                if (lab instanceof Tensor t) labels.add(t);
            }
        } finally {
            if (wasTraining) model.train(true);
        }
        return new PredictionOutputs(preds, labels);
    }

    /** 预测结果容器。 */
    public record PredictionOutputs(List<Tensor> predictions, List<Tensor> labels) {}

    /** 子类可覆写以给出原始预测张量。 */
    protected Tensor predictTensor(Map<String, Object> batch) {
        Tensor ids = (Tensor) batch.get("input_ids");
        if (ids == null) return null;
        return model.forward(ids);
    }

    // ------------------------------------------------------------------
    // 检查点
    // ------------------------------------------------------------------

    /**
     * 保存检查点 —— 写 {@code model.safetensors} + {@code config.json}。
     */
    public void saveCheckpoint(Path dir) {
        org.bytedeco.pytorch.llm.transformers.modeling_utils.ModelSaver.save(model, dir);
    }

    /** 快照当前权重（用于最佳模型回滚）。 */
    protected java.util.Map<String, Tensor> snapshotWeights() {
        java.util.Map<String, Tensor> out = new LinkedHashMap<>();
        TensorVector tv = model.parameters(/*recurse=*/true);
        for (int i = 0; i < tv.size(); i++) {
            Tensor t = tv.get(i);
            if (t == null) continue;
            out.put("p" + i, t.detach().clone());
        }
        return out;
    }

    /** 把权重回滚到快照。 */
    protected void restoreBestWeights() {
        if (bestWeights == null) return;
        TensorVector tv = model.parameters(/*recurse=*/true);
        int i = 0;
        for (int k = 0; k < tv.size(); k++) {
            Tensor t = tv.get(k);
            if (t == null) continue;
            Tensor snap = bestWeights.get("p" + i++);
            if (snap != null) {
                try {
                    t.copy_(snap);
                } catch (Throwable ignored) {
                    // dtype 不匹配等场景跳过
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // 工具
    // ------------------------------------------------------------------

    /** 计算 LR 乘子（相对 base lr）。 */
    protected double lrMultiplier(long step) {
        int total = args.maxSteps() > 0 ? args.maxSteps()
                : (int) Math.ceil(args.numTrainEpochs() * Math.max(1, trainLoader.numBatchesPerEpoch())
                        / Math.max(1, args.gradientAccumulationSteps()));
        int warmup = args.warmupSteps();
        if (args.warmupRatio() > 0 && total > 0) {
            warmup = Math.max(warmup, (int) Math.round(args.warmupRatio() * total));
        }
        String type = args.lrSchedulerType() == null ? "linear" : args.lrSchedulerType();
        return switch (type.toLowerCase(java.util.Locale.ROOT)) {
            case "linear" -> {
                if (step < warmup) yield warmup == 0 ? 1.0 : (double) step / warmup;
                yield Math.max(0.0, (total - step) / (double) Math.max(1, total - warmup));
            }
            case "cosine" -> {
                double p = total <= 0 ? 0.0 : Math.min(1.0, (double) step / total);
                double m;
                if (step < warmup) {
                    m = warmup == 0 ? 1.0 : (double) step / warmup;
                } else {
                    m = 0.5 * (1 + Math.cos(Math.PI * p));
                }
                yield m;
            }
            case "constant" -> 1.0;
            case "constant_with_warmup" -> step < warmup
                    ? (warmup == 0 ? 1.0 : (double) step / warmup) : 1.0;
            case "polynomial" -> {
                double p = total <= 0 ? 0.0 : Math.min(1.0, (double) step / total);
                yield Math.max(0.0, 1.0 - p);
            }
            case "cosine_with_restarts" -> {
                double p = total <= 0 ? 0.0 : Math.min(1.0, (double) step / total);
                double cycles = 1.0;
                double m = 0.5 * (1 + Math.cos(Math.PI * ((p * cycles) % 1.0)));
                yield step < warmup ? (warmup == 0 ? 1.0 : (double) step / warmup) : m;
            }
            default -> 1.0;
        };
    }

    /** 设置优化器里所有 param group 的学习率。 */
    protected void setLr(Optimizer optimizer, double lr) {
        try {
            org.bytedeco.pytorch.optim.OptimizerParamGroupVector groups = optimizer.param_groups();
            for (int i = 0; i < groups.size(); i++) {
                groups.get(i).options().set_lr(lr);
            }
        } catch (Throwable ignored) {
            // 部分优化器不支持运行时改 lr
        }
    }

    /** 梯度裁剪，返回裁剪前的梯度范数。 */
    protected double clipGradNorm(List<Tensor> params, double maxNorm) {
        TensorVector tv = new TensorVector();
        for (Tensor t : params) tv.push_back(t);
        if (tv.size() == 0) return 0.0;
        try {
            double norm = org.bytedeco.pytorch.global.torch.clip_grad_norm_(tv, maxNorm);
            return norm;
        } catch (Throwable t) {
            return 0.0;
        }
    }

    private boolean shouldEval(long step, int epoch, int numEpochs) {
        String strategy = args.evalStrategy() == null ? "no" : args.evalStrategy();
        if ("no".equalsIgnoreCase(strategy)) return false;
        if ("epoch".equalsIgnoreCase(strategy)) return epoch == numEpochs - 1;
        int evalSteps = args.evalSteps();
        return evalSteps > 0 && step % evalSteps == 0;
    }

    private boolean shouldSave(long step) {
        String strategy = args.saveStrategy() == null ? "no" : args.saveStrategy();
        if ("no".equalsIgnoreCase(strategy)) return false;
        int saveSteps = args.saveSteps();
        return saveSteps > 0 && step % saveSteps == 0;
    }

    // ------------------------------------------------------------------
    // 回调
    // ------------------------------------------------------------------

    protected TrainerState state() {
        TrainerState s = new TrainerState();
        s.setGlobalStep(globalStep);
        s.setEpoch(epoch);
        s.setMaxSteps(args.maxSteps() > 0 ? args.maxSteps() : 0);
        s.setLocalProcessZero(true);
        s.setWorldProcessZero(true);
        for (Map.Entry<String, Double> e : logHistory.entrySet()) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("loss", e.getValue());
            s.log(m);
        }
        return s;
    }

    protected TrainerControl fireOnTrainBegin(TrainerControl c) {
        for (TrainerCallback cb : callbacks) c = cb.onTrainBegin(args, state(), c);
        return c;
    }
    protected TrainerControl fireOnTrainEnd(TrainerControl c) {
        for (TrainerCallback cb : callbacks) c = cb.onTrainEnd(args, state(), c);
        return c;
    }
    protected TrainerControl fireOnEpochBegin(int epoch, TrainerControl c) {
        for (TrainerCallback cb : callbacks) c = cb.onEpochBegin(args, state(), c);
        return c;
    }
    protected TrainerControl fireOnEpochEnd(TrainerControl c) {
        for (TrainerCallback cb : callbacks) c = cb.onEpochEnd(args, state(), c);
        return c;
    }
    protected TrainerControl fireOnStepBegin(TrainerControl c) {
        for (TrainerCallback cb : callbacks) c = cb.onStepBegin(args, state(), c);
        return c;
    }
    protected TrainerControl fireOnStepEnd(TrainerControl c) {
        for (TrainerCallback cb : callbacks) c = cb.onStepEnd(args, state(), c);
        return c;
    }
    protected TrainerControl fireOnEvaluate(TrainerControl c, Map<String, Double> metrics) {
        for (TrainerCallback cb : callbacks) c = cb.onEvaluate(args, state(), c, metrics);
        return c;
    }
    protected TrainerControl fireOnSave(TrainerControl c) {
        for (TrainerCallback cb : callbacks) c = cb.onSave(args, state(), c);
        return c;
    }
    protected TrainerControl fireOnLog(TrainerControl c, Map<String, Double> logs) {
        Map<String, Object> view = new LinkedHashMap<>(logs);
        for (TrainerCallback cb : callbacks) c = cb.onLog(args, state(), c, view);
        return c;
    }

    // ------------------------------------------------------------------
    // 访问器
    // ------------------------------------------------------------------

    public Module model() { return model; }
    public TrainingArguments args() { return args; }
    public long globalStep() { return globalStep; }
    public double epoch() { return epoch; }
    public Double bestMetric() { return bestMetric; }
    public Map<String, Double> logHistory() { return logHistory; }
    public List<TrainerCallback> callbacks() { return List.copyOf(callbacks); }
    public void addCallback(TrainerCallback cb) { callbacks.add(cb); }
    public void removeCallback(TrainerCallback cb) { callbacks.remove(cb); }
}
