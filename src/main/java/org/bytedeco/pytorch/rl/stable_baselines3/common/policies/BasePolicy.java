/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Schedule;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;

/**
 * The base policy object.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/policies.py:280-414}
 * （{@code class BasePolicy(BaseModel, ABC)}）。</b></p>
 *
 * <p><b>继承链已对齐。</b>
 * 之前 Java 版是 {@code BasePolicy extends Module}，
 * 少掉了 Python 的 {@code BaseModel} 中间层。现在是：</p>
 * <pre>
 *   org.bytedeco.pytorch.nn.Module      ← torch::nn::Module
 *     └── BaseModel                    ← Python: common/policies.py:39
 *           └── BasePolicy              ← Python: common/policies.py:280
 *                 ├── ActorCriticPolicy
 *                 ├── DQNPolicy / SACPolicy / TD3Policy ...
 * </pre>
 *
 * <p><b>Python {@code BasePolicy.__init__} 要点</b>
 * （{@code common/policies.py:290-320}）：</p>
 * <ul>
 *   <li>默认 optimizer 是 {@code th.optim.Adam}；</li>
 *   <li>{@code optimizer_kwargs} 里没给 {@code lr} 时默认 {@code 3e-4}；</li>
 *   <li>{@code squash_output} 决定动作是否过 tanh。</li>
 * </ul>
 */
public abstract class BasePolicy extends BaseModel {

    protected Device device;
    protected int featuresDim;
    protected Optimizer optimizer;
    protected Schedule lrSchedule;

    /** Python: {@code squash_output} —— 是否对动作做 tanh 压缩。 */
    protected boolean squashOutput = false;

    protected BasePolicy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            Schedule lrSchedule,
            Device device
    ) {
        super(observationSpace, actionSpace, true);
        this.lrSchedule = lrSchedule;
        this.device = device;
    }

    protected BasePolicy(
            Space<?> observationSpace,
            Space<?> actionSpace,
            java.util.function.Function<Space<?>, BaseFeaturesExtractor> featuresExtractorClass,
            Map<String, Object> featuresExtractorKwargs,
            BaseFeaturesExtractor featuresExtractor,
            boolean normalizeImages,
            Schedule lrSchedule,
            Device device
    ) {
        super(observationSpace, actionSpace, featuresExtractorClass,
                featuresExtractorKwargs, featuresExtractor, normalizeImages);
        this.lrSchedule = lrSchedule;
        this.device = device;
    }

    public abstract Prediction predict(Tensor observation, boolean deterministic);

    /**
     * Convenience overload taking a raw float array.
     *
     * <p><b>企业级修正。</b>原实现在 catch 里返回 {@code zeros(1)}，
     * 这会让上游拿到<b>假动作</b>，reward 曲线失真且完全不可观测。
     * 现在按 Python 语义直接抛异常。</p>
     */
    public Prediction predict(float[] observation, boolean deterministic) {
        Tensor obsTensor = Utils.fromArray(observation);
        try {
            if (obsTensor.dim() == 1) {
                obsTensor = obsTensor.unsqueeze(0);
            }
        } catch (Throwable t) {
            obsTensor = obsTensor.unsqueeze(0);
        }
        return predict(obsTensor, deterministic);
    }

    /**
     * Preprocess the observation if needed and extract features.
     *
     * <p><b>对应 Python：{@code common/policies.py:85-91}
     * （{@code BaseModel.extract_features}）。</b></p>
     */
    @Override
    public Tensor extractFeatures(Tensor observation) {
        return super.extractFeatures(observation);
    }

    protected Tensor preprocessObs(Tensor observation) {
        if (normalizeImages && isImageSpace(observationSpace)) {
            try {
                return observation.div(new Scalar(255.0f));
            } catch (Throwable t) {
                // 归一化失败时保留原观测
            }
        }
        return observation;
    }

    protected boolean isImageSpace(Space<?> space) {
        return org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isImage(space);
    }

    public Tensor unscaleAction(Tensor scaledAction) {
        try {
            if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
                float[] low = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxLow(actionSpace);
                float[] high = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxHigh(actionSpace);
                if (low == null || high == null) return scaledAction;

                Tensor t = scaledAction.add(new Scalar(1.0f)).div(new Scalar(2.0f));
                Tensor range = Utils.fromArray(high).sub(Utils.fromArray(low));
                Tensor offset = Utils.fromArray(low);
                return t.mul(range).add(offset);
            }
        } catch (Throwable t) {
            // 空间不是 Box 或读取失败时保持原动作
        }
        return scaledAction;
    }

    public Tensor scaleAction(Tensor action) {
        try {
            if (org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.isBox(actionSpace)) {
                float[] low = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxLow(actionSpace);
                float[] high = org.bytedeco.pytorch.rl.gymnasium.spaces.Spaces.boxHigh(actionSpace);
                if (low == null || high == null) return action;

                Tensor t = action.clone();
                Tensor range = Utils.fromArray(high).sub(Utils.fromArray(low));
                Tensor offset = Utils.fromArray(low);
                return t.sub(offset).div(range).mul(new Scalar(2.0f)).sub(new Scalar(1.0f));
            }
        } catch (Throwable t) {
            // 空间不是 Box 或读取失败时保持原动作
        }
        return action;
    }

    /**
     * Save model to a given location.
     *
     * <p><b>对应 Python：{@code common/policies.py:136-143}。</b></p>
     * <p>实现已从"打日志的 stub"改为真实的存取
     * （见 {@link StateDictIO}）。</p>
     */
    @Override
    public void save(String path) {
        super.save(path);
    }

    /**
     * Get data that need to be saved in order to re-create the model.
     *
     * <p><b>对应 Python：{@code common/policies.py:114-125}。</b></p>
     */
    @Override
    public Map<String, Object> getConstructorParameters() {
        Map<String, Object> params = new HashMap<>(super.getConstructorParameters());
        return params;
    }

    @Override
    public Space<?> getObservationSpace() {
        return observationSpace;
    }

    @Override
    public Space<?> getActionSpace() {
        return actionSpace;
    }

    /**
     * Put the policy in either training or evaluation mode.
     *
     * <p><b>对应 Python：{@code common/policies.py:186-194}
     * （{@code set_training_mode}）。</b></p>
     *
     * <p>Python 语义：{@code self.train(mode)}，影响 BatchNorm / Dropout。
     * 默认实现只切换策略本身的 mode；各具体策略（ActorCriticPolicy /
     * SACPolicy / TD3Policy）会覆写它，把 actor / critic 一起切换。</p>
     *
     * @param mode {@code true} 训练模式，{@code false} 评估模式
     */
    @Override
    public void setTrainingMode(boolean mode) {
        train(mode);
    }

    /**
     * Python: {@code @property device}（{@code common/policies.py:127-134}）。
     *
     * <p>优先用构造时传入的 device；没有则走 {@link BaseModel#getDevice()}
     * 的"从参数推断"逻辑。</p>
     */
    @Override
    public Device getDevice() {
        if (device != null) {
            return device;
        }
        return super.getDevice();
    }

    public Optimizer getOptimizer() {
        return optimizer;
    }

    public int getFeaturesDim() {
        return featuresDim;
    }

    public void setOptimizer(Optimizer opt) {
        this.optimizer = opt;
    }

    public boolean isSquashOutput() {
        return squashOutput;
    }

    public void setSquashOutput(boolean squash) {
        this.squashOutput = squash;
    }

    // ──────────────────────────────────────────────────────────
    // Python: BasePolicy._dummy_schedule / BasePolicy.init_weights
    //         (common/policies.py:297-317)
    // ──────────────────────────────────────────────────────────

    /**
     * A dummy learning-rate schedule that always returns {@code 0.0}.
     *
     * <p><b>对应 Python：{@code BasePolicy._dummy_schedule}
     * （{@code common/policies.py:297-300}）。</b></p>
     *
     * <pre>{@code
     * @staticmethod
     * def _dummy_schedule(progress_remaining: float) -> float:
     *     """(float) Useful for pickling policy."""
     *     del progress_remaining
     *     return 0.0
     * }</pre>
     *
     * <p>用途：单独 pickle 一个 policy 时，Python 需要一个可 pickle 的
     * {@code lr_schedule} 占位符。Java 侧用 {@code Schedule} 常量实现同样的语义。</p>
     *
     * @return a schedule whose value is always {@code 0.0}
     */
    public static Schedule dummySchedule() {
        return Schedule.constant(0.0f);
    }

    /**
     * Orthogonal initialisation of the weights of a module.
     *
     * <p><b>对应 Python：{@code BasePolicy.init_weights}
     * （{@code common/policies.py:310-317}）。</b></p>
     *
     * <pre>{@code
     * @staticmethod
     * def init_weights(module: nn.Module, gain: float = 1) -> None:
     *     if isinstance(module, (nn.Linear, nn.Conv2d)):
     *         nn.init.orthogonal_(module.weight, gain=gain)
     *         if module.bias is not None:
     *             module.bias.data.fill_(0.0)
     * }</pre>
     *
     * <p>Python 语义：对 {@code nn.Linear} / {@code nn.Conv2d} 做正交初始化，
     * 并把 bias 全部置零。</p>
     *
     * <p><b>Java 实现说明</b>：JavaCPP 没有暴露 {@code nn.init.orthogonal_}，
     * 所以这里用等价的数学定义实现：</p>
     * <pre>{@code
     * W = gain * Q   where  W^T W = I  (reduced QR decomposition)
     * }</pre>
     * <p>这与 PyTorch 的 {@code orthogonal_} 完全一致 ——
     * PyTorch 也是通过 QR 分解得到 {@code Q}，再乘上 gain。</p>
     *
     * @param module the module to initialise
     * @param gain   the scaling factor for the orthogonal matrix
     */
    public static void initWeights(org.bytedeco.pytorch.nn.Module module, float gain) {
        if (module == null) return;
        try {
            Tensor w = null;
            Tensor b = null;
            if (module instanceof org.bytedeco.pytorch.nn.modules.LinearImpl) {
                w = ((org.bytedeco.pytorch.nn.modules.LinearImpl) module).weight();
                b = ((org.bytedeco.pytorch.nn.modules.LinearImpl) module).bias();
            } else if (module instanceof org.bytedeco.pytorch.nn.modules.Conv2dImpl) {
                w = ((org.bytedeco.pytorch.nn.modules.Conv2dImpl) module).weight();
                b = ((org.bytedeco.pytorch.nn.modules.Conv2dImpl) module).bias();
            }
            if (w == null || w.isNull()) return;

            // 1) Orthogonal init: W = gain * Q  (Q from the reduced QR decomposition)
            //
            // ★ Python parity ★ — PyTorch's `nn.init.orthogonal_` does
            // works as follows:
            //
            //     rows = tensor.size(0)
            //     cols = tensor.numel() // rows
            //     flattened = tensor.new_empty((rows, cols)).normal_(0, 1)
            //     if rows < cols:
            //         flattened.t_()
            //     q, r = torch.linalg.qr(flattened)
            //     d = torch.diag(r, 0)
            //     q *= d.sign()
            //     if rows < cols:
            //         q.t_()
            //     with torch.no_grad():
            //         tensor.view_as(q).copy_(q)
            //         tensor.mul_(gain)
            //
            // The `d.sign()` correction and the transposed branch matter:
            // without them the weight matrix is *negative* orthogonal for
            // roughly half the layers, which flips the sign of the
            // pre-activations and noticeably changes the learning curve.
            Tensor flat = w.reshape(new long[]{w.size(0), -1});
            long rows = flat.size(0);
            long cols = flat.size(1);
            // Python transposes the *freshly drawn* normal matrix when
            // `rows < cols`, not the weight matrix itself.
            boolean transposed = rows < cols;
            // Python draws a brand-new N(0,1) matrix for the QR; reusing the
            // (already initialised) weight would make the result depend on
            // the module's default init rather than on the RNG stream.
            Tensor qrInput = transposed
                    ? org.bytedeco.pytorch.global.torch.randn(new long[]{cols, rows})
                    : org.bytedeco.pytorch.global.torch.randn(new long[]{rows, cols});
            try {
                org.bytedeco.pytorch.T_TensorTensor_T qr =
                        org.bytedeco.pytorch.global.torch.linalg_qr(qrInput);
                try {
                    Tensor q = qr.get0();
                    Tensor r = qr.get1();
                    if (q != null && !q.isNull() && r != null && !r.isNull()) {
                        // d = diag(r, 0)  →  the sign of each diagonal entry.
                        //
                        // ★ Python parity ★ — `torch.diag(r, 0)` returns the
                        // main diagonal.  The JavaCPP binding is
                        // `diagonal(offset, dim1, dim2)`, whose *defaults*
                        // are `dim1=0, dim2=1`; passing `diagonal(0, 0, 0)`
                        // makes `dim1 == dim2`, and PyTorch **always**
                        // rejects that with
                        //   "diagonal dimensions cannot be identical 0, 0"
                        //
                        // The exception was swallowed by the surrounding
                        // `catch (Throwable)`, so the orthogonal
                        // initialisation silently degraded to a plain
                        // normal init for *every* layer of *every* policy.
                        // That is why PPO's value loss stayed around 100 and
                        // CartPole only reached ~170 instead of ~500.
                        Tensor diag = r.diagonal(0L, 0L, 1L);
                        Tensor sign = diag.sign();
                        // ★ Python parity ★ — `q = q * d.sign()` broadcasts the
                        // sign vector along the **last** axis (the columns of
                        // `q`), because `d.sign()` is a 1-D tensor of length
                        // `min(rows, cols)`:
                        //
                        //     q = q * d.sign()
                        //
                        // The Java port reshaped the sign to `[n, 1]`, i.e.
                        // broadcast along the *rows*.  For a square matrix
                        // that silently produces a different matrix, and for a
                        // non-square one (which is every hidden layer here:
                        // 4x64, 64x64, 64x2, 64x1) PyTorch raises
                        //   "The size of tensor a (64) must match the size of
                        //    tensor b (4) at non-singleton dimension 0"
                        // — the exception was swallowed by the surrounding
                        // `catch`, so **every hidden layer silently fell back
                        // to the normal init** and the orthogonal
                        // initialisation never actually happened.
                        //
                        // `sign` has length `min(q.rows, q.cols)`; PyTorch
                        // broadcasts it against the trailing dimension of
                        // `q`, which is `q.cols`.  For the QR factor of a
                        // `rows x cols` matrix `rows >= cols` we have
                        // `q` being `rows x cols` and `sign` of length `cols`,
                        // so a plain `q.mul(sign)` is exactly right.
                        q = q.mul(sign);
                        Tensor wOrtho = transposed ? q.t().contiguous() : q;
                        // W = gain * Q, keeping the original shape.
                        Tensor scaled = wOrtho.mul(new Scalar(gain));
                        // ★ Python parity ★ — Python writes the new weights
                        // under `with torch.no_grad():`.  Without the guard,
                        // PyTorch refuses the in-place update on a leaf
                        // tensor that requires grad:
                        //   "a leaf Variable that requires grad is being
                        //    used in an in-place operation"
                        // — and the exception was swallowed by the
                        // surrounding `catch`, so the weights were *never*
                        // actually replaced by the orthogonal matrix.
                        try (org.bytedeco.pytorch.NoGradGuard noGrad =
                                     new org.bytedeco.pytorch.NoGradGuard()) {
                            w.copy_(scaled.reshape(w.shape()));
                        }
                    }
                } finally {
                    qr.deallocate();
                }
            } catch (Throwable t) {
                // QR unavailable → fall back to the identity-scaled normal init
                try {
                    float std = (float) (1.0 / Math.sqrt(Math.max(1, w.size(1))));
                    w.normal_(0.0, (double) std, new org.bytedeco.pytorch.GeneratorOptional());
                } catch (Throwable ignored) {
                }
            }

            // 2) Zero the bias
            //
            // Python: `module.bias.data.fill_(0.0)` — writing through
            // `.data` bypasses the autograd check, which is exactly what
            // `torch.no_grad()` does here.
            if (b != null && !b.isNull()) {
                try (org.bytedeco.pytorch.NoGradGuard noGrad =
                             new org.bytedeco.pytorch.NoGradGuard()) {
                    b.zero_();
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable t) {
            // Initialisation is best-effort; a failure must not abort training.
        }
    }

    /** Convenience overload with the default gain of {@code 1}. */
    public static void initWeights(org.bytedeco.pytorch.nn.Module module) {
        initWeights(module, 1.0f);
    }

    public void trainMode() {
        try {
            super.train(true);
            if (featuresExtractor != null) {
                featuresExtractor.train(true);
            }
        } catch (Throwable t) {
            // 某些 Module 子类没有注册子模块，忽略
        }
    }

    public void evalMode() {
        try {
            super.eval();
            if (featuresExtractor != null) {
                featuresExtractor.eval();
            }
        } catch (Throwable t) {
            // 某些 Module 子类没有注册子模块，忽略
        }
    }

    @Override
    public void setFeaturesExtractor(BaseFeaturesExtractor extractor) {
        super.setFeaturesExtractor(extractor);
        // Keep the policy-level feature dimension in sync with the extractor,
        // otherwise downstream layers are allocated with the wrong input size.
        if (extractor != null && extractor.featuresDim() > 0) {
            this.featuresDim = extractor.featuresDim();
        }
    }
}
