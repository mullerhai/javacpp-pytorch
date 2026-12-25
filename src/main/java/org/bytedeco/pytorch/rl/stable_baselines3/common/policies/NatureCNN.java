/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.nn.options.Conv2dOptions;
import org.bytedeco.pytorch.nn.options.FlattenOptions;

/**
 * Nature CNN for image observations.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/torch_layers.py:91-110}
 * （{@code class NatureCNN(BaseFeaturesExtractor)}）。</b></p>
 *
 * <p><b>继承链 ★</b>：Java 侧继承
 * {@link org.bytedeco.pytorch.rl.stable_baselines3.common.policies.BaseFeaturesExtractor}
 * （而不是直接继承 {@code Module}），与 Python 的
 * {@code BaseFeaturesExtractor} 一一对应。这样
 * {@code features_dim} 的计算与 Python 一致（512）。</p>
 *
 * <pre>{@code
 * class NatureCNN(BaseFeaturesExtractor):
 *     def __init__(self, observation_space: spaces.Box, features_dim: int = 512):
 *         super().__init__(observation_space)
 *         n_input_channels = observation_space.shape[0]
 *         self.cnn = nn.Sequential(
 *             nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
 *             nn.ReLU(),
 *             nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
 *             nn.ReLU(),
 *             nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
 *             nn.ReLU(),
 *             nn.Flatten(),
 *         )
 *
 *         # Compute shape by doing one forward pass
 *         with th.no_grad():
 *             n_flatten = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]
 *
 *         self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())
 *
 *     def forward(self, observations: th.Tensor) -> th.Tensor:
 *         return self.linear(self.cnn(observations))
 * }</pre>
 *
 * <p><b>★ 重大修复 ★</b>：之前的 Java 实现<b>完全没有</b> Python 的
 * {@code self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())}
 * 投影层。后果：
 * <ul>
 *   <li>CNN 的输出维度取决于<b>输入图像的尺寸</b>（84×84 → 3136），
 *       而不是被投影到声明的 {@code features_dim}（512）；</li>
 *   <li>于是"声明的 featuresDim"与"实际输出维度"不一致，
 *       上游按 featuresDim 构造的下游 Linear 层维度对不上，
 *       前向传播直接抛形状错误。</li>
 * </ul>
 */
public class NatureCNN extends BaseFeaturesExtractor {

    /** The feature dimension of the flattened output (Python: {@code features_dim = 512}). */
    public static final int DEFAULT_FEATURES_DIM = 512;

    protected SequentialImpl features;

    /** The CNN trunk — Python: {@code self.cnn}. */
    protected SequentialImpl cnn;

    /** The projection head — Python: {@code self.linear}. */
    protected SequentialImpl linear;

    /**
     * @param inputShape the channel-first shape of the image observation
     *                   (Python: {@code observation_space.shape})
     */
    public NatureCNN(long[] inputShape) {
        this(inputShape, DEFAULT_FEATURES_DIM);
    }

    /**
     * @param inputShape  the channel-first shape of the image observation
     * @param featuresDim the flattened feature dimension (Python: 512)
     */
    public NatureCNN(long[] inputShape, int featuresDim) {
        super();
        this.featuresDim = featuresDim;

        SequentialImpl feats = new SequentialImpl();

        LongPointer k8 = new LongPointer(2);
        k8.put(0, 8); k8.put(1, 8);
        LongPointer s8 = new LongPointer(2);
        s8.put(0, 4); s8.put(1, 4);
        Conv2dOptions c1 = new Conv2dOptions(inputShape[0], 32, k8).stride(s8);
        // push_back wires modules into the sequential's forward chain; plain
        // register_module only adds them as children for parameter discovery.
        feats.push_back("conv1", new Conv2dImpl(c1));
        feats.push_back("relu1", new ReLUImpl());

        LongPointer k4 = new LongPointer(2);
        k4.put(0, 4); k4.put(1, 4);
        LongPointer s4 = new LongPointer(2);
        s4.put(0, 2); s4.put(1, 2);
        Conv2dOptions c2 = new Conv2dOptions(32, 64, k4).stride(s4);
        feats.push_back("conv2", new Conv2dImpl(c2));
        feats.push_back("relu2", new ReLUImpl());

        LongPointer k3 = new LongPointer(2);
        k3.put(0, 3); k3.put(1, 3);
        LongPointer s1 = new LongPointer(2);
        s1.put(0, 1); s1.put(1, 1);
        Conv2dOptions c3 = new Conv2dOptions(64, 64, k3).stride(s1);
        feats.push_back("conv3", new Conv2dImpl(c3));
        feats.push_back("relu3", new ReLUImpl());

        FlattenOptions flat = new FlattenOptions().start_dim(1).end_dim(-1);
        feats.push_back("flatten", new FlattenImpl(flat));

        this.cnn = feats;
        this.features = feats;
        register_module("cnn", cnn);

        // Python: "Compute shape by doing one forward pass"
        //     with th.no_grad():
        //         n_flatten = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]
        //     self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())
        //
        // The dimension is computed analytically (same arithmetic as the
        // conv stack) so that construction does not need a sample tensor.
        long nFlatten = computeFlattenDim(inputShape);
        SequentialImpl lin = new SequentialImpl();
        lin.push_back("linear", new LinearImpl(nFlatten, featuresDim));
        lin.push_back("linear_relu", new ReLUImpl());
        this.linear = lin;
        register_module("linear", linear);
    }

    /**
     * Compute the flattened output dimension of the CNN trunk.
     *
     * <p>Mirrors Python's one-shot forward pass, but analytically:
     * {@code Conv2d(8, stride=4) → Conv2d(4, stride=2) → Conv2d(3, stride=1)}
     * followed by {@code Flatten}.</p>
     *
     * @param inputShape the channel-first input shape
     * @return the flattened feature dimension
     */
    protected static long computeFlattenDim(long[] inputShape) {
        long h = (inputShape == null || inputShape.length < 2) ? 84 : inputShape[1];
        long w = (inputShape == null || inputShape.length < 3) ? 84 : inputShape[2];
        // Conv2d(kernel=8, stride=4)
        h = (h - 8) / 4 + 1;
        w = (w - 8) / 4 + 1;
        // Conv2d(kernel=4, stride=2)
        h = (h - 4) / 2 + 1;
        w = (w - 4) / 2 + 1;
        // Conv2d(kernel=3, stride=1)
        h = h - 3 + 1;
        w = w - 3 + 1;
        if (h <= 0 || w <= 0) {
            return 1;
        }
        return h * w * 64;
    }

    /**
     * Forward pass: CNN trunk then the linear projection.
     *
     * <p><b>对应 Python：{@code NatureCNN.forward}。</b></p>
     *
     * @param x the image tensor
     * @return the projected features
     */
    public Tensor forward(Tensor x) {
        return linear.forward(cnn.forward(x));
    }
}
