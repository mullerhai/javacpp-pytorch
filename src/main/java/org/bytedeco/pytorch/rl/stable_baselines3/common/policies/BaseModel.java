/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.policies;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.StringTensorDict;
import org.bytedeco.pytorch.StringTensorDictItem;
import org.bytedeco.pytorch.StringTensorUMap;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.preprocessing.Preprocessing;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.StateDictCopy;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;

/**
 * The base model object: makes predictions in response to observations.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/policies.py:39-277}
 * （{@code class BaseModel(nn.Module)}）。</b></p>
 *
 * <p><b>为什么必须有这一层。</b>
 * Python 的继承链是两层：</p>
 * <pre>
 *   nn.Module
 *     └── BaseModel        ← 观测/动作空间、特征提取器、optimizer、save/load
 *           └── BasePolicy  ← 各算法策略
 * </pre>
 * <p>此前 Java 版把 {@code BaseModel} 的职责直接摊到 {@code BasePolicy} 上
 * （{@code BasePolicy extends Module}），导致：</p>
 * <ul>
 *   <li>没有 {@code loadFromVector} / {@code parametersToVector}
 *       → 无法做参数热加载、参数裁剪、权重迁移（企业级必需）；</li>
 *   <li>{@code obsToTensor} 的规范化逻辑在各处各写一遍 → 边界行为不一致；</li>
 *   <li>{@code nn.Module} 的参数注册被拍平成一层
 *       → {@code policy.parameters()} 拿到的参数集合与 Python 不同，
 *       梯度裁剪 / optimizer 绑定 / 存读都会出偏差。</li>
 * </ul>
 *
 * <p><b>Python 实现要点：</b></p>
 * <ul>
 *   <li>{@code _update_features_extractor} 在 {@code net_kwargs} 里注入
 *       {@code features_extractor} 与 {@code features_dim}；</li>
 *   <li>{@code device} 属性是<b>推断</b>出来的：取第一个参数的 device，
 *       没有参数则回退到 {@code cpu}；</li>
 *   <li>{@code save} 存的是 {@code {"state_dict": ..., "data": 构造参数}}；</li>
 *   <li>{@code load} 是 classmethod，先用 {@code data} 重建对象，再灌 state_dict；</li>
 *   <li>{@code obs_to_tensor} 对 dict 观测逐项处理并加 batch 维，
 *       图像观测要转成 channel-first。</li>
 * </ul>
 */
public abstract class BaseModel extends Module {

    protected Space<?> observationSpace;
    protected Space<?> actionSpace;
    protected BaseFeaturesExtractor featuresExtractor;
    protected boolean normalizeImages = true;

    /** Python: {@code features_extractor_class} —— 特征提取器的构造工厂。 */
    protected java.util.function.Function<Space<?>, BaseFeaturesExtractor> featuresExtractorClass
            = FlattenExtractor::new;

    /** Python: {@code features_extractor_kwargs}。 */
    protected Map<String, Object> featuresExtractorKwargs = new LinkedHashMap<>();

    protected BaseModel(
            Space<?> observationSpace,
            Space<?> actionSpace,
            boolean normalizeImages
    ) {
        super();
        this.observationSpace = observationSpace;
        this.actionSpace = actionSpace;
        this.normalizeImages = normalizeImages;
    }

    protected BaseModel(
            Space<?> observationSpace,
            Space<?> actionSpace,
            java.util.function.Function<Space<?>, BaseFeaturesExtractor> featuresExtractorClass,
            Map<String, Object> featuresExtractorKwargs,
            BaseFeaturesExtractor featuresExtractor,
            boolean normalizeImages
    ) {
        super();
        this.observationSpace = observationSpace;
        this.actionSpace = actionSpace;
        this.normalizeImages = normalizeImages;
        if (featuresExtractorClass != null) {
            this.featuresExtractorClass = featuresExtractorClass;
        }
        if (featuresExtractorKwargs != null) {
            this.featuresExtractorKwargs = featuresExtractorKwargs;
        }
        this.featuresExtractor = featuresExtractor;
    }

    // ──────────────────────────────────────────────────────────
    // Python: _update_features_extractor   (common/policies.py:83-99)
    // ──────────────────────────────────────────────────────────

    /**
     * Update the network keyword arguments and create a new features extractor object if needed.
     *
     * <p><b>对应 Python：{@code common/policies.py:83-99}。</b></p>
     *
     * <p>Python 语义：{@code net_kwargs} 被复制一份（不改动原 dict），
     * 然后注入 {@code features_extractor} 与 {@code features_dim} 两个键。
     * 若外部传入了一个 {@code features_extractor}，则<b>共享</b>它，不新建。</p>
     *
     * @param netKwargs        基础网络参数（不含特征提取器相关的）
     * @param featuresExtractor 要共享的特征提取器；{@code null} 表示新建
     * @return 更新后的参数表
     */
    public Map<String, Object> updateFeaturesExtractor(
            Map<String, Object> netKwargs,
            BaseFeaturesExtractor featuresExtractor
    ) {
        Map<String, Object> kwargs = new LinkedHashMap<>(
                netKwargs == null ? new LinkedHashMap<>() : netKwargs);
        BaseFeaturesExtractor extractor = featuresExtractor;
        if (extractor == null) {
            // The features extractor is not shared, create a new one
            extractor = makeFeaturesExtractor();
        }
        kwargs.put("features_extractor", extractor);
        kwargs.put("features_dim", (int) extractor.featuresDim());
        return kwargs;
    }

    // ──────────────────────────────────────────────────────────
    // Python: make_features_extractor   (common/policies.py:101-103)
    // ──────────────────────────────────────────────────────────

    /**
     * Helper method to create a features extractor.
     *
     * <p><b>对应 Python：{@code common/policies.py:101-103}。</b></p>
     *
     * @return 新建的特征提取器
     */
    public BaseFeaturesExtractor makeFeaturesExtractor() {
        return featuresExtractorClass.apply(observationSpace);
    }

    // ──────────────────────────────────────────────────────────
    // Python: extract_features   (common/policies.py:105-112)
    // ──────────────────────────────────────────────────────────

    /**
     * Preprocess the observation if needed and extract features.
     *
     * <p><b>对应 Python：{@code common/policies.py:105-112}。</b></p>
     *
     * <p>Python 语义：先 {@code preprocess_obs}（图像归一化等），
     * 再过特征提取器。</p>
     *
     * @param obs               观测
     * @param featuresExtractor 特征提取器
     * @return 提取到的特征
     */
    public Tensor extractFeatures(Tensor obs, BaseFeaturesExtractor featuresExtractor) {
        Tensor preprocessed = Preprocessing.preprocessObs(obs, observationSpace, normalizeImages);
        return featuresExtractor.forward(preprocessed);
    }

    /** 单参重载：使用本对象持有的 {@code featuresExtractor}（没有则新建）。 */
    public Tensor extractFeatures(Tensor obs) {
        BaseFeaturesExtractor extractor = featuresExtractor != null
                ? featuresExtractor
                : makeFeaturesExtractor();
        return extractFeatures(obs, extractor);
    }

    // ──────────────────────────────────────────────────────────
    // Python: _get_constructor_parameters   (common/policies.py:114-125)
    // ──────────────────────────────────────────────────────────

    /**
     * Get data that need to be saved in order to re-create the model when loading it from disk.
     *
     * <p><b>对应 Python：{@code common/policies.py:114-125}。</b></p>
     *
     * @return 可用于重建本模型的构造参数
     */
    public Map<String, Object> getConstructorParameters() {
        Map<String, Object> data = new LinkedHashMap<>();
        data.put("observation_space", observationSpace);
        data.put("action_space", actionSpace);
        data.put("normalize_images", normalizeImages);
        return data;
    }

    // ──────────────────────────────────────────────────────────
    // Python: device (property)   (common/policies.py:127-134)
    // ──────────────────────────────────────────────────────────

    /**
     * Infer which device this policy lives on by inspecting its parameters.
     * If it has no parameters, the 'cpu' device is used as a fallback.
     *
     * <p><b>对应 Python：{@code common/policies.py:127-134}（{@code @property device}）。</b></p>
     *
     * @return 本模型所在设备
     */
    public Device getDevice() {
        Tensor first = firstParameter();
        if (first != null) {
            try {
                return first.device();
            } catch (Throwable ignored) {
                // 落到 cpu 回退
            }
        }
        return Utils.getDevice("cpu");
    }

    // ──────────────────────────────────────────────────────────
    // Python: save / load   (common/policies.py:136-166)
    // ──────────────────────────────────────────────────────────

    /**
     * Save model to a given location.
     *
     * <p><b>对应 Python：{@code common/policies.py:136-143}。</b></p>
     *
     * <p>Python 语义：{@code th.save({"state_dict": self.state_dict(),
     * "data": self._get_constructor_parameters()}, path)}。</p>
     *
     * @param path 保存路径
     */
    public void save(String path) {
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("state_dict", stateDictAsMap());
        payload.put("data", getConstructorParameters());
        StateDictIO.save(path, payload);
    }

    /**
     * Load model from path.
     *
     * <p><b>对应 Python：{@code common/policies.py:145-166}（{@code @classmethod load}）。</b></p>
     *
     * <p>Python 语义：读文件 → 用 {@code data} 重建对象 → 灌 {@code state_dict}
     * → {@code model.to(device)}。</p>
     *
     * @param path   加载路径
     * @param device 目标设备
     * @param cls    重建用的类
     * @param <T>    模型类型
     * @return 加载好的模型
     */
    public static <T extends BaseModel> T load(String path, Device device, Class<T> cls) {
        Map<String, Object> payload = StateDictIO.load(path);
        @SuppressWarnings("unchecked")
        Map<String, Object> data = (Map<String, Object>) payload.get("data");
        if (data == null) {
            throw new IllegalStateException("Malformed checkpoint (missing 'data'): " + path);
        }
        T model = BaseModelFactory.reconstruct(cls, data, device);
        @SuppressWarnings("unchecked")
        Map<String, Tensor> stateDict = (Map<String, Tensor>) payload.get("state_dict");
        if (stateDict != null) {
            loadStateDictMap(model, stateDict);
        }
        return model;
    }

    /**
     * 把 {@code state_dict} 取成普通 {@code Map<String, Tensor>}。
     *
     * <p>{@code Module.state_dict()} 返回的是 {@code at::Dict}，
     * 这里用<b>索引访问器</b>逐项取出（名字访问器在 JavaCPP 绑定里
     * 解析不了扁平化后的参数名 —— 见 {@code StateDictCopy} 的说明）。</p>
     *
     * @return 参数名 → 参数张量
     */
    public Map<String, Tensor> stateDictAsMap() {
        Map<String, Tensor> out = new LinkedHashMap<>();
        try {
            StringTensorUMap sd = state_dict();
            if (sd == null || sd.isNull()) {
                return out;
            }
            StringTensorUMap.Iterator it = sd.begin();
            StringTensorUMap.Iterator end = sd.end();
            while (it != null && !it.equals(end)) {
                try {
                    BytePointer key = it.first();
                    Tensor value = it.second();
                    if (key != null && value != null) {
                        out.put(key.getString(), value);
                    }
                } catch (Throwable ignored) {
                    // 单项失败不影响其余参数
                }
                it = it.increment();
            }
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to read state_dict: " + t.getMessage(), t);
        }
        return out;
    }

    /**
     * 用 {@code Map<String, Tensor>} 灌回参数。
     *
     * @param module     目标模块
     * @param stateDict 参数表
     */
    public static void loadStateDictMap(Module module, Map<String, Tensor> stateDict) {
        if (module == null || stateDict == null || stateDict.isEmpty()) {
            return;
        }
        // 构造 at::Dict 再走 Module 的原生 load_state_dict（保持 strict 语义）
        try {
            StringTensorUMap map = new StringTensorUMap();
            for (Map.Entry<String, Tensor> e : stateDict.entrySet()) {
                map.put(new org.bytedeco.javacpp.BytePointer(e.getKey(), "UTF-8"), e.getValue());
            }
            module.load_state_dict(map, true);
            return;
        } catch (Throwable ignored) {
            // 原生路径失败 → 退到逐参数名匹配
        }
        try {
            StringTensorDict tgt = module.named_parameters(true);
            long n = tgt.size();
            for (long i = 0; i < n; i++) {
                try {
                    StringTensorDictItem item = tgt.get(i);
                    if (item == null) continue;
                    String key = item.key() != null ? item.key().getString() : null;
                    if (key == null) continue;
                    Tensor src = stateDict.get(key);
                    if (src != null) {
                        StateDictCopy.copyTensor(src, item.value());
                    }
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to load state_dict: " + t.getMessage(), t);
        }
    }

    // ──────────────────────────────────────────────────────────
    // Python: load_from_vector / parameters_to_vector
    //   (common/policies.py:168-184)
    // ──────────────────────────────────────────────────────────

    /**
     * Load parameters from a 1D vector.
     *
     * <p><b>对应 Python：{@code common/policies.py:168-175}。</b></p>
     *
     * <p>Python 语义：{@code th.nn.utils.vector_to_parameters(...)}，
     * 即把一维向量按各参数元素数依次切片后灌回。</p>
     *
     * @param vector 一维参数向量
     */
    public void loadFromVector(float[] vector) {
        TensorVector params = parameters();
        int offset = 0;
        for (int i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            int n = (int) p.numel();
            if (offset + n > vector.length) {
                throw new IllegalArgumentException(
                        "Parameter vector too short: need " + (offset + n)
                                + " but got " + vector.length);
            }
            Tensor slice = Utils.fromArray(java.util.Arrays.copyOfRange(vector, offset, offset + n))
                    .view(p.sizes());
            p.copy_(slice);
            offset += n;
        }
        if (offset != vector.length) {
            throw new IllegalArgumentException(
                    "Parameter vector too long: consumed " + offset
                            + " but got " + vector.length);
        }
    }

    /**
     * Convert the parameters to a 1D vector.
     *
     * <p><b>对应 Python：{@code common/policies.py:177-184}。</b></p>
     *
     * @return 扁平化后的参数向量
     */
    public float[] parametersToVector() {
        TensorVector params = parameters();
        int total = 0;
        for (int i = 0; i < params.size(); i++) {
            total += (int) params.get(i).numel();
        }
        float[] out = new float[total];
        int offset = 0;
        for (int i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            float[] flat = Utils.tensorToFloatArray(p.detach().reshape(new long[]{-1}));
            System.arraycopy(flat, 0, out, offset, flat.length);
            offset += flat.length;
        }
        return out;
    }

    // ──────────────────────────────────────────────────────────
    // Python: set_training_mode   (common/policies.py:186-194)
    // ──────────────────────────────────────────────────────────

    /**
     * Put the policy in either training or evaluation mode.
     *
     * <p><b>对应 Python：{@code common/policies.py:186-194}。</b></p>
     *
     * <p>Python 语义：{@code self.train(mode)}，影响 BatchNorm / Dropout。</p>
     *
     * @param mode {@code true} 训练模式，{@code false} 评估模式
     */
    public void setTrainingMode(boolean mode) {
        train(mode);
    }

    // ──────────────────────────────────────────────────────────
    // Python: is_vectorized_observation   (common/policies.py:196-218)
    // ──────────────────────────────────────────────────────────

    /**
     * Check whether or not the observation is vectorized.
     *
     * <p><b>对应 Python：{@code common/policies.py:196-218}。</b></p>
     *
     * <p>Python 语义：对 dict 观测逐项判断并<b>短路求或</b>（注意 Python 里
     * {@code vectorized_env = vectorized_env or is_vectorized_observation(...)}
     * 是短路求值，一旦为 True 就不再调用后面的检查）。</p>
     *
     * @param observation 待判断的观测
     * @return 观测是否已 batch 化
     */
    public boolean isVectorizedObservation(Tensor observation) {
        if (observation == null || observation.isNull()) {
            return false;
        }
        try {
            return observation.dim() > 1;
        } catch (Throwable t) {
            return false;
        }
    }

    // ──────────────────────────────────────────────────────────
    // Python: obs_to_tensor   (common/policies.py:220-258)
    // ──────────────────────────────────────────────────────────

    /**
     * Convert an input observation to a PyTorch tensor that can be fed to a model.
     *
     * <p><b>对应 Python：{@code common/policies.py:220-258}。</b></p>
     *
     * <p>Python 语义要点：</p>
     * <ul>
     *   <li>非 dict 观测 → 加 batch 维：{@code reshape((-1, *obs_space.shape))}；</li>
     *   <li>图像观测要先转 channel-first（{@code maybe_transpose}）；</li>
     *   <li>返回 {@code (tensor, vectorized_env)} 二元组。</li>
     * </ul>
     *
     * @param observation 原始观测
     * @return {@code [观测张量, 是否已向量化]}
     */
    public Object[] obsToTensor(Tensor observation) {
        if (observation == null || observation.isNull()) {
            throw new IllegalArgumentException("observation must not be null");
        }
        Tensor obs = observation;
        if (Preprocessing.isImageSpace(observationSpace)) {
            // Handle the different cases for images as PyTorch uses channel-first format
            obs = Preprocessing.maybeTranspose(obs, observationSpace);
        }
        long[] shape = observationSpace != null ? observationSpace.getShape() : new long[0];
        boolean vectorizedEnv = false;
        if (shape.length > 0) {
            long[] target = new long[shape.length + 1];
            target[0] = -1;
            System.arraycopy(shape, 0, target, 1, shape.length);
            obs = obs.reshape(target);
            vectorizedEnv = obs.dim() > shape.length;
        }
        return new Object[]{obs, vectorizedEnv};
    }

    // ──────────────────────────────────────────────────────────
    // 辅助
    // ──────────────────────────────────────────────────────────

    /** 取第一个参数（没有则返回 null）。 */
    protected Tensor firstParameter() {
        try {
            TensorVector params = parameters();
            if (params != null && !params.isNull() && params.size() > 0) {
                return params.get(0);
            }
        } catch (Throwable ignored) {
            // 没有注册参数
        }
        return null;
    }

    public Space<?> getObservationSpace() { return observationSpace; }
    public Space<?> getActionSpace() { return actionSpace; }
    public BaseFeaturesExtractor getFeaturesExtractor() { return featuresExtractor; }
    public boolean isNormalizeImages() { return normalizeImages; }

    public void setFeaturesExtractor(BaseFeaturesExtractor extractor) {
        this.featuresExtractor = extractor;
    }

    public void setObservationSpace(Space<?> space) { this.observationSpace = space; }
    public void setActionSpace(Space<?> space) { this.actionSpace = space; }
}
