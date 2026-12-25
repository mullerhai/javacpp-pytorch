/*
 * Ported from torch-rechub-scala: torchrec/models/multi_task/SingleTaskModel.scala
 *
 * Single-Task Model (Independent Multi-Task) — no parameter sharing.
 */
package org.bytedeco.pytorch.recommend.models.multi_task;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.layers.EmbeddingLayer;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class SingleTaskModel extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int nTask;
    /**
     * Task-specific embedding layers.
     *
     * <p><b>修复说明</b>：早期版本用的是 {@code List<EmbeddingLayer> taskEmbeddings}
     * （普通 {@code ArrayList}）。问题在于：</p>
     * <ul>
     *   <li>{@code Module.to(device)} 只递归遍历 <b>registered</b> 的
     *       submodule / parameter / buffer。一个普通的 Java {@code List}
     *       字段对 libtorch 完全不可见，{@code .to(device)} 不会下探到里面。</li>
     *   <li>虽然这里同时调用了 {@code register_module("embedding_" + i, emb)}，
     *       但同一批子模块同时被两套容器管理，状态容易不一致。</li>
     * </ul>
     * <p>现在统一改用 {@link ModuleListImpl}，与 {@code taskBottoms} /
     * {@code taskTowers} 保持一致：三个列表都由 PyTorch 的
     * {@code ModuleList} 托管，{@code .to(device)}、{@code state_dict()}、
     * {@code train()/eval()} 都能正确递归下去。</p>
     */
    private final ModuleListImpl taskEmbeddings = new ModuleListImpl();
    private final ModuleListImpl taskBottoms = new ModuleListImpl();
    private final ModuleListImpl taskTowers = new ModuleListImpl();

    public SingleTaskModel(List<? extends Feature> features, List<String> taskNames) {
        this(features, taskNames, 8, new long[]{128L}, new long[]{64L}, 0.2f, DeviceSupport.backend());
    }

    public SingleTaskModel(List<? extends Feature> features, List<String> taskNames,
                           int embedDim, long[] bottomDims, long[] towerDims,
                           float dropout, String device) {
        super("SingleTaskModel");
        if (features == null || features.isEmpty()) {
            throw new IllegalArgumentException("features cannot be empty");
        }
        if (taskNames == null || taskNames.isEmpty()) {
            throw new IllegalArgumentException("taskNames cannot be empty");
        }

        List<Feature> featList = new ArrayList<>(features);
        this.nTask = taskNames.size();
        int inputDims = 0;
        for (Feature f : featList) inputDims += f.embedDim();

        long bottomLast = bottomDims[bottomDims.length - 1];

        for (int i = 0; i < nTask; i++) {
            EmbeddingLayer emb = new EmbeddingLayer(featList, embedDim, device);
            register_module("embedding_" + i, emb);
            // ★ 用 ModuleListImpl 托管，保证 .to(device) 递归生效 ★
            taskEmbeddings.push_back(emb);

            MLP bottom = new MLP(inputDims, bottomDims, bottomLast, "relu", dropout,
                    false, false, false, device);
            register_module("bottom_" + i, bottom);
            taskBottoms.push_back(bottom);

            MLP tower = new MLP(bottomLast, towerDims, 1L, "relu", dropout,
                    false, false, true, device);
            register_module("tower_" + i, tower);
            taskTowers.push_back(tower);
        }
    
        ConstructorArgs.record(this, "features", features, "taskNames", taskNames, "embedDim", embedDim, "bottomDims", bottomDims, "towerDims", towerDims, "dropout", dropout, "device", device);
    }

    public Tensor forward(Map<String, Tensor> x) {
        TensorVector outputs = new TensorVector();
        for (int i = 0; i < nTask; i++) {
            // ★ ModuleListImpl.get() 返回的是**裸基类 Module 包装**，
            //   Java 侧 getClass() 恒为 Module，直接强转会抛
            //   "class org.bytedeco.pytorch.nn.Module cannot be cast to EmbeddingLayer"。
            //   必须先用 ModuleAsHelper.recoverTyped() 找回具体的 Java peer。
            EmbeddingLayer emb = resolveEmbedding(i);
            Tensor embeddings = emb.forward(x, Collections.emptyMap(), true);
            Tensor bottomOut = taskBottoms.get(i).forward(embeddings);
            Tensor towerOut = taskTowers.get(i).forward(bottomOut);
            outputs.push_back(torch.sigmoid(towerOut));
        }
        return torch.cat(outputs, 1);
    }

    /**
     * 从 {@link ModuleListImpl} 里取回具体的 {@link EmbeddingLayer}。
     *
     * <p>{@code ModuleListImpl.get(i)} 返回的是 C++ 侧 {@code shared_ptr<Module>}
     * 的裸基类包装，Java 侧 {@code getClass()} 恒为 {@code Module}，
     * 直接强转抛 {@code ClassCastException}。
     * {@code ModuleAsHelper.recoverTyped()} 会按 native 指针地址在注册表里
     * 找回当初压栈时的那个 Java peer，从而恢复真实类型。</p>
     */
    private EmbeddingLayer resolveEmbedding(int idx) {
        Module raw = taskEmbeddings.get(idx);
        Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(raw);
        if (typed == null || typed.isNull()) {
            typed = raw;
        }
        if (typed instanceof EmbeddingLayer) {
            return (EmbeddingLayer) typed;
        }
        throw new IllegalStateException(
                "SingleTaskModel: taskEmbeddings[" + idx + "] 不是 EmbeddingLayer，实际为 "
                + typed.getClass().getName());
    }
}
