/*
 * Ported from torch-rechub-scala: torchrec/models/ranking/EDCN.scala
 *
 * Enhanced Deep & Cross Network with Bridge and Regulation (EDCN, KDD'2021).
 * //    private final List<CrossLayer> crossLayers = new ArrayList<>();
//    private final List<MLP> mlps = new ArrayList<>();
//    private final List<BridgeModule> bridges = new ArrayList<>();
* //    private final ModuleListImpl regulationModules = new ModuleListImpl(); //  - ranking/EDCN : RuntimeException: Module::forward_tuple_tensor_tensor(input) is not implemented for RegulationModule Exception raised from forward_tuple_tensor_tensor at /Users/muller/Documents/code/rust/javacpp-presets/pytorch/cppbuild/macosx-arm64/pytorch/torch/include/to...

 * Reference: https://dlp-kdd.github.io/assets/pdf/DLP-KDD_2021_paper_12.pdf
 */
package org.bytedeco.pytorch.recommend.models.ranking;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.T_TensorTensor_T;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.layers.CrossLayer;
import org.bytedeco.pytorch.recommend.basic.layers.EmbeddingLayer;
import org.bytedeco.pytorch.recommend.basic.layers.LR;
import org.bytedeco.pytorch.recommend.basic.layers.MLP;
import org.bytedeco.pytorch.recommend.basic.layers.RegulationModule;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class EDCN extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int numFields;
    private final int dims;
    private final int nCrossLayers;
    private final EmbeddingLayer embedding;

    // ★★★ 模型结构：只用 ModuleListImpl，不保留任何 Java layer 数组 ★★★
    //
    // 【曾经的 workaround 与它的误诊】
    // 之前同时持有 RegulationModule[] / CrossLayer[] / MLP[] / BridgeModule[]
    // 四个数组，理由是「ModuleListImpl.get(i) 返回裸 Module peer，
    // forwardT_TensorTensor_T 落不到 Java 子类覆写」。
    // 但真正的根因在框架层：
    //
    //   preset 注册的是 Info("torch::nn::ModuleListImpl::operator[]")，
    //   而 JavaCPP Parser 查找的 key 是 "...::operator []"（**中间有空格**，
    //   来自 Parser.operator() 把 '[' ']' 原样拼回）。
    //   InfoMap.get() 是精确 key 查找，normalize 不会去掉这个空格
    //   -> key 永不命中 -> get() 的 javaText 包装被静默丢弃
    //   -> get(i) 只能返回裸 Module peer。
    //
    // 框架层修好之后（见 presets/torch.java 里 operator [] 的 Info key）：
    //   get(i) 直接返回**带 Java 具体类型**的 peer
    //     -> forwardT_TensorTensor_T 的 Java 虚分派自然命中
    //        RegulationModule 的覆写
    //     -> forward(Tensor, Tensor) 自然命中 CrossLayer / MLP 的覆写
    //     -> 模型层只剩 ModuleListImpl 一层，与 PyTorch 语义完全一致。
    //
    // 【保持模型结构的收益】
    //   * named_modules() / named_parameters() 层级正确；
    //   * state_dict 的 key 路径与 Python 版一致（cross_0.… / mlp_0.…）；
    //   * .to(device) 递归搬运参数只走 ModuleList 一条路径。
    private final ModuleListImpl regulationModules = new ModuleListImpl();
    private final ModuleListImpl crossLayers = new ModuleListImpl();
    private final ModuleListImpl mlps = new ModuleListImpl();
    private final ModuleListImpl bridges = new ModuleListImpl();

    private final LR finalLinear;

    public EDCN(List<? extends Feature> features) {
        this(features, 3, defaultMlpParams(), "hadamard_product", true, 1.0f, DeviceSupport.backend());
    }

    public EDCN(List<? extends Feature> features, int nCrossLayers, Map<String, Object> mlpParams,
                String bridgeType, boolean useRegulationModule, float temperature, String device) {
        super("EDCN");
        if (features == null || features.isEmpty()) {
            throw new IllegalArgumentException("EDCN: features cannot be empty");
        }
        if (nCrossLayers <= 0) {
            throw new IllegalArgumentException("EDCN: nCrossLayers must be > 0, got " + nCrossLayers);
        }
        List<String> allowed = Arrays.asList(
                "hadamard_product", "pointwise_addition", "concatenation", "attention_pooling");
        if (!allowed.contains(bridgeType)) {
            throw new IllegalArgumentException("EDCN: bridgeType '" + bridgeType + "' not supported");
        }

        List<Feature> featList = new ArrayList<>(features);
        this.numFields = featList.size();
        int d = 0;
        int[] feaDimsArr = new int[featList.size()];
        for (int i = 0; i < featList.size(); i++) {
            feaDimsArr[i] = featList.get(i).embedDim();
            d += feaDimsArr[i];
        }
        this.dims = d;
        this.nCrossLayers = nCrossLayers;

        this.embedding = new EmbeddingLayer(featList, 8, device);
        register_module("embedding", embedding);

        if (mlpParams == null) {
            mlpParams = defaultMlpParams();
        }
        String activation = mlpParams.containsKey("activation")
                ? mlpParams.get("activation").toString() : "relu";
        float dropout = mlpParams.containsKey("dropout")
                ? ((Number) mlpParams.get("dropout")).floatValue() : 0.2f;

        for (int i = 0; i < nCrossLayers; i++) {
            CrossLayer crossLayer = new CrossLayer(dims, device);
            register_module("cross_" + i, crossLayer);
            crossLayers.insert(i, crossLayer);

            // Python: mlp dims forced to [dims, dims], outputLayer=false
            MLP mlp = new MLP(dims, new long[]{dims, dims}, dims, activation, dropout,
                    false, false, false, device);
            register_module("mlp_" + i, mlp);
            mlps.insert(i, mlp);

            BridgeModule bridge = new BridgeModule(dims, bridgeType, device);
            register_module("bridge_" + i, bridge);
            bridges.insert(i, bridge);

            RegulationModule reg = new RegulationModule(numFields, feaDimsArr, temperature, useRegulationModule);
            register_module("regulation_" + i, reg);
            regulationModules.insert(i, reg);
        }

        this.finalLinear = new LR(dims * 3L, false, device);
        register_module("final_linear", finalLinear);
    
        ConstructorArgs.record(this, "features", features, "nCrossLayers", nCrossLayers, "mlpParams", mlpParams, "bridgeType", bridgeType, "useRegulationModule", useRegulationModule, "temperature", temperature, "device", device);
}

    private static Map<String, Object> defaultMlpParams() {
        Map<String, Object> m = new HashMap<>();
        m.put("dims", Arrays.asList(256L, 128L));
        m.put("activation", "relu");
        m.put("dropout", 0.2f);
        return m;
    }

    public Tensor forward(Map<String, Tensor> sparseFeats) {
        Tensor embedX = embedding.forward(sparseFeats, java.util.Collections.emptyMap(), true); // (B, dims)

        // ModuleListImpl.get(i) 已由框架层修好：返回带 Java 具体类型的 peer，
        // 所以 forwardT_TensorTensor_T 的虚分派自然命中 RegulationModule 的覆写。
        T_TensorTensor_T firstReg = regulationModules.get(0).forwardT_TensorTensor_T(embedX);
        Tensor crossI = firstReg.get0();
        Tensor deepI = firstReg.get1();
        Tensor cross0 = crossI;
        Tensor bridgeI = crossI.clone();

        for (int i = 0; i < nCrossLayers; i++) {
            if (i > 0) {
                T_TensorTensor_T reg = regulationModules.get(i).forwardT_TensorTensor_T(bridgeI);
                crossI = reg.get0();
                deepI = reg.get1();
            }
            crossI = crossI.add(crossLayers.get(i).forward(cross0, crossI));
            deepI = mlps.get(i).forward(deepI);
            bridgeI = bridges.get(i).forward(crossI, deepI);
        }

        TensorVector vec = new TensorVector();
        vec.push_back(crossI);
        vec.push_back(deepI);
        vec.push_back(bridgeI);
        Tensor xStack = torch.cat(vec, 1L);
        Tensor y = finalLinear.forward(xStack);
        return torch.sigmoid(y.squeeze(1));
    }
}
