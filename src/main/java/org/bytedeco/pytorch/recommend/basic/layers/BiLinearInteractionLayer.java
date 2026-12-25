/*
 * Ported from torch-rechub-scala: torchrec/basic/layers/BiLinearInteractionLayer.scala
 *
 * Bilinear feature interaction (FFM-style / FiBiNet).
 * bilinearType: field_all | field_each | field_interaction
 */
package org.bytedeco.pytorch.recommend.basic.layers;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;

import java.util.ArrayList;
import java.util.List;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class BiLinearInteractionLayer extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final long inputDim;
    private final int numFields;
    private final String bilinearType;
    private final int[][] pairs;
    private final ModuleListImpl bilinearLayers = new ModuleListImpl();
//    private final List<LinearImpl> bilinearLayers = new ArrayList<>();

    public BiLinearInteractionLayer(long inputDim, int numFields) {
        this(inputDim, numFields, "field_interaction", DeviceSupport.backend());
    }

    public BiLinearInteractionLayer(long inputDim, int numFields, String bilinearType) {
        this(inputDim, numFields, bilinearType, DeviceSupport.backend());
    }

    public BiLinearInteractionLayer(long inputDim, int numFields, String bilinearType, String device) {
        super("BiLinearInteractionLayer");
        if (numFields < 2) {
            throw new IllegalArgumentException(
                    "BiLinearInteractionLayer needs numFields >= 2, got " + numFields);
        }
        this.inputDim = inputDim;
        this.numFields = numFields;
        this.bilinearType = bilinearType;

        List<int[]> pairList = new ArrayList<>();
        for (int i = 0; i < numFields; i++) {
            for (int j = i + 1; j < numFields; j++) {
                pairList.add(new int[]{i, j});
            }
        }
        this.pairs = pairList.toArray(new int[0][]);

        // Skip Module.to(device) for bias=false LinearImpl (Scala notes crash risk).
        switch (bilinearType) {
            case "field_all": {
                LinearImpl layer = new LinearImpl(new LinearOptions(inputDim, inputDim).bias(false));
                register_module("bilinear_layer", layer);
                bilinearLayers.push_back(layer);
//                bilinearLayers.add(layer);
                break;
            }
            case "field_each": {
                // ★ 修复：FFM 的 field_each 需要为**每一个 field 对 (i,j)** 准备独立的
                // 权重矩阵，而不是只按左端 field i 复用同一个矩阵。
                // 原实现 `bilinearLayers.get(i)` 只有 numFields 个权重，
                // 且同左端的所有 pair 共用同一个 W —— 这不是 FFM，
                // 而只是"左端 field 决定"的退化双线性，退化成了 field_all 的特例。
                for (int idx = 0; idx < pairs.length; idx++) {
                    LinearImpl layer = new LinearImpl(new LinearOptions(inputDim, inputDim).bias(false));
                    register_module("bilinear_layer_" + idx, layer);
                    bilinearLayers.push_back(layer);
//                    bilinearLayers.add(layer);
                }
                break;
            }
            case "field_interaction": {
                for (int idx = 0; idx < pairs.length; idx++) {
                    LinearImpl layer = new LinearImpl(new LinearOptions(inputDim, inputDim).bias(false));
                    register_module("bilinear_layer_" + idx, layer);
                    bilinearLayers.push_back(layer);
//                    bilinearLayers.add(layer);
                }
                break;
            }
            default:
                throw new UnsupportedOperationException("bilinearType " + bilinearType + " not implemented");
        }
    
        ConstructorArgs.record(this, "inputDim", inputDim, "numFields", numFields, "bilinearType", bilinearType, "device", device);
}

    @Override
    public Tensor forward(Tensor x) {
        int nf = (int) x.size(1);
        Tensor[] fields = new Tensor[nf];
        for (int i = 0; i < nf; i++) {
            fields[i] = x.select(1, i);
        }

        List<Tensor> out = new ArrayList<>();
        switch (bilinearType) {
            case "field_all": {
                LinearImpl shared = (LinearImpl)bilinearLayers.get(0);
                for (int[] pair : pairs) {
                    out.add(shared.forward(fields[pair[0]]).mul(fields[pair[1]]));
                }
                break;
            }
            case "field_each": {
                // ★ 修复：每个 (i,j) 对使用自己独立的权重矩阵（真正的 FFM） ★
                for (int idx = 0; idx < pairs.length; idx++) {
                    int i = pairs[idx][0];
                    int j = pairs[idx][1];
                    out.add(bilinearLayers.get(idx).forward(fields[i]).mul(fields[j]));
                }
                break;
            }
            case "field_interaction": {
                for (int idx = 0; idx < pairs.length; idx++) {
                    int i = pairs[idx][0];
                    int j = pairs[idx][1];
                    out.add(bilinearLayers.get(idx).forward(fields[i]).mul(fields[j]));
                }
                break;
            }
            default:
                throw new UnsupportedOperationException("bilinearType " + bilinearType + " not implemented");
        }

        if (out.isEmpty()) {
            return torch.empty(0L);
        }
        TensorVector vec = new TensorVector();
        for (Tensor t : out) {
            vec.push_back(t);
        }
        return torch.cat(vec, 1L);
    }
}
