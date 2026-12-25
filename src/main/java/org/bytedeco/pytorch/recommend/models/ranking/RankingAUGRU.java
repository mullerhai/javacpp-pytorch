/*
 * Ported from torch-rechub-scala: torchrec/models/ranking/DIEN.scala (AUGRU wrapper)
 *
 * Ranking-local AUGRU: forward(history, target, mask) returns (allSteps, lastHidden).
 * Named RankingAUGRU to avoid clash with basic.layers.AUGRU.
 */
package org.bytedeco.pytorch.recommend.models.ranking;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.DevConst;

import java.util.ArrayList;
import java.util.List;

@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class RankingAUGRU extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final int embedDim;
    private final RankingAUGRUCell cell;

    public RankingAUGRU(int embedDim) {
        this(embedDim, DeviceSupport.backend());
    }

    public RankingAUGRU(int embedDim, String device) {
        super("AUGRU");
        this.embedDim = embedDim;
        this.cell = new RankingAUGRUCell(embedDim, device);
        register_module("cell", cell);

        // ★ 统一把整棵子树搬到目标设备 ★
        // 不搬的话 cell 的权重留在 CPU 上，与 MPS 激活做 mm 会报
        // "Tensor for argument #1 'mat1' is on CPU, but expected it to be on GPU"。
        if (device != null && !"cpu".equals(device)) {
            this.to(new Device(device), false);
        }

        ConstructorArgs.record(this, "embedDim", embedDim, "device", device);
}


    @Override
    public TensorVector forward(TensorVector history_target_mask) {
        // simplified attention
        var history = history_target_mask.get(0);
        var target = history_target_mask.get(1);
        var mask = history_target_mask.get(2);
        Tensor scores = history.mul(target.unsqueeze(1L)).sum(-1L);
        // ★ mask 必须与 scores 同设备 ★
        // masked_fill 要求 self 和 mask 同设备，
        // 否则报 "expected self and mask to be on the same device"。
        Tensor m = mask.gt(new Scalar(0L)).toType(ScalarType.Bool);
        if (!m.device().is_mps() && scores.device().is_mps()) {
            m = m.to(scores.device(), ScalarType.Bool);
        }
        Tensor masked = scores.masked_fill(m.logical_not(), new Scalar(Double.NEGATIVE_INFINITY));
        Tensor attn = masked.softmax(1L).unsqueeze(-1L);

        long batch = history.size(0);
        long time = history.size(1);
        // ★ 初始隐状态必须与 history 同设备 ★
        // torch.zeros 默认在 CPU 上创建；把它喂给 cell.forward 做 matmul 时，
        // MPS 权重 + CPU 隐状态会报
        // "Tensor for argument #1 'mat1' is on CPU, but expected it to be on GPU"。
        Tensor h = DevConst.zeros(history, ScalarType.Float, batch, embedDim);
        List<Tensor> outs = new ArrayList<>();
        for (long t = 0; t < time; t++) {
            h = cell.forward(history.select(1L, t), h, attn.select(1L, t));
            outs.add(h.unsqueeze(1L));
        }
        TensorVector vec = new TensorVector();
        for (Tensor o : outs) vec.push_back(o);
        Tensor allSteps = torch.cat(vec, 1L);
        TensorVector stepH = new TensorVector();
        stepH.push_back(allSteps);
        stepH.push_back(h);
        return stepH;
    }
    /**
     * Run AUGRU over sequence.
     * @return array of [allSteps, lastHidden]
     */
    public Tensor[] run(Tensor history, Tensor target, Tensor mask) {
        // simplified attention
        Tensor scores = history.mul(target.unsqueeze(1L)).sum(-1L);
        // ★ mask 必须与 scores 同设备 ★
        // masked_fill 要求 self 和 mask 同设备，
        // 否则报 "expected self and mask to be on the same device"。
        Tensor m = mask.gt(new Scalar(0L)).toType(ScalarType.Bool);
        if (!m.device().is_mps() && scores.device().is_mps()) {
            m = m.to(scores.device(), ScalarType.Bool);
        }
        Tensor masked = scores.masked_fill(m.logical_not(), new Scalar(Double.NEGATIVE_INFINITY));
        Tensor attn = masked.softmax(1L).unsqueeze(-1L);

        long batch = history.size(0);
        long time = history.size(1);
        // ★ 初始隐状态必须与 history 同设备 ★
        // torch.zeros 默认在 CPU 上创建；把它喂给 cell.forward 做 matmul 时，
        // MPS 权重 + CPU 隐状态会报
        // "Tensor for argument #1 'mat1' is on CPU, but expected it to be on GPU"。
        Tensor h = DevConst.zeros(history, ScalarType.Float, batch, embedDim);
        List<Tensor> outs = new ArrayList<>();
        for (long t = 0; t < time; t++) {
            h = cell.forward(history.select(1L, t), h, attn.select(1L, t));
            outs.add(h.unsqueeze(1L));
        }
        TensorVector vec = new TensorVector();
        for (Tensor o : outs) vec.push_back(o);
        Tensor allSteps = torch.cat(vec, 1L);
        return new Tensor[]{allSteps, h};
    }
}
