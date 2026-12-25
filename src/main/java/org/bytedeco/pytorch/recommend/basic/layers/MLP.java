/*
 * Ported from torch-rechub-scala: torchrec/basic/layers/MLP.scala
 *
 * Multi-Layer Perceptron using SequentialImpl (matching PyTorch's nn.Sequential).
 * Note: Scala did not register sequential as a submodule; we register it so
 * parameters() / optimizers see the Linear weights.
 */
package org.bytedeco.pytorch.recommend.basic.layers;

import org.bytedeco.pytorch.export.ConstructorArgs;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.Parameter;
import org.bytedeco.pytorch.nn.functional.FunctionalDropout;
import org.bytedeco.pytorch.nn.modules.BatchNorm1dImpl;
import org.bytedeco.pytorch.nn.modules.GELUImpl;
import org.bytedeco.pytorch.nn.modules.IdentityImpl;
import org.bytedeco.pytorch.nn.modules.LayerNormImpl;
import org.bytedeco.pytorch.nn.modules.LeakyReLUImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.PReLUImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.SiLUImpl;
import org.bytedeco.pytorch.nn.modules.SigmoidImpl;
import org.bytedeco.pytorch.nn.modules.SoftmaxImpl;
import org.bytedeco.pytorch.nn.modules.TanhImpl;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.nn.options.BatchNormOptions;
import org.bytedeco.pytorch.recommend.DeviceSupport;

import static org.bytedeco.pytorch.global.torch.kaiming_uniform_;

/**
 * Multi-Layer Perceptron using SequentialImpl (matching PyTorch's nn.Sequential)
 *
 * <p>Parameters
 * <ul>
 *   <li>inputDim — Input dimension.</li>
 *   <li>hiddenDims — Hidden layer sizes.</li>
 *   <li>outputDim — Output dimension (default=1).</li>
 *   <li>activation — Activation function (sigmoid, relu, prelu, dice, softmax, ...).</li>
 *   <li>dropout — Dropout probability.</li>
 *   <li>useBatchNorm — Whether to use batch norm.</li>
 *   <li>useLayerNorm — Whether to use layer norm.</li>
 *   <li>outputLayer — Whether to append a final Linear(*, outputDim) (default=true).</li>
 *   <li>device — Device for computation.</li>
 * </ul>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class MLP extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final SequentialImpl sequential;
    private int moduleCounter = 0;
    private float dropout;
    private boolean useLinearOutFunc = false;
    private Parameter linearOutWeight;

    /**
     * 把子模块压进 {@link #sequential}。
     *
     * <p><b>注意：这里刻意「不」再调用 {@code register_module(name, m)}。</b></p>
     *
     * <p>原因：{@code sequential} 本身已经作为 MLP 的唯一子模块注册过
     * （见构造末尾的 {@code register_module("sequential", sequential)}）。
     * 如果再把每个子模块单独注册到 MLP 名下，同一个 {@code Parameter}
     * 就会以<b>两条路径</b>出现在 {@code named_parameters()} 里：</p>
     *
     * <pre>
     *   expert_0.layer_0.weight
     *   expert_0.sequential.layer_0.weight   &lt;-- 同一个张量
     * </pre>
     *
     * <p>后果有三：</p>
     * <ol>
     *   <li>导出（safetensors / gguf / pickle）写出两份同张量，体积翻倍；</li>
     *   <li>回填时靠「模糊匹配」找源键，PLE 的
     *       {@code expert_specific_0.layer_0.weight} 与
     *       {@code expert_specific_1.layer_0.weight} 高度相似，
     *       一旦顺序错位就会<b>把权重灌到别的专家身上</b>——
     *       这正是 PLE / AITM / MMOE 的 safetensors、gguf、pt、pickle
     *       四种格式报 "tensor a (32) must match tensor b (2)"、
     *       "Expected size 32 but got size 128" 的根因；</li>
     *   <li>与 PyTorch 原生语义不符（PyTorch 的
     *       {@code nn.Sequential} 只注册自己一次）。</li>
     * </ol>
     *
     * <p>因此这里只压栈，不重复注册。参数路径保持
     * {@code <父模块>.sequential.layer_N.weight}，与 PyTorch 一致。</p>
     */
    private void addModule(Module m) {
        String name = "layer_" + moduleCounter++;
        sequential.push_back(name, m);
    }

    private void addModule(String name, Module m) {
        sequential.push_back(name, m);
    }

    public MLP(long inputDim, long[] hiddenDims) {
        this(inputDim, hiddenDims, 1L, "relu", 0.0f, false, false, true, DeviceSupport.backend());
    }

    public MLP(long inputDim, long[] hiddenDims, long outputDim, String activation,
               float dropout, boolean useBatchNorm, String device) {
        this(inputDim, hiddenDims, outputDim, activation, dropout, useBatchNorm, false, true, device);
    }

    public MLP(long inputDim, long[] hiddenDims, long outputDim, String activation,
               float dropout, boolean useBatchNorm, boolean useLayerNorm,
               boolean outputLayer, String device) {
        super("MLP");
        this.sequential = new SequentialImpl();
        long prevDim = inputDim;

        if (hiddenDims != null) {
            for (long dim : hiddenDims) {
            addModule(new LinearImpl(prevDim, dim));

                if (useLayerNorm) {
                    LongVector vec = new LongVector(1);
                    vec.put(0, dim);
                addModule(new LayerNormImpl(vec));
                } else if (useBatchNorm && !"relu".equals(activation)) {
                addModule(new BatchNorm1dImpl(new BatchNormOptions(dim)));
                }

                String act = activation == null ? "relu" : activation.toLowerCase();
                switch (act) {
                    case "relu":
                    addModule(new ReLUImpl());
                        break;
                    case "sigmoid":
                    addModule(new SigmoidImpl());
                        break;
                    case "tanh":
                    addModule(new TanhImpl());
                        break;
                    case "silu":
                    case "swish":
                    addModule(new SiLUImpl());
                        break;
                    case "gelu":
                    addModule(new GELUImpl());
                        break;
                    case "prelu":
                    addModule(new PReLUImpl());
                        break;
                    case "leaky_relu":
                    case "leakyrelu":
                    addModule(new LeakyReLUImpl());
                        break;
                    case "none":
                    case "identity":
                    addModule(new IdentityImpl());
                        break;
                    case "softmax":
                    // ★ softmax 归一化必须在「最后一维」上做 ★
                    //
                    // MLP 的激活是逐层施加在 Linear 的输出上的，形状恒为
                    // (batch, dim)。所以归一化维度固定是 -1（最后一维）。
                    //
                    // 【为什么必须补这个分支】MLP 的 default 分支是 ReLU。
                    // 而 MMOE / CGC / PLE / AITM 的 gate 全部用
                    // activation="softmax" 构造 —— 静默退化成 ReLU 之后，
                    // gate 输出既非负（ReLU 会截负）也不归一化（和 ≠ 1），
                    // 于是「专家混合权重」退化成「随机 ReLU 加权」，
                    // 训出来的模型既不是 MMOE 也不是 CGC。
                    //
                    // 实测：gate[0] sum=0.82、gate[1] sum=2.44 —— 都 ≠ 1。
                    addModule(new SoftmaxImpl(-1L));
                        break;
                    default:
                    addModule(new ReLUImpl());
                        break;
                }

                if (dropout > 0) {
                    this.dropout = dropout;
                    // Use functional wrapper to avoid ambiguity between DropoutImpl forward overloads
                    // (e.g., forward(Tensor) vs forward(Tensor, boolean)) which can cause native crashes.
                addModule(new FunctionalDropout(dropout));
                }
                prevDim = dim;
            }
        }
        if (outputLayer || hiddenDims == null || hiddenDims.length == 0) {
            addModule(new LinearImpl(prevDim, outputDim));
        }
        // Register so parameters() sees Linear weights (Scala omitted this).
        register_module("sequential", sequential);

        if (device != null && !"cpu".equals(device)) {
            Device dev = new Device(device);
            sequential.to(dev, false);
            this.to(dev, false);
        }
    
        ConstructorArgs.record(this, "inputDim", inputDim, "hiddenDims", hiddenDims, "outputDim", outputDim, "activation", activation, "dropout", dropout, "useBatchNorm", useBatchNorm, "useLayerNorm", useLayerNorm, "outputLayer", outputLayer, "device", device);
}

    /** DNN alias factory (Scala object DNN). */
    public static MLP dnn(long inputDim, long[] hiddenDims, long outputDim, String activation,
                          float dropout, boolean useBatchNorm, String device) {
        return new MLP(inputDim, hiddenDims, outputDim, activation, dropout, useBatchNorm,
                false, true, device);
    }

    @Override
    public Tensor forward(Tensor x) {
        if (x == null) {
            throw new IllegalArgumentException("Input tensor cannot be null");
        }
        if (x.numel() == 0) {
            throw new IllegalArgumentException("Input tensor has no elements");
        }
        Tensor out = x;
        for (int i = 0; i < sequential.children().size(); i++) {
            var module = sequential.children().get(i);
            // children() 返回的是裸基类 Module 指针，会丢掉 Java 子类类型
            // （如 FunctionalDropout 这类自定义层）。必须先 recover 出具体类型，
            // 否则会落到基类 forward_tensor shim 并抛
            // "Module::forward_tensor(input) is not implemented for XXX"。
            Module typed = org.bytedeco.pytorch.nn.ModuleAsHelper.recoverTyped(module);
            if (typed != null && !typed.isNull()) module = typed;
            out = module.forward(out);
        }
        return out;
    }
}



//            out = sequential.forward(out);
//            if (dropout > 0){
//                out = torch.dropout(out, dropout, this.is_training());
//            }
//            if(useLinearOutFunc){
////                Tensor castedOut = out.to(torch.kFloat());
//                System.out.println("MLP Layer CastedOut final shape: " + java.util.Arrays.toString(out.shape())+ "out type: " +out.dtype().toScalarType().name()+" MLP Layer final linearOutWeight shape: " + java.util.Arrays.toString(linearOutWeight.shape()) +" weight type: " + linearOutWeight.dtype().toScalarType().name());
//                out = torch.linear(out, linearOutWeight.toType(out.dtype().toScalarType()));
//            }


//        if (outputLayer && dropout <= 0) {
//            this.useLinearOutFunc = false;
//            addModule(new LinearImpl(prevDim, outputDim));
//        }else if(outputLayer && dropout > 0){
//            this.useLinearOutFunc = true;
//            long finalDim = hiddenDims != null && hiddenDims.length > 0
//                    ? hiddenDims[hiddenDims.length - 1]
//                    : outputDim;
//            var weight = torch.empty(new long[]{finalDim, prevDim},new TensorOptions()
////                    .dtype(new ScalarTypeOptional(torch.kFloat()))
//                            .device(new DeviceOptional(new Device(device))),
////                            .requires_grad(new BoolOptional(true)),
//                    new MemoryFormatOptional());
//            kaiming_uniform_(weight, Math.sqrt(5.0),new FanModeType(new kFanOut()),new Nonlinearity(new kLeakyReLU()));
//            this.linearOutWeight = new Parameter(weight);
//        }else{
//            this.useLinearOutFunc = false;
//        }