package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;

/**
 * 探针：验证 {@code Module.to(Device)} 是否真的把 register_parameter 注册的
 * 参数搬到目标设备，以及 Tensor.to() 是否为 out-of-place。
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class DeviceProbe extends Module {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private final LinearImpl lin;
    private Tensor param;

    public DeviceProbe(String device) {
        super("DeviceProbe");
        this.lin = new LinearImpl(8, 8);
        register_module("lin", lin);
        this.param = torch.zeros(new long[]{4},
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
        register_parameter("param", param);
        Device dev = new Device(device);
        lin.to(dev, false);
        // 故意用 out-of-place 的 Tensor.to（结果丢弃）
        param.to(dev, ScalarType.Float);
    }

    @Override
    public Tensor forward(Tensor x) {
        return lin.forward(x);
    }

    public static void main(String[] args) {
        String device = args.length > 0 ? args[0] : "mps";
        DeviceProbe m = new DeviceProbe(device);
        System.out.println("== 构造后（未调用 Module.to）==");
        dump(m);
        Device dev = new Device(device);
        m.to(dev, false);
        System.out.println("== 调用 Module.to(dev) 之后 ==");
        dump(m);
    }

    private static void dump(Module m) {
        org.bytedeco.pytorch.StringTensorDict p = m.named_parameters(false);
        for (int i = 0; i < p.size(); i++) {
            org.bytedeco.pytorch.StringTensorDictItem it = p.get(i);
            Tensor v = it.value();
            System.out.println("  param " + it.key() + " device=" + v.device() + " isMps=" + v.device().is_mps());
        }
        org.bytedeco.pytorch.StringTensorDict b = m.named_buffers(false);
        for (int i = 0; i < b.size(); i++) {
            org.bytedeco.pytorch.StringTensorDictItem it = b.get(i);
            Tensor v = it.value();
            System.out.println("  buffer " + it.key() + " device=" + v.device());
        }
    }
}
