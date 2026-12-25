package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.options.ReLUOptions;

/** 探针：ReLUImpl(Options) 是否会崩。 */
public final class ReLUProbe {
    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        System.out.println("no-arg...");
        ReLUImpl a = new ReLUImpl();
        System.out.println("ok " + a);
        System.out.println("options...");
        ReLUOptions o = new ReLUOptions();
        System.out.println("opts ok " + o);
        ReLUImpl b = new ReLUImpl(o);
        System.out.println("ok " + b);
    }
}
