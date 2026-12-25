package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Probe: isolate the device-direct bind path. */
public class ProbeMpsAlloc {
    public static void main(String[] args) throws Exception {
        org.bytedeco.pytorch.Device mps = new org.bytedeco.pytorch.Device(torch.kMPS(), (byte) 0);

        System.out.println("step 1: load safetensors -> MPS");
        Map<String, Tensor> w = SafeTensors.loadAsTensors(
                new File("models/_synthetic_qwen2vl/model.safetensors"), true, mps);
        System.out.println("  loaded " + w.size() + " tensors");

        // find a 2-D weight
        String key = null;
        for (String k : w.keySet()) {
            if (w.get(k).dim() == 2) { key = k; break; }
        }
        System.out.println("  using key=" + key + " shape=" + java.util.Arrays.toString(w.get(key).shape()));

        System.out.println("step 2: bind it into a Linear param via set_data");
        LinearImpl lin = new LinearImpl(new LinearOptions(
                (int) w.get(key).size(1), (int) w.get(key).size(0)).bias(false));
        Tensor dest = lin.weight();
        Tensor src = w.get(key);
        dest.requires_grad_(false);
        dest.set_data(src);
        System.out.println("  bound dev=" + dest.device().type() + " dim=" + dest.dim());

        System.out.println("step 3: drop the source map (simulating part.clear())");
        w.clear();
        for (int i = 0; i < 5; i++) {
            System.gc();
            Thread.sleep(50);
        }
        System.out.println("  after GC: dest.dim()=" + dest.dim()
                + " sum=" + dest.sum().item().toFloat());

        System.out.println("step 4: keep strong refs and repeat");
        Map<String, Tensor> w2 = SafeTensors.loadAsTensors(
                new File("models/_synthetic_qwen2vl/model.safetensors"), true, mps);
        String key2 = null;
        for (String k : w2.keySet()) {
            if (w2.get(k).dim() == 2) { key2 = k; break; }
        }
        List<Tensor> keep = new ArrayList<>();
        keep.add(w2.get(key2));
        LinearImpl lin2 = new LinearImpl(new LinearOptions(
                (int) w2.get(key2).size(1), (int) w2.get(key2).size(0)).bias(false));
        Tensor d2 = lin2.weight();
        d2.requires_grad_(false);
        d2.set_data(w2.get(key2));
        w2.clear();
        for (int i = 0; i < 5; i++) {
            System.gc();
            Thread.sleep(50);
        }
        System.out.println("  after GC (kept): d2.dim()=" + d2.dim()
                + " sum=" + d2.sum().item().toFloat());
        System.out.println("DONE");
    }
}
