package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.global.torch;

/** Single-process probe: where does the FSDP gradient go? */
public final class DbgGradFlow {

    private static final int NUM_CLASSES = 8;
    private static final int BATCH = 4;
    private static final int IN_FEATURES = 16;
    private static final int HIDDEN = 32;
    private static final long SEED = 1234L;

    public static void main(String[] args) throws Exception {
        Module model = buildModel();
        Tensor x = buildInput();
        Tensor target = buildTarget();
        Tensor out = model.forward(x);
        Tensor loss = org.bytedeco.pytorch.distributed.DistributedLoss.crossEntropy(out, target);
        loss.backward();
        System.out.println("loss=" + loss.item_double());
        try (TensorVector pv = model.parameters()) {
            for (long i = 0; i < pv.size(); i++) {
                Tensor p = pv.get(i);
                Tensor g = p.grad();
                System.out.println("param " + i + " numel=" + p.numel()
                        + " grad=" + (g == null || g.isNull() ? "null" : g.numel() + " " + g.reshape(-1).narrow(0, 0, 3)));
            }
        }
        // Now emulate what FSDP does: copy_ a full param in place, then backward again
        Module model2 = buildModel();
        Tensor out2 = model2.forward(x);
        Tensor loss2 = org.bytedeco.pytorch.distributed.DistributedLoss.crossEntropy(out2, target);
        try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {
            try (TensorVector pv = model2.parameters()) {
                Tensor p = pv.get(0);
                p.copy_(p.clone());
            }
        }
        try {
            loss2.backward();
            System.out.println("inplace-before-backward OK");
        } catch (Throwable t) {
            System.out.println("inplace-before-backward FAILED: " + t.getMessage());
        }
    }

    private static Module buildModel() {
        torch.manual_seed(SEED);
        SequentialImpl m = new SequentialImpl();
        m.push_back("fc1", new LinearImpl(IN_FEATURES, HIDDEN));
        m.push_back("fc2", new LinearImpl(HIDDEN, NUM_CLASSES));
        return m;
    }

    private static Tensor buildInput() {
        Tensor x = torch.zeros(new long[]{BATCH, IN_FEATURES});
        for (int i = 0; i < BATCH; i++) {
            for (int j = 0; j < IN_FEATURES; j++) {
                x.narrow(0, i, 1).narrow(1, j, 1).fill_(new Scalar((i * 7 + j) % 5));
            }
        }
        return x;
    }

    private static Tensor buildTarget() {
        return torch.tensor(new long[]{0, 1, 2, 3});
    }
}
