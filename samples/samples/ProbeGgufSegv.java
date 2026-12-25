package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;

import java.nio.file.Files;
import java.nio.file.Path;

/** Reproduce the GGUF -> TorchScript SIGSEGV in isolation. */
public final class ProbeGgufSegv {
    public static void main(String[] args) throws Exception {
        Path work = Files.createTempDirectory("gguf-probe-");
        Path p = work.resolve("model.gguf");
        SequentialImpl seq = new SequentialImpl();
        seq.push_back(new LinearImpl(8, 16));
        seq.push_back(new ReLUImpl());
        seq.push_back(new LinearImpl(16, 4));
        seq.eval();
        org.bytedeco.pytorch.export.GGUFExporter.export(seq, p.toFile(), "TestModel");
        System.out.println("exported: " + Files.size(p) + " bytes");

        System.out.println("--- calling loadGgufAsJit ---");
        System.out.flush();
        try {
            org.bytedeco.pytorch.loader.ModelLoader.loadGgufAsJit(p.toFile());
            System.out.println("no crash");
        } catch (Throwable t) {
            System.out.println("caught: " + t);
        }
    }
}
