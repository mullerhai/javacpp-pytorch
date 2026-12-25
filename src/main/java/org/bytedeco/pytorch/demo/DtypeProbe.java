/*
 * 探针：确认 from_blob + clone 的 dtype 行为，以及 safetensors 保存时的 dtype 推断。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.global.torch;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;

public final class DtypeProbe {

    public static void main(String[] args) throws Exception {
        System.out.println("=== dtype 探针 ===");

        float[] vals = {0.00093f, 0.0005f, 0.000569f, 0.000511f};
        org.bytedeco.javacpp.FloatPointer fp = new org.bytedeco.javacpp.FloatPointer(vals);
        TensorOptions fOpts = new TensorOptions(torch.kFloat());
        Tensor t = torch.from_blob(fp, new long[]{2, 2}, fOpts);
        System.out.println("  from_blob(kFloat) dtype = " + t.scalar_type().intern());
        Tensor c = t.clone();
        System.out.println("  clone() dtype           = " + c.scalar_type().intern());

        // 保存再读回
        File out = new File("/tmp/dtype_probe.safetensors");
        java.util.Map<String, Tensor> m = new java.util.LinkedHashMap<>();
        m.put("s", c);
        m.put("b", torch.zeros(new long[]{4}, new TensorOptions(torch.kByte())));
        SafeTensors.save(m, out, null);

        // 读 header
        byte[] all = Files.readAllBytes(Path.of(out.getPath()));
        long n = java.nio.ByteBuffer.wrap(all).order(java.nio.ByteOrder.LITTLE_ENDIAN).getLong();
        String hdr = new String(all, 8, (int) n);
        System.out.println("  header = " + hdr.replaceAll("\\s+", " "));

        java.util.Map<String, Tensor> back = SafeTensors.loadFile(out);
        System.out.println("  读回 s dtype = " + back.get("s").scalar_type().intern());
        out.delete();
    }
}
