package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.utils.T;

public class DbgBf {
  public static void main(String[] a) {
    float[] v = {0f,-0f,1e-8f,-1e-8f,65504f,-65504f,1f,-1f, 3.14159f, -2.71828f};
    Tensor t = torch.tensor(v, new TensorOptions(torch.kFloat()));
    System.out.println("orig numel=" + t.numel() + " dtype=" + t.scalar_type());
    System.out.println("orig: " + java.util.Arrays.toString(T.toFloatArray(t)));

    Tensor b = t.to(torch.kBFloat16());
    System.out.println("bf16 dtype=" + b.scalar_type() + " numel=" + b.numel());
    Tensor f = b.to(torch.kFloat()).contiguous();
    System.out.println("f dtype=" + f.scalar_type() + " numel=" + f.numel());
    System.out.println("roundtrip: " + java.util.Arrays.toString(T.toFloatArray(f)));

    // 手写 bf16 对比
    float[] ref = T.toFloatArray(f);
    org.bytedeco.javacpp.BytePointer bp = new org.bytedeco.javacpp.BytePointer(64);
    for (int i = 0; i < v.length; i++) {
      int bits = Float.floatToIntBits(v[i]);
      int r = bits + 0x7FFF + ((bits >>> 16) & 1);
      bp.putShort((long) i * 2, (short) (r >>> 16));
    }
    StringBuilder sb = new StringBuilder("mine:  ");
    for (int i = 0; i < v.length; i++) {
      int b16 = bp.getShort((long) i * 2) & 0xFFFF;
      sb.append(String.format("%.6g ", Float.intBitsToFloat(b16 << 16)));
    }
    System.out.println(sb);
  }
}
