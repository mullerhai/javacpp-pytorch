package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
public class DtypeProbe2 {
  public static void main(String[] a) {
    // (1) constructor with ScalarTypeOptional -> matched TensorOptions(Pointer)! type confusion
    TensorOptions o1 = new TensorOptions(new ScalarTypeOptional(torch.ScalarType.BFloat16));
    System.out.println("(1) ctor(ScalarTypeOptional) has_dtype=" + o1.has_dtype()
            + " zeros=" + torch.zeros(new long[]{2,4}, o1).scalar_type());
    // (2) constructor with ScalarType -> correct
    TensorOptions o2 = new TensorOptions(torch.ScalarType.BFloat16);
    System.out.println("(2) ctor(ScalarType) has_dtype=" + o2.has_dtype()
            + " zeros=" + torch.zeros(new long[]{2,4}, o2).scalar_type());
    // (3) builder form .dtype(ScalarTypeOptional)
    TensorOptions o3 = new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.BFloat16));
    System.out.println("(3) builder.dtype(ScalarTypeOptional) has_dtype=" + o3.has_dtype()
            + " zeros=" + torch.zeros(new long[]{2,4}, o3).scalar_type());
    // (4) builder .dtype(ScalarType)
    TensorOptions o4 = new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.BFloat16));
    System.out.println("(4) builder.dtype(ScalarType) has_dtype=" + o4.has_dtype()
            + " zeros=" + torch.zeros(new long[]{2,4}, o4).scalar_type());
    // (5) builder + device
    TensorOptions o5 = new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.BFloat16))
            .device(new DeviceOptional(new Device(torch.kCPU())));
    System.out.println("(5) builder+device zeros=" + torch.zeros(new long[]{2,4}, o5).scalar_type());
  }
}
