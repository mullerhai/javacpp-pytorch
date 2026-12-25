package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.global.torch;

import java.lang.reflect.Method;

/** 直接探查 writeChunkAsDtype 的字节写入行为。 */
public class WriteChunkProbe {
    public static void main(String[] a) throws Exception {
        Class<?> cls = Class.forName(
                "org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader");
        Method wc = cls.getDeclaredMethod("writeChunkAsDtype", float[].class, int.class,
                int.class, org.bytedeco.javacpp.BytePointer.class, long.class,
                torch.ScalarType.class);
        wc.setAccessible(true);

        float[] buf = new float[8];
        for (int i = 0; i < 8; i++) buf[i] = -0.2f + i * 0.1f;

        org.bytedeco.javacpp.BytePointer bp = new org.bytedeco.javacpp.BytePointer(64);
        bp.zero();
        wc.invoke(null, buf, 1, 8, bp, 0L, torch.kBFloat16());

        System.out.println("buf (fp32):");
        for (float v : buf) System.out.printf("  %.6f  (0x%08X)%n", v, Float.floatToIntBits(v));

        System.out.println("写入的字节:");
        for (int i = 0; i < 16; i++) {
            System.out.printf("  byte[%2d] = 0x%02X%n", i, bp.get(i) & 0xFF);
        }
        System.out.println("按 getShort(i*2) 读:");
        for (int i = 0; i < 8; i++) {
            short v = bp.getShort((long) i * 2);
            float f = Float.intBitsToFloat((v & 0xFFFF) << 16);
            System.out.printf("  [%d] 0x%04X → %.6f%n", i, v & 0xFFFF, f);
        }
        System.out.println("按 getShort(i) 读（元素下标）:");
        for (int i = 0; i < 8; i++) {
            short v = bp.getShort(i);
            float f = Float.intBitsToFloat((v & 0xFFFF) << 16);
            System.out.printf("  [%d] 0x%04X → %.6f%n", i, v & 0xFFFF, f);
        }
    }
}
