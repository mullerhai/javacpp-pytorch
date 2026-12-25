package org.bytedeco.pytorch.demo;

import org.bytedeco.javacpp.BytePointer;

/** 确认 BytePointer.putShort/getShort 的索引语义。 */
public class PtrSemantics {
    public static void main(String[] a) {
        BytePointer bp = new BytePointer(16);
        bp.zero();
        // 写入 0x1122, 0x3344, 0x5566, 0x7788
        bp.putShort(0, (short) 0x1122);
        bp.putShort(2, (short) 0x3344);
        bp.putShort(4, (short) 0x5566);
        bp.putShort(6, (short) 0x7788);

        System.out.println("写入后逐字节:");
        for (int i = 0; i < 8; i++) {
            System.out.printf("  byte[%d] = 0x%02X%n", i, bp.get(i) & 0xFF);
        }
        System.out.println("按 getShort(i*2) 读:");
        for (int i = 0; i < 4; i++) {
            System.out.printf("  getShort(%d) = 0x%04X%n", i * 2, bp.getShort((long) i * 2) & 0xFFFF);
        }
        System.out.println("按 getShort(i) 读:");
        for (int i = 0; i < 4; i++) {
            System.out.printf("  getShort(%d) = 0x%04X%n", i, bp.getShort(i) & 0xFFFF);
        }
        System.out.println("putShort(0) 单参覆盖测试:");
        BytePointer bp2 = new BytePointer(8);
        bp2.zero();
        bp2.putShort((short) 0xAABB);
        bp2.putShort(2, (short) 0xCCDD);
        for (int i = 0; i < 4; i++) {
            System.out.printf("  byte[%d] = 0x%02X%n", i, bp2.get(i) & 0xFF);
        }
    }
}
