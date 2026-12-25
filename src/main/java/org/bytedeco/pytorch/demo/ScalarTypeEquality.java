package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.global.torch;

/** 检查 ScalarType 的相等语义。 */
public class ScalarTypeEquality {
    public static void main(String[] a) {
        torch.ScalarType b1 = torch.kBFloat16();
        torch.ScalarType b2 = torch.kBFloat16();
        torch.ScalarType h1 = torch.kHalf();
        torch.ScalarType f1 = torch.kFloat();

        System.out.println("b1 == b2 : " + (b1 == b2));
        System.out.println("b1.equals(b2) : " + b1.equals(b2));
        System.out.println("b1.hashCode() = " + b1.hashCode() + "   b2.hashCode() = " + b2.hashCode());
        System.out.println("b1.toString() = " + b1);
        System.out.println("b2.toString() = " + b2);
        System.out.println("b1.value = " + b1.value + "  b2.value = " + b2.value);
        System.out.println("b1.intern() == b2.intern() : " + (b1.intern() == b2.intern()));
        System.out.println();
        System.out.println("h1 == kHalf() : " + (h1 == torch.kHalf()));
        System.out.println("f1 == kFloat() : " + (f1 == torch.kFloat()));
        System.out.println();
        System.out.println("★ 结论：== 比较不可靠，必须用 equals 或比较 value/name");
    }
}
