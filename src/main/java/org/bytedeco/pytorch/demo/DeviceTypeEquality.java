package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.global.torch;

/** 检查 DeviceType 的比较语义。 */
public class DeviceTypeEquality {
    public static void main(String[] a) {
        torch.DeviceType c1 = torch.DeviceType.CPU;
        torch.DeviceType c2 = torch.DeviceType.CPU;
        System.out.println("c1 == c2 : " + (c1 == c2));
        System.out.println("c1.equals(c2) : " + c1.equals(c2));
        System.out.println("class = " + c1.getClass());
        System.out.println("isEnum = " + c1.getClass().isEnum());
        System.out.println("c1 = " + c1);
    }
}
