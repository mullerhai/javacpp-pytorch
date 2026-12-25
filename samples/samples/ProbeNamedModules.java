package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.container.*;

import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict;
import org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDictItem;

public class ProbeNamedModules {
    public static void main(String[] args) throws Exception {
        java.nio.file.Path dir = java.nio.file.Path.of(args[0]);
        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, "mps");
        Module m = l.model;
        StringSharedModuleDict nm = m.named_modules();
        System.out.println("named_modules size = " + nm.size());
        StringVector keys = nm.keys();
        System.out.println("keys size = " + keys.size());
        for (int i = 0; i < Math.min(8, keys.size()); i++) {
            org.bytedeco.javacpp.BytePointer bp = keys.get(i);
            System.out.println("  key[" + i + "] ptr=" + (bp == null ? "NULL" : ("@" + bp.address()))
                    + " str=" + (bp == null ? "NULL" : bp.getString()));
        }
        System.out.println("--- items() 方式:");
        try {
            org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDictItemVector items = nm.items();
            System.out.println("items size = " + items.size());
            for (int i = 0; i < Math.min(5, items.size()); i++) {
                StringSharedModuleDictItem it = items.get(i);
                org.bytedeco.javacpp.BytePointer bp = it.key();
                System.out.println("  item[" + i + "] ptr=" + (bp == null ? "NULL" : "@" + bp.address())
                        + " str=" + (bp == null ? "NULL" : bp.getString()));
            }
        } catch (Throwable t) {
            System.out.println("items() 失败: " + t);
        }
        System.out.println("--- named_children:");
        try {
            StringSharedModuleDict nc = m.named_children();
            System.out.println("named_children size = " + nc.size());
        } catch (Throwable t) {
            System.out.println("named_children 失败: " + t);
        }
        System.out.println("--- Device toString:");
        System.out.println("device = " + m.parameters().get(0).device());
    }
}
