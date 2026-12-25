package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.pytorch.export.BlockResolver;
import org.bytedeco.pytorch.export.LayerCatalog;
import org.bytedeco.pytorch.export.LayerFactory;
import org.bytedeco.pytorch.nn.options.LayerOptions;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.DeviceSupport;

import java.util.Map;
import java.util.TreeMap;
import java.util.TreeSet;

/** 内置层覆盖率探针：扫描 libtorch 内置层目录 + 自定义 block 目录。 */
public final class LayerCoverageProbe {
    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType("cpu"));

        System.out.println("== LayerCatalog ==");
        System.out.println("扫描成功 = " + LayerCatalog.scanned() + "  " + LayerCatalog.scanInfo());
        System.out.println("内置层条目数 = " + LayerCatalog.all().size());

        // 逐个试构造（用最简超参），统计哪些能真的造出来
        int ok = 0, bad = 0;
        StringBuilder badList = new StringBuilder();
        for (Map.Entry<String, LayerCatalog.Entry> e : LayerCatalog.all().entrySet()) {
            Map<String, String> attrs = new TreeMap<>();
            LayerCatalog.Entry en = e.getValue();
            Class<?> oc = en.optionsClass();
            if (oc != null) {
                // 从 Options 的字段名里生成一个默认超参表
                Map<String, String> snap = LayerOptions.snapshot(newOptionsOrNull(oc));
                if (snap != null) attrs.putAll(snap);
            }
            Module m = null;
            try { m = LayerFactory.create(e.getKey(), attrs); } catch (Throwable t) { }
            if (m != null) { ok++; }
            else {
                bad++;
                if (badList.length() < 3000) badList.append("  ").append(e.getKey()).append('\n');
            }
        }
        System.out.println("可构造 = " + ok + "   构造失败 = " + bad);
        System.out.println("失败清单:\n" + badList);

        System.out.println("== BlockResolver ==");
        System.out.println("扫描成功 = " + BlockResolver.scanInfo());
        System.out.println("自定义 block 类数 = " + BlockResolver.knownNames().size());
        System.out.println(BlockResolver.knownNames());

        System.out.println("== LayerFactory 静态表 token 数 = " + LayerFactory.supportedTokens().size());
    }

    static Object newOptionsOrNull(Class<?> oc) {
        try {
            java.lang.reflect.Constructor<?> c = oc.getDeclaredConstructor();
            c.setAccessible(true);
            return c.newInstance();
        } catch (Throwable t) { return null; }
    }
}
