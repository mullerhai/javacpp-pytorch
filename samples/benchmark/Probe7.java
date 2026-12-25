/*
 * Decompiled with CFR 0.152.
 */
import java.lang.reflect.Constructor;
import java.lang.reflect.Parameter;
import java.lang.reflect.Type;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.Map;
import org.bytedeco.pytorch.export.BlockResolver;
import org.bytedeco.pytorch.export.CtorCodec;

public class Probe7 {
    static void dump(String cls, Map<String, String> args) {
        Class<?> c = BlockResolver.find(cls);
        System.out.println("=== " + cls + " -> " + String.valueOf(c));
        if (c == null) {
            return;
        }
        ArrayList<Constructor<?>> ctors = new ArrayList<>();
        for (Constructor<?> ct : c.getDeclaredConstructors()) {
            ctors.add(ct);
        }
        ctors.sort((x, y) -> Integer.compare(y.getParameterCount(), x.getParameterCount()));
        for (Constructor<?> constructor : ctors) {
            System.out.println("  ctor params=" + constructor.getParameterCount());
            Class<?>[] types = constructor.getParameterTypes();
            Type[] gt = constructor.getGenericParameterTypes();
            Parameter[] ps = constructor.getParameters();
            Object[] argv = new Object[types.length];
            boolean ok = true;
            for (int i = 0; i < types.length; ++i) {
                String v = args.get(ps[i].getName());
                if (v == null) {
                    System.out.println("    MISSING " + ps[i].getName());
                    ok = false;
                    break;
                }
                Object dec = CtorCodec.decode(v);
                Object conv = CtorCodec.coerce(dec, types[i], gt[i]);
                if (conv == null) {
                    System.out.println("    COERCE-FAIL " + ps[i].getName() + " " + types[i].getSimpleName() + " generic=" + String.valueOf(gt[i]) + " dec=" + (dec == null ? "null" : dec.getClass().getSimpleName()));
                }
                argv[i] = conv;
            }
            if (!ok) continue;
            try {
                constructor.setAccessible(true);
                Object o = constructor.newInstance(argv);
                System.out.println("    OK " + o.getClass().getSimpleName());
            }
            catch (Throwable t) {
                System.out.println("    FAIL " + String.valueOf(t));
            }
        }
    }

    public static void main(String[] a) {
        LinkedHashMap<String, String> sine = new LinkedHashMap<String, String>();
        sine.put("features", "f:f0|64|8|s||;f1|64|8|s||");
        sine.put("sequenceFeature", "f:seq0|64|8|q|mean||8|0");
        sine.put("embedDim", "n:8");
        sine.put("numInterests", "n:4");
        sine.put("mlpDims", "l:n:32,n:16");
        sine.put("dropout", "d:0.0");
        sine.put("device", "s:cpu");
        Probe7.dump("SINE", sine);
        LinkedHashMap<String, String> tiger = new LinkedHashMap<String, String>();
        tiger.put("embedDim", "n:8");
        tiger.put("hiddenDim", "n:16");
        tiger.put("numLayers", "n:1");
        tiger.put("dropout", "d:0.0");
        tiger.put("device", "s:cpu");
        Probe7.dump("TIGER", tiger);
        LinkedHashMap<String, String> hllm = new LinkedHashMap<String, String>();
        hllm.put("vocabSize", "n:64");
        hllm.put("dModel", "n:8");
        hllm.put("nHeads", "n:2");
        hllm.put("nLayers", "n:1");
        hllm.put("maxSeqLen", "n:32");
        hllm.put("dropout", "d:0.0");
        hllm.put("useRelPosBias", "b:true");
        hllm.put("useTimeEmbedding", "b:true");
        hllm.put("numTimeBuckets", "n:64");
        hllm.put("timeBucketFn", "s:sqrt");
        hllm.put("temperature", "d:0.07");
        hllm.put("device", "s:cpu");
        Probe7.dump("HLLM", hllm);
    }
}
