/*
 * Decompiled with CFR 0.152.
 */
import java.lang.reflect.Constructor;
import java.lang.reflect.Parameter;
import java.lang.reflect.Type;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import org.bytedeco.pytorch.export.BlockResolver;
import org.bytedeco.pytorch.export.CtorCodec;

public class Probe6 {
    public static void main(String[] stringArray) throws Exception {
        Class<?> clazz = BlockResolver.find("AutoInt");
        LinkedHashMap<String, String> linkedHashMap = new LinkedHashMap<String, String>();
        linkedHashMap.put("sparseFeatures", "f:f0|64|8|s||;f1|64|8|s||;f2|64|8|s||;f3|64|8|s||");
        linkedHashMap.put("denseFeatures", "l:");
        linkedHashMap.put("numAttnHeads", "n:2");
        linkedHashMap.put("numLayers", "n:1");
        linkedHashMap.put("mlpDims", "l:n:32,n:16");
        linkedHashMap.put("dropout", "d:0.0");
        linkedHashMap.put("useMlp", "b:true");
        linkedHashMap.put("device", "s:cpu");
        ArrayList<Constructor<?>> arrayList = new ArrayList<>();
        for (Constructor<?> typeArray : clazz.getDeclaredConstructors()) {
            arrayList.add(typeArray);
        }
        arrayList.sort((constructor, constructor2) -> Integer.compare(constructor2.getParameterCount(), constructor.getParameterCount()));
        for (Constructor<?> constructor3 : arrayList) {
            System.out.println("--- ctor params=" + constructor3.getParameterCount());
            Class<?>[] classArray = constructor3.getParameterTypes();
            Type[] typeArray = constructor3.getGenericParameterTypes();
            Parameter[] parameterArray = constructor3.getParameters();
            Object[] objectArray = new Object[classArray.length];
            boolean bl = true;
            for (int throwable = 0; throwable < classArray.length; ++throwable) {
                String string = (String)linkedHashMap.get(parameterArray[throwable].getName());
                if (string == null) {
                    System.out.println("   MISSING " + parameterArray[throwable].getName());
                    bl = false;
                    break;
                }
                Object object = CtorCodec.decode(string);
                Object object2 = CtorCodec.coerce(object, classArray[throwable], typeArray[throwable]);
                System.out.println("   " + parameterArray[throwable].getName() + " " + classArray[throwable].getSimpleName() + " -> " + String.valueOf(object2));
                objectArray[throwable] = object2;
            }
            if (!bl) continue;
            try {
                constructor3.setAccessible(true);
                Object t = constructor3.newInstance(objectArray);
                System.out.println("   OK " + t.getClass().getSimpleName());
            }
            catch (Throwable throwable) {
                System.out.println("   FAIL " + String.valueOf(throwable));
            }
        }
    }
}
