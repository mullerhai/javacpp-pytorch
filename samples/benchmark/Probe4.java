/*
 * Decompiled with CFR 0.152.
 */
import java.lang.reflect.Constructor;
import java.lang.reflect.Parameter;
import java.lang.reflect.Type;
import java.util.LinkedHashMap;
import org.bytedeco.pytorch.export.BlockResolver;
import org.bytedeco.pytorch.export.CtorCodec;

public class Probe4 {
    public static void main(String[] stringArray) throws Exception {
        Class<?> clazz = BlockResolver.find("DeepFM");
        LinkedHashMap<String, String> linkedHashMap = new LinkedHashMap<String, String>();
        linkedHashMap.put("deepFeatures", "f:f0|64|8|s||");
        linkedHashMap.put("fmFeatures", "f:f0|64|8|s||");
        linkedHashMap.put("embedDim", "n:8");
        linkedHashMap.put("mlpDims", "l:n:32,n:16");
        linkedHashMap.put("dropout", "d:0.0");
        linkedHashMap.put("device", "s:cpu");
        for (Constructor<?> constructor : clazz.getDeclaredConstructors()) {
            if (constructor.getParameterCount() != 6) continue;
            Class<?>[] classArray = constructor.getParameterTypes();
            Type[] typeArray = constructor.getGenericParameterTypes();
            Parameter[] parameterArray = constructor.getParameters();
            Object[] objectArray = new Object[classArray.length];
            for (int i = 0; i < classArray.length; ++i) {
                String string = (String)linkedHashMap.get(parameterArray[i].getName());
                Object object = CtorCodec.decode(string);
                Object object2 = CtorCodec.coerce(object, classArray[i], typeArray[i]);
                System.out.println(parameterArray[i].getName() + " type=" + String.valueOf(classArray[i]) + " dec=" + String.valueOf(object) + " (" + (object == null ? "null" : object.getClass().getSimpleName()) + ") conv=" + String.valueOf(object2) + " (" + (object2 == null ? "null" : object2.getClass().getSimpleName()) + ")");
                objectArray[i] = object2;
            }
            try {
                constructor.setAccessible(true);
                Object obj = constructor.newInstance(objectArray);
                System.out.println("OK " + String.valueOf(obj.getClass()));
            }
            catch (Throwable throwable) {
                System.out.println("FAIL " + String.valueOf(throwable));
                throwable.printStackTrace();
            }
        }
    }
}
