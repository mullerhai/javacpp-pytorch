package org.bytedeco.pytorch.data.serialize;
import org.bytedeco.pytorch.c10.*;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.pickle.Pickle;
import org.bytedeco.pytorch.data.pt.NativePT;
import org.bytedeco.pytorch.data.pt.PT;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Unified facade for torch checkpoints, delegating to hardened engines:
 * ZIP .pt/.pth via {@link NativePT#loadTensors} (mmap storage, correct stride/dtype,
 * ZIP64) then {@link PT#toTensor}; standalone Fickle via {@link Pickle#loads} with
 * {@code torch.storage._load_from_bytes} → legacy storage, reconstructed here.
 * Preserves legacy public API for StructureSpec/ModelWeights/UnifiedModelLoader/etc.
 */
public final class TorchPthReader {
    private TorchPthReader() {}

    public static Map<String, Tensor> loadStateDict(File file) throws IOException {
        if (file == null || !file.isFile()) throw new IOException("not a file: " + file);
        if (isStandalonePickle(file)) return loadPickleStateDict(file);
        Map<String, PT.TensorData> td = NativePT.loadTensors(file);
        Map<String, Tensor> out = new LinkedHashMap<>();
        for (Map.Entry<String, PT.TensorData> e : td.entrySet()) {
            Tensor t = PT.toTensor(e.getValue());
            if (t != null) out.put(e.getKey(), t);
        }
        // Unwrap single checkpoint wrapper (model_state_dict.* -> *) to match legacy TorchUnpickler semantics,
        // only when every tensor shares the same wrapper prefix.
        for (String w : new String[]{"model_state_dict", "state_dict", "model", "module", "net"}) {
            String pref = w + ".";
            boolean all = !out.isEmpty();
            for (String k : out.keySet()) if (!k.startsWith(pref)) { all = false; break; }
            if (all) {
                Map<String, Tensor> unwrapped = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> e : out.entrySet()) unwrapped.put(e.getKey().substring(pref.length()), e.getValue());
                return unwrapped;
            }
        }
        return out;
    }
    public static Map<String, Tensor> loadStateDictAndPrint(File file) throws IOException {
        Map<String, Tensor> sd = loadStateDict(file);
        ModelStructure.printStateDict(file.getName(), sd);
        return sd;
    }
    public static Map<String, Tensor> loadStateDictAndPrint(String path) throws IOException { return loadStateDictAndPrint(new File(path)); }
    public static Map<String, Tensor> loadStateDict(Path path) throws IOException { return loadStateDict(path.toFile()); }
    public static Map<String, Tensor> loadStateDict(String path) throws IOException { return loadStateDict(new File(path)); }

    /** ZIP: converted native-tensor map graph; standalone: Pickle.loads graph (tensors as PythonObject/EmbeddedStorage stubs are converted by extractStateDict). */
    public static Object loadRaw(File file) throws IOException {
        if (file == null || !file.isFile()) throw new IOException("not a file: " + file);
        if (isZipTorch(file)) {
            // Build graph view: map of live Tensors (already extracted) is most useful & faithful.
            return loadStateDict(file);
        }
        if (isStandalonePickle(file)) return loadStandalonePickle(file);
        throw new IOException("Not a torch ZIP or standalone pickle: " + file);
    }
    public static boolean isZipTorch(File file) throws IOException {
        if (file == null || !file.isFile() || file.length() < 4) return false;
        try (InputStream in = Files.newInputStream(file.toPath())) {
            byte[] m = in.readNBytes(4);
            return m.length == 4 && m[0] == 'P' && m[1] == 'K' && m[2] == 3 && m[3] == 4;
        }
    }
    public static boolean isZipTorch(Path path) throws IOException { return isZipTorch(path.toFile()); }
    public static boolean isStandalonePickle(File file) throws IOException {
        if (file == null || !file.isFile() || file.length() < 2) return false;
        try (InputStream in = Files.newInputStream(file.toPath())) {
            int b0 = in.read(); if (b0 < 0) return false;
            int b1 = in.read();
            if (b0 == 0x80 && b1 >= 0x02 && b1 <= 0x05) return true;
            return b0 == '(' || b0 == 'd' || b0 == '}' || b0 == 'l' || b0 == ']';
        }
    }
    public static Object loadStandalonePickle(File file) throws IOException {
        if (file == null || !file.isFile()) throw new IOException("not a file: " + file);
        if (!isStandalonePickle(file)) throw new IOException("Not a standalone pickle file: " + file);
        byte[] pkl = Files.readAllBytes(file.toPath());
        return Pickle.loads(pkl);
    }
    public static Map<String, Tensor> loadPickleStateDict(File file) throws IOException {
        Object root = loadStandalonePickle(file);
        return extractStateDict(root);
    }
    @SuppressWarnings("unchecked")
    public static Map<String, Tensor> extractStateDict(Object root) {
        if (root == null) return Map.of();
        // Convert any _rebuild_tensor_v2 PythonObjects with EmbeddedStorage to live tensors first (in-place map walk)
        if (root instanceof Map) {
            Map<?,?> m=(Map<?,?>)root;
            for (String key : new String[]{"model_state_dict","state_dict","model","module","net"}) {
                Object v=m.get(key);
                if (v instanceof Map && looksLikeStateDict((Map<?,?>)v)) return toTensorMap((Map<?,?>)v);
            }
            if (looksLikeStateDict(m)) return toTensorMap(m);
            Map<String,Tensor> flat=new LinkedHashMap<>(); flattenTensors("", m, flat);
            if (!flat.isEmpty()) return flat;
            // Fallback: convert rebuild objects
            Map<String,Tensor> conv=new LinkedHashMap<>(); convertMap("", m, conv);
            if (!conv.isEmpty()) return conv;
        }
        if (root instanceof Tensor) { Map<String,Tensor> one=new LinkedHashMap<>(); one.put("tensor",(Tensor)root); return one; }
        Tensor single = tryRebuild(root);
        if (single != null) { Map<String,Tensor> one=new LinkedHashMap<>(); one.put("tensor",single); return one; }
        throw new IllegalArgumentException("Cannot extract state_dict from "+root.getClass().getName());
    }
    private static boolean looksLikeStateDict(Map<?,?> m){
        if(m.isEmpty()) return false; int tensors=0,keys=0;
        for(Map.Entry<?,?> e:m.entrySet()){ if(!(e.getKey() instanceof String)) return false; keys++; if(e.getValue() instanceof Tensor || isRebuild(e.getValue())) tensors++; }
        return keys>0 && tensors*2>=keys;
    }
    private static Map<String,Tensor> toTensorMap(Map<?,?> m){
        Map<String,Tensor> out=new LinkedHashMap<>();
        for(Map.Entry<?,?> e:m.entrySet()){ if(e.getKey() instanceof String){ Tensor t=asTensor(e.getValue()); if(t!=null) out.put((String)e.getKey(),t); } }
        return out;
    }
    private static void flattenTensors(String prefix, Map<?,?> m, Map<String,Tensor> out){
        for(Map.Entry<?,?> e:m.entrySet()){ if(!(e.getKey() instanceof String)) continue; String k=(String)e.getKey(); String name=prefix.isEmpty()?k:prefix+"."+k; Object v=e.getValue();
            if(v instanceof Tensor) out.put(name,(Tensor)v);
            else if(v instanceof Map) flattenTensors(name,(Map<?,?>)v,out);
            else { Tensor t=tryRebuild(v); if(t!=null) out.put(name,t); }
        }
    }
    private static void convertMap(String prefix, Map<?,?> m, Map<String,Tensor> out){ flattenTensors(prefix,m,out); }
    private static boolean isRebuild(Object v){
        if (!(v instanceof Pickle.PythonObject)) return false;
        Object c=((Pickle.PythonObject)v).callable();
        return c instanceof Pickle.QualifiedClass && (((Pickle.QualifiedClass)c).qualifiedName().endsWith("_rebuild_tensor_v2") || ((Pickle.QualifiedClass)c).qualifiedName().endsWith("_rebuild_tensor") || ((Pickle.QualifiedClass)c).qualifiedName().endsWith("_rebuild_parameter"));
    }
    private static Tensor asTensor(Object v){ if(v instanceof Tensor) return (Tensor)v; return tryRebuild(v); }
    static Tensor tryRebuild(Object v){
        try{
            if (v instanceof Pickle.PythonObject) {
                Pickle.PythonObject po=(Pickle.PythonObject)v; Object call=po.callable();
                if (call instanceof Pickle.QualifiedClass) {
                    String cn=((Pickle.QualifiedClass)call).qualifiedName();
                    Object args=po.args();
                    List<Object> a = toList(args);
                    if (cn.endsWith("_rebuild_parameter") && !a.isEmpty()) return tryRebuild(a.get(0));
                    if ((cn.endsWith("_rebuild_tensor_v2")||cn.endsWith("_rebuild_tensor")) && a.size()>=4) {
                        Object storage=a.get(0);
                        byte[] bytes=null; String dtypeClass="";
                        if (storage instanceof Pickle.EmbeddedStorage) { Pickle.EmbeddedStorage es=(Pickle.EmbeddedStorage)storage; dtypeClass=es.dtypeClass(); bytes=es.bytes(); }
                        else if (storage instanceof Pickle.PersistentId) { return null; }
                        else if (storage instanceof byte[]) bytes=(byte[])storage;
                        if (bytes==null) return null;
                        long offset=asLong(a.get(1)); long[] shape=toLongArray(a.get(2)); long[] stride=toLongArray(a.get(3));
                        String dtype=dtypeFromStorageClass(dtypeClass);
                        PT.TensorData td = NativePT.fromBytes("t", dtype, bytes, shape, offset, stride);
                        return td==null?null:PT.toTensor(td);
                    }
                }
            }
        }catch(Throwable ignored){}
        return null;
    }
    private static List<Object> toList(Object o){
        List<Object> out=new ArrayList<>();
        if(o instanceof List) out.addAll((List<?>)o); else if(o instanceof Pickle.Tuple) out.addAll((Pickle.Tuple)o); else if(o instanceof Object[]) { for(Object x:(Object[])o) out.add(x); }
        return out;
    }
    private static long asLong(Object o){ if(o==null) return 0; if(o instanceof Number) return ((Number)o).longValue(); if(o instanceof Boolean) return ((Boolean)o)?1:0; try{return Long.parseLong(String.valueOf(o));}catch(Exception e){return 0;} }
    private static long[] toLongArray(Object o){ List<Object> l=toList(o); long[] r=new long[l.size()]; for(int i=0;i<l.size();i++) r[i]=asLong(l.get(i)); return r; }
    private static String dtypeFromStorageClass(String cls){
        if(cls==null||cls.isEmpty()) return "float32";
        String n=cls; int d=n.lastIndexOf('.'); if(d>=0) n=n.substring(d+1); n=n.replace("Storage","");
        switch(n){ case "Float": return "float32"; case "Double": return "float64"; case "Half": return "float16"; case "BFloat16": return "bfloat16"; case "Long": return "int64"; case "Int": return "int32"; case "Short": return "int16"; case "Char": return "int8"; case "Byte": return "uint8"; case "Bool": return "bool"; default: return "float32"; }
    }
}
