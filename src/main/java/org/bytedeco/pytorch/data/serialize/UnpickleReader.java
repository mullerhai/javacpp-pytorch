package org.bytedeco.pytorch.data.serialize;
import org.bytedeco.pytorch.c10.*;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.pickle.Pickle;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Legacy-compatible facade over hardened {@link Pickle} engine (protocols 0-5).
 * Raw dispatch removed; graph converted: QualifiedClass->GlobalRef, PythonObject->StubObject,
 * PersistentId->StubObject("persistent:..."), EmbeddedStorage->EmbeddedPickle,
 * _rebuild_tensor_v2 with embedded storage -> live Tensor (via TorchPthReader.tryRebuild).
 * Encrypted/malicious inputs now rejected by Pickle bounds (length, depth, memo limits).
 */
public class UnpickleReader {
    public static final Object MARKER = new Object(){ @Override public String toString(){return "MARKER";} };
    private final byte[] data; private final InputStream input;
    public UnpickleReader(byte[] data){ this.data=data; this.input=new ByteArrayInputStream(data==null?new byte[0]:data); }
    public UnpickleReader(InputStream input){ this.input=input; this.data=null; }
    public Object load() throws IOException {
        Object raw;
        if (data != null) raw = Pickle.loads(data);
        else raw = Pickle.load(input);
        return convert(raw);
    }
    public Map<String,Tensor> loadStateDict() throws IOException { Object r=load(); try{ return TorchPthReader.extractStateDict(r);}catch(Throwable e){ return new LinkedHashMap<>(); } }
    @SuppressWarnings("unchecked")
    public static Object convert(Object o){
        if (o==null || o instanceof String || o instanceof Number || o instanceof Boolean) return o;
        if (o instanceof Tensor) return o;
        if (o instanceof byte[]) return o;
        if (o instanceof Pickle.EmbeddedStorage) return new EmbeddedPickle(((Pickle.EmbeddedStorage)o).rawBytes());
        if (o instanceof Pickle.PersistentId) { Pickle.PersistentId pid=(Pickle.PersistentId)o; return new StubObject("persistent:"+pid.parts(), null); }
        if (o instanceof Pickle.QualifiedClass) { Pickle.QualifiedClass q=(Pickle.QualifiedClass)o; int dot=q.module.lastIndexOf('.'); return new GlobalRef(q.module, q.name); }
        if (o instanceof Pickle.PythonObject) {
            Pickle.PythonObject po=(Pickle.PythonObject)o;
            // Try tensor rebuild first (standalone pickle case)
            Tensor t = TorchPthReader.tryRebuild(po);
            if (t!=null) return t;
            Object callable=o instanceof Pickle.PythonObject ? po.callable() : null;
            // Preserve _rebuild_* stub shape if not convertible
            Object argsConv = convert(po.args());
            String type;
            if (callable instanceof Pickle.QualifiedClass) type=((Pickle.QualifiedClass)callable).qualifiedName();
            else type=String.valueOf(callable);
            // If it's a rebuild_tensor with EmbeddedStorage arg, tryRebuild already handled; fallback stub keeps args
            return new StubObject(type, argsConv);
        }
        if (o instanceof Pickle.Tuple) { List<Object> l=new ArrayList<>(); for(Object x:(Pickle.Tuple)o) l.add(convert(x)); return l; }
        if (o instanceof List) { List<Object> l=new ArrayList<>(); for(Object x:(List<?>)o) l.add(convert(x)); return new ArrayList<>(l); }
        if (o instanceof Map) { Map<Object,Object> m=new LinkedHashMap<>(); for(Map.Entry<?,?> e:((Map<?,?>)o).entrySet()) m.put(convert(e.getKey()), convert(e.getValue())); return m; }
        if (o instanceof Object[]) { List<Object> l=new ArrayList<>(); for(Object x:(Object[])o) l.add(convert(x)); return l; }
        return o;
    }
    public static class GlobalRef {
        public final String module; public final String name; public final boolean stub;
        public GlobalRef(String module,String name){this(module,name,false);}
        public GlobalRef(String module,String name,boolean stub){ this.module=module!=null?module.trim():""; this.name=name!=null?name.trim():""; this.stub=stub; }
        public boolean is(String m,String n){ return module.equals(m)&&name.equals(n); }
        @Override public String toString(){ return module+"."+name; }
        @Override public boolean equals(Object o){ if(!(o instanceof GlobalRef)) return false; GlobalRef g=(GlobalRef)o; return module.equals(g.module)&&name.equals(g.name)&&stub==g.stub; }
        @Override public int hashCode(){ return module.hashCode()*31+name.hashCode(); }
    }
    public static class StubObject {
        public final String type; public final Object args;
        public StubObject(String type,Object args){ this.type=type; this.args=args; }
        @Override public String toString(){ return "Stub("+type+")"; }
    }
    public static class EmbeddedPickle {
        public final byte[] data; public EmbeddedPickle(byte[] data){ this.data=data; }
    }
}
