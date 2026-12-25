package org.bytedeco.pytorch.data.pt;

import java.io.*;
import java.nio.*;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.zip.*;
import java.util.regex.*;

/**
 * Enterprise-grade PyTorch .pt file reader with full pickle support.
 * 
 * <p>PyTorch .pt files are ZIP archives containing:</p>
 * <ul>
 *   <li>{name}/data.pkl: Protocol 2 pickle with tensor rebuild instructions</li>
 *   <li>{name}/data/{idx}: Binary tensor storage files</li>
 *   <li>{name}/byteorder: Endianness (usually "little")</li>
 *   <li>{name}/version: Format version (2 or 3)</li>
 * </ul>
 * 
 * <p>This module provides:</p>
 * <ul>
 *   <li>Full pickle protocol 2 parsing with persistent ID resolution</li>
 *   <li>PyTorch tensor reconstruction via torch._utils._rebuild_tensor_v2</li>
 *   <li>Conversion to/from SafeTensors format</li>
 *   <li>DataFrame integration</li>
 * </ul>
 */
public class PT {

    // PyTorch's pickle stream uses BINPERSID (0x51) with a 5-tuple
    // ('storage', dtype_class, '<file>', '<device>', size) to reference
    // external storage data. The classic 'MARK + persistent ID' description
    // for PID_TENSOR 0x94 was a misreading: 0x94 is the MEMOIZE opcode.
    // Actual constant kept here only as a marker for documentation.
    private static final byte PID_TENSOR = (byte) 0x51;
    
    private PT() {}

    // ---- Public API ----

    /**
     * Load a .pt file and return all tensors as a map.
     * Uses torch._utils._rebuild_tensor_v2 to reconstruct tensors.
     */
    public static Map<String, TensorData> load(File file) throws IOException {
        return load(file, true);
    }

    /**
     * Load tensors with optional fast mode (direct binary reading).
     * 
     * @param file the .pt file
     * @param parsePickle if true, parse pickle metadata for tensor names/shapes;
     *                     if false, use fast binary inference mode
     */
    public static Map<String, TensorData> load(File file, boolean parsePickle) throws IOException {
        if (!file.exists()) {
            throw new FileNotFoundException("PT file not found: " + file);
        }
        // Delegate to NativePT: memory-mapped storages (no whole-file heap copy),
        // correct stride/dtype handling and ZIP64 support. The old loadFast
        // heuristic *guessed* dtype/shape from raw bytes and silently produced
        // wrong tensors, so parsePickle=false now still parses the pickle.
        return NativePT.loadTensors(file);
    }

    /** @deprecated heuristic guessing removed; see {@link #load(File, boolean)}. */
    @Deprecated
    public static Map<String, TensorData> loadFastEntry(File f) throws IOException { return load(f, true); }

    /**
     * Load all tensors as float arrays.
     */
    public static Map<String, float[]> loadFloatTensors(File file) throws IOException {
        Map<String, TensorData> tensors = load(file);
        Map<String, float[]> result = new LinkedHashMap<>();
        for (Map.Entry<String, TensorData> e : tensors.entrySet()) {
            if (e.getValue().dtype.isFloat()) {
                result.put(e.getKey(), e.getValue().asFloatArray());
            }
        }
        return result;
    }

    /**
     * Load all tensors as long arrays.
     */
    public static Map<String, long[]> loadLongTensors(File file) throws IOException {
        Map<String, TensorData> tensors = load(file);
        Map<String, long[]> result = new LinkedHashMap<>();
        for (Map.Entry<String, TensorData> e : tensors.entrySet()) {
            if (e.getValue().dtype == DataType.INT64) {
                result.put(e.getKey(), e.getValue().asLongArray());
            }
        }
        return result;
    }

    /**
     * Convert .pt tensors to SafeTensors format.
     */
    public static void toSafeTensors(File ptFile, File ssFile) throws IOException {
        Map<String, TensorData> tensors = load(ptFile);
        org.bytedeco.pytorch.data.safetensors.SafeTensors.save(
            tensorsToTorchTensors(tensors), ssFile
        );
    }

    /**
     * Create a .pt file from a SafeTensors file.
     */
    public static void fromSafeTensors(File ssFile, File ptFile) throws IOException {
        Map<String, org.bytedeco.pytorch.Tensor> tensors = 
            org.bytedeco.pytorch.data.safetensors.SafeTensors.loadAsTensors(ssFile, false);
        
        saveTorchTensors(tensors, ptFile);
    }

    /**
     * Create a .pt file from tensor map.
     */
    public static void save(Map<String, org.bytedeco.pytorch.Tensor> tensors, File file) throws IOException {
        saveTorchTensors(tensors, file);
    }

    // ---- Pickle parsing with persistent IDs ----

    private static Map<String, TensorData> loadWithPickle(
            Map<String, byte[]> zipContents, String root, ByteOrder order) throws IOException {
        
        byte[] pklData = zipContents.get(root + "data.pkl");
        if (pklData == null) {
            throw new IOException("Missing data.pkl in PT file");
        }

        // Parse pickle with persistent ID resolution
        Map<String, StorageInfo> storages = new LinkedHashMap<>();
        Map<String, TensorBuildInfo> tensors = new LinkedHashMap<>();
        
        // First pass: extract storage data from ZIP and sort by numeric
        // filename so that data/2 < data/10.
        List<String> dataFiles = new ArrayList<>();
        for (String name : zipContents.keySet()) {
            if (name.startsWith(root + "data/") && !name.endsWith("/")) {
                dataFiles.add(name);
            }
        }
        dataFiles.sort((a, b) -> {
            String sa = a.substring(a.lastIndexOf('/') + 1);
            String sb = b.substring(b.lastIndexOf('/') + 1);
            try {
                int na = Integer.parseInt(sa);
                int nb = Integer.parseInt(sb);
                return Integer.compare(na, nb);
            } catch (NumberFormatException ex) {
                return sa.compareTo(sb);
            }
        });

        Map<Integer, byte[]> storageData = new HashMap<>();
        for (int i = 0; i < dataFiles.size(); i++) {
            storageData.put(i, zipContents.get(dataFiles.get(i)));
        }

        // Parse pickle protocol 2
        PickleParser parser = new PickleParser(pklData);
        parser.parse(storages, tensors, storageData, order);

        // Build result tensors
        Map<String, TensorData> result = new LinkedHashMap<>();
        for (Map.Entry<String, TensorBuildInfo> e : tensors.entrySet()) {
            TensorData td;
            try { td = buildTensor(e.getValue(), storages, order); } catch (IOException ex) { throw ex; }
            if (td != null) {
                result.put(e.getKey(), td);
            }
        }
        
        return result;
    }

    private static TensorData buildTensor(TensorBuildInfo info,
            Map<String, StorageInfo> storages, ByteOrder order) throws IOException {
        if (info == null || info.shape == null) return null;
        StorageInfo storage = findStorage(storages, info.storageKey);
        if (storage == null) throw new IOException("missing storage for tensor " + info.name + " key=" + info.storageKey);
        byte[] data = storage.data;
        if (data == null) throw new IOException("empty storage for tensor " + info.name);
        DataType dtype = DataType.fromString(storage.dtype);
        int elemSize = dtype.sizeBytes();
        long numel = 1;
        for (long dim : info.shape) {
            if (dim < 0) throw new IOException("negative dim in tensor " + info.name);
            numel = Math.multiplyExact(numel, dim);
        }
        if (info.shape.length == 0) numel = 1; // scalar tensor
        if (numel > Integer.MAX_VALUE) throw new IOException("tensor too large: " + info.name + " numel=" + numel);
        long offset = info.storageOffset;
        if (offset < 0) throw new IOException("negative storage offset for " + info.name);
        long startByte = Math.multiplyExact(offset, (long) elemSize);
        // validate against storage (stride-aware max index)
        long[] stride = info.stride;
        boolean contiguous = stride == null || stride.length != info.shape.length || isContiguousStrides(info.shape, stride);
        long needElems = numel;
        if (!contiguous && numel > 0) {
            long maxIdx = 0;
            for (int i = 0; i < info.shape.length; i++) {
                if (info.shape[i] == 0) { maxIdx = 0; break; }
                maxIdx += (info.shape[i] - 1) * stride[i];
            }
            needElems = maxIdx + 1;
        }
        long needBytes = Math.multiplyExact(needElems, (long) elemSize);
        if (startByte + needBytes > data.length)
            throw new IOException("storage overrun for tensor " + info.name + ": need " + (startByte+needBytes) + " have " + data.length);
        // decode contiguous storage segment
        Object storageArr = decodeArray(data, (int) startByte, (int) needElems, dtype, order);
        Object array = contiguous ? storageArr : gatherStrided(storageArr, dtype, info.shape, stride, (int) numel);
        return new TensorData(info.name, dtype, info.shape, array);
    }

    private static boolean isContiguousStrides(long[] shape, long[] stride) {
        if (shape.length == 0) return true;
        long expect = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            if (shape[i] == 1) continue;
            if (stride[i] != expect) return false;
            expect *= shape[i];
        }
        return true;
    }

    private static Object decodeArray(byte[] data, int start, int n, DataType dtype, ByteOrder order) {
        ByteBuffer buf = ByteBuffer.wrap(data, start, n * dtype.sizeBytes()).order(order);
        switch (dtype) {
            case FLOAT64: { double[] a=new double[n]; buf.asDoubleBuffer().get(a); return a; }
            case FLOAT32: { float[] a=new float[n]; buf.asFloatBuffer().get(a); return a; }
            case FLOAT16: case BFLOAT16: case INT16: { short[] a=new short[n]; buf.asShortBuffer().get(a); return a; }
            case INT64: { long[] a=new long[n]; buf.asLongBuffer().get(a); return a; }
            case INT32: { int[] a=new int[n]; buf.asIntBuffer().get(a); return a; }
            default: { byte[] a=new byte[n]; buf.get(a); return a; } // INT8/UINT8/BOOL/FLOAT8: raw bits (FLOAT8 views as bytes)
        }
    }

    private static Object gatherStrided(Object storageArr, DataType dtype, long[] shape, long[] stride, int numel) {
        Object out = java.lang.reflect.Array.newInstance(storageArr.getClass().getComponentType(), numel);
        int[] idx = new int[shape.length];
        for (int flat = 0; flat < numel; flat++) {
            long src = 0;
            int tmp = flat;
            // decompose flat row-major index
            for (int d = shape.length - 1; d >= 0; d--) {
                int dim = (int) shape[d];
                int coord = dim == 0 ? 0 : tmp % dim;
                tmp = dim == 0 ? 0 : tmp / dim;
                idx[d] = coord;
                src += (long) coord * stride[d];
            }
            java.lang.reflect.Array.set(out, flat, java.lang.reflect.Array.get(storageArr, (int) src));
        }
        return out;
    }

    private static StorageInfo findStorage(Map<String, StorageInfo> storages, String key) {
        if (key == null) return null;
        StorageInfo s = storages.get(key);
        if (s != null) return s;
        // Fall back to matching by filename only, regardless of dtype prefix.
        for (Map.Entry<String, StorageInfo> e : storages.entrySet()) {
            if (e.getKey().endsWith(":" + key)) return e.getValue();
            if (e.getKey().equals(key)) return e.getValue();
        }
        return null;
    }

    private static DataType parseDataType(String dtype) {
        return DataType.fromString(dtype);
    }

    // ---- Fast binary loading ----

    private static Map<String, TensorData> loadFast(
            Map<String, byte[]> zipContents, String root, ByteOrder order) {
        
        List<String> dataFiles = new ArrayList<>();
        for (String name : zipContents.keySet()) {
            if (name.startsWith(root + "data/") && !name.endsWith("/")) {
                dataFiles.add(name);
            }
        }
        Collections.sort(dataFiles);
        
        Map<String, TensorData> result = new LinkedHashMap<>();
        int idx = 0;
        
        for (String fileName : dataFiles) {
            byte[] data = zipContents.get(fileName);
            String tensorName = "tensor_" + idx;
            
            DataType dtype = inferDataType(data, order);
            int elemSize = dtype.sizeBytes();
            long count = data.length / elemSize;
            long[] shape = inferShape(count);
            
            Object array;
            if (dtype.isFloat()) {
                float[] floats = new float[(int) count];
                ByteBuffer.wrap(data).order(order).asFloatBuffer().get(floats);
                array = floats;
            } else {
                long[] longs = new long[(int) count];
                ByteBuffer.wrap(data).order(order).asLongBuffer().get(longs);
                array = longs;
            }
            
            result.put(tensorName, new TensorData(tensorName, dtype, shape, array));
            idx++;
        }
        
        return result;
    }

    private static DataType inferDataType(byte[] data, ByteOrder order) {
        // Sample data to detect float vs int
        int samples = Math.min(20, data.length / 4);
        int floatCount = 0;
        
        for (int i = 0; i < samples; i++) {
            int bits = ByteBuffer.wrap(data, i * 4, 4).order(order).getInt();
            int exponent = (bits >> 23) & 0xff;
            int mantissa = bits & 0x7fffff;
            
            // Float has non-zero mantissa with reasonable exponent
            if (exponent > 0 && exponent < 255 && mantissa != 0) {
                floatCount++;
            }
        }
        
        // If >50% look like floats, treat as float32
        if (floatCount > samples / 2) {
            return DataType.FLOAT32;
        }
        
        // Check size pattern
        if (data.length % 8 == 0) return DataType.INT64;
        if (data.length % 4 == 0) return DataType.INT32;
        return DataType.INT64;
    }

    private static long[] inferShape(long elementCount) {
        // Try to find a reasonable shape
        // Common shapes: (N, 128), (N, 256), (N, 512), (N, 768), etc.
        long[][] candidates = {
            {elementCount},  // 1D
            {elementCount / 128, 128},  // common embedding dim
            {elementCount / 256, 256},
            {elementCount / 512, 512},
            {elementCount / 768, 768},
            {elementCount / 1024, 1024},
        };
        
        for (long[] shape : candidates) {
            boolean valid = true;
            for (long dim : shape) {
                if (dim <= 0 || dim > elementCount) {
                    valid = false;
                    break;
                }
            }
            if (valid) return shape;
        }
        
        return new long[]{elementCount};
    }

    // ---- SafeTensors conversion ----

    private static Map<String, org.bytedeco.pytorch.Tensor> tensorsToTorchTensors(
            Map<String, TensorData> tensors) throws IOException {
        
        Map<String, org.bytedeco.pytorch.Tensor> result = new LinkedHashMap<>();
        
        for (Map.Entry<String, TensorData> e : tensors.entrySet()) {
            String name = e.getKey();
            TensorData td = e.getValue();
            org.bytedeco.pytorch.Tensor t = createTorchTensor(td);
            if (t != null) {
                result.put(name, t);
            }
        }
        
        return result;
    }

    /** Convert decoded tensor data to a live libtorch {@link org.bytedeco.pytorch.Tensor}. */
    public static org.bytedeco.pytorch.Tensor toTensor(TensorData td) {
        return createTorchTensor(td);
    }

    private static org.bytedeco.pytorch.Tensor createTorchTensor(TensorData td) {
        long[] shape = td.shape;
        Object arr = td.array;
        org.bytedeco.pytorch.Tensor t = null;
        try {
            switch (td.dtype) {
                case FLOAT32: if (arr instanceof float[]) t = org.bytedeco.pytorch.global.torch.tensor((float[]) arr); break;
                case FLOAT64: if (arr instanceof double[]) t = org.bytedeco.pytorch.global.torch.tensor((double[]) arr); break;
                case INT64: if (arr instanceof long[]) t = org.bytedeco.pytorch.global.torch.tensor((long[]) arr); break;
                case INT32: if (arr instanceof int[]) t = org.bytedeco.pytorch.global.torch.tensor((int[]) arr); break;
                case INT16: if (arr instanceof short[]) t = org.bytedeco.pytorch.global.torch.tensor((short[]) arr); break;
                case INT8: case UINT8: if (arr instanceof byte[]) t = org.bytedeco.pytorch.global.torch.tensor((byte[]) arr); break;
                case BOOL: {
                    // torch.tensor(boolean[]) has no JavaCPP overload; build a byte tensor and cast.
                    byte[] b;
                    if (arr instanceof byte[]) b = (byte[]) arr;
                    else if (arr instanceof boolean[]) { boolean[] ba=(boolean[])arr; b=new byte[ba.length]; for(int i=0;i<b.length;i++) b[i]=(byte)(ba[i]?1:0); }
                    else break;
                    t = org.bytedeco.pytorch.global.torch.tensor(b).to(org.bytedeco.pytorch.global.torch.ScalarType.Bool);
                    break; }
                case FLOAT16: case BFLOAT16: {
                    float[] f = td.asFloatArray();
                    t = org.bytedeco.pytorch.global.torch.tensor(f);
                    t = t.to(td.dtype == DataType.FLOAT16 ? org.bytedeco.pytorch.global.torch.ScalarType.Half : org.bytedeco.pytorch.global.torch.ScalarType.BFloat16);
                    break; }
                default: break;
            }
        } catch (Throwable ex) {
            return null;
        }
        if (t != null && shape != null && shape.length > 1) t = t.reshape(shape);
        else if (t != null && shape != null && shape.length == 0) t = t.reshape(new long[0]);
        return t;
    }

    private static void saveTorchTensors(
            Map<String, org.bytedeco.pytorch.Tensor> tensors, File file) throws IOException {
        
        Map<String, org.bytedeco.pytorch.Tensor> cpuTensors = new LinkedHashMap<>();
        for (Map.Entry<String, org.bytedeco.pytorch.Tensor> e : tensors.entrySet()) {
            if (e.getValue() != null && e.getValue().defined()) {
                cpuTensors.put(e.getKey(), e.getValue().cpu().contiguous());
            }
        }
        
        // Write a genuine torch.save ZIP pickle archive (readable by Python torch.load),
        // not safetensors bytes under a .pt name.
        Map<String, TensorData> tdMap = new LinkedHashMap<>();
        for (Map.Entry<String, org.bytedeco.pytorch.Tensor> e : cpuTensors.entrySet()) {
            TensorData td = org.bytedeco.pytorch.loader.ModelLoader.toTensorData(e.getKey(), e.getValue());
            if (td != null) tdMap.put(e.getKey(), td);
        }
        NativePT.save(tdMap, file);
    }

    // ---- ZIP reading ----

    /**
     * 读取 ZIP 内所有条目。
     *
     * 注意：不能直接用 {@link ZipInputStream}。PyTorch 的 torch.save 在
     * 流式写入时用的是 STORED（不压缩）+ data descriptor（zip64），
     * ZipInputStream 遇到这种条目会抛
     * "only DEFLATED entries can have EXT descriptor"。
     * {@link ZipFile} 走 central directory，能正确处理。
     *
     * 另外要兼容「非 zip 的裸 pickle 文件」（老版本 torch.save(_use_new_zipfile_serialization=False)）。
     */
    private static Map<String, byte[]> readZipContents(File file) throws IOException {
        Map<String, byte[]> contents = new LinkedHashMap<>();

        // 先判断是不是 ZIP（magic = "PK\003\004"）。
        byte[] head = new byte[4];
        try (FileInputStream in = new FileInputStream(file)) {
            int n = in.read(head);
            if (n < 4 || head[0] != 'P' || head[1] != 'K' ||
                    (head[2] != 3 && head[2] != 5 && head[2] != 7)) {
                // 裸 pickle 流
                byte[] all = readAllBytes(file);
                contents.put("", all);
                return contents;
            }
        }

        try (ZipFile zf = new ZipFile(file)) {
            Enumeration<? extends ZipEntry> en = zf.entries();
            while (en.hasMoreElements()) {
                ZipEntry entry = en.nextElement();
                if (entry.isDirectory()) continue;
                try (InputStream in = zf.getInputStream(entry)) {
                    contents.put(entry.getName(), readAllBytes(in));
                }
            }
        }
        return contents;
    }

    private static byte[] readAllBytes(File file) throws IOException {
        try (InputStream in = new FileInputStream(file)) {
            return readAllBytes(in);
        }
    }

    private static byte[] readAllBytes(InputStream in) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        int read;
        while ((read = in.read(buffer)) != -1) {
            baos.write(buffer, 0, read);
        }
        return baos.toByteArray();
    }

    private static String findRoot(Set<String> names) {
        for (String name : names) {
            if (name.endsWith("/data.pkl")) {
                return name.substring(0, name.length() - "data.pkl".length());
            }
        }
        return "";
    }

    private static String readMetadata(Map<String, byte[]> contents, String key, String defaultValue) {
        byte[] data = contents.get(key);
        if (data == null) return defaultValue;
        return new String(data, StandardCharsets.US_ASCII).trim();
    }

    // ---- Show / display methods ----

    /**
     * Print tensors to stdout in PyTorch-style format.
     */
    public static void printSchema(File file) throws IOException {
        System.out.println(schema(file));
    }

    /**
     * Get DataFrame-style schema string showing all tensor metadata.
     */
    public static String schema(File file) throws IOException {
        return schema(load(file));
    }

    /**
     * Get DataFrame-style schema string.
     */
    public static String schema(Map<String, TensorData> tensors) {
        return new PTShow().schema(tensors);
    }

    /**
     * Get a string representation of the tensors (like Python print).
     */
    public static String show(File file) throws IOException {
        return show(load(file));
    }

    public static String show(Map<String, TensorData> tensors) {
        return new PTShow().showString(tensors);
    }

    private static String formatShape(long[] shape) {
        if (shape == null || shape.length == 0) return "[]";
        StringBuilder sb = new StringBuilder();
        sb.append("[");
        for (int i = 0; i < shape.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(shape[i]);
        }
        sb.append("]");
        return sb.toString();
    }

    // ---- Inner classes ----

    public enum DataType {
        FLOAT64(8, true), FLOAT32(4, true), FLOAT16(2, true), BFLOAT16(2, true),
        FLOAT8(1, true),
        INT64(8, false), INT32(4, false), INT16(2, false), INT8(1, false),
        UINT8(1, false), BOOL(1, false);

        private final int size;
        private final boolean isFloat;

        DataType(int size, boolean isFloat) {
            this.size = size;
            this.isFloat = isFloat;
        }

        public int sizeBytes() { return size; }
        public int elementSize() { return size; }
        public boolean isFloat() { return isFloat; }

        /** 按名字解析 dtype（{@code "float32"} / {@code "torch.float32"} / {@code "FLOAT32"}）。 */
        public static DataType fromString(String s) {
            if (s == null) return FLOAT32;
            String n = s.trim();
            int dot = n.lastIndexOf('.');
            if (dot >= 0) n = n.substring(dot + 1);
            switch (n.toLowerCase()) {
                case "float64": case "double": return FLOAT64;
                case "float32": case "float": return FLOAT32;
                case "float16": case "half": return FLOAT16;
                case "bfloat16": case "bf16": return BFLOAT16;
                case "float8": case "float8_e4m3fn": case "float8_e5m2": return FLOAT8;
                case "int64": case "long": return INT64;
                case "int32": case "int": return INT32;
                case "int16": case "short": return INT16;
                case "int8": case "char": return INT8;
                case "uint8": case "byte": return UINT8;
                case "bool": return BOOL;
                default: return FLOAT32;
            }
        }
    }

    public static class TensorData {
        public final String name;
        public final DataType dtype;
        public final long[] shape;
        public final Object array; // float[] or long[]

        public TensorData(String name, DataType dtype, long[] shape, Object array) {
            this.name = name;
            this.dtype = dtype;
            this.shape = shape;
            this.array = array;
        }

        public long elementCount() {
            long count = 1;
            for (long d : shape) count *= d;
            return count;
        }

        public float[] asFloatArray() {
            if (array instanceof float[]) return (float[]) array;
            if (array instanceof long[]) {
                long[] src = (long[]) array;
                float[] dst = new float[src.length];
                for (int i = 0; i < src.length; i++) dst[i] = src[i];
                return dst;
            }
            if (array instanceof int[]) {
                int[] src = (int[]) array;
                float[] dst = new float[src.length];
                for (int i = 0; i < src.length; i++) dst[i] = src[i];
                return dst;
            }
            // ★ BF16 / F16：底层存的是 16 位，需要正确解码 ★
            // 旧实现漏掉这一支，导致 BF16 权重取出来全是 0（数值回填静默失效）。
            if (array instanceof short[]) {
                short[] src = (short[]) array;
                float[] dst = new float[src.length];
                if (dtype == DataType.BFLOAT16) {
                    for (int i = 0; i < src.length; i++) dst[i] = bf16ToFloat(src[i]);
                } else {
                    for (int i = 0; i < src.length; i++) dst[i] = f16ToFloat(src[i]);
                }
                return dst;
            }
            if (array instanceof byte[]) {
                byte[] src = (byte[]) array;
                float[] dst = new float[src.length];
                if (dtype == DataType.BOOL) {
                    for (int i = 0; i < src.length; i++) dst[i] = src[i] != 0 ? 1f : 0f;
                } else if (dtype == DataType.UINT8) {
                    for (int i = 0; i < src.length; i++) dst[i] = src[i] & 0xFF;
                } else {
                    for (int i = 0; i < src.length; i++) dst[i] = src[i];
                }
                return dst;
            }
            if (array instanceof double[]) {
                double[] src = (double[]) array;
                float[] dst = new float[src.length];
                for (int i = 0; i < src.length; i++) dst[i] = (float) src[i];
                return dst;
            }
            return new float[0];
        }

        /** bfloat16（高 16 位截断的 float32）解码。 */
        public static float bf16ToFloat(short bits) {
            return Float.intBitsToFloat(((int) bits & 0xFFFF) << 16);
        }

        /** IEEE 754 half（f16）解码。 */
        public static float f16ToFloat(short bits) {
            int h = bits & 0xFFFF;
            int sign = (h >>> 15) & 0x1;
            int exp = (h >>> 10) & 0x1F;
            int man = h & 0x3FF;
            int bits32;
            if (exp == 0) {
                if (man == 0) {
                    bits32 = sign << 31;               // ±0
                } else {
                    // 次正规：正规化
                    exp = 127 - 15 + 1;
                    while ((man & 0x400) == 0) { man <<= 1; exp--; }
                    man &= 0x3FF;
                    bits32 = (sign << 31) | (exp << 23) | (man << 13);
                }
            } else if (exp == 0x1F) {
                bits32 = (sign << 31) | 0x7F800000 | (man << 13);  // Inf / NaN
            } else {
                bits32 = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
            }
            return Float.intBitsToFloat(bits32);
        }

        public long[] asLongArray() {
            if (array instanceof long[]) return (long[]) array;
            if (array instanceof float[]) {
                float[] src = (float[]) array; long[] dst = new long[src.length];
                for (int i = 0; i < src.length; i++) dst[i] = (long) src[i]; return dst;
            }
            if (array instanceof double[]) {
                double[] src = (double[]) array; long[] dst = new long[src.length];
                for (int i = 0; i < src.length; i++) dst[i] = (long) src[i]; return dst;
            }
            if (array instanceof int[]) {
                int[] src = (int[]) array; long[] dst = new long[src.length];
                for (int i = 0; i < src.length; i++) dst[i] = src[i]; return dst;
            }
            if (array instanceof short[]) {
                short[] src = (short[]) array; long[] dst = new long[src.length];
                for (int i = 0; i < src.length; i++) dst[i] = src[i]; return dst;
            }
            if (array instanceof byte[]) {
                byte[] src = (byte[]) array; long[] dst = new long[src.length];
                for (int i = 0; i < src.length; i++) dst[i] = dtype == DataType.UINT8 ? (src[i] & 0xFF) : (dtype == DataType.BOOL ? (src[i] != 0 ? 1 : 0) : src[i]);
                return dst;
            }
            if (array instanceof boolean[]) {
                boolean[] src = (boolean[]) array; long[] dst = new long[src.length];
                for (int i = 0; i < src.length; i++) dst[i] = src[i] ? 1 : 0; return dst;
            }
            return new long[0];
        }

        public String preview() {
            int show = Math.min(5, (int) Math.min(elementCount(), (long) (array == null ? 0 : java.lang.reflect.Array.getLength(array)))); if (show <= 0) return "";
            if (dtype.isFloat) {
                float[] arr = asFloatArray();
                StringBuilder sb = new StringBuilder();
                for (int i = 0; i < show; i++) {
                    if (i > 0) sb.append(", ");
                    sb.append(String.format("%.4f", arr[i]));
                }
                if (elementCount() > show) sb.append(", ...");
                return sb.toString();
            } else {
                long[] arr = asLongArray();
                StringBuilder sb = new StringBuilder();
                for (int i = 0; i < show; i++) {
                    if (i > 0) sb.append(", ");
                    sb.append(arr[i]);
                }
                if (elementCount() > show) sb.append(", ...");
                return sb.toString();
            }
        }
    }

    static class StorageInfo {
        String dtype;
        String device;
        int size;
        byte[] data;
    }

    static class TensorBuildInfo {
        String name;
        String storageKey;
        long[] shape;
        long storageOffset;
        long[] stride;
        boolean requiresGrad;
    }

    // ---- Pickle Parser ----
    //
    // Pure-Java pickle unpickler that extracts PyTorch tensor rebuild metadata
    // from a .pt file's data.pkl without executing Python code.
    //
    // Strategy:
    //   - Run a real pickle dispatch (stack + memo + BINPERSID).
    //   - On GLOBAL/STACK_GLOBAL for torch.*Storage, capture a storage
    //     placeholder and remember its dtype / filename / device / size.
    //   - On REDUCE for torch._utils._rebuild_tensor_v2 / _rebuild_qtensor /
    //     _rebuild_parameter / _rebuild_sparse_tensor etc., capture
    //     (storage, offset, size, stride, requires_grad, ...).
    //   - Top-level DICT keys become tensor names; values become
    //     TensorBuildInfo entries. Nested dicts are flattened with
    //     dot-separated paths. Top-level non-dict objects fall back to
    //     positional names tensor_0, tensor_1, ...

    static class PickleParser {
        // Pickle opcodes we actually need.
        private static final int OP_PROTO       = 0x80;
        private static final int OP_FRAME       = 0x95;
        private static final int OP_MEMOIZE     = 0x94;
        private static final int OP_MARK        = '('; // 0x28
        private static final int OP_STOP        = '.'; // 0x2e
        private static final int OP_POP         = '0'; // 0x30
        private static final int OP_POP_MARK    = '1'; // 0x31
        private static final int OP_EMPTY_TUPLE = ')'; // 0x29
        private static final int OP_EMPTY_LIST  = ']'; // 0x5d
        private static final int OP_EMPTY_DICT  = '}'; // 0x7d
        private static final int OP_TUPLE1      = 0x85;
        private static final int OP_TUPLE2      = 0x86;
        private static final int OP_TUPLE3      = 0x87;
        private static final int OP_TUPLE       = 't'; // 0x74
        private static final int OP_LIST        = 'l'; // 0x6c
        private static final int OP_DICT        = 'd'; // 0x75
        private static final int OP_SETITEM     = 's'; // 0x73
        private static final int OP_SETITEMS    = 0x75; // 'u'
        private static final int OP_APPEND      = 0x61; // 'a'
        private static final int OP_APPENDS     = 0x65; // 'e'
        private static final int OP_ADDITEMS    = 0x90;
        private static final int OP_FROZENSET   = 0x91;
        private static final int OP_GLOBAL      = 'c'; // 0x63
        private static final int OP_STACK_GLOBAL= 0x93;
        private static final int OP_INST        = 'i'; // 0x69
        private static final int OP_OBJ         = 'o'; // 0x6f
        private static final int OP_NEWOBJ      = 0x81;
        private static final int OP_NEWOBJ_EX   = 0x92;
        private static final int OP_REDUCE      = 'R'; // 0x52
        private static final int OP_BUILD       = 'b'; // 0x62
        private static final int OP_PERSID      = 'P'; // 0x50
        private static final int OP_BINPERSID   = 'Q'; // 0x51
        private static final int OP_PUT         = 'p'; // 0x70
        private static final int OP_BINPUT      = 'q'; // 0x71
        private static final int OP_LONG_BINPUT = 0x72; // 'r'
        private static final int OP_GET         = 'g'; // 0x67
        private static final int OP_BINGET      = 'h'; // 0x68
        private static final int OP_LONG_BINGET = 0x6a;
        private static final int OP_NONE        = 'N'; // 0x4e
        private static final int OP_NEW_TRUE    = 0x88; // protocol 4
        private static final int OP_NEW_FALSE   = 0x89; // protocol 4
        // protocol 0/1/2 has no dedicated TRUE/FALSE opcodes; legacy code uses
        // INT with payload '01\n' / '00\n'. We don't define OP_TRUE / OP_FALSE.
        private static final int OP_INT         = 'I'; // 0x49
        private static final int OP_BININT      = 'J'; // 0x4a
        private static final int OP_BININT1     = 'K'; // 0x4b
        private static final int OP_BININT2     = 'M'; // 0x4d
        private static final int OP_LONG1       = 0x8a;
        private static final int OP_DUP           = '2';
        private static final int OP_LONG4       = 0x8b;
        // 注意：上面的 OP_LONG1=0x83 / OP_LONG4=0x8b 是本文件自定义的
        // 「长度前缀字符串」解析路径，与 pickle 标准不同。
        // 标准 pickle 协议 2 的整数编码是：
        //   'K'  = BININT1（1 字节无符号）
        //   'J'  = BININT （4 字节有符号小端）
        //   'M'  = BININT2（2 字节无符号小端）
        // 写侧（NativePT.writeInt）用的就是这套标准编码。
        private static final int OP_LONG        = 'L'; // 0x4c
        private static final int OP_FLOAT       = 'F'; // 0x46
        private static final int OP_BINFLOAT    = 'G'; // 0x47
        private static final int OP_STRING      = 'S'; // 0x53
        private static final int OP_BINSTRING   = 'T'; // 0x54
        private static final int OP_SHORT_BINSTRING = 'U'; // 0x55
        private static final int OP_BINBYTES    = 'B'; // 0x42
        private static final int OP_SHORT_BINBYTES = 'C'; // 0x43
        private static final int OP_BINBYTES8   = 0x8e;
        private static final int OP_BINUNICODE  = 'X'; // 0x58
        private static final int OP_SHORT_BINUNICODE = 0x8c;
        private static final int OP_BINUNICODE8 = 0x8d;
        private static final int OP_UNICODE     = 'V'; // 0x56

        private final byte[] data;
        // 用 LinkedList 而不是 ArrayDeque：pickle 的 NONE opcode 会往栈里压入
        // null，而 ArrayDeque 不允许 null 元素（会抛 NPE）。
        private final Deque<Object> stack = new LinkedList<>();
        private final Map<Integer, Object> memo = new HashMap<>();
        private final Deque<Integer> markPositions = new ArrayDeque<>();

        // Pending tensor build info, keyed by REDUCE-call order. The final
        // names come from the surrounding container (dict keys, list index).
        private final Map<Integer, TensorBuildInfo> pendingTensors = new HashMap<>();
        // Filename seen in a persistent-id tuple -> StorageInfo placeholder.
        private final Map<String, StorageInfo> storageByFilename = new HashMap<>();
        // Filename -> integer index into the ZIP's data/ directory.
        private final Map<String, Integer> storageIndex = new HashMap<>();
        // Top-level object left on the stack after STOP.
        private Object rootObject;

        PickleParser(byte[] data) {
            this.data = data;
        }

        /**
         * Run the unpickler and collect tensor rebuild metadata.
         */
        void parse(Map<String, StorageInfo> outStorages,
                   Map<String, TensorBuildInfo> outTensors,
                   Map<Integer, byte[]> storageData,
                   ByteOrder order) throws IOException {

            int[] p = new int[]{0};
            dispatchLoop(this.data, p, data.length);
            finalizeResults(outStorages, outTensors, storageData);
        }

        // Single-pass dispatch loop. Reads bytes from `buf` starting at
        // `p[0]` and advances p[0] as it consumes each opcode. Stops on
        // STOP or end of buffer.
        private void dispatchLoop(byte[] buf, int[] p, int end) {
            while (p[0] < end) {
                int op = buf[p[0]++] & 0xff;
                if (op == OP_STOP) {
                    // Capture the top of the stack as the root object.
                    rootObject = stack.isEmpty() ? null : stack.peek();
                    return;
                }
                if (op == OP_PROTO) {
                    if (p[0] < end) p[0]++; // skip protocol byte
                    continue;
                }
                if (op == OP_FRAME) {
                    if (p[0] + 8 > end) return;
                    long frameLen = ByteBuffer.wrap(buf, p[0], 8)
                            .order(ByteOrder.LITTLE_ENDIAN).getLong();
                    p[0] += 8;
                    if (frameLen < 0 || p[0] + frameLen > end) return;
                    int frameStart = p[0];
                    int frameEnd = p[0] + (int) frameLen;
                    dispatchLoop(buf, p, frameEnd);
                    // any leftover bytes after the frame are ignored by design
                    return;
                }
                dispatchWith(op, buf, p);
            }
        }

        private void finalizeResults(Map<String, StorageInfo> outStorages,
                                     Map<String, TensorBuildInfo> outTensors,
                                     Map<Integer, byte[]> storageData) {
            // Resolve storages from collected info: map filename -> bytes.
            for (Map.Entry<String, StorageInfo> e : storageByFilename.entrySet()) {
                String fn = e.getKey();
                StorageInfo si = e.getValue();
                Integer idx = null;
                try { idx = Integer.parseInt(fn); } catch (NumberFormatException nfe) { idx = storageIndex.get(fn); }
                if (idx != null && storageData.containsKey(idx)) {
                    si.data = storageData.get(idx);
                }
                outStorages.put(si.dtype + ":" + fn, si);
                outStorages.put(fn, si);
            }

            // If the top-level container was a dict, prefer those keys for
            // naming the tensors. Otherwise fall back to positional names.
            if (rootObject instanceof Map) {
                flattenDict((Map<?, ?>) rootObject, "", outTensors);
            } else if (rootObject instanceof List) {
                int idx = 0;
                for (Object v : (List<?>) rootObject) {
                    if (v instanceof TensorBuildInfo) {
                        TensorBuildInfo t = (TensorBuildInfo) v;
                        t.name = "tensor_" + idx;
                        outTensors.put(t.name, t);
                    }
                    idx++;
                }
            } else if (rootObject instanceof TensorBuildInfo) {
                TensorBuildInfo t = (TensorBuildInfo) rootObject;
                t.name = "tensor_0";
                outTensors.put(t.name, t);
            } else {
                // Last resort: emit all pending tensors positionally.
                int idx = 0;
                for (TensorBuildInfo t : pendingTensors.values()) {
                    if (t.name == null || t.name.isEmpty() || t.name.startsWith("tensor_")) {
                        // already named; keep
                    }
                    outTensors.put(t.name, t);
                    idx++;
                }
            }
        }

        @SuppressWarnings("unchecked")
        private void flattenDict(Map<?, ?> dict, String prefix,
                                 Map<String, TensorBuildInfo> outTensors) {
            for (Map.Entry<?, ?> e : dict.entrySet()) {
                String key = String.valueOf(e.getKey());
                String fullKey = prefix.isEmpty() ? key : prefix + "." + key;
                Object v = e.getValue();
                if (v instanceof TensorBuildInfo) {
                    TensorBuildInfo t = (TensorBuildInfo) v;
                    t.name = fullKey;
                    outTensors.put(fullKey, t);
                } else if (v instanceof Map) {
                    flattenDict((Map<?, ?>) v, fullKey, outTensors);
                } else if (v instanceof List) {
                    int idx = 0;
                    for (Object item : (List<?>) v) {
                        if (item instanceof TensorBuildInfo) {
                            TensorBuildInfo t = (TensorBuildInfo) item;
                            String name = fullKey + "." + idx;
                            t.name = name;
                            outTensors.put(name, t);
                        } else if (item instanceof Map) {
                            flattenDict((Map<?, ?>) item, fullKey + "." + idx, outTensors);
                        }
                        idx++;
                    }
                }
            }
        }

        private void dispatchWith(int op, byte[] buf, int[] idxHolder) {
            int p = idxHolder[0];
            try {
                switch (op) {
                    // ---- Stack manipulation ----
                    case OP_MARK: {
                        markPositions.push(stack.size());
                        break;
                    }
                    case OP_POP: {
                        if (!stack.isEmpty()) stack.pop();
                        break;
                    }
                    case OP_DUP: {
                        if (!stack.isEmpty()) stack.push(stack.peek());
                        break;
                    }
                    // ---- Containers ----
                    case OP_EMPTY_TUPLE: {
                        stack.push(Collections.emptyList());
                        break;
                    }
                    case OP_EMPTY_LIST: {
                        stack.push(new ArrayList<>());
                        break;
                    }
                    case OP_EMPTY_DICT: {
                        stack.push(new LinkedHashMap<>());
                        break;
                    }
                    case OP_TUPLE1: collectTuple(1, buf, idxHolder); return;
                    case OP_TUPLE2: collectTuple(2, buf, idxHolder); return;
                    case OP_TUPLE3: collectTuple(3, buf, idxHolder); return;
                    case OP_TUPLE: {
                        int mark = markPositions.isEmpty() ? -1 : markPositions.pop();
                        List<Object> items = new ArrayList<>();
                        if (mark >= 0) {
                            Object[] arr = stack.toArray();
                            for (int i = mark; i < arr.length; i++) items.add(arr[i]);
                            // remove those elements
                            while (stack.size() > mark) stack.pop();
                        }
                        stack.push(items);
                        break;
                    }
                    case OP_LIST: {
                        int mark = markPositions.isEmpty() ? -1 : markPositions.pop();
                        List<Object> items = new ArrayList<>();
                        if (mark >= 0) {
                            Object[] arr = stack.toArray();
                            for (int i = mark; i < arr.length; i++) items.add(arr[i]);
                            while (stack.size() > mark) stack.pop();
                        }
                        stack.push(items);
                        break;
                    }
                    case OP_DICT: {
                        int mark = markPositions.isEmpty() ? -1 : markPositions.pop();
                        Map<String, Object> m = new LinkedHashMap<>();
                        if (mark >= 0) {
                            Object[] arr = stack.toArray();
                            for (int i = mark; i + 1 < arr.length; i += 2) {
                                m.put(String.valueOf(arr[i]), arr[i + 1]);
                            }
                            while (stack.size() > mark) stack.pop();
                        }
                        stack.push(m);
                        break;
                    }
                    case OP_SETITEM: {
                        if (stack.size() >= 2) {
                            Object v = stack.pop();
                            Object k = stack.pop();
                            Object target = stack.peek();
                            if (target instanceof Map) {
                                ((Map<Object, Object>) target).put(k, v);
                            }
                        }
                        break;
                    }
                    case OP_SETITEMS: {
                        int mark = markPositions.isEmpty() ? -1 : markPositions.pop();
                        Object target = stack.isEmpty() ? null : stack.peek();
                        if (target instanceof Map && mark >= 0) {
                            Object[] arr = stack.toArray();
                            for (int i = mark; i + 1 < arr.length; i += 2) {
                                ((Map<Object, Object>) target).put(arr[i], arr[i + 1]);
                            }
                            while (stack.size() > mark + 1) stack.pop();
                        }
                        break;
                    }
                    case OP_APPEND: {
                        if (stack.size() >= 2) {
                            Object v = stack.pop();
                            Object target = stack.peek();
                            if (target instanceof List) {
                                ((List<Object>) target).add(v);
                            }
                        }
                        break;
                    }
                    case OP_APPENDS: {
                        int mark = markPositions.isEmpty() ? -1 : markPositions.pop();
                        Object target = stack.isEmpty() ? null : stack.peek();
                        if (target instanceof List && mark >= 0) {
                            Object[] arr = stack.toArray();
                            for (int i = mark; i < arr.length; i++) {
                                ((List<Object>) target).add(arr[i]);
                            }
                            while (stack.size() > mark + 1) stack.pop();
                        }
                        break;
                    }
                    case OP_ADDITEMS: {
                        int mark = markPositions.isEmpty() ? -1 : markPositions.pop();
                        Object target = stack.isEmpty() ? null : stack.peek();
                        if (target instanceof Set && mark >= 0) {
                            Object[] arr = stack.toArray();
                            for (int i = mark; i < arr.length; i++) {
                                ((Set<Object>) target).add(arr[i]);
                            }
                            while (stack.size() > mark + 1) stack.pop();
                        }
                        break;
                    }
                    case OP_FROZENSET: {
                        int mark = markPositions.isEmpty() ? -1 : markPositions.pop();
                        Set<Object> s = new LinkedHashSet<>();
                        if (mark >= 0) {
                            Object[] arr = stack.toArray();
                            for (int i = mark; i < arr.length; i++) s.add(arr[i]);
                            while (stack.size() > mark) stack.pop();
                        }
                        stack.push(s);
                        break;
                    }

                    // ---- Memo ----
                    case OP_MEMOIZE: {
                        memo.put(memo.size(), stack.isEmpty() ? null : stack.peek());
                        break;
                    }
                    case OP_PUT: {
                        int idx = readLineInt(buf, idxHolder);
                        Object top = stack.isEmpty() ? null : stack.peek();
                        memo.put(idx, top);
                        break;
                    }
                    case OP_BINPUT: {
                        if (idxHolder[0] >= buf.length) break;
                        int idx = buf[idxHolder[0]++] & 0xff;
                        Object top = stack.isEmpty() ? null : stack.peek();
                        memo.put(idx, top);
                        break;
                    }
                    case OP_LONG_BINPUT: {
                        if (idxHolder[0] + 4 > buf.length) break;
                        int idx = ByteBuffer.wrap(buf, idxHolder[0], 4)
                                .order(ByteOrder.LITTLE_ENDIAN).getInt();
                        idxHolder[0] += 4;
                        Object top = stack.isEmpty() ? null : stack.peek();
                        memo.put(idx, top);
                        break;
                    }
                    case OP_GET: {
                        int idx = readLineInt(buf, idxHolder);
                        stack.push(memo.get(idx));
                        break;
                    }
                    case OP_BINGET: {
                        if (idxHolder[0] >= buf.length) break;
                        int idx = buf[idxHolder[0]++] & 0xff;
                        stack.push(memo.get(idx));
                        break;
                    }
                    case OP_LONG_BINGET: {
                        if (idxHolder[0] + 4 > buf.length) break;
                        int idx = ByteBuffer.wrap(buf, idxHolder[0], 4)
                                .order(ByteOrder.LITTLE_ENDIAN).getInt();
                        idxHolder[0] += 4;
                        stack.push(memo.get(idx));
                        break;
                    }

                    // ---- Singletons ----
                    case OP_NONE: stack.push(null); break;
                    case OP_NEW_TRUE: stack.push(Boolean.TRUE); break;
                    case OP_NEW_FALSE: stack.push(Boolean.FALSE); break;
                    // protocol 0/1/2 has no dedicated TRUE/FALSE opcodes;
                    // legacy code uses INT with payload '01\n' / '00\n'.

                    // ---- Numbers ----
                    case OP_INT: {
                        String s = readLineAscii(buf, idxHolder);
                        stack.push(parseIntLike(s));
                        break;
                    }
                    case OP_BININT: {
                        // pickle 的 'J' = BININT：**4 字节有符号小端**
                        if (idxHolder[0] + 4 > buf.length) break;
                        int v = ByteBuffer.wrap(buf, idxHolder[0], 4)
                                .order(ByteOrder.LITTLE_ENDIAN).getInt();
                        idxHolder[0] += 4;
                        stack.push(v);
                        break;
                    }
                    case OP_BININT1: {
                        if (idxHolder[0] >= buf.length) break;
                        int v = buf[idxHolder[0]++] & 0xff;
                        stack.push(v);
                        break;
                    }
                    case OP_BININT2: {
                        // 'M' = BININT2：**2 字节无符号**小端
                        if (idxHolder[0] + 2 > buf.length) break;
                        int v = ByteBuffer.wrap(buf, idxHolder[0], 2)
                                .order(ByteOrder.LITTLE_ENDIAN).getShort() & 0xffff;
                        idxHolder[0] += 2;
                        stack.push(v);
                        break;
                    }
                    case OP_LONG: {
                        String s = readLineAscii(buf, idxHolder);
                        try {
                            stack.push(Long.parseLong(s.trim()));
                        } catch (NumberFormatException ex) {
                            stack.push(0L);
                        }
                        break;
                    }
                    case OP_LONG1: {
                        if (idxHolder[0] >= buf.length) break;
                        int n = buf[idxHolder[0]++] & 0xff;
                        if (idxHolder[0] + n > buf.length) break;
                        byte[] lb = Arrays.copyOfRange(buf, idxHolder[0], idxHolder[0]+n); idxHolder[0] += n;
                        stack.push(decodeLongBinary(lb));
                        break;
                    }
                    case OP_LONG4: {
                        if (idxHolder[0] + 4 > buf.length) break;
                        int n = ByteBuffer.wrap(buf, idxHolder[0], 4)
                                .order(ByteOrder.LITTLE_ENDIAN).getInt();
                        idxHolder[0] += 4;
                        if (n < 0 || idxHolder[0] + n > buf.length) break;
                        byte[] lb = Arrays.copyOfRange(buf, idxHolder[0], idxHolder[0]+n); idxHolder[0] += n;
                        stack.push(decodeLongBinary(lb));
                        break;
                    }
                    case OP_BINFLOAT: {
                        if (idxHolder[0] + 8 > buf.length) break;
                        double v = ByteBuffer.wrap(buf, idxHolder[0], 8)
                                .order(ByteOrder.BIG_ENDIAN).getDouble();
                        idxHolder[0] += 8;
                        stack.push(v);
                        break;
                    }
                    case OP_FLOAT: {
                        String s = readLineAscii(buf, idxHolder);
                        try {
                            stack.push(Double.parseDouble(s));
                        } catch (NumberFormatException ex) {
                            stack.push(0.0);
                        }
                        break;
                    }

                    // ---- Strings / bytes ----
                    case OP_STRING: {
                        String s = readQuotedString(buf, idxHolder);
                        stack.push(s);
                        break;
                    }
                    case OP_BINSTRING: {
                        if (idxHolder[0] + 4 > buf.length) break;
                        int n = ByteBuffer.wrap(buf, idxHolder[0], 4)
                                .order(ByteOrder.LITTLE_ENDIAN).getInt();
                        idxHolder[0] += 4;
                        if (idxHolder[0] + n > buf.length) break;
                        String s = new String(buf, idxHolder[0], n, StandardCharsets.UTF_8);
                        idxHolder[0] += n;
                        stack.push(s);
                        break;
                    }
                    case OP_SHORT_BINSTRING: {
                        if (idxHolder[0] >= buf.length) break;
                        int n = buf[idxHolder[0]++] & 0xff;
                        if (idxHolder[0] + n > buf.length) break;
                        String s = new String(buf, idxHolder[0], n, StandardCharsets.UTF_8);
                        idxHolder[0] += n;
                        stack.push(s);
                        break;
                    }
                    case OP_UNICODE: {
                        String s = readQuotedString(buf, idxHolder);
                        stack.push(s);
                        break;
                    }
                    case OP_SHORT_BINUNICODE: {
                        if (idxHolder[0] >= buf.length) break;
                        int n = buf[idxHolder[0]++] & 0xff;
                        if (idxHolder[0] + n > buf.length) break;
                        String s = new String(buf, idxHolder[0], n, StandardCharsets.UTF_8);
                        idxHolder[0] += n;
                        stack.push(s);
                        break;
                    }
                    case OP_BINUNICODE: {
                        if (idxHolder[0] + 4 > buf.length) break;
                        int n = ByteBuffer.wrap(buf, idxHolder[0], 4)
                                .order(ByteOrder.LITTLE_ENDIAN).getInt();
                        idxHolder[0] += 4;
                        if (idxHolder[0] + n > buf.length) break;
                        String s = new String(buf, idxHolder[0], n, StandardCharsets.UTF_8);
                        idxHolder[0] += n;
                        stack.push(s);
                        break;
                    }
                    case OP_BINUNICODE8: {
                        if (idxHolder[0] + 8 > buf.length) break;
                        long n = ByteBuffer.wrap(buf, idxHolder[0], 8)
                                .order(ByteOrder.LITTLE_ENDIAN).getLong();
                        idxHolder[0] += 8;
                        if (n < 0 || n > Integer.MAX_VALUE
                                || idxHolder[0] + n > buf.length) break;
                        String s = new String(buf, idxHolder[0], (int) n, StandardCharsets.UTF_8);
                        idxHolder[0] += n;
                        stack.push(s);
                        break;
                    }
                    case OP_BINBYTES: {
                        if (idxHolder[0] + 4 > buf.length) break;
                        int n = ByteBuffer.wrap(buf, idxHolder[0], 4)
                                .order(ByteOrder.LITTLE_ENDIAN).getInt();
                        idxHolder[0] += 4;
                        if (idxHolder[0] + n > buf.length) break;
                        byte[] bytes = Arrays.copyOfRange(buf, idxHolder[0], idxHolder[0] + n);
                        idxHolder[0] += n;
                        stack.push(bytes);
                        break;
                    }
                    case OP_SHORT_BINBYTES: {
                        if (idxHolder[0] >= buf.length) break;
                        int n = buf[idxHolder[0]++] & 0xff;
                        if (idxHolder[0] + n > buf.length) break;
                        byte[] bytes = Arrays.copyOfRange(buf, idxHolder[0], idxHolder[0] + n);
                        idxHolder[0] += n;
                        stack.push(bytes);
                        break;
                    }
                    case OP_BINBYTES8: {
                        if (idxHolder[0] + 8 > buf.length) break;
                        long n = ByteBuffer.wrap(buf, idxHolder[0], 8)
                                .order(ByteOrder.LITTLE_ENDIAN).getLong();
                        idxHolder[0] += 8;
                        if (n < 0 || n > Integer.MAX_VALUE
                                || idxHolder[0] + n > buf.length) break;
                        byte[] bytes = Arrays.copyOfRange(buf, idxHolder[0], idxHolder[0] + (int) n);
                        idxHolder[0] += n;
                        stack.push(bytes);
                        break;
                    }

                    // ---- Class lookup ----
                    case OP_GLOBAL: {
                        String module = readLineAscii(buf, idxHolder);
                        String name = readLineAscii(buf, idxHolder);
                        stack.push(new GlobalRef(module, name));
                        break;
                    }
                    case OP_STACK_GLOBAL: {
                        Object name = stack.isEmpty() ? null : stack.pop();
                        Object module = stack.isEmpty() ? null : stack.pop();
                        String m = module instanceof String ? (String) module : String.valueOf(module);
                        String n = name instanceof String ? (String) name : String.valueOf(name);
                        stack.push(new GlobalRef(m, n));
                        break;
                    }
                    case OP_INST: {
                        // INST pops module and name from the stack, finds
                        // class, then pops args (collected from the last
                        // MARK) and pushes the constructed instance.
                        if (stack.size() < 2) break;
                        Object name = stack.pop();
                        Object module = stack.pop();
                        String m = module instanceof String ? (String) module : String.valueOf(module);
                        String n = name instanceof String ? (String) name : String.valueOf(name);
                        int mark = markPositions.isEmpty() ? -1 : markPositions.pop();
                        List<Object> args = new ArrayList<>();
                        if (mark >= 0 && mark <= stack.size()) {
                            Object[] arr = stack.toArray();
                            for (int i = mark; i < arr.length; i++) args.add(arr[i]);
                            while (stack.size() > mark) stack.pop();
                        }
                        stack.push(applyCallable(new GlobalRef(m, n), args));
                        break;
                    }
                    case OP_OBJ:
                    case OP_NEWOBJ: {
                        // Pop args tuple, pop callable (GlobalRef), invoke.
                        if (stack.size() < 2) break;
                        Object args = stack.pop();
                        Object callable = stack.pop();
                        stack.push(applyCallable(callable, args));
                        break;
                    }
                    case OP_NEWOBJ_EX: {
                        // args, kwargs -> cls(*args, **kwargs)
                        if (stack.size() < 3) break;
                        Object kwargs = stack.pop();
                        Object args = stack.pop();
                        Object callable = stack.pop();
                        stack.push(applyCallable(callable, args));
                        break;
                    }

                    case OP_REDUCE: {
                        if (stack.size() < 2) break;
                        Object args = stack.pop();
                        Object callable = stack.pop();
                        Object result = applyCallable(callable, args);
                        stack.push(result);
                        break;
                    }
                    case OP_BUILD: {
                        if (stack.size() < 2) break;
                        Object state = stack.pop();
                        Object target = stack.pop();
                        applyBuild(target, state);
                        stack.push(target);
                        break;
                    }

                    // ---- Persistent ID ----
                    // In Python pickle both PERSID and BINPERSID pop a
                    // (stack-built) pid tuple from the stack and pass it to
                    // the unpickler's persistent_load hook. We don't
                    // consume bytes for PERSID / BINPERSID; instead we read
                    // the pid from the stack.
                    case OP_PERSID:
                    case OP_BINPERSID: {
                        if (stack.isEmpty()) break;
                        Object pid = stack.pop();
                        stack.push(resolvePersistent(pid));
                        break;
                    }

                    case 0x8f: { stack.push(new LinkedHashSet<>()); break; } // EMPTY_SET
                    case 0x96: { // BYTEARRAY8
                        if (idxHolder[0] + 8 > buf.length) break;
                        long n = ByteBuffer.wrap(buf, idxHolder[0], 8).order(ByteOrder.LITTLE_ENDIAN).getLong(); idxHolder[0]+=8;
                        if (n < 0 || n > Integer.MAX_VALUE || idxHolder[0] + n > buf.length) break;
                        stack.push(Arrays.copyOfRange(buf, idxHolder[0], idxHolder[0]+(int)n)); idxHolder[0]+=n; break;
                    }
                    case 0x97: { stack.push(new byte[0]); break; } // NEXT_BUFFER unsupported in .pt data.pkl (protocol2); placeholder
                    case 0x98: break; // READONLY_BUFFER
                    case OP_POP_MARK: {
                        int mark = markPositions.isEmpty() ? -1 : markPositions.pop();
                        if (mark >= 0) while (stack.size() > mark) stack.pop();
                        break;
                    }
                    default:
                        // Skip unknown opcodes conservatively: try to push a
                        // placeholder so subsequent STACK_GLOBAL / REDUCE
                        // still line up.
                        stack.push(new UnknownOp(op));
                        break;
                }
            } finally {
                // idxHolder[0] may have been advanced by helper; commit back.
                // (No-op when dispatchWith was called with this.data.)
            }
        }

        private void collectTuple(int n, byte[] buf, int[] idxHolder) {
            if (stack.size() < n) {
                stack.push(new ArrayList<>());
                return;
            }
            Object[] arr = stack.toArray();
            List<Object> items = new ArrayList<>(n);
            for (int i = arr.length - n; i < arr.length; i++) items.add(arr[i]);
            while (stack.size() > arr.length - n) stack.pop();
            stack.push(items);
        }

        private static int readLineInt(byte[] buf, int[] idxHolder) {
            String s = readLineAscii(buf, idxHolder);
            try {
                return Integer.parseInt(s.trim());
            } catch (NumberFormatException ex) {
                return 0;
            }
        }

        private static String readLineAscii(byte[] buf, int[] idxHolder) {
            int start = idxHolder[0];
            while (idxHolder[0] < buf.length && buf[idxHolder[0]] != '\n') {
                idxHolder[0]++;
            }
            int end = idxHolder[0];
            if (idxHolder[0] < buf.length) idxHolder[0]++; // consume '\n'
            return new String(buf, start, end - start, StandardCharsets.US_ASCII);
        }

        private static String readQuotedString(byte[] buf, int[] idxHolder) {
            int start = idxHolder[0];
            while (idxHolder[0] < buf.length && buf[idxHolder[0]] != '\n') {
                idxHolder[0]++;
            }
            int end = idxHolder[0];
            if (idxHolder[0] < buf.length) idxHolder[0]++;
            // Pickle STRING: '...'\\n with possible escape sequences. We
            // unescape minimally: \\n -> \n, \\t -> \t, \\\\ -> \\, \\' -> '.
            String raw = new String(buf, start, end - start, StandardCharsets.UTF_8);
            return unescapePickleString(raw);
        }

        private static String unescapePickleString(String raw) {
            if (raw.indexOf('\\') < 0) return raw;
            StringBuilder sb = new StringBuilder(raw.length());
            for (int i = 0; i < raw.length(); i++) {
                char c = raw.charAt(i);
                if (c != '\\' || i + 1 >= raw.length()) {
                    sb.append(c);
                    continue;
                }
                char n = raw.charAt(++i);
                switch (n) {
                    case 'n': sb.append('\n'); break;
                    case 't': sb.append('\t'); break;
                    case 'r': sb.append('\r'); break;
                    case '\\': sb.append('\\'); break;
                    case '\'': sb.append('\''); break;
                    case '"': sb.append('"'); break;
                    case 'a': sb.append('\007'); break;
                    case 'b': sb.append('\b'); break;
                    case 'f': sb.append('\f'); break;
                    case 'v': sb.append('\u000b'); break;
                    case '0': case '1': case '2': case '3':
                    case '4': case '5': case '6': case '7': {
                        int oct = n - '0';
                        for (int k = 0; k < 2 && i + 1 < raw.length(); k++) {
                            char d = raw.charAt(i + 1);
                            if (d < '0' || d > '7') break;
                            oct = oct * 8 + (d - '0');
                            i++;
                        }
                        sb.append((char) oct);
                        break;
                    }
                    case 'x': {
                        if (i + 2 < raw.length()) {
                            int hex = Integer.parseInt(raw.substring(i + 1, i + 3), 16);
                            sb.append((char) hex);
                            i += 2;
                        }
                        break;
                    }
                    default:
                        sb.append(n);
                }
            }
            return sb.toString();
        }

        private static Object decodeLongBinary(byte[] b) {
            if (b.length <= 8) { long v=0; for(int i=b.length-1;i>=0;i--) v=(v<<8)|(b[i]&0xFFL); int sh=64-8*b.length; return (v<<sh)>>sh; }
            byte[] r=new byte[b.length]; for(int i=0;i<b.length;i++) r[i]=b[b.length-1-i]; return new java.math.BigInteger(r);
        }

        private static Object parseIntLike(String s) {
            s = s.trim();
            if (s.isEmpty()) return 0;
            char c0 = s.charAt(0);
            if (c0 == '0' && s.length() > 1 && (s.charAt(1) == 'x' || s.charAt(1) == 'X')) {
                return Integer.parseInt(s.substring(2), 16);
            }
            // Pickle INT uses '01'/'00' as True/False in legacy protocol 0.
            if (s.equals("01")) return Boolean.TRUE;
            if (s.equals("00")) return Boolean.FALSE;
            try {
                return Long.parseLong(s);
            } catch (NumberFormatException ex) {
                return 0L;
            }
        }

        private Object applyCallable(Object callable, Object args) {
            if (!(callable instanceof GlobalRef)) {
                return new BuiltinResult(callable, args);
            }
            GlobalRef ref = (GlobalRef) callable;
            String key = ref.module + " " + ref.name;

            // PyTorch tensor rebuild functions: capture (storage, offset,
            // size, stride, requires_grad, ...) and produce a TensorBuildInfo.
            if (key.startsWith("torch._utils") &&
                    (ref.name.equals("_rebuild_tensor_v2")
                            || ref.name.equals("_rebuild_tensor")
                            || ref.name.equals("_rebuild_qtensor")
                            || ref.name.equals("_rebuild_sparse_tensor")
                            || ref.name.equals("_rebuild_meta_tensor_no_storage")
                            || ref.name.equals("_rebuild_parameter")
                            || ref.name.equals("_rebuild_storage_tensor")
                            || ref.name.equals("_rebuild_subclass"))) {
                TensorBuildInfo info = parseRebuildTensor(ref.name, args);
                if (info != null) {
                    pendingTensors.put(pendingTensors.size(), info);
                }
                return info;
            }

            // torch.*Storage class called as a constructor: persistent_load
            // will have already populated a StorageInfo; the args list usually
            // contains (size,). We just return the storage placeholder.
            if (key.startsWith("torch.") && ref.name.endsWith("Storage")
                    && args instanceof List) {
                List<?> a = (List<?>) args;
                if (!a.isEmpty() && a.get(0) instanceof StorageRef) {
                    return a.get(0);
                }
            }

            // torch.save / torch.* wrappers we don't care about.
            return new BuiltinResult(callable, args);
        }

        private void applyBuild(Object target, Object state) {
            // PyTorch sets backward_hooks via BUILD on the result of
            // _rebuild_tensor_v2; the state dict is typically empty
            // OrderedDict, but it can also be metadata dicts in newer
            // versions. Nothing meaningful to do for tensor objects here.
        }

        private TensorBuildInfo parseRebuildTensor(String fnName, Object args) {
            if (!(args instanceof List)) return null;
            List<?> a = (List<?>) args;
            TensorBuildInfo info = new TensorBuildInfo();
            info.name = "tensor";

            // storage (positional 0): either a StorageRef (BINPERSID) or a
            // memoized object that resolved to one.
            if (a.size() > 0 && a.get(0) instanceof StorageRef) {
                info.storageKey = ((StorageRef) a.get(0)).filename;
            }

            // storage_offset (1)
            if (a.size() > 1) {
                info.storageOffset = asLong(a.get(1));
            }

            // size (2) - tuple of ints
            if (a.size() > 2 && a.get(2) instanceof List) {
                info.shape = ((List<?>) a.get(2)).stream()
                        .mapToLong(o -> asLong(o)).toArray();
            }

            // stride (3) - tuple of ints
            if (a.size() > 3 && a.get(3) instanceof List) {
                info.stride = ((List<?>) a.get(3)).stream()
                        .mapToLong(o -> asLong(o)).toArray();
            }

            // requires_grad (4)
            if (a.size() > 4) {
                Object rg = a.get(4);
                if (rg instanceof Boolean) {
                    info.requiresGrad = (Boolean) rg;
                } else if (rg instanceof Number) {
                    info.requiresGrad = ((Number) rg).intValue() != 0;
                } else if (rg != null) {
                    info.requiresGrad = Boolean.parseBoolean(String.valueOf(rg));
                }
            }

            return info;
        }

        private static long asLong(Object o) {
            if (o == null) return 0;
            if (o instanceof Long) return (Long) o;
            if (o instanceof Integer) return ((Integer) o).longValue();
            if (o instanceof Number) return ((Number) o).longValue();
            if (o instanceof Boolean) return ((Boolean) o) ? 1L : 0L;
            try {
                return Long.parseLong(String.valueOf(o));
            } catch (NumberFormatException ex) {
                return 0L;
            }
        }

        private Object resolvePersistent(Object pidObj) {
            // pidObj is a stack-built tuple (or list) that PyTorch's
            // persistent_load receives. Its shape is:
            //   ('storage', dtype_class, '', '<device>', size)
            // dtype_class is normally a GlobalRef from the preceding
            // GLOBAL/STACK_GLOBAL opcode in the pickle stream.
            StorageInfo si = new StorageInfo();
            si.dtype = "Unknown";
            si.device = "cpu";
            si.size = 0;

            String filename = null;
            String dtypeClassName = null;

            try {
                if (pidObj instanceof List) {
                    List<?> pid = (List<?>) pidObj;
                    if (pid.size() >= 5) {
                        String tag = String.valueOf(pid.get(0));
                        if ("storage".equals(tag) || "Storage".equals(tag)) {
                            Object dtypeClass = pid.get(1);
                            if (dtypeClass instanceof GlobalRef) {
                                dtypeClassName = ((GlobalRef) dtypeClass).name;
                            } else {
                                dtypeClassName = String.valueOf(dtypeClass);
                            }
                            filename = String.valueOf(pid.get(2));
                            si.device = String.valueOf(pid.get(3));
                            Object sizeObj = pid.get(4);
                            if (sizeObj instanceof Number) {
                                si.size = ((Number) sizeObj).intValue();
                            } else {
                                try {
                                    si.size = Integer.parseInt(String.valueOf(sizeObj));
                                } catch (NumberFormatException ex) {
                                    si.size = 0;
                                }
                            }
                        }
                    }
                }
            } catch (RuntimeException ex) {
                // Best-effort; leave defaults.
            }

            if (dtypeClassName != null) {
                si.dtype = classNameToDtype(dtypeClassName);
            }
            if (filename == null || filename.isEmpty()) {
                filename = "_anon_" + storageIndex.size();
            }
            if (!storageByFilename.containsKey(filename)) {
                storageByFilename.put(filename, si);
                storageIndex.put(filename, storageIndex.size());
            }
            return new StorageRef(filename, si);
        }

        private static String classNameToDtype(String className) {
            // e.g. "torch.FloatStorage", "torch.cuda.LongStorage",
            //      "torch.BFloat16Storage", "torch.HalfStorage".
            String n = className;
            int dot = n.lastIndexOf('.');
            if (dot >= 0) n = n.substring(dot + 1);
            n = n.replace("Storage", "");
            if (n.endsWith("CUDA") || n.endsWith("Cuda")) {
                n = n.substring(0, n.length() - 4);
            }
            // Convert Python class name -> canonical dtype string used
            // elsewhere in PT.java's parseDataType.
            switch (n) {
                case "Float":   return "float32";
                case "Double":  return "float64";
                case "Half":    return "float16";
                case "BFloat16":return "bfloat16";
                case "Long":    return "int64";
                case "Int":     return "int32";
                case "Short":   return "int16";
                case "Char":    return "int8";
                case "Byte":    return "uint8";
                case "Bool":    return "bool";
                case "ComplexFloat": return "complex64";
                case "ComplexDouble": return "complex128";
                default:        return n;
            }
        }

        /** Tag class to remember a class+module from GLOBAL/STACK_GLOBAL. */
        static final class GlobalRef {
            final String module;
            final String name;
            GlobalRef(String module, String name) {
                this.module = module;
                this.name = name;
            }
            @Override
            public String toString() {
                return module + "." + name;
            }
        }

        /** Tag class for an unknown opcode pushed onto the stack. */
        static final class UnknownOp {
            final int op;
            UnknownOp(int op) { this.op = op; }
        }

        /** Tag class for results of REDUCE that we don't recognize. */
        static final class BuiltinResult {
            final Object callable;
            final Object args;
            BuiltinResult(Object callable, Object args) {
                this.callable = callable;
                this.args = args;
            }
        }

        /** Reference to a storage placeholder, captured from BINPERSID. */
        static final class StorageRef {
            final String filename;
            final StorageInfo info;
            StorageRef(String filename, StorageInfo info) {
                this.filename = filename;
                this.info = info;
            }
            @Override
            public String toString() {
                return "StorageRef(" + filename + ", " + info.dtype + ", " + info.size + ")";
            }
        }
    }
}
