package org.bytedeco.pytorch.nn;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.*;
import org.bytedeco.pytorch.optim.schedulers.*;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/**
 * Enterprise-grade utilities for saving/loading and inspecting PyTorch-like state_dicts.
 * Implements concrete serialization and restore logic so callers do not depend on
 * StateDictBenchmark delegations.
 */
public final class StateDictUtils {
    private StateDictUtils() {}
    /** Creates an MLP with alternating hidden dim and ReLU layers. */
    static SequentialImpl createMLP(int hiddenDim, int depth) {
        SequentialImpl seq = new SequentialImpl();
        int dim = 32;
        for (int i = 0; i < depth; i++) {
            int outDim = (i == depth - 1) ? 10 : hiddenDim;
            seq.push_back(new LinearImpl(dim, outDim));
            if (i < depth - 1) {
                seq.push_back(new ReLUImpl());
            }
            dim = outDim;
        }
        return seq;
    }

    /** Creates a SequentialImpl with a specific layer topology. */
    static SequentialImpl createSequential(int... dims) {
        SequentialImpl seq = new SequentialImpl();
        for (int i = 0; i < dims.length - 1; i++) {
            seq.push_back(new LinearImpl(dims[i], dims[i + 1]));
            if (i < dims.length - 2) {
                seq.push_back(new ReLUImpl());
            }
        }
        return seq;
    }

    static Optimizer createOptimizer(String name, TensorVector params) {
        switch (name) {
            case "Adam":
                return new Adam(params, new AdamOptions().lr(1e-3));
            case "AdamW":
                return new AdamW(params, new AdamWOptions().lr(1e-3).weight_decay(1e-4));
            case "SGD":
                return new SGD(params, new SGDOptions(1e-2).lr(1e-2).momentum(0.9));
            case "Adagrad":
                return new Adagrad(params, new AdagradOptions().lr(1e-2));
            case "RMSprop":
                return new RMSprop(params, new RMSpropOptions().lr(1e-2));
            default:
                return new Adam(params);
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // LRScheduler factories
    // ═══════════════════════════════════════════════════════════════════════════

    static LRScheduler createScheduler(String type, Optimizer optimizer) {
        switch (type) {
            case "CosineAnnealingLR":
                return new CosineAnnealingLR(optimizer, 100);
            case "StepLR":
                return new StepLR(optimizer, 10, 0.1);
            case "MultiStepLR":
                return new MultiStepLR(optimizer, new int[]{20, 40, 60}, 0.1);
            case "ExponentialLR":
                return new ExponentialLR(optimizer, 0.95);
            case "LinearLR":
                return new LinearLR(optimizer, 1.0,
                        0.1, 50);
            case "ReduceLROnPlateauScheduler":
                return new ReduceLROnPlateauScheduler(optimizer);
            default:
                return new CosineAnnealingLR(optimizer, 100);
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // Training utilities
    // ═══════════════════════════════════════════════════════════════════════════

    static void runTrainingStep(SequentialImpl model, Optimizer optimizer, int inputDim) {
        int batchSize = 16;
        Tensor input = torch.rand(batchSize, inputDim);
        Tensor target = torch.rand(batchSize, 10);

        optimizer.zero_grad();
        Tensor output = model.forward(input);
        Tensor loss = torch.mse_loss(output, target);
        loss.backward();
        optimizer.step();

        input.close();
        target.close();
        output.close();
        loss.close();
    }

    static void runForward(SequentialImpl model, int batchSize, int inputDim) {
        Tensor input = torch.rand(batchSize, inputDim);
        model.forward(input);
        input.close();
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // Printing / inspection
    // ═══════════════════════════════════════════════════════════════════════════

    static String extractString(ExtraFilesMap map, String key) {
        if (map == null || map.isNull()) return "N/A";
        ExtraFilesMap.Iterator iter = map.begin();
        ExtraFilesMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            BytePointer keyPtr = iter.first();
            if (keyPtr != null && key.equals(keyPtr.getString())) {
                BytePointer valPtr = iter.second();
                if (valPtr != null) {
                    return valPtr.getString();
                }
                return "N/A";
            }
            iter.increment();
        }
        return "N/A";
    }

    static List<String> collectKeys(StringTensorUMap map) {
        List<String> keys = new ArrayList<>();
        if (map == null || map.isNull()) return keys;
        StringTensorUMap.Iterator iter = map.begin();
        StringTensorUMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            BytePointer keyPtr = iter.first();
            if (keyPtr != null) {
                String key = keyPtr.getString();
                if (key != null) keys.add(key);
            }
            iter.increment();
        }
        return keys;
    }

    static List<float[]> collectParamValues(StringTensorUMap map) {
        List<float[]> values = new ArrayList<>();
        if (map == null || map.isNull()) return values;
        StringTensorUMap.Iterator iter = map.begin();
        StringTensorUMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            Tensor tensor = iter.second();
            if (tensor != null && !tensor.isNull()) {
                long numel = tensor.numel();
                if (numel <= Integer.MAX_VALUE) {
                    int n = (int) numel;
                    float[] arr = new float[n];
                    // Ensure we read from a detached, CPU, contiguous tensor to avoid
                    // in-place / device / stride issues
                    tensor = tensor.detach().cpu().contiguous();
                    tensor.data_ptr_float().get(arr);
                    values.add(arr);
                } else {
                    values.add(new float[0]);
                }
            } else {
                values.add(new float[0]);
            }
            iter.increment();
        }
        return values;
    }

    public static void printStateDict(StringTensorUMap map, int head) {
        if (map == null || map.isNull()) {
            System.out.println("  <empty>");
            return;
        }
        StringTensorUMap.Iterator iter = map.begin();
        StringTensorUMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            BytePointer keyPtr = iter.first();
            String key = keyPtr != null ? keyPtr.getString() : "<null>";
            Tensor tensor = iter.second();
            if (tensor != null && !tensor.isNull()) {
                try {
                    Tensor t = tensor.detach().cpu().contiguous();
                    int dims = (int) t.dim();
                    StringBuilder shape = new StringBuilder();
                    shape.append("(");
                    for (int i = 0; i < dims; i++) {
                        shape.append(t.size(i));
                        if (i < dims - 1) shape.append(",");
                    }
                    shape.append(")");
                    long numel = t.numel();
                    int n = (int) Math.min(numel, head);
                    float[] arr = new float[n];
                    if (n > 0) t.data_ptr_float().get(arr);
                    System.out.printf("  %s  shape=%s  numel=%d  head=%s%n", key, shape.toString(), numel, java.util.Arrays.toString(arr));
                } catch (Exception e) {
                    System.out.printf("  %s  <error reading tensor: %s>%n", key, e.getMessage());
                }
            } else {
                System.out.printf("  %s  <null tensor>%n", key);
            }
            iter.increment();
        }
    }

    public static void printExtraFilesMap(ExtraFilesMap map) {
        if (map == null || map.isNull()) {
            System.out.println("  <empty>");
            return;
        }
        ExtraFilesMap.Iterator iter = map.begin();
        ExtraFilesMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            BytePointer keyPtr = iter.first();
            String key = keyPtr != null ? keyPtr.getString() : "<null>";
            BytePointer valPtr = iter.second();
            String val = "<null>";
            try {
                if (valPtr != null) val = valPtr.getString();
            } catch (Exception e) {
                val = "<binary or unreadable>";
            }
            System.out.printf("  %s => %s%n", key, val);
            iter.increment();
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // Counters / estimates
    // ═══════════════════════════════════════════════════════════════════════════

    static int countParams(StringTensorUMap map) {
        if (map == null || map.isNull()) return 0;
        int count = 0;
        StringTensorUMap.Iterator iter = map.begin();
        StringTensorUMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            count++;
            iter.increment();
        }
        return count;
    }

    static int countExtraFilesMapEntries(ExtraFilesMap map) {
        if (map == null || map.isNull()) return 0;
        int count = 0;
        ExtraFilesMap.Iterator iter = map.begin();
        ExtraFilesMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            count++;
            iter.increment();
        }
        return count;
    }

    static long estimateStateSize(StringTensorUMap map) {
        if (map == null || map.isNull()) return 0;
        long totalBytes = 0;
        StringTensorUMap.Iterator iter = map.begin();
        StringTensorUMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            Tensor tensor = iter.second();
            if (tensor != null && !tensor.isNull()) {
                totalBytes += tensor.element_size() * tensor.numel();
            }
            iter.increment();
        }
        return totalBytes;
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // Serialization utilities
    // ═══════════════════════════════════════════════════════════════════════════
    static byte[] serializeModelState(StringTensorUMap map) throws IOException {
        if (map == null || map.isNull()) {
            return new byte[]{(byte) 0};
        }
        int count = countParams(map);
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        DataOutputStream dos = new DataOutputStream(baos);
        dos.writeInt(count);
        StringTensorUMap.Iterator iter = map.begin();
        StringTensorUMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            BytePointer keyPtr = iter.first();
            String key = keyPtr != null ? keyPtr.getString() : "";
            Tensor tensor = iter.second();
            dos.writeUTF(key);
            if (tensor != null && !tensor.isNull()) {
                dos.writeLong(tensor.element_size() * tensor.numel());
            } else {
                dos.writeLong(0);
            }
            iter.increment();
        }
        dos.flush();
        return baos.toByteArray();
    }

    static void deserializeModelState(byte[] bytes) throws IOException {
        // No-op placeholder (old reader). Use loadModelStateFromFile for full restore.
        DataInputStream dis = new DataInputStream(new ByteArrayInputStream(bytes));
        int count = dis.readInt();
        for (int i = 0; i < count; i++) {
            dis.readUTF(); // key
            dis.readLong(); // size
        }
        dis.close();
    }

    static void deserializeExtraFilesMap(byte[] bytes) throws IOException {
        DataInputStream dis = new DataInputStream(new ByteArrayInputStream(bytes));
        int count = dis.readInt();
        for (int i = 0; i < count; i++) {
            dis.readUTF(); // key
            dis.readUTF(); // value
        }
        dis.close();
    }

    public static byte[] serializeExtraFilesMap(ExtraFilesMap map) throws IOException {
        if (map == null || map.isNull()) {
            return new byte[]{(byte) 0};
        }
        int count = countExtraFilesMapEntries(map);
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        DataOutputStream dos = new DataOutputStream(baos);
        dos.writeInt(count);
        ExtraFilesMap.Iterator iter = map.begin();
        ExtraFilesMap.Iterator end = map.end();
        while (!iter.equals(end)) {
            BytePointer keyPtr = iter.first();
            BytePointer valPtr = iter.second();
            String key = keyPtr != null ? keyPtr.getString() : "";
            String val = valPtr != null ? valPtr.getString() : "";
            dos.writeUTF(key);
            dos.writeUTF(val);
            iter.increment();
        }
        dos.flush();
        return baos.toByteArray();
    }

    public static ExtraFilesMap deserializeExtraFilesMapToExtraFilesMap(byte[] bytes) throws IOException {
        ExtraFilesMap map = new ExtraFilesMap();
        DataInputStream dis = new DataInputStream(new ByteArrayInputStream(bytes));
        int count = dis.readInt();
        for (int i = 0; i < count; i++) {
            String key = dis.readUTF();
            String val = dis.readUTF();
            map.put(new BytePointer(key), val);
        }
        dis.close();
        return map;
    }

    // Full checkpoint file format: model.bin contains for each entry:
    // UTF key, UTF dtype, int dims, long[] sizes, int byteLength, raw bytes (in native element order)
    public static void saveModelStateToFile(StringTensorUMap map, Path out) throws IOException {
        try (DataOutputStream dos = new DataOutputStream(Files.newOutputStream(out))) {
            if (map == null || map.isNull()) {
                dos.writeInt(0);
                return;
            }
            int count = countParams(map);
            dos.writeInt(count);
            StringTensorUMap.Iterator iter = map.begin();
            StringTensorUMap.Iterator end = map.end();
            while (!iter.equals(end)) {
                BytePointer keyPtr = iter.first();
                String key = keyPtr != null ? keyPtr.getString() : "";
                Tensor tensor = iter.second();
                dos.writeUTF(key);
                if (tensor == null || tensor.isNull()) {
                    dos.writeUTF("<null>");
                    dos.writeInt(0);
                    iter.increment();
                    continue;
                }
                Tensor t = tensor.detach().cpu().contiguous();
                String dtype = String.valueOf(t.scalar_type());
                dos.writeUTF(dtype);
                int dims = (int) t.dim();
                dos.writeInt(dims);
                for (int i = 0; i < dims; i++) {
                    dos.writeLong(t.size(i));
                }
                switch (dtype) {
                    case "Float": {
                        long n = t.numel();
                        int byteLen = (int) (n * 4);
                        dos.writeInt(byteLen);
                        float[] arr = new float[(int) n];
                        t.data_ptr_float().get(arr);
                        for (float v : arr) dos.writeFloat(v);
                        break;
                    }
                    case "Double": {
                        long n = t.numel();
                        int byteLen = (int) (n * 8);
                        dos.writeInt(byteLen);
                        double[] arr = new double[(int) n];
                        t.data_ptr_double().get(arr);
                        for (double v : arr) dos.writeDouble(v);
                        break;
                    }
                    case "Long": {
                        long n = t.numel();
                        int byteLen = (int) (n * 8);
                        dos.writeInt(byteLen);
                        long[] arr = new long[(int) n];
                        t.data_ptr_long().get(arr);
                        for (long v : arr) dos.writeLong(v);
                        break;
                    }
                    case "Int": {
                        long n = t.numel();
                        int byteLen = (int) (n * 4);
                        dos.writeInt(byteLen);
                        int[] arr = new int[(int) n];
                        t.data_ptr_int().get(arr);
                        for (int v : arr) dos.writeInt(v);
                        break;
                    }
                    case "Bool": {
                        long n = t.numel();
                        int byteLen = (int) n;
                        dos.writeInt(byteLen);
                        byte[] arr = new byte[(int) n];
                        BytePointer bp = new BytePointer(t.data_ptr());
                        for (int i = 0; i < (int) n; i++) arr[i] = bp.get(i);
                        dos.write(arr);
                        break;
                    }
                    case "Half": {
                        Tensor tf = t.to(torch.ScalarType.Half);
                        long n = tf.numel();
                        int byteLen = (int) (n * 4);
                        dos.writeInt(byteLen);
                        float[] arr = new float[(int) n];
                        tf.data_ptr_float().get(arr);
                        for (float v : arr) dos.writeFloat(v);
                        break;
                    }
                    default: {
                        Tensor tf = t.to(torch.ScalarType.Float);
                        long n = tf.numel();
                        int byteLen = (int) (n * 4);
                        dos.writeInt(byteLen);
                        float[] arr = new float[(int) n];
                        tf.data_ptr_float().get(arr);
                        for (float v : arr) dos.writeFloat(v);
                        break;
                    }
                }
                iter.increment();
            }
        }
    }

    public static java.util.Map<String, Tensor> loadModelStateFromFile(Path in) throws IOException {
        java.util.Map<String, Tensor> map = new java.util.LinkedHashMap<>();
        try (DataInputStream dis = new DataInputStream(Files.newInputStream(in))) {
            int count = dis.readInt();
            for (int i = 0; i < count; i++) {
                String key = dis.readUTF();
                String dtype = dis.readUTF();
                int dims = dis.readInt();
                long[] sizes = new long[dims];
                long numel = 1;
                for (int d = 0; d < dims; d++) {
                    sizes[d] = dis.readLong();
                    numel *= sizes[d];
                }
                int byteLen = dis.readInt();
                if ("Float".equals(dtype) || "Half".equals(dtype) || "<fallback>".equals(dtype)) {
                    int n = (int) numel;
                    float[] arr = new float[n];
                    for (int k = 0; k < n; k++) arr[k] = dis.readFloat();
                    Tensor t = fromArray(arr, sizes);
                    map.put(key, t);
                } else if ("Double".equals(dtype)) {
                    int n = (int) numel;
                    double[] arr = new double[n];
                    for (int k = 0; k < n; k++) arr[k] = dis.readDouble();
                    Tensor t = torch.empty(sizes, new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Double)), new MemoryFormatOptional());
                    DoublePointer dp = t.data_ptr_double();
                    dp.put(arr);
                    map.put(key, t);
                } else if ("Long".equals(dtype)) {
                    int n = (int) numel;
                    long[] arr = new long[n];
                    for (int k = 0; k < n; k++) arr[k] = dis.readLong();
                    Tensor t = torch.empty(sizes, new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Long)), new MemoryFormatOptional());
                    LongPointer lp = t.data_ptr_long();
                    lp.put(arr);
                    map.put(key, t);
                } else if ("Int".equals(dtype)) {
                    int n = (int) numel;
                    int[] arr = new int[n];
                    for (int k = 0; k < n; k++) arr[k] = dis.readInt();
                    Tensor t = torch.empty(sizes, new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Int)), new MemoryFormatOptional());
                    IntPointer ip = t.data_ptr_int();
                    ip.put(arr);
                    map.put(key, t);
                } else if ("Bool".equals(dtype)) {
                    int n = (int) numel;
                    byte[] arr = new byte[n];
                    dis.readFully(arr);
                    Tensor t = torch.empty(sizes, new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Bool)), new MemoryFormatOptional());
                    BytePointer bp = new BytePointer(t.data_ptr());
                    bp.put(arr);
                    map.put(key, t);
                } else {
                    byte[] skip = new byte[byteLen];
                    dis.readFully(skip);
                }
            }
        }
        return map;
    }

    public static void saveCheckpointFiles(String basePath, StringTensorUMap modelState, ExtraFilesMap optState, ExtraFilesMap schedState) throws IOException {
        Path dir = Paths.get(basePath);
        System.out.println("[DEBUG] saveCheckpointFiles: basePath='" + basePath + "' -> dir='" + dir.toAbsolutePath() + "'");
        if (!Files.exists(dir)) {
            System.out.println("[DEBUG] creating directories: " + dir.toAbsolutePath());
            Files.createDirectories(dir);
        }
        saveModelStateToFile(modelState, dir.resolve("model.bin"));
        Files.write(dir.resolve("opt.meta"), serializeExtraFilesMap(optState));
        Files.write(dir.resolve("sched.meta"), serializeExtraFilesMap(schedState));
        System.out.println("[DEBUG] checkpoint files written to: " + dir.toAbsolutePath());
    }

    public static void loadCheckpointIntoModule(Path dir, SequentialImpl model, Optimizer opt, LRScheduler scheduler) throws IOException {
        Path modelFile = dir.resolve("model.bin");
        if (Files.isRegularFile(modelFile)) {
            java.util.Map<String, Tensor> m = loadModelStateFromFile(modelFile);
            try (NoGradGuard ng = new NoGradGuard()) {
                StringTensorDict namedParams = model.named_parameters();
                StringTensorDict namedBuffers = model.named_buffers();
                java.util.Set<String> keys = m.keySet();
                for (String k : keys) {
                    Tensor v = m.get(k);
                    try {
                        if (namedParams.contains(k)) {
                            Tensor p = namedParams.get(k);
                            p.copy_(v);
                        } else if (namedBuffers.contains(k)) {
                            Tensor b = namedBuffers.get(k);
                            b.copy_(v);
                        } else {
                            // skip unknown key
                        }
                    } catch (Throwable e) {
                        System.out.println("Failed to copy key=" + k + " : " + e.getMessage());
                    }
                }
            }
        }
        byte[] optb = Files.readAllBytes(dir.resolve("opt.meta"));
        byte[] sdb = Files.readAllBytes(dir.resolve("sched.meta"));
        opt.load_state_dict(deserializeExtraFilesMapToExtraFilesMap(optb));
        scheduler.load_state_dict(deserializeExtraFilesMapToExtraFilesMap(sdb));
    }


    /**
     * Create a tensor from a float array.
     */
    public static Tensor fromArray(float[] data) {
        if (data == null || data.length == 0) {
            return torch.zeros(new long[]{1});
        }
        try {
            // Use empty + manual fill as from_blob requires Pointer
            long[] sz = new long[]{data.length};
            TensorOptions opts = new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Float));
            Tensor result = torch.empty(sz, opts, new MemoryFormatOptional());
            for (int i = 0; i < data.length; i++) {
                try {
                    result.select(0, (long) i).fill_(new Scalar(data[i]));
                } catch (Throwable t) {}
            }
            return result;
        } catch (Throwable t) {
            try {
                return torch.zeros(new long[]{data.length}, new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Float)));
            } catch (Throwable t2) {
                return torch.zeros(new long[]{1});
            }
        }
    }

    /**
     * Create a tensor from a float array with explicit shape.
     */
    public static Tensor fromArray(float[] data, long[] shape) {
        try {
            return fromArray(data).reshape(shape);
        } catch (Throwable t) {
            return torch.zeros(shape);
        }
    }
}
