package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.distributed.*;
import org.bytedeco.pytorch.autograd.*;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 通用 Inductor 中间表示（IR）。
 *
 * <p>与 Python 的 {@code torch._inductor.ir} 同构，但只保留 C++ 可表达、
 * 且 AOTI C ABI 能覆盖的部分，从而让「任意模型」的图都能走同一条 codegen 流水线。
 *
 * <p>IR 分四层：
 * <ul>
 *   <li>{@link Value} —— SSA 值，带 dtype 与静态 shape。</li>
 *   <li>{@link Node} —— 算子节点。</li>
 *   <li>{@link Buffer} —— 内存缓冲（输入 / 输出 / 常量）。</li>
 *   <li>{@link Graph} —— 节点的有序集合 + 输入输出列表。</li>
 * </ul>
 *
 * <p>与 Python Inductor 的差异：Python 侧有 scheduler 做循环变换（unroll / fuse / tiling），
 * 本实现先做「aten 直通」路线 —— 每个节点直接映射到一条 {@code aoti_torch_*} C ABI 调用，
 * 由 libtorch 内部的 device kernel 执行。这样已经消除了 TorchScript 解释器开销
 * （9 tok/s → 190+ tok/s 的主要来源），后续再针对热点算子补融合 kernel。
 */
public final class InductorIr {

    private InductorIr() { }

    /** 支持的数据类型。映射到 AOTI 的 {@code aoti_torch_dtype_*} 常量。 */
    public enum DType {
        FLOAT32("float32", "float", 4),
        FLOAT16("float16", "half", 2),
        FLOAT64("float64", "double", 8),
        BFLOAT16("bfloat16", "bfloat16", 2),
        INT64("int64", "long", 8),
        INT32("int32", "int", 4),
        INT16("int16", "short", 2),
        BOOL("bool", "bool", 1),
        UINT8("uint8", "byte", 1),
        INT8("int8", "char", 1);

        public final String atenName;
        public final String cppName;
        public final int elemSize;

        DType(String atenName, String cppName, int elemSize) {
            this.atenName = atenName;
            this.cppName = cppName;
            this.elemSize = elemSize;
        }
    }

    /** 一个 SSA 值。 */
    public static final class Value {
        public final int id;

        /**
         * 值的类型。
         *
         * <p>★ 为什么必须有 {@link #INT_LIST} / {@link #TENSOR_LIST} ★
         *
         * <p>PyTorch 的 aten 算子有一大类参数不是标量也不是单个张量，
         * 而是「列表」：
         * <pre>
         *   aten::view(Tensor, int[])          —— 目标 shape
         *   aten::expand(Tensor, int[], bool) —— 目标 shape
         *   aten::reshape(Tensor, int[])      —— 目标 shape
         *   aten::rms_norm(Tensor, int[], Tensor?, float?) —— normalized_shape
         *   aten::cat(Tensor[], int)          —— 待拼接的张量列表
         * </pre>
         *
         * <p>早期版本这里只有 {@code TENSOR/INT/FLOAT/BOOL/UNKNOWN}，
         * 于是这些算子的 list 参数既没法在 IR 里表达，
         * 也没法在 codegen 里打包成 StableIValue —— 结果整节点被跳过
         * （实测 2006 个节点里跳过 481 个），下游拿到 nullptr 句柄，
         * 运行期直接段错误。
         *
         * <p>★ 为什么必须有 {@link #NONE} ★
         *
         * <p>aten 算子有一大类参数是 <b>optional</b>，在图里表现为
         * {@code NoneType}：
         * <pre>
         *   aten::scaled_dot_product_attention(Tensor, Tensor, Tensor,
         *       Tensor?, float, bool, float?, bool)  ← attn_mask / scale
         *   aten::rms_norm(Tensor, int[], Tensor?, float?)  ← weight / eps
         *   aten::to(Tensor, int, bool, bool, int?)
         *   aten::arange(Scalar, Scalar, Scalar, int?, int?, Device?, bool?)
         * </pre>
         *
         * <p>早期版本这类值落到 {@link #UNKNOWN}，于是
         * {@code dispatchStack} 直接返回 null → 整节点被跳过。
         * 实测 Qwen3 上会跳过 28 个 {@code scaled_dot_product_attention}
         * + 2 个 {@code arange} + 2 个 {@code to} = 32 个节点，
         * 下游拿到未赋值的句柄 → SIGSEGV。
         */
        public enum Kind { TENSOR, INT, FLOAT, BOOL, INT_LIST, TENSOR_LIST, NONE, DEVICE, UNKNOWN,
            /**
             * ★ 运行期整型（不是编译期常量）★
             *
             * <p>见 {@link #runtimeIntVar}。用于「形状/位置随输入变化」的参数，
             * 最典型是 KV cache 解码图里 RoPE 表的行选择起点。</p>
             */
            RUNTIME_INT }

        public final Kind kind;
        public DType dtype = DType.FLOAT32;
        /** 静态形状。INT/FLOAT/BOOL 为 {1}。 */
        public int[] shape = new int[] {1};
        /** 生成该值的节点（输入为 null）。 */
        public Node producer;
        /** 调试名（用于生成可读的 C++ 变量名）。 */
        public String name = "";
        /** 标量常量的整数值。 */
        public long intConst;
        /** 标量常量的浮点值。 */
        public double doubleConst;
        /**
         * INT_LIST 的元素（形状 / size 列表）。
         *
         * <p>这些值在 trace 图里是 {@code prim::ListConstruct} 的常量，
         * 全都是编译期已知的字面量，所以直接存成 Java 的 int 数组即可。
         */
        public int[] intList = new int[0];
        /**
         * TENSOR_LIST 的元素（待拼接的张量列表）。
         *
         * <p>元素本身是别的 SSA 值（张量或常量），这里存 value 名。
         */
        public List<String> tensorListNames = new ArrayList<>();
        /**
         * DEVICE 类型的设备类型（c10::DeviceType 的 ordinal）。
         *
         * <p>arange 的 {@code device:Device?} 参数用得上。
         */
        public int deviceType;
        public int deviceIndex = -1;
        /**
         * ★ 运行期整型值 ★
         *
         * <p>非 null 时表示这个值**不是**编译期常量，而是运行期算出来的
         * int（存的是对应的 C++ 局部变量名）。</p>
         *
         * <p>用在 KV cache 解码图里：RoPE 表的行选择起点
         * {@code aten::narrow(rope_cos, 0, positionOffset, 1)} 的
         * {@code positionOffset} 必须随解码步数变化，烘焙成常量就废了。</p>
         */
        public String runtimeIntVar;
        /**
         * ★ 运行期 int 的「长度来源」图输入下标 ★
         *
         * <p>非负时，C++ 侧生成：
         * <pre>
         *   runtime_past_len =
         *       (*reinterpret_cast&lt;at::Tensor*&gt;(input_handles[idx]))-&gt;size(2);
         * </pre>
         * 即「取这个图输入的第 2 维长度」。</p>
         *
         * <p>KV cache 的 past_key / past_value 形状是
         * {@code [1, nHeads, pastLen, headDim]}，第 2 维正是缓存长度。</p>
         */
        public int runtimeIntSourceInput = -1;
        /** 运行期 int 的来源维度（默认 2 = 缓存长度维）。 */
        public int runtimeIntSourceDim = 2;
        /** 是否是图输入。 */
        public boolean isGraphInput;
        /** 是否是图输出。 */
        public boolean isGraphOutput;

        public Value(int id, Kind kind) {
            this.id = id;
            this.kind = kind;
        }

        public boolean isTensor() {
            return kind == Kind.TENSOR;
        }

        /** 是否是列表型值（int[] 或 Tensor[]）。 */
        public boolean isList() {
            return kind == Kind.INT_LIST || kind == Kind.TENSOR_LIST;
        }

        /** 元素个数。 */
        public int numel() {
            int n = 1;
            for (int s : shape) {
                n *= s;
            }
            return n;
        }

        /** 形状的可读形式，例如 {@code [1, 8, 128]}。 */
        public String shapeStr() {
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < shape.length; i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                sb.append(shape[i]);
            }
            return sb.append(']').toString();
        }

        @Override
        public String toString() {
            return (name.isEmpty() ? "v" + id : name) + ":" + dtype + shapeStr();
        }
    }

    /** 一个算子节点。 */
    public static final class Node {
        /** TorchScript 的 kind，例如 {@code aten::mm}。 */
        public final String kind;
        public final List<Value> inputs = new ArrayList<>();
        public final List<Value> outputs = new ArrayList<>();
        /**
         * schema 的 overload 名（空串 = 该算子的默认 overload）。
         *
         * <p>★ 为什么必须记这个 ★
         *
         * <p>dispatcher 找 schema 时是 {@code findSchemaOrThrow(name, overload)}
         * —— overload 名必须<b>精确</b>匹配。实测：
         * <pre>
         *   findSchemaOrThrow("aten::transpose", "")   → 抛异常（只有 "int"）
         *   findSchemaOrThrow("aten::slice", "")      → 抛异常（只有 "Tensor"）
         *   findSchemaOrThrow("aten::to", "")         → 抛异常（有 dtype/device/other）
         *   findSchemaOrThrow("aten::arange", "")     → 存在（"end" 版）
         *   findSchemaOrThrow("aten::arange", "start")→ 存在（"start" 版）
         * </pre>
         *
         * <p>而 TorchScript 图里的节点 kind 形如 {@code aten::transpose.int}，
         * {@code aten::slice.Tensor} —— 短名后面那段就是 overload 名。
         * 所以这里从节点 kind 里解析出来（比猜表可靠得多）。
         */
        public String overload = "";
        /** 是否已成功生成代码（false 表示 codegen 跳过了它）。 */
        public boolean generated;
        /** 生成的代码行数（诊断用）。 */
        public int codeLines;

        public Node(String kind) {
            this.kind = kind;
        }

        @Override
        public String toString() {
            return kind + "(" + inputs + ")";
        }
    }

    /** 内存缓冲：图的输入、输出或中间张量。 */
    public static final class Buffer {
        public final Value value;
        public final String name;
        /**
         * 常量数据（CPU 字节）。
         *
         * <p><b>注意</b>：大模型的权重合计可达 GB 级，全部放在堆里会
         * 直接 OOM。所以正常路径下这个字段是 {@code null}，
         * 数据存在磁盘上的 {@link InductorConstStore} 里，
         * 用 {@link #constantOffset} / {@link #constantSize} 定位。
         * 只有显式要求「常量放内存」的小模型才会填这个字段。
         */
        public byte[] constantData;
        /** 常量在 blob 文件里的偏移（-1 表示无）。 */
        public long constantOffset = -1;
        /**
         * 常量的 **storage_offset（元素数）**。
         *
         * <p>对应官方 AOTI 常量表的 {@code offset} 字段
         * （官方导出器写的是 {@code t.storage_offset()}）。
         * 运行期用它作为 {@code aoti_torch_create_tensor_from_blob_v2}
         * 的 storage_offset 参数 —— 单位是**元素**，不是字节。
         *
         * <p>绝大多数常量是独立分配的连续张量，storage_offset = 0。
         */
        public long constantStorageOffset;
        /** 常量的有效数据长度。 */
        public int constantSize;
        public int[] constantShape;
        public DType constantDtype;

        public Buffer(Value value, String name) {
            this.value = value;
            this.name = name;
        }

        /** 是否是权重常量。 */
        public boolean isConstant() {
            return constantData != null || constantSize > 0;
        }

        /** 常量数据长度（内存模式与磁盘模式统一）。 */
        public int constantByteSize() {
            return constantData != null ? constantData.length : constantSize;
        }
    }

    /** 一张图。 */
    public static final class Graph {
        public final List<Node> nodes = new ArrayList<>();
        public final List<Buffer> inputs = new ArrayList<>();
        public final List<Buffer> outputs = new ArrayList<>();
        /** 常量缓冲（权重），顺序即 AOTI 常量表的顺序。 */
        public final Map<String, Buffer> constants = new LinkedHashMap<>();
        /**
         * ★ 运行期整型值 ★
         *
         * <p>这些值不是任何节点的输出，而是**绑定到图输入**的运行期标量
         * （例如 KV cache 的当前长度）。codegen 会为每个生成一段
         * 「从图输入算出这个 int」的 C++ 代码。</p>
         *
         * <p>用途：让编译产物能处理「历史长度 / 位置偏移随解码步数变化」
         * 的场景，而不是把 trace 时的常量烘焙死。</p>
         */
        public final List<Value> runtimeInts = new ArrayList<>();

        private int nextId = 0;

        /** 分配一个新的 SSA value id。 */
        public int nextValueId() {
            return nextId++;
        }

        /** 新建一个 SSA value。 */
        public Value newValue(Value.Kind kind) {
            return new Value(nextValueId(), kind);
        }

        /** 追加一个算子节点。 */
        public Node addNode(String kind) {
            Node n = new Node(kind);
            nodes.add(n);
            return n;
        }

        /** 节点数。 */
        public int size() {
            return nodes.size();
        }
    }

    /** 未被 codegen 支持的算子会抛出此异常。 */
    public static final class UnsupportedOpException extends RuntimeException {
        public final String kind;

        public UnsupportedOpException(String kind, String message) {
            super("Inductor 不支持算子 " + kind + ": " + message);
            this.kind = kind;
        }
    }
}
