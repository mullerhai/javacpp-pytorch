/*
 * Ported from torch-rechub-scala: torchrec/utils/DeviceSupport.scala
 *
 * Central device selector for the recommend stack.
 */
package org.bytedeco.pytorch.recommend;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.lang.management.ManagementFactory;
import java.lang.reflect.Method;

/**
 * Central device selector for the whole recommend project.
 *
 * <p>The active backend ("cuda" | "mps" | "cpu") is resolved exactly once on first use and then
 * cached. It can be chosen, in priority order, via:
 * <ol>
 *   <li>programmatic override: {@code DeviceSupport.setDevice(DeviceType.CUDA)} (call BEFORE building the model)</li>
 *   <li>system property: {@code -Dnanovllm.device=cuda}</li>
 *   <li>environment variable: {@code NANOVLLM_DEVICE=cuda}</li>
 *   <li>AUTO (default): MPS on macOS, else CUDA if available, else CPU.</li>
 * </ol>
 *
 * <p>Every tensor-allocation site goes through {@link #deviceOf()} / {@code *Opts()} / {@link #backend()},
 * so flipping this one flag switches the entire project between CUDA and MPS (and CPU).
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class DeviceSupport {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    /** Device selection flag. AUTO performs platform-aware auto-detection. */
    public enum DeviceType {
        AUTO, CUDA, MPS, CPU, XPU, NPU
    }

    private static final String osName = System.getProperty("os.name", "").toLowerCase();

    private static volatile DeviceType requested = readInitialRequest();
    private static volatile String resolvedBackend = null;

    private static Boolean cudaAvailableCache = null;
    private static Boolean mpsAvailableCache = null;
    private static boolean mpsProbed = false;
    private static String backendCache = null;
    private static Boolean acceleratorAvailableCache = null;

    private DeviceSupport() {}

    private static DeviceType readInitialRequest() {
        String prop = System.getProperty("nanovllm.device");
        if (prop == null || prop.trim().isEmpty()) {
            prop = System.getenv("NANOVLLM_DEVICE");
        }
        if (prop == null || prop.trim().isEmpty()) {
            return DeviceType.AUTO;
        }
        return parseDeviceType(prop.trim());
    }

    /** Parse a free-form device string into a {@link DeviceType}. Unknown values map to AUTO. */
    public static DeviceType parseDeviceType(String name) {
        String n = name.trim().toLowerCase();
        switch (n) {
            case "cuda":
            case "gpu":
            case "nvidia":
                return DeviceType.CUDA;
            case "mps":
            case "metal":
                return DeviceType.MPS;
            case "cpu":
                return DeviceType.CPU;
            case "auto":
            case "":
                return DeviceType.AUTO;
            case "xpu":
                return DeviceType.XPU;
            case "npu":
                return DeviceType.NPU;
            default:
                System.out.println("[DeviceSupport] Unknown device '" + name + "', falling back to AUTO");
                return DeviceType.AUTO;
        }
    }

    /** Programmatically choose the backend. Must be called before the device is first used. */
    public static synchronized void setDevice(DeviceType dt) {
        if (resolvedBackend != null) {
            String target = resolveBackend(dt);
            if (!resolvedBackend.equals(target)) {
                System.out.println("[DeviceSupport] WARNING: device already initialized as '" + resolvedBackend
                        + "'; request to switch to '" + target + "' is ignored. Choose the device before creating the model "
                        + "(use -Dnanovllm.device / NANOVLLM_DEVICE, or call setDevice earlier).");
            }
        } else {
            requested = dt;
        }
    }

    /** Convenience overload accepting a string flag ("cuda" | "mps" | "cpu" | "auto"). */
    public static void setDevice(String name) {
        setDevice(parseDeviceType(name));
    }

    /** The currently requested (possibly unresolved) selection. */
    public static DeviceType requestedDevice() {
        return requested;
    }

    // ---- availability -------------------------------------------------------

    private static boolean invokeTorchBoolean(String methodName) {
        try {
            Method method = Class.forName("org.bytedeco.pytorch.global.torch").getMethod(methodName);
            Object result = method.invoke(null);
            return result instanceof Boolean && (Boolean) result;
        } catch (Throwable t) {
            return false;
        }
    }

    /**
     * 调用 {@code torch::<ns>::<method>()} 这种带命名空间的方法。
     *
     * <p>JavaCPP 把 C++ 命名空间映射成 Java 包名（{@code torch::mps} -&gt;
     * {@code org.bytedeco.pytorch.global.torch.mps}），
     * 所以这里用反射按类名去拿。</p>
     */
    private static boolean invokeTorchBooleanIn(String ns, String methodName) {
        try {
            Class<?> cls = Class.forName(
                    "org.bytedeco.pytorch.global.torch." + ns.replace("::", "."));
            Method method = cls.getMethod(methodName);
            Object result = method.invoke(null);
            return result instanceof Boolean && (Boolean) result;
        } catch (Throwable t) {
            return false;
        }
    }

    public static synchronized boolean cudaAvailable() {
        if (cudaAvailableCache == null) {
            try {
                cudaAvailableCache = torch.cuda_is_available();
            } catch (Throwable t) {
                cudaAvailableCache = false;
            }
        }
        return cudaAvailableCache;
    }

    public static synchronized boolean mpsAvailable() {
        if (mpsAvailableCache == null) {
            // ★ 唯一可靠的判据：真实地分配一张 MPS 张量 ★
            //
            // 为什么不用 at::hasMPS() / torch::mps::is_available()：
            //   这两个 API 在 libtorch 2.x 里对应的是 MPSHooks::hasMPS()，
            //   它反映的是「MPS 设备上下文是否已初始化」，
            //   而不是「MPS 后端是否可用」：
            //     - 同一进程内多次调用结果会漂移（首次 true，之后 false）；
            //     - 没有先初始化设备时恒为 false。
            //   实测在 Apple Silicon 上 torch.hasMPS() 首次 true、
            //   之后全部 false，而 MPS 张量分配完全正常。
            //
            // 为什么必须「真实分配」：
            //   macOS 的 Metal 设备同一时刻只允许一个进程持有。
            //   父进程（批量验证的协调者）一旦分配 MPS 张量，
            //   子进程就再也拿不到 MPS —— 所以父进程绝不能调用本方法。
            //   子进程串行执行时（每个模型一个子 JVM，waitFor 后再起下一个），
            //   真实分配探测是安全且准确的。
            //
            // 失败时重试几次，规避偶发的初始化竞争。
            mpsAvailableCache = false;
            for (int attempt = 0; attempt < 3; attempt++) {
                try {
                    Tensor probe = torch.zeros(new long[]{1L}, floatOptsFor("mps"));
                    probe.close();
                    mpsAvailableCache = true;
                    break;
                } catch (Throwable t) {
                    System.out.println("[DeviceSupport] MPS 分配探测失败（第 " + (attempt + 1)
                            + " 次）：" + t.getClass().getSimpleName() + " - " + t.getMessage());
                    try {
                        Thread.sleep(300L * (attempt + 1));
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                    }
                }
            }
            mpsProbed = true;
        }
        return mpsAvailableCache;
    }

    // ---- resolution ---------------------------------------------------------

    private static String resolveBackend(DeviceType dt) {
        switch (dt) {
            case CPU:
                return "cpu";
            case CUDA:
                if (cudaAvailable()) {
                    return "cuda";
                }
                System.out.println("[DeviceSupport] CUDA requested but not available; falling back to AUTO");
                return autoBackend();
            case MPS:
                if (mpsAvailable()) {
                    return "mps";
                }
                System.out.println("[DeviceSupport] MPS requested but not available; falling back to AUTO");
                return autoBackend();
            case AUTO:
            default:
                return autoBackend();
        }
    }

    private static String autoBackend() {
        if (osName.contains("mac") && mpsAvailable()) {
            return "mps";
        } else if (cudaAvailable()) {
            return "cuda";
        } else {
            return "cpu";
        }
    }

    /** Alias for {@link #backend()}: the device string to use as the project-wide default. */
    public static String defaultDevice() {
        return backend();
    }

    /**
     * 把「请求的设备类型」解析成 libtorch 的设备字符串。
     *
     * <p>与 {@link #backend()} 的区别：{@code backend()} 会做**可用性回退**
     * （例如请求 MPS 但机器不支持时退回 AUTO/CPU），而本方法只做
     * 「类型 → 字符串」的直译，用于「按请求的设备构造张量」这种
     * 需要与请求保持一致的场合（例如 {@code torch.device("mps")}）。</p>
     *
     * @param dt 设备类型；{@code null} 视为 AUTO
     * @return "cuda" / "mps" / "cpu"（AUTO 时按可用性回退）
     */
    public static String resolveDeviceString(DeviceType dt) {
        if (dt == null) dt = requested;
        switch (dt) {
            case CPU:
                return "cpu";
            case CUDA:
                return "cuda";
            case MPS:
                return "mps";
            case AUTO:
            default:
                return backend();
        }
    }

    /** The resolved backend string: "cuda" | "mps" | "cpu". Resolved once, then cached. */
    public static synchronized String backend() {
        if (backendCache != null) {
            return backendCache;
        }
        if (resolvedBackend == null) {
            String r = resolveBackend(requested);
            resolvedBackend = r;
            // ★ 打印 mps= 时不能调用 mpsAvailable() ★
            // mpsAvailable() 的兜底分支会分配一张 MPS 探测张量，
            // 而 macOS 的 Metal 设备同一时刻只允许一个进程持有。
            // 父进程（批量验证的协调者）如果在这里分配 MPS 张量，
            // 后面 fork 出来的子进程就再也拿不到 MPS，只能静默回退到 CPU。
            // 所以只在「已经主动探测过」时才打印真实值，否则只打印请求值。
            boolean probed = mpsProbed;
            System.out.println("[DeviceSupport] active device backend: " + r
                    + " (requested=" + requested
                    + ", cuda=" + (probed ? cudaAvailable() : "未探测")
                    + ", mps=" + (probed ? String.valueOf(mpsAvailableCache) : "未探测")
                    + ", os=" + osName + ")");
        }
        backendCache = resolvedBackend;
        return backendCache;
    }

    /**
     * 提前完成设备可用性探测并缓存结果。
     *
     * <p>必须在 TorchScript tracer / ONNX 导出激活<b>之前</b>调用。
     * {@link #mpsAvailable()} 的兜底分支会调用 {@code torch.zeros(..., "mps")}
     * 分配一张探测张量；若该调用发生在 tracer 激活期间，探测张量会被
     * tracer 当作常量节点写进图里，随后在 {@code torch::jit::Node::addInput}
     * 处触发 native SIGSEGV（JavaCPP 无从捕获，进程直接 abort）。</p>
     *
     * <p>这里把探测提前到安全时机执行，并把结果缓存，后续不再重复分配。</p>
     */
    public static synchronized void warmupDeviceProbes() {
        try { cudaAvailable(); } catch (Throwable ignored) { }
        try { mpsAvailable(); } catch (Throwable ignored) { }
        try { backend(); } catch (Throwable ignored) { }
    }

    public static synchronized boolean acceleratorAvailable() {
        if (acceleratorAvailableCache == null) {
            acceleratorAvailableCache = !"cpu".equals(backend());
        }
        return acceleratorAvailableCache;
    }

    // ---- tensor option helpers ---------------------------------------------

    public static Device deviceOf() {
        return deviceOf(backend());
    }

    public static Device deviceOf(String deviceType) {
        return new Device(deviceType);
    }

    public static TensorOptions opts(ScalarType dtype) {
        return opts(dtype, backend());
    }

    public static TensorOptions opts(ScalarType dtype, String deviceType) {
        return new TensorOptions()
                .dtype(new ScalarTypeOptional(dtype))
                .device(new DeviceOptional(deviceOf(deviceType)));
    }

    public static TensorOptions floatOpts() {
        return floatOpts(backend());
    }

    public static TensorOptions floatOpts(String deviceType) {
        return opts(ScalarType.Float, deviceType);
    }

    public static TensorOptions longOpts() {
        return longOpts(backend());
    }

    public static TensorOptions longOpts(String deviceType) {
        return opts(ScalarType.Long, deviceType);
    }

    // internal variant that does not trigger backend resolution (used by the mps probe)
    private static TensorOptions floatOptsFor(String deviceType) {
        return new TensorOptions()
                .dtype(new ScalarTypeOptional(ScalarType.Float))
                .device(new DeviceOptional(new Device(deviceType)));
    }

    // ---- memory estimation --------------------------------------------------

    /** Free VRAM in bytes for the active CUDA device, if queryable. */
    private static Long cudaFreeMemoryBytes() {
        try {
            // getMemoryInfo returns (free, total)
            var info = torch.getMemoryInfo((byte) 0);
            long free = info.first();
            if (free > 0L) {
                return free;
            }
            return null;
        } catch (Throwable t) {
            return null;
        }
    }

    /** Total VRAM in bytes for the active CUDA device, if queryable. */
    private static Long cudaTotalMemoryBytes() {
        try {
            var info = torch.getMemoryInfo((byte) 0);
            long total = info.second();
            if (total > 0L) {
                return total;
            }
            return null;
        } catch (Throwable t) {
            return null;
        }
    }

    private static long physicalMemoryBytes() {
        try {
            Object bean = ManagementFactory.getOperatingSystemMXBean();
            Method method = bean.getClass().getMethod("getTotalMemorySize");
            Object result = method.invoke(bean);
            if (result instanceof Long) {
                return (Long) result;
            }
            if (result instanceof Number) {
                return ((Number) result).longValue();
            }
        } catch (Throwable ignored) {
        }
        return 16L << 30;
    }

    /**
     * Estimate the memory budget available for the KV cache, scaled by {@code utilization}.
     *
     * <p>On CUDA: uses {@code total_GPU_memory * utilization}, which correctly reserves
     * space for model weights, activations, and KV cache proportionally.
     * Falls back to {@code free_GPU_memory * utilization} if total is unavailable.
     * On MPS/CPU: uses a fraction of system RAM.
     */
    public static long estimateAvailableMemoryBytes(float utilization) {
        long budget;
        if ("cuda".equals(backend())) {
            Long total = cudaTotalMemoryBytes();
            if (total != null) {
                budget = (long) (total * utilization);
            } else {
                Long free = cudaFreeMemoryBytes();
                if (free != null) {
                    budget = (long) (free * utilization);
                } else {
                    budget = (long) (physicalMemoryBytes() * Math.min(utilization, 0.5f));
                }
            }
        } else {
            budget = (long) (physicalMemoryBytes() * utilization);
        }
        return Math.max(512L << 20, budget);
    }

    /**
     * Returns the actual free GPU memory in bytes (after model weights are loaded).
     * This is what should be used for KV cache allocation when model is already on GPU.
     */
    public static long getActualFreeMemoryBytes() {
        if ("cuda".equals(backend())) {
            Long free = cudaFreeMemoryBytes();
            if (free != null) {
                return free;
            }
            return (long) (physicalMemoryBytes() * 0.3);
        }
        return (long) (physicalMemoryBytes() * 0.5);
    }

    /** Returns estimated allocated GPU memory in bytes (approximation). */
    public static long getAllocatedMemory() {
        if ("cuda".equals(backend())) {
            long free = cudaFreeMemoryBytes() != null ? cudaFreeMemoryBytes() : 0L;
            return physicalMemoryBytes() - free;
        }
        return physicalMemoryBytes() / 2;
    }
}
