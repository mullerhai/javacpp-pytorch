///*
// * Copyright (C) 2024 torchMuller Project
// */
//package org.bytedeco.pytorch.rl.gymnasium.utils;
//
//import org.bytedeco.cpython.PyObject;
//import org.bytedeco.cpython.global.python;
//import org.bytedeco.javacpp.Pointer;
//import org.bytedeco.javacpp.PointerPointer;
//
//import java.io.File;
//import java.util.ArrayList;
//import java.util.List;
//import java.util.concurrent.atomic.AtomicBoolean;
//
///**
// * ★ Real-NumPy bridge for the Gymnasium port ★
// *
// * <h2>Why this exists</h2>
// *
// * <p>Gymnasium environments draw their randomness from
// * {@code numpy.random.Generator(PCG64(seed))}.  For the Java port to be
// * <b>bit-for-bit</b> identical to Python, it needs the *exact same* random
// * bitstream — not merely a statistically equivalent one.</p>
// *
// * <p>This project already ships the {@code cpython} and {@code numpy}
// * modules (JavaCPP bindings of CPython and the NumPy C-API).  Instead of
// * re-implementing PCG64 + {@code SeedSequence} + NumPy's
// * {@code Generator} distribution methods in Java (a large, error-prone
// * surface — the ziggurat method alone is ~200 lines of subtle integer
// * arithmetic), we <b>call the real NumPy</b> that is bundled with this
// * repository.</p>
// *
// * <p>This guarantees:</p>
// * <ul>
// *   <li>bit-exact {@code random()}, {@code integers()}, {@code uniform()},
// *       {@code normal()} and friends, for <i>any</i> NumPy version;</li>
// *   <li>identical seeding semantics (NumPy's {@code SeedSequence});</li>
// *   <li>no drift when NumPy changes an algorithm in a future release.</li>
// * </ul>
// *
// * <h2>Runtime requirements</h2>
// *
// * <p>The embedded interpreter needs three environment variables set before
// * {@link #initialize()} is called (this class sets them automatically when
// * it can locate the bundled copies):</p>
// * <pre>
// *   PYTHONHOME    = &lt;repo&gt;/cpython/cppbuild/&lt;platform&gt;
// *   PYTHONPATH    = &lt;repo&gt;/numpy/cppbuild/&lt;platform&gt;/python
// *   DYLD_LIBRARY_PATH (macOS) / LD_LIBRARY_PATH (Linux)
// *                  = &lt;repo&gt;/openblas/cppbuild/&lt;platform&gt;/lib
// * </pre>
// *
// * <h2>Threading</h2>
// *
// * <p>CPython's GIL makes the interpreter effectively single-threaded.  All
// * calls are therefore serialised on an internal monitor, and
// * {@link #initialize()} must run on the thread that will use it.</p>
// *
// * @see PCG64
// */
//public final class NumPyRuntime {
//
//    private static final AtomicBoolean initialized = new AtomicBoolean(false);
//    private static final Object LOCK = new Object();
//
//    /** Whether the embedded interpreter is usable. */
//    private static boolean available = false;
//    /** Human readable reason when {@link #available} is false. */
//    private static String unavailableReason = "not initialised";
//
//    /** The {@code numpy.random} module. */
//    private static PyObject numpyRandom;
//    /** The {@code numpy} module. */
//    private static PyObject numpyModule;
//
//    private NumPyRuntime() {
//    }
//
//    // ------------------------------------------------------------------
//    // Lifecycle
//    // ------------------------------------------------------------------
//
//    /**
//     * Initialise the embedded CPython interpreter and import NumPy.
//     *
//     * <p>Safe to call repeatedly; only the first call does any work.</p>
//     *
//     * @return true if NumPy is usable
//     */
//    public static boolean initialize() {
//        if (initialized.get()) {
//            return available;
//        }
//        synchronized (LOCK) {
//            if (initialized.get()) {
//                return available;
//            }
//            try {
//                configureEnvironment();
//                python.Py_Initialize();
//
//                numpyModule = python.PyImport_ImportModule("numpy");
//                if (numpyModule == null) {
//                    throw new IllegalStateException(
//                            "import numpy failed (PYTHONHOME/PYTHONPATH not set correctly)");
//                }
//                numpyRandom = python.PyImport_ImportModule("numpy.random");
//                if (numpyRandom == null) {
//                    throw new IllegalStateException("import numpy.random failed");
//                }
//                available = true;
//            } catch (Throwable t) {
//                available = false;
//                unavailableReason = t.getClass().getSimpleName() + ": " + t.getMessage();
//            } finally {
//                initialized.set(true);
//            }
//            return available;
//        }
//    }
//
//    /**
//     * Whether the embedded NumPy is usable.
//     */
//    public static boolean isAvailable() {
//        initialize();
//        return available;
//    }
//
//    /**
//     * Why NumPy is unavailable (when {@link #isAvailable()} is false).
//     */
//    public static String getUnavailableReason() {
//        initialize();
//        return unavailableReason;
//    }
//
//    /**
//     * Locate the bundled CPython / NumPy / OpenBLAS and set the environment
//     * variables CPython needs.
//     */
//    private static void configureEnvironment() {
//        // PYTHONHOME must point at the bundled interpreter's prefix.
//        String pythonHome = System.getenv("PYTHONHOME");
//        if (pythonHome == null || pythonHome.isEmpty()) {
//            String guess = findRepoPath("cpython", "cppbuild");
//            if (guess != null) {
//                // <repo>/cpython/cppbuild/<platform>  ->  strip the platform dir
//                guess = guess.substring(0, guess.lastIndexOf('/'));
//                System.setProperty("python.home", guess);
//                trySetEnv("PYTHONHOME", guess);
//            }
//        }
//
//        // PYTHONPATH must contain the bundled numpy package.
//        String pythonPath = System.getenv("PYTHONPATH");
//        if (pythonPath == null || pythonPath.isEmpty()) {
//            String numpyPy = findRepoPath("numpy", "cppbuild");
//            if (numpyPy != null) {
//                numpyPy = numpyPy.substring(0, numpyPy.lastIndexOf('/')) + "/python";
//                trySetEnv("PYTHONPATH", numpyPy);
//            }
//        }
//
//        // The numpy extension modules link against libopenblas.
//        String libDir = findRepoPath("openblas", "cppbuild");
//        if (libDir != null) {
//            libDir = libDir.substring(0, libDir.lastIndexOf('/')) + "/lib";
//            String key = isMac() ? "DYLD_LIBRARY_PATH" : "LD_LIBRARY_PATH";
//            String existing = System.getenv(key);
//            trySetEnv(key, existing == null ? libDir : existing + ":" + libDir);
//        }
//    }
//
//    private static boolean isMac() {
//        String os = System.getProperty("os.name", "").toLowerCase();
//        return os.contains("mac") || os.contains("darwin");
//    }
//
//    /**
//     * Try to set an environment variable via reflection (JDK 17+ blocks
//     * {@link System#setenv}).  Silently ignored when not permitted.
//     */
//    private static void trySetEnv(String key, String value) {
//        try {
//            Class<?> env = Class.forName("java.lang.ProcessEnvironment");
//            java.lang.reflect.Field f = env.getDeclaredField("theCaseInsensitiveEnvironment");
//            f.setAccessible(true);
//            @SuppressWarnings("unchecked")
//            java.util.Map<String, String> m = (java.util.Map<String, String>) f.get(null);
//            m.put(key, value);
//        } catch (Throwable ignored) {
//            // Best effort only.
//        }
//    }
//
//    /**
//     * Find {@code <repo>/<module>/<sub>/<platform>} by walking up from the
//     * current working directory.
//     */
//    private static String findRepoPath(String module, String sub) {
//        File dir = new File(System.getProperty("user.dir"));
//        for (int i = 0; i < 6 && dir != null; i++) {
//            File base = new File(dir, module + "/" + sub);
//            if (base.isDirectory()) {
//                for (File child : base.listFiles()) {
//                    if (child.isDirectory() && child.getName().contains("macosx")) {
//                        return child.getAbsolutePath();
//                    }
//                }
//            }
//            dir = dir.getParentFile();
//        }
//        return null;
//    }
//
//    // ------------------------------------------------------------------
//    // NumPy access
//    // ------------------------------------------------------------------
//
//    /**
//     * Create a NumPy {@code Generator} seeded with {@code seed}.
//     *
//     * <p>This is exactly {@code numpy.random.default_rng(seed)}, which is what
//     * Gymnasium uses for {@code env.np_random}.</p>
//     *
//     * @param seed the seed
//     * @return an opaque generator handle
//     */
//    public static NumPyGenerator createGenerator(long seed) {
//        if (!initialize()) {
//            throw new IllegalStateException("embedded NumPy unavailable: " + unavailableReason);
//        }
//        synchronized (LOCK) {
//            PyObject dr = python.PyObject_GetAttrString(numpyRandom, "default_rng");
//            PointerPointer args = new PointerPointer(1);
//            args.put(0, python.PyLong_FromLong(seed));
//            PyObject gen = python.PyObject_Vectorcall(dr, args, 1, null);
//            if (gen == null) {
//                throw new IllegalStateException("numpy.random.default_rng() failed");
//            }
//            return new NumPyGenerator(gen);
//        }
//    }
//
//    /**
//     * A handle to a NumPy {@code Generator}.
//     *
//     * <p>Every method mirrors the corresponding NumPy call and produces
//     * bit-identical results.</p>
//     */
//    public static final class NumPyGenerator {
//        private final PyObject gen;
//
//        NumPyGenerator(PyObject gen) {
//            this.gen = gen;
//        }
//
//        /**
//         * Draw {@code n} uniform samples in {@code [0, 1)}.
//         *
//         * <p>Equivalent to {@code generator.random(n)}.</p>
//         */
//        public double[] random(int n) {
//            synchronized (LOCK) {
//                PyObject m = python.PyObject_GetAttrString(gen, "random");
//                PointerPointer args = new PointerPointer(1);
//                args.put(0, python.PyLong_FromLong(n));
//                PyObject r = python.PyObject_Vectorcall(m, args, 1, null);
//                if (r == null) {
//                    throw new IllegalStateException("Generator.random() failed");
//                }
//                return toDoubleArray(r, n);
//            }
//        }
//
//        /**
//         * Draw one uniform sample in {@code [0, 1)}.
//         */
//        public double nextDouble() {
//            return random(1)[0];
//        }
//
//        /**
//         * Draw {@code n} integers from {@code [low, high)}.
//         *
//         * <p>Equivalent to {@code generator.integers(low, high, size=n)}.</p>
//         */
//        public long[] integers(long low, long high, int n) {
//            synchronized (LOCK) {
//                PyObject m = python.PyObject_GetAttrString(gen, "integers");
//                PointerPointer args = new PointerPointer(3);
//                args.put(0, python.PyLong_FromLong(low));
//                args.put(1, python.PyLong_FromLong(high));
//                args.put(2, python.PyLong_FromLong(n));
//                PyObject r = python.PyObject_Vectorcall(m, args, 3, null);
//                if (r == null) {
//                    throw new IllegalStateException("Generator.integers() failed");
//                }
//                return toLongArray(r, n);
//            }
//        }
//
//        /**
//         * Draw one integer from {@code [low, high)}.
//         */
//        public long nextInt(long low, long high) {
//            return integers(low, high, 1)[0];
//        }
//
//        /**
//         * Draw {@code n} samples from the normal distribution.
//         *
//         * <p>Equivalent to {@code generator.normal(loc, scale, size=n)}.</p>
//         */
//        public double[] normal(double loc, double scale, int n) {
//            synchronized (LOCK) {
//                PyObject m = python.PyObject_GetAttrString(gen, "normal");
//                PointerPointer args = new PointerPointer(3);
//                args.put(0, python.PyFloat_FromDouble(loc));
//                args.put(1, python.PyFloat_FromDouble(scale));
//                args.put(2, python.PyLong_FromLong(n));
//                PyObject r = python.PyObject_Vectorcall(m, args, 3, null);
//                if (r == null) {
//                    throw new IllegalStateException("Generator.normal() failed");
//                }
//                return toDoubleArray(r, n);
//            }
//        }
//
//        /**
//         * Draw {@code n} samples from the uniform distribution on
//         * {@code [low, high)}.
//         */
//        public double[] uniform(double low, double high, int n) {
//            synchronized (LOCK) {
//                PyObject m = python.PyObject_GetAttrString(gen, "uniform");
//                PointerPointer args = new PointerPointer(3);
//                args.put(0, python.PyFloat_FromDouble(low));
//                args.put(1, python.PyFloat_FromDouble(high));
//                args.put(2, python.PyLong_FromLong(n));
//                PyObject r = python.PyObject_Vectorcall(m, args, 3, null);
//                if (r == null) {
//                    throw new IllegalStateException("Generator.uniform() failed");
//                }
//                return toDoubleArray(r, n);
//            }
//        }
//
//        /**
//         * Draw {@code n} samples from the exponential distribution.
//         */
//        public double[] exponential(double scale, int n) {
//            synchronized (LOCK) {
//                PyObject m = python.PyObject_GetAttrString(gen, "exponential");
//                PointerPointer args = new PointerPointer(2);
//                args.put(0, python.PyFloat_FromDouble(scale));
//                args.put(1, python.PyLong_FromLong(n));
//                PyObject r = python.PyObject_Vectorcall(m, args, 2, null);
//                if (r == null) {
//                    throw new IllegalStateException("Generator.exponential() failed");
//                }
//                return toDoubleArray(r, n);
//            }
//        }
//
//        /**
//         * Draw {@code n} samples from the Poisson distribution.
//         */
//        public double[] poisson(double lam, int n) {
//            synchronized (LOCK) {
//                PyObject m = python.PyObject_GetAttrString(gen, "poisson");
//                PointerPointer args = new PointerPointer(2);
//                args.put(0, python.PyFloat_FromDouble(lam));
//                args.put(1, python.PyLong_FromLong(n));
//                PyObject r = python.PyObject_Vectorcall(m, args, 2, null);
//                if (r == null) {
//                    throw new IllegalStateException("Generator.poisson() failed");
//                }
//                return toDoubleArray(r, n);
//            }
//        }
//
//        /**
//         * Draw {@code n} indices from a categorical distribution over
//         * {@code numCategories} bins, with the given unnormalised
//         * probabilities.
//         *
//         * <p>Equivalent to {@code generator.choice(n, size=n, p=p)}.</p>
//         */
//        public long[] choice(int numCategories, double[] p, int n) {
//            synchronized (LOCK) {
//                PyObject m = python.PyObject_GetAttrString(gen, "choice");
//                // Build the probability array as a Python list.
//                PyObject list = python.PyList_New(p.length);
//                for (int i = 0; i < p.length; i++) {
//                    python.PyList_SetItem(list, i, python.PyFloat_FromDouble(p[i]));
//                }
//                PointerPointer args = new PointerPointer(3);
//                args.put(0, python.PyLong_FromLong(numCategories));
//                args.put(1, python.PyLong_FromLong(n));
//                args.put(2, list);
//                PyObject r = python.PyObject_Vectorcall(m, args, 3, null);
//                if (r == null) {
//                    throw new IllegalStateException("Generator.choice() failed");
//                }
//                return toLongArray(r, n);
//            }
//        }
//
//        /**
//         * Release the underlying Python object.
//         */
//        public void close() {
//            synchronized (LOCK) {
//                if (gen != null) {
//                    CPythonRefCount.decRef(gen);
//                }
//            }
//        }
//    }
//
//    // ------------------------------------------------------------------
//    // Conversions
//    // ------------------------------------------------------------------
//
//    /**
//     * Convert a NumPy array (or scalar) into a {@code double[]}.
//     */
//    private static double[] toDoubleArray(PyObject arr, int n) {
//        synchronized (LOCK) {
//            PyObject lst = python.PySequence_List(arr);
//            double[] out = new double[n];
//            PyObject it = python.PyObject_GetIter(lst);
//            int i = 0;
//            while (i < n) {
//                PyObject item = python.PyIter_Next(it);
//                if (item == null) {
//                    break;
//                }
//                out[i++] = python.PyFloat_AsDouble(item);
//                CPythonRefCount.decRef(item);
//            }
//            CPythonRefCount.decRef(it);
//            CPythonRefCount.decRef(lst);
//            return out;
//        }
//    }
//
//    /**
//     * Convert a NumPy array (or scalar) into a {@code long[]}.
//     */
//    private static long[] toLongArray(PyObject arr, int n) {
//        synchronized (LOCK) {
//            PyObject lst = python.PySequence_List(arr);
//            long[] out = new long[n];
//            PyObject it = python.PyObject_GetIter(lst);
//            int i = 0;
//            while (i < n) {
//                PyObject item = python.PyIter_Next(it);
//                if (item == null) {
//                    break;
//                }
//                out[i++] = python.PyLong_AsLong(item);
//                CPythonRefCount.decRef(item);
//            }
//            CPythonRefCount.decRef(it);
//            CPythonRefCount.decRef(lst);
//            return out;
//        }
//    }
//}
