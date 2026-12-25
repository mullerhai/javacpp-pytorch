///*
// * Copyright (C) 2024 torchMuller Project
// */
//package org.bytedeco.pytorch.rl.gymnasium.utils;
//
//import org.bytedeco.cpython.PyObject;
//import org.bytedeco.javacpp.Loader;
//import org.bytedeco.javacpp.Pointer;
//
///**
// * Low-level CPython reference-counting helpers.
// *
// * <h2>Why this class is needed</h2>
// *
// * <p>{@code Py_IncRef()} / {@code Py_DecRef()} are <i>macros</i> in CPython's
// * public headers, so JavaCPP does not generate bindings for them (it skips
// * function-like macros).  The underlying C functions
// * {@code _Py_IncRef()} / {@code _Py_DecRef()} <i>are</i> exported from
// * {@code libpython}, so we resolve them at runtime with
// * {@link Loader#getFunctionAddress(String)}.</p>
// *
// * <p>This lets the embedded-NumPy bridge release the Python objects it
// * creates instead of leaking them for the lifetime of the JVM.</p>
// */
//public final class CPythonRefCount {
//
//    /** Address of {@code _Py_IncRef}. */
//    private static final Pointer INC_REF;
//    /** Address of {@code _Py_DecRef}. */
//    private static final Pointer DEC_REF;
//
//    static {
//        Pointer inc = null;
//        Pointer dec = null;
//        try {
//            // Make sure libpython is loaded into the process first.
//            Loader.load(org.bytedeco.cpython.presets.python.class);
//            inc = Loader.getFunctionAddress("_Py_IncRef");
//            dec = Loader.getFunctionAddress("_Py_DecRef");
//        } catch (Throwable t) {
//            inc = null;
//            dec = null;
//        }
//        INC_REF = inc;
//        DEC_REF = dec;
//    }
//
//    private CPythonRefCount() {
//    }
//
//    /**
//     * Whether the reference-count helpers could be resolved.
//     */
//    public static boolean isAvailable() {
//        return INC_REF != null && DEC_REF != null;
//    }
//
//    /**
//     * Increment the reference count of a Python object.
//     *
//     * @param o the object
//     */
//    public static void incRef(PyObject o) {
//        if (o == null || INC_REF == null) {
//            return;
//        }
//        INC_REF.call(o);
//    }
//
//    /**
//     * Decrement the reference count of a Python object (deallocating it when
//     * the count reaches zero).
//     *
//     * <p>Implemented through the CPython C-API function
//     * {@code _Py_DecRef}, which is exported by {@code libpython} but is not
//     * bound by JavaCPP (the public {@code Py_DecRef} is a macro).</p>
//     *
//     * @param o the object
//     */
//    public static void decRef(PyObject o) {
//        if (o == null || DEC_REF == null) {
//            return;
//        }
//        DEC_REF.call(o);
//    }
//}
