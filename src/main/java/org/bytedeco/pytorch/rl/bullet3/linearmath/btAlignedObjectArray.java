/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's btAlignedObjectArray.
 * Reference: bullet3-master/src/LinearMath/btAlignedObjectArray.h.
 */
package org.bytedeco.pytorch.rl.bullet3.linearmath;

import java.util.Arrays;

/**
 * Lightweight growable typed array that mirrors {@code btAlignedObjectArray}.
 * Java's {@code ArrayList} already provides dynamic resizing; this class is
 * preserved as a thin wrapper to keep API names such as {@code size()},
 * {@code push_back()}, {@code resize()}, and {@code at()} identical to the C++
 * source for direct porting.
 */
public class btAlignedObjectArray<T> {

    private Object[] m_data;
    private int m_size;

    public btAlignedObjectArray() {
        this(0);
    }

    @SuppressWarnings("unchecked")
    public btAlignedObjectArray(int initialCapacity) {
        m_data = new Object[Math.max(initialCapacity, 0)];
        m_size = 0;
    }

    public int size() {
        return m_size;
    }

    public boolean empty() {
        return m_size == 0;
    }

    public int capacity() {
        return m_data.length;
    }

    @SuppressWarnings("unchecked")
    public T at(int i) {
        return (T) m_data[i];
    }

    @SuppressWarnings("unchecked")
    public T get(int i) {
        return (T) m_data[i];
    }

    @SuppressWarnings("unchecked")
    public void set(int i, T value) {
        if (i >= m_size) {
            throw new ArrayIndexOutOfBoundsException(i);
        }
        m_data[i] = value;
    }

    public void push_back(T value) {
        if (m_size == m_data.length) {
            grow(m_size + 1);
        }
        m_data[m_size++] = value;
    }

    /** Same semantics as std::vector::push_back — alias to {@link #push_back}. */
    public void add(T value) {
        push_back(value);
    }

    public void pop_back() {
        if (m_size == 0) {
            throw new IllegalStateException("pop_back on empty array");
        }
        m_data[--m_size] = null;
    }

    public T back() {
        if (m_size == 0) {
            throw new IllegalStateException("back on empty array");
        }
        @SuppressWarnings("unchecked")
        T v = (T) m_data[m_size - 1];
        return v;
    }

    public T front() {
        if (m_size == 0) {
            throw new IllegalStateException("front on empty array");
        }
        @SuppressWarnings("unchecked")
        T v = (T) m_data[0];
        return v;
    }

    public void clear() {
        for (int i = 0; i < m_size; i++) m_data[i] = null;
        m_size = 0;
    }

    public void resize(int newSize) {
        resize(newSize, null);
    }

    @SuppressWarnings("unchecked")
    public void resize(int newSize, T fillValue) {
        if (newSize > m_data.length) {
            grow(newSize);
        }
        for (int i = m_size; i < newSize; i++) m_data[i] = fillValue;
        for (int i = newSize; i < m_size; i++) m_data[i] = null;
        m_size = newSize;
    }

    public void reserve(int capacity) {
        if (capacity > m_data.length) {
            grow(capacity);
        }
    }

    private void grow(int min) {
        int cap = m_data.length == 0 ? 1 : m_data.length;
        while (cap < min) cap *= 2;
        m_data = Arrays.copyOf(m_data, cap);
    }

    public void removeAt(int index) {
        if (index < 0 || index >= m_size) {
            throw new ArrayIndexOutOfBoundsException(index);
        }
        int copyLen = m_size - index - 1;
        if (copyLen > 0) {
            System.arraycopy(m_data, index + 1, m_data, index, copyLen);
        }
        m_data[--m_size] = null;
    }

    public Object[] rawArray() {
        return m_data;
    }

    public boolean contains(T value) {
        for (int i = 0; i < m_size; i++) {
            if (m_data[i] == null ? value == null : m_data[i].equals(value)) {
                return true;
            }
        }
        return false;
    }
}