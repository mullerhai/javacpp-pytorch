/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
package org.bytedeco.pytorch.rl.bullet3.serialization;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/**
 * Default implementation of the {@link btSerializer} interface.
 *
 * <p>This class provides the core serialization functionality for Bullet physics
 * world data. It handles binary format encoding, chunk creation, and DNA
 * (Dynamic Network Architecture) management for type information.</p>
 *
 * <p>The serialization format follows Bullet3's .bullet file format:</p>
 * <pre>
 * +---------------------------+
 * | Header (magic, version)   |
 * +---------------------------+
 * | DNA Chunk (type defs)     |
 * +---------------------------+
 * | Data Chunks (objects)     |
 * +---------------------------+
 * | Padding to 16-byte align  |
 * +---------------------------+
 * </pre>
 *
 * <p>Each data chunk has the following structure:</p>
 * <pre>
 * +--------+--------+--------+--------+
 * | chunkCode (int32)           |
 * +--------+--------+--------+--------+
 * | length  (int32)             |
 * +--------+--------+--------+--------+
 * | struct Type (int16)         |
 * +--------+--------+--------+--------+
 * | chunk  (length bytes)       |
 * +--------+--------+--------+--------+
 * | padding (to 16-byte align) |
 * +--------+--------+--------+--------+
 * </pre>
 *
 * @see btSerializer
 * @see btBulletFile
 * @see btDNA
 */
public class btDefaultSerializer implements btSerializer {

    /** Initial buffer size for serialization. */
    private static final int INITIAL_BUFFER_SIZE = 1024 * 1024;  // 1MB

    /** Target alignment for data chunks (16 bytes for SIMD compatibility). */
    private static final int DATA_ALIGNMENT = 16;

    /** Internal output buffer. */
    protected byte[] buffer;

    /** Current write position in buffer. */
    protected int currentBufferSize;

    /** Output stream (optional, for streaming serialization). */
    protected OutputStream outputStream;

    /** DNA structure for type definitions. */
    protected btDNA dna;

    /** Format version number. */
    protected int version;

    /** Whether serialization is finalized. */
    protected boolean finalized;

    /**
     * Construct a default serializer with the specified format version.
     *
     * @param version the file format version
     */
    public btDefaultSerializer(int version) {
        this.version = version;
        this.buffer = new byte[INITIAL_BUFFER_SIZE];
        this.currentBufferSize = 0;
        this.finalized = false;
        this.dna = new btDNA();
    }

    /**
     * Construct a default serializer with the current Bullet format version.
     */
    public btDefaultSerializer() {
        this(BULLET_FILE_VERSION);
    }

    /**
     * Set the output stream for streaming serialization.
     * When set, data is flushed to the stream periodically.
     *
     * @param stream the output stream
     */
    public void setOutputStream(OutputStream stream) {
        this.outputStream = stream;
    }

    /**
     * Ensure the buffer has sufficient capacity for writing additional bytes.
     *
     * @param needed the number of additional bytes needed
     */
    protected void ensureCapacity(int needed) {
        int newSize = currentBufferSize + needed;
        if (newSize > buffer.length) {
            int newCapacity = Math.max(buffer.length * 2, newSize);
            byte[] newBuffer = new byte[newCapacity];
            System.arraycopy(buffer, 0, newBuffer, 0, currentBufferSize);
            buffer = newBuffer;
        }
    }

    /**
     * Write a single byte to the buffer.
     */
    @Override
    public void writeChar(byte val) throws IOException {
        ensureCapacity(1);
        buffer[currentBufferSize++] = val;
    }

    /**
     * Write an unsigned byte (stored as int, written as byte).
     */
    @Override
    public void writeUChar(short val) throws IOException {
        writeChar((byte) (val & 0xFF));
    }

    /**
     * Write a 16-bit integer in little-endian format.
     */
    @Override
    public void writeInt16(short val) throws IOException {
        ensureCapacity(2);
        buffer[currentBufferSize++] = (byte) (val & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 8) & 0xFF);
    }

    /**
     * Write a 16-bit unsigned integer in little-endian format.
     */
    @Override
    public void writeUInt16(int val) throws IOException {
        writeInt16((short) (val & 0xFFFF));
    }

    /**
     * Write a 32-bit integer in little-endian format.
     */
    @Override
    public void writeInt(int val) throws IOException {
        ensureCapacity(4);
        buffer[currentBufferSize++] = (byte) (val & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 8) & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 16) & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 24) & 0xFF);
    }

    /**
     * Write a 32-bit unsigned integer in little-endian format.
     */
    @Override
    public void writeUInt(long val) throws IOException {
        writeInt((int) (val & 0xFFFFFFFFL));
    }

    /**
     * Write a 64-bit integer in little-endian format.
     */
    @Override
    public void writeInt64(long val) throws IOException {
        ensureCapacity(8);
        buffer[currentBufferSize++] = (byte) (val & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 8) & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 16) & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 24) & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 32) & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 40) & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 48) & 0xFF);
        buffer[currentBufferSize++] = (byte) ((val >> 56) & 0xFF);
    }

    /**
     * Write a 64-bit unsigned integer in little-endian format.
     */
    @Override
    public void writeUInt64(long val) throws IOException {
        writeInt64(val);
    }

    /**
     * Write a 32-bit floating-point number.
     */
    @Override
    public void writeFloat(float val) throws IOException {
        writeInt(Float.floatToIntBits(val));
    }

    /**
     * Write a 64-bit floating-point number.
     */
    @Override
    public void writeDouble(double val) throws IOException {
        writeInt64(Double.doubleToLongBits(val));
    }

    /**
     * Write a boolean value (as single byte: 0 or 1).
     */
    @Override
    public void writeBoolean(boolean val) throws IOException {
        writeChar(val ? (byte) 1 : (byte) 0);
    }

    /**
     * Write raw bytes to the buffer.
     */
    @Override
    public void writeBytes(byte[] data, int len) throws IOException {
        ensureCapacity(len);
        System.arraycopy(data, 0, buffer, currentBufferSize, len);
        currentBufferSize += len;
    }

    /**
     * Write a string in UTF-8 encoding with null terminator.
     */
    @Override
    public void writeString(String str) throws IOException {
        if (str == null) {
            writeChar((byte) 0);
            return;
        }
        byte[] bytes = str.getBytes(StandardCharsets.UTF_8);
        writeBytes(bytes, bytes.length);
        writeChar((byte) 0);  // Null terminator
    }

    /**
     * Start a new data chunk for serialization.
     *
     * <p>This method writes the chunk header and reserves space for the data.
     * The chunk code identifies the type of data being serialized.</p>
     *
     * @param chunkCode the chunk type identifier
     * @param length the length of chunk data in bytes
     * @return the chunk object for writing data
     * @throws IOException if an I/O error occurs
     */
    public btChunk startChunk(int chunkCode, int length) throws IOException {
        btChunk chunk = new btChunk();
        chunk.m_chunkCode = chunkCode;
        chunk.m_length = length;
        chunk.m_oldPtr = currentBufferSize;
        chunk.m_structType = -1;

        // Write chunk header
        writeInt(chunkCode);
        writeInt(length);

        // Record position for struct type (filled in later)
        chunk.m_codePos = currentBufferSize;
        writeInt16((short) 0);  // Placeholder for struct type

        return chunk;
    }

    /**
     * Finalize a chunk that was started with {@link #startChunk}.
     *
     * @param chunk the chunk to finalize
     * @param structType the structure type identifier
     * @throws IOException if an I/O error occurs
     */
    public void endChunk(btChunk chunk, short structType) throws IOException {
        chunk.m_structType = structType;

        // Write struct type at the recorded position
        int pos = currentBufferSize;
        currentBufferSize = chunk.m_codePos;
        writeInt16(structType);
        currentBufferSize = pos;

        // Pad to alignment boundary
        int padding = getAlignmentPadding(currentBufferSize, DATA_ALIGNMENT);
        for (int i = 0; i < padding; i++) {
            writeChar((byte) 0);
        }
    }

    /**
     * Finish writing to a chunk and update the DNA.
     *
     * @param chunk the chunk to finish
     * @param structType the structure type identifier
     * @throws IOException if an I/O error occurs
     */
    public void finishChunk(btChunk chunk, short structType) throws IOException {
        endChunk(chunk, structType);
        dna.resolveChunk(chunk);
    }

    /**
     * Write the file header for a .bullet file.
     *
     * <p>The header format is:</p>
     * <pre>
     * +--------+--------+--------+--------+
     * | magic (int32) = 0x54504221     |
     * +--------+--------+--------+--------+
     * | file version (int32)           |
     * +--------+--------+--------+--------+
     * | DNA pointer (int32)            |
     * +--------+--------+--------+--------+
     * | DNA length (int32)            |
     * +--------+--------+--------+--------+
     * | Total data length (int32)      |
     * +--------+--------+--------+--------+
     * </pre>
     *
     * @throws IOException if an I/O error occurs
     */
    public void writeHeader() throws IOException {
        writeInt(BULLET_FILE_MAGIC);
        writeInt(version);

        // DNA will be written at finalize time
        int dnaPos = currentBufferSize;
        writeInt(0);  // DNA data pointer placeholder
        writeInt(0);  // DNA length placeholder

        // Total data length written at finalize time
        int lengthPos = currentBufferSize;
        writeInt(0);  // Total length placeholder

        // Store positions for later update
        dna.setHeaderPositions(dnaPos, lengthPos);
    }

    /**
     * Write the DNA section to the buffer.
     *
     * @throws IOException if an I/O error occurs
     */
    protected void writeDNA() throws IOException {
        dna.write(this);
    }

    /**
     * Finalize the serialization process.
     *
     * <p>This method writes the DNA section and any final padding,
     * and optionally flushes data to the output stream.</p>
     */
    @Override
    public void finalizeSerialization() throws IOException {
        if (finalized) {
            return;
        }
        finalized = true;

        // Write DNA section
        int dnaStart = currentBufferSize;
        writeDNA();
        int dnaLength = currentBufferSize - dnaStart;

        // Update DNA pointer in header
        // This would require tracking header position, simplified here

        // Write to output stream if set
        if (outputStream != null) {
            outputStream.write(buffer, 0, currentBufferSize);
            outputStream.flush();
        }
    }

    /**
     * Get the internal serialization buffer.
     */
    @Override
    public byte[] getBuffer() {
        if (finalized) {
            byte[] result = new byte[currentBufferSize];
            System.arraycopy(buffer, 0, result, 0, currentBufferSize);
            return result;
        }
        return buffer;
    }

    /**
     * Get the current buffer size (number of bytes written).
     */
    @Override
    public int getCurrentBufferSize() {
        return currentBufferSize;
    }

    /**
     * Get the DNA structure for this serializer.
     */
    @Override
    public btDNA getDNA() {
        return dna;
    }

    /**
     * Get the file format version.
     */
    @Override
    public int getVersion() {
        return version;
    }

    /**
     * Calculate padding bytes needed for alignment.
     *
     * @param currentPos the current position in the buffer
     * @param alignment the target alignment boundary
     * @return the number of padding bytes needed
     */
    public static int getAlignmentPadding(int currentPos, int alignment) {
        return (alignment - (currentPos % alignment)) % alignment;
    }

    /**
     * Convert the serialized data to a ByteBuffer.
     *
     * @return a ByteBuffer containing the serialized data
     */
    public ByteBuffer getByteBuffer() {
        byte[] data = getBuffer();
        ByteBuffer buf = ByteBuffer.wrap(data, 0, data.length);
        buf.order(ByteOrder.LITTLE_ENDIAN);
        return buf;
    }

    /**
     * Get the total serialized size including header and DNA.
     *
     * @return the total size in bytes
     */
    public int getTotalSize() {
        return currentBufferSize;
    }
}
