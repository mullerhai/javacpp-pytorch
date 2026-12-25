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
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;

/**
 * Main file handler for Bullet .bullet format files.
 *
 * <p>This class provides high-level file I/O for Bullet physics world
 * serialization and deserialization. It wraps the underlying serializer
 * and provides a convenient API for reading and writing .bullet files.</p>
 *
 * <p>File format structure:</p>
 * <pre>
 * +---------------------------+
 * | File Header               |
 * |   - Magic number (4 bytes)|
 * |   - Version (4 bytes)     |
 * |   - DNA offset (4 bytes) |
 * |   - DNA length (4 bytes)  |
 * |   - Total length (4 bytes)|
 * +---------------------------+
 * | DNA Chunk                 |
 * |   - Type definitions      |
 * +---------------------------+
 * | Data Chunks               |
 * |   - Collision shapes      |
 * |   - Rigid bodies          |
 * |   - Constraints           |
 * |   - Vehicles              |
 * +---------------------------+
 * | Padding                   |
 * +---------------------------+
 * </pre>
 *
 * <p>Usage example:</p>
 * <pre>{@code
 * // Save
 * btBulletFile file = new btBulletFile("scene.bullet", true);
 * file.writeHeader();
 * serializeWorld(world, file.getSerializer());
 * file.finish();
 *
 * // Load
 * btBulletFile file = new btBulletFile("scene.bullet", false);
 * btDNA dna = file.readHeader();
 * deserializeWorld(world, dna, file.getBuffer());
 * }</pre>
 *
 * @see btSerializer
 * @see btDefaultSerializer
 * @see btDNA
 */
public class btBulletFile {

    /** File header size in bytes. */
    public static final int FILE_HEADER_SIZE = 24;  // 6 * 4 bytes

    /** Default buffer size for reading. */
    private static final int DEFAULT_BUFFER_SIZE = 64 * 1024 * 1024;  // 64MB

    /** The serializer for writing. */
    protected btDefaultSerializer serializer;

    /** Input buffer for reading. */
    protected ByteBuffer buffer;

    /** File name (for error messages). */
    protected String fileName;

    /** File mode (true = write, false = read). */
    protected boolean writing;

    /** Whether the file has been finalized. */
    protected boolean finished;

    /** DNA structure parsed from file. */
    protected btDNA dna;

    /** File format version. */
    protected int version;

    /** Total file length. */
    protected int fileLength;

    /** DNA chunk position. */
    protected int dnaStart;

    /** DNA chunk length. */
    protected int dnaLength;

    /** List of parsed chunks. */
    protected List<btChunk> chunks;

    /** Chunk currently being processed. */
    protected int currentChunkIndex;

    /** File header values. */
    protected int[] headerValues;

    /**
     * Construct a file handler for writing.
     *
     * @param fileName the output file name
     */
    public btBulletFile(String fileName) {
        this(fileName, true, DEFAULT_BUFFER_SIZE);
    }

    /**
     * Construct a file handler for reading or writing.
     *
     * @param fileName the file name
     * @param writing true for write mode, false for read mode
     */
    public btBulletFile(String fileName, boolean writing) {
        this(fileName, writing, DEFAULT_BUFFER_SIZE);
    }

    /**
     * Construct a file handler with custom buffer size.
     *
     * @param fileName the file name
     * @param writing true for write mode, false for read mode
     * @param bufferSize the buffer size for reading
     */
    public btBulletFile(String fileName, boolean writing, int bufferSize) {
        this.fileName = fileName;
        this.writing = writing;
        this.finished = false;
        this.chunks = new ArrayList<>();
        this.currentChunkIndex = 0;
        this.headerValues = new int[6];

        if (writing) {
            this.serializer = new btDefaultSerializer();
        } else {
            this.buffer = ByteBuffer.allocateDirect(bufferSize);
            this.buffer.order(ByteOrder.LITTLE_ENDIAN);
        }
    }

    /**
     * Construct from existing buffer (for reading).
     *
     * @param data the byte buffer containing file data
     */
    public btBulletFile(ByteBuffer data) {
        this.writing = false;
        this.buffer = data;
        this.buffer.order(ByteOrder.LITTLE_ENDIAN);
        this.fileName = "";
        this.finished = false;
        this.chunks = new ArrayList<>();
        this.currentChunkIndex = 0;
        this.headerValues = new int[6];
    }

    // ---- Writing methods ----

    /**
     * Get the serializer for writing.
     */
    public btDefaultSerializer getSerializer() {
        return serializer;
    }

    /**
     * Write the file header.
     *
     * @throws IOException if an I/O error occurs
     */
    public void writeHeader() throws IOException {
        if (!writing || finished) {
            throw new IOException("Cannot write header in current mode");
        }
        serializer.writeHeader();
    }

    /**
     * Start a new data chunk.
     *
     * @param chunkCode the chunk type code
     * @param length the chunk data length
     * @return the started chunk
     * @throws IOException if an I/O error occurs
     */
    public btChunk startChunk(int chunkCode, int length) throws IOException {
        if (!writing || finished) {
            throw new IOException("Cannot start chunk in current mode");
        }
        btChunk chunk = serializer.startChunk(chunkCode, length);
        chunk.m_chunkId = chunks.size();
        chunks.add(chunk);
        return chunk;
    }

    /**
     * End a chunk that was started with {@link #startChunk}.
     *
     * @param chunk the chunk to end
     * @param structType the structure type index
     * @throws IOException if an I/O error occurs
     */
    public void endChunk(btChunk chunk, short structType) throws IOException {
        if (!writing || finished) {
            throw new IOException("Cannot end chunk in current mode");
        }
        serializer.endChunk(chunk, structType);
    }

    /**
     * Finish a chunk (end and resolve in DNA).
     *
     * @param chunk the chunk to finish
     * @param structType the structure type index
     * @throws IOException if an I/O error occurs
     */
    public void finishChunk(btChunk chunk, short structType) throws IOException {
        if (!writing || finished) {
            throw new IOException("Cannot finish chunk in current mode");
        }
        serializer.finishChunk(chunk, structType);
    }

    /**
     * Finish writing and finalize the file.
     *
     * @throws IOException if an I/O error occurs
     */
    public void finish() throws IOException {
        if (!writing || finished) {
            return;
        }
        serializer.finalizeSerialization();
        finished = true;
    }

    /**
     * Get the serialized data as a byte array.
     */
    public byte[] getData() {
        if (writing) {
            return serializer.getBuffer();
        }
        byte[] data = new byte[buffer.remaining()];
        buffer.get(data);
        return data;
    }

    /**
     * Get the serialized data as a ByteBuffer.
     */
    public ByteBuffer getBuffer() {
        if (writing) {
            return serializer.getByteBuffer();
        }
        return buffer;
    }

    // ---- Reading methods ----

    /**
     * Read and validate the file header.
     *
     * @return the DNA structure from the file
     * @throws IOException if the header is invalid
     */
    public btDNA readHeader() throws IOException {
        if (writing || finished) {
            throw new IOException("Cannot read header in current mode");
        }

        // Read header values
        for (int i = 0; i < 6; i++) {
            headerValues[i] = buffer.getInt();
        }

        int magic = headerValues[0];
        version = headerValues[1];
        int dnaPtr = headerValues[2];
        dnaLength = headerValues[3];
        fileLength = headerValues[4];

        // Validate magic number
        if (magic != btSerializer.BULLET_FILE_MAGIC) {
            throw new IOException("Invalid Bullet file: bad magic number");
        }

        // Validate version
        if (version > btSerializer.BULLET_FILE_VERSION) {
            throw new IOException("Unsupported Bullet file version: " + version);
        }

        // Parse DNA
        dnaStart = dnaPtr;
        buffer.position(dnaStart);

        byte[] dnaData = new byte[dnaLength];
        buffer.get(dnaData);

        dna = new btDNA();
        dna.read(ByteBuffer.wrap(dnaData), dnaLength);

        // Reset to after header
        buffer.position(FILE_HEADER_SIZE);

        return dna;
    }

    /**
     * Read the next chunk from the file.
     *
     * @return the next chunk, or null if no more chunks
     * @throws IOException if the chunk is invalid
     */
    public btChunk readChunk() throws IOException {
        if (writing || finished) {
            throw new IOException("Cannot read chunk in current mode");
        }

        if (!buffer.hasRemaining()) {
            return null;  // End of file
        }

        btChunk chunk = new btChunk();
        chunk.m_codePos = buffer.position();

        // Read chunk header
        chunk.m_chunkCode = buffer.getInt();
        chunk.m_length = buffer.getInt();
        chunk.m_structType = buffer.getShort();

        chunk.m_dataPos = buffer.position();
        chunk.m_chunkId = chunks.size();

        // Skip to end of chunk data
        int chunkEnd = chunk.m_dataPos + chunk.m_length;
        int padding = btDefaultSerializer.getAlignmentPadding(
            chunk.m_length, 16);

        // Validate chunk
        if (chunk.m_chunkCode == 0) {
            throw new IOException("Invalid chunk code at position " +
                                chunk.m_codePos);
        }

        chunks.add(chunk);
        buffer.position(chunkEnd + padding);

        return chunk;
    }

    /**
     * Peek at the next chunk without advancing.
     *
     * @return the next chunk, or null if no more chunks
     */
    public btChunk peekNextChunk() {
        if (writing || finished || !buffer.hasRemaining()) {
            return null;
        }

        int savedPos = buffer.position();

        btChunk chunk = new btChunk();
        chunk.m_chunkCode = buffer.getInt();
        chunk.m_length = buffer.getInt();
        chunk.m_structType = buffer.getShort();

        buffer.position(savedPos);
        return chunk;
    }

    /**
     * Get data for a specific chunk.
     *
     * @param chunk the chunk to read
     * @return buffer positioned at chunk data
     */
    public ByteBuffer getChunkData(btChunk chunk) {
        ByteBuffer data = buffer.slice();
        data.position(chunk.m_dataPos);
        data.limit(chunk.m_dataPos + chunk.m_length);
        return data.slice();
    }

    /**
     * Read all chunks from the file.
     *
     * @return list of all chunks
     * @throws IOException if a chunk is invalid
     */
    public List<btChunk> readAllChunks() throws IOException {
        chunks.clear();
        btChunk chunk;
        while ((chunk = readChunk()) != null) {
            // Continue reading
        }
        return chunks;
    }

    // ---- Accessors ----

    /**
     * Get the file format version.
     */
    public int getVersion() {
        return version;
    }

    /**
     * Get the total file length.
     */
    public int getFileLength() {
        return fileLength;
    }

    /**
     * Get the DNA section length.
     */
    public int getDNALength() {
        return dnaLength;
    }

    /**
     * Get the DNA structure.
     */
    public btDNA getDNA() {
        return dna;
    }

    /**
     * Get all parsed chunks.
     */
    public List<btChunk> getChunks() {
        return chunks;
    }

    /**
     * Get the number of chunks.
     */
    public int getNumChunks() {
        return chunks.size();
    }

    /**
     * Check if this is a write handle.
     */
    public boolean isWriting() {
        return writing;
    }

    /**
     * Check if the file is finished.
     */
    public boolean isFinished() {
        return finished;
    }

    /**
     * Get the file name.
     */
    public String getFileName() {
        return fileName;
    }

    /**
     * Check if the file is valid.
     */
    public boolean isValid() {
        if (writing) {
            return finished && serializer.getCurrentBufferSize() > 0;
        }
        return buffer != null && buffer.capacity() >= FILE_HEADER_SIZE;
    }

    // ---- Chunk finding ----

    /**
     * Find chunks by type code.
     *
     * @param chunkCode the chunk code to search for
     * @return list of matching chunks
     */
    public List<btChunk> findChunks(int chunkCode) {
        List<btChunk> result = new ArrayList<>();
        for (btChunk chunk : chunks) {
            if (chunk.m_chunkCode == chunkCode) {
                result.add(chunk);
            }
        }
        return result;
    }

    /**
     * Find the first chunk with a given code.
     *
     * @param chunkCode the chunk code to search for
     * @return the matching chunk, or null
     */
    public btChunk findChunk(int chunkCode) {
        for (btChunk chunk : chunks) {
            if (chunk.m_chunkCode == chunkCode) {
                return chunk;
            }
        }
        return null;
    }

    // ---- Debug methods ----

    /**
     * Print file structure summary.
     */
    public void printSummary() {
        System.out.println("Bullet File: " + fileName);
        System.out.println("  Version: " + version);
        System.out.println("  File Length: " + fileLength);
        System.out.println("  DNA Length: " + dnaLength);
        System.out.println("  Chunks: " + chunks.size());

        // Count by type
        int[] chunkCounts = new int[10];
        for (btChunk chunk : chunks) {
            int idx = Math.min(chunk.m_chunkCode, 9);
            if (idx >= 0) {
                chunkCounts[idx]++;
            }
        }

        System.out.println("  Chunk Types:");
        for (int i = 0; i < chunkCounts.length; i++) {
            if (chunkCounts[i] > 0) {
                String typeName;
                switch (i) {
                    case 1: typeName = "HEADER"; break;
                    case 2: typeName = "SHAPE"; break;
                    case 3: typeName = "RIGID_BODY"; break;
                    case 4: typeName = "CONSTRAINT"; break;
                    case 5: typeName = "VEHICLE"; break;
                    case 6: typeName = "LIGHT"; break;
                    case 666: typeName = "DNA"; break;
                    default: typeName = "TYPE_" + i; break;
                }
                System.out.println("    " + typeName + ": " + chunkCounts[i]);
            }
        }
    }
}
