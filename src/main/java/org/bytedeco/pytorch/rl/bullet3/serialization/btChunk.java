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

/**
 * Represents a data chunk in the Bullet serialization format.
 *
 * <p>Bullet's .bullet file format uses a chunk-based structure where each
 * chunk contains:</p>
 * <ul>
 *   <li>A chunk code identifying the data type</li>
 *   <li>The length of the data in bytes</li>
 *   <li>A structure type index into the DNA table</li>
 *   <li>The actual binary data</li>
 *   <li>Padding for 16-byte alignment</li>
 * </ul>
 *
 * <p>Chunks are self-describing and can be read independently, making the
 * format suitable for streaming and partial loading.</p>
 *
 * <p>Common chunk codes:</p>
 * <ul>
 *   <li>{@code 1} - Header chunk</li>
 *   <li>{@code 2} - Collision shape chunk</li>
 *   <li>{@code 3} - Rigid body chunk</li>
 *   <li>{@code 4} - Constraint chunk</li>
 *   <li>{@code 666} - DNA structure chunk</li>
 * </ul>
 *
 * @see btSerializer
 * @see btDefaultSerializer
 * @see btDNA
 */
public class btChunk {

    /** Chunk type identifier (e.g., BT_SERIALIZER_RIGID_BODY). */
    public int m_chunkCode;

    /** Length of the chunk data in bytes. */
    public int m_length;

    /** Index into the DNA structure table (-1 if not resolved). */
    public short m_structType;

    /** Pointer to the original data (for reference tracking). */
    public long m_oldPtr;

    /** Position in file/buffer where chunk code was written. */
    public int m_codePos;

    /** Position where struct type was written. */
    public int m_structPos;

    /** Position where actual data starts. */
    public int m_dataPos;

    /** Unique chunk identifier for debugging. */
    public int m_chunkId;

    /** Optional name for the chunk (for debugging/identification). */
    public String m_name;

    /** Sequence number for chunk ordering. */
    public int m_sequenceNumber;

    /** Flag indicating if chunk has been processed. */
    public boolean m_processed;

    /** Cached hash code for the chunk. */
    private int hashCode;

    /**
     * Construct an empty chunk.
     */
    public btChunk() {
        m_chunkCode = 0;
        m_length = 0;
        m_structType = -1;
        m_oldPtr = 0;
        m_codePos = 0;
        m_structPos = 0;
        m_dataPos = 0;
        m_chunkId = 0;
        m_name = "";
        m_sequenceNumber = 0;
        m_processed = false;
    }

    /**
     * Construct a chunk with the specified parameters.
     *
     * @param chunkCode the chunk type identifier
     * @param length the data length in bytes
     * @param structType the DNA structure type index
     * @param oldPtr the original data pointer
     */
    public btChunk(int chunkCode, int length, short structType, long oldPtr) {
        this.m_chunkCode = chunkCode;
        this.m_length = length;
        this.m_structType = structType;
        this.m_oldPtr = oldPtr;
        this.m_codePos = 0;
        this.m_structPos = 0;
        this.m_dataPos = 0;
        this.m_chunkId = 0;
        this.m_name = "";
        this.m_sequenceNumber = 0;
        this.m_processed = false;
    }

    /**
     * Create a copy of this chunk.
     *
     * @return a new chunk with the same values
     */
    public btChunk copy() {
        btChunk other = new btChunk();
        other.m_chunkCode = this.m_chunkCode;
        other.m_length = this.m_length;
        other.m_structType = this.m_structType;
        other.m_oldPtr = this.m_oldPtr;
        other.m_codePos = this.m_codePos;
        other.m_structPos = this.m_structPos;
        other.m_dataPos = this.m_dataPos;
        other.m_chunkId = this.m_chunkId;
        other.m_name = this.m_name;
        other.m_sequenceNumber = this.m_sequenceNumber;
        other.m_processed = this.m_processed;
        return other;
    }

    /**
     * Get the chunk code as a string for debugging.
     *
     * @return the chunk code name
     */
    public String getChunkCodeName() {
        switch (m_chunkCode) {
            case 1: return "HEADER";
            case 2: return "SHAPE";
            case 3: return "RIGID_BODY";
            case 4: return "CONSTRAINT";
            case 5: return "VEHICLE";
            case 6: return "LIGHT";
            case 7: return "SHAPE_RAW";
            case 666: return "DNA";
            default: return "UNKNOWN(" + m_chunkCode + ")";
        }
    }

    /**
     * Check if this chunk is the DNA chunk.
     *
     * @return true if this is the DNA chunk
     */
    public boolean isDNAChunk() {
        return m_chunkCode == 666;
    }

    /**
     * Check if this chunk is a data chunk (not header or DNA).
     *
     * @return true if this is a data chunk
     */
    public boolean isDataChunk() {
        return m_chunkCode > 0 && m_chunkCode != 666;
    }

    /**
     * Get the total chunk size including header and padding.
     *
     * @return the total size in bytes
     */
    public int getTotalSize() {
        // Header: 4 (code) + 4 (length) + 2 (struct) + data + padding
        int headerSize = 10;
        int padding = btDefaultSerializer.getAlignmentPadding(
            headerSize + m_length, 16);
        return headerSize + m_length + padding;
    }

    /**
     * Set the chunk name for debugging.
     *
     * @param name the name to set
     * @return this chunk for chaining
     */
    public btChunk setName(String name) {
        this.m_name = name;
        return this;
    }

    /**
     * Mark the chunk as processed.
     */
    public void markProcessed() {
        this.m_processed = true;
    }

    /**
     * Check if the chunk has been processed.
     *
     * @return true if processed
     */
    public boolean isProcessed() {
        return m_processed;
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof btChunk)) return false;
        btChunk other = (btChunk) obj;
        return m_chunkCode == other.m_chunkCode
            && m_length == other.m_length
            && m_structType == other.m_structType
            && m_oldPtr == other.m_oldPtr;
    }

    @Override
    public int hashCode() {
        if (hashCode == 0) {
            int h = 17;
            h = 31 * h + m_chunkCode;
            h = 31 * h + m_length;
            h = 31 * h + m_structType;
            h = 31 * h + (int) (m_oldPtr ^ (m_oldPtr >>> 32));
            hashCode = h;
        }
        return hashCode;
    }

    @Override
    public String toString() {
        return "btChunk[" + getChunkCodeName() +
               ", len=" + m_length +
               ", struct=" + m_structType +
               ", ptr=0x" + Long.toHexString(m_oldPtr) +
               ", name=" + m_name + "]";
    }
}
