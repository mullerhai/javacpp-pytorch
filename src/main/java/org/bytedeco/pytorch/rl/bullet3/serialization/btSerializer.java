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

/**
 * Base interface for Bullet physics serialization.
 *
 * <p>This interface defines the contract for serializing and deserializing
 * Bullet physics world data. Implementations handle the binary .bullet format
 * used by Bullet3 for saving and loading physics simulations.</p>
 *
 * <p>The Bullet serialization format consists of:</p>
 * <ul>
 *   <li>File header with magic number, version, and DNA pointer</li>
 *   <li>Data chunks containing type IDs, lengths, and binary data</li>
 *   <li>DNA structure defining data types and names</li>
 * </ul>
 *
 * @see btDefaultSerializer
 * @see btBulletFile
 */
public interface btSerializer {

    /** Serialization type codes used in Bullet's chunk structure. */
    int BT_SERIALIZER_HEADER    = 1;
    int BT_SERIALIZER_SHAPE     = 2;
    int BT_SERIALIZER_RIGID_BODY = 3;
    int BT_SERIALIZER_CONSTRAINT = 4;
    int BT_SERIALIZER_VEHICLE    = 5;
    int BT_SERIALIZER_LIGHT      = 6;
    int BT_SERIALIZER_SHAPE_RAW  = 7;

    /** Bullet file format magic number (ASCII "BT"). */
    int BULLET_FILE_MAGIC = 0x54504221;  // "!BPT" in little-endian

    /** Current Bullet file format version. */
    int BULLET_FILE_VERSION = 2;

    /** DNA structure identifier. */
    int BT_SERIALIZER_DNA = 666;

    /**
     * Write a single byte.
     *
     * @param val the byte value to write
     * @throws IOException if an I/O error occurs
     */
    void writeChar(byte val) throws IOException;

    /**
     * Write an unsigned byte.
     *
     * @param val the value to write (0-255)
     * @throws IOException if an I/O error occurs
     */
    void writeUChar(short val) throws IOException;

    /**
     * Write a 16-bit integer.
     *
     * @param val the value to write
     * @throws IOException if an I/O error occurs
     */
    void writeInt16(short val) throws IOException;

    /**
     * Write a 16-bit unsigned integer.
     *
     * @param val the value to write (0-65535)
     * @throws IOException if an I/O error occurs
     */
    void writeUInt16(int val) throws IOException;

    /**
     * Write a 32-bit integer.
     *
     * @param val the value to write
     * @throws IOException if an I/O error occurs
     */
    void writeInt(int val) throws IOException;

    /**
     * Write a 32-bit unsigned integer.
     *
     * @param val the value to write (0 to 2^32-1)
     * @throws IOException if an I/O error occurs
     */
    void writeUInt(long val) throws IOException;

    /**
     * Write a 64-bit integer.
     *
     * @param val the value to write
     * @throws IOException if an I/O error occurs
     */
    void writeInt64(long val) throws IOException;

    /**
     * Write a 64-bit unsigned integer.
     *
     * @param val the value to write
     * @throws IOException if an I/O error occurs
     */
    void writeUInt64(long val) throws IOException;

    /**
     * Write a 32-bit floating-point number.
     *
     * @param val the value to write
     * @throws IOException if an I/O error occurs
     */
    void writeFloat(float val) throws IOException;

    /**
     * Write a 64-bit floating-point number (double).
     *
     * @param val the value to write
     * @throws IOException if an I/O error occurs
     */
    void writeDouble(double val) throws IOException;

    /**
     * Write a boolean value.
     *
     * @param val the value to write
     * @throws IOException if an I/O error occurs
     */
    void writeBoolean(boolean val) throws IOException;

    /**
     * Write raw bytes.
     *
     * @param data the byte array to write
     * @param len number of bytes to write
     * @throws IOException if an I/O error occurs
     */
    void writeBytes(byte[] data, int len) throws IOException;

    /**
     * Write a string (null-terminated in output).
     *
     * @param str the string to write
     * @throws IOException if an I/O error occurs
     */
    void writeString(String str) throws IOException;

    /**
     * Get the current output buffer.
     *
     * @return the internal buffer containing serialized data
     */
    byte[] getBuffer();

    /**
     * Get the current number of bytes written.
     *
     * @return the buffer size / byte count
     */
    int getCurrentBufferSize();

    /**
     * Finalize the serialization and perform any necessary cleanup.
     *
     * @throws IOException if an I/O error occurs
     */
    void finalizeSerialization() throws IOException;

    /**
     * Get the internal data pointer for DNA information.
     *
     * @return the DNA data pointer
     */
    btDNA getDNA();

    /**
     * Get the format version.
     *
     * @return the file format version
     */
    int getVersion();
}
