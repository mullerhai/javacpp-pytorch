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
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Utility class for dumping and inspecting Bullet serialization data.
 *
 * <p>This class provides debugging and analysis tools for Bullet .bullet files.
 * It can display file structure, dump chunk contents, and validate serialization
 * data.</p>
 *
 * <p>Features:</p>
 * <ul>
 *   <li>Hex dump of file contents</li>
 *   <li>Chunk structure analysis</li>
 *   <li>DNA structure inspection</li>
 *   <li>Validation and error detection</li>
 *   <li>Statistics generation</li>
 * </ul>
 *
 * <p>Usage example:</p>
 * <pre>{@code
 * // Dump a file to console
 * BulletSerializationDump.dumpFile("scene.bullet");
 *
 * // Analyze structure
 * BulletSerializationDump.Analysis analysis =
 *     BulletSerializationDump.analyzeFile("scene.bullet");
 * analysis.printSummary();
 *
 * // Validate file integrity
 * boolean valid = BulletSerializationDump.validateFile("scene.bullet");
 * }</pre>
 *
 * @see btBulletFile
 * @see btChunk
 * @see btDNA
 */
public class BulletSerializationDump {

    /** Maximum bytes to display per line in hex dump. */
    private static final int HEX_DUMP_BYTES_PER_LINE = 16;

    /** Output writer interface. */
    public interface Output {
        void print(String s);
        void println(String s);
    }

    /** Default output to System.out. */
    public static final Output DEFAULT_OUTPUT = new Output() {
        @Override public void print(String s) { System.out.print(s); }
        @Override public void println(String s) { System.out.println(s); }
    };

    /**
     * Analysis results from file inspection.
     */
    public static class Analysis {
        public String fileName;
        public int fileSize;
        public int version;
        public int dnaLength;
        public int numChunks;
        public Map<Integer, Integer> chunkTypeCounts;
        public int totalChunkDataSize;
        public int paddingSize;
        public int numStructs;
        public int numTypes;
        public int numMembers;
        public long analysisTimeMs;
        public boolean valid;
        public String errorMessage;

        public Analysis() {
            chunkTypeCounts = new HashMap<>();
            valid = true;
        }

        public void printSummary() {
            System.out.println("=== Bullet File Analysis ===");
            System.out.println("File: " + fileName);
            System.out.println("Size: " + fileSize + " bytes");
            System.out.println("Version: " + version);
            System.out.println("Valid: " + valid);
            if (!valid) {
                System.out.println("Error: " + errorMessage);
            }
            System.out.println("");
            System.out.println("DNA:");
            System.out.println("  Length: " + dnaLength + " bytes");
            System.out.println("  Structs: " + numStructs);
            System.out.println("  Types: " + numTypes);
            System.out.println("  Members: " + numMembers);
            System.out.println("");
            System.out.println("Chunks:");
            System.out.println("  Total: " + numChunks);
            System.out.println("  Data Size: " + totalChunkDataSize + " bytes");
            System.out.println("  Padding: " + paddingSize + " bytes");
            System.out.println("  By Type:");
            for (Map.Entry<Integer, Integer> entry : chunkTypeCounts.entrySet()) {
                String typeName = getChunkTypeName(entry.getKey());
                System.out.println("    " + typeName + ": " + entry.getValue());
            }
            System.out.println("");
            System.out.println("Analysis time: " + analysisTimeMs + " ms");
        }

        private String getChunkTypeName(int code) {
            switch (code) {
                case 1: return "HEADER";
                case 2: return "SHAPE";
                case 3: return "RIGID_BODY";
                case 4: return "CONSTRAINT";
                case 5: return "VEHICLE";
                case 6: return "LIGHT";
                case 7: return "SHAPE_RAW";
                case 666: return "DNA";
                default: return "UNKNOWN(" + code + ")";
            }
        }
    }

    /**
     * Dump file structure to console.
     */
    public static void dumpFile(String fileName) {
        dumpFile(fileName, DEFAULT_OUTPUT);
    }

    /**
     * Dump file structure with custom output.
     */
    public static void dumpFile(String fileName, Output out) {
        try {
            byte[] data = java.nio.file.Files.readAllBytes(
                java.nio.file.Paths.get(fileName));
            dumpData(data, out);
        } catch (IOException e) {
            out.println("Error reading file: " + e.getMessage());
        }
    }

    /**
     * Dump raw data bytes.
     */
    public static void dumpData(byte[] data) {
        dumpData(data, DEFAULT_OUTPUT);
    }

    /**
     * Dump raw data bytes with custom output.
     */
    public static void dumpData(byte[] data, Output out) {
        ByteBuffer buffer = ByteBuffer.wrap(data);
        buffer.order(ByteOrder.LITTLE_ENDIAN);

        out.println("=== Hex Dump ===");
        out.println("Total size: " + data.length + " bytes");
        out.println("");

        int pos = 0;
        while (pos < data.length) {
            StringBuilder line = new StringBuilder();

            // Address
            line.append(String.format("%08X: ", pos));

            // Hex bytes
            for (int i = 0; i < HEX_DUMP_BYTES_PER_LINE; i++) {
                if (pos + i < data.length) {
                    line.append(String.format("%02X ", data[pos + i]));
                } else {
                    line.append("   ");
                }
                if (i == 7) line.append(" ");  // Extra space in middle
            }

            line.append(" |");

            // ASCII representation
            for (int i = 0; i < HEX_DUMP_BYTES_PER_LINE; i++) {
                if (pos + i < data.length) {
                    byte b = data[pos + i];
                    if (b >= 32 && b < 127) {
                        line.append((char) b);
                    } else {
                        line.append('.');
                    }
                }
            }

            line.append("|");
            out.println(line.toString());
            pos += HEX_DUMP_BYTES_PER_LINE;
        }
    }

    /**
     * Dump parsed chunk information.
     */
    public static void dumpChunks(List<btChunk> chunks) {
        dumpChunks(chunks, DEFAULT_OUTPUT);
    }

    /**
     * Dump parsed chunk information with custom output.
     */
    public static void dumpChunks(List<btChunk> chunks, Output out) {
        out.println("=== Chunk Summary ===");
        out.println("Total chunks: " + chunks.size());
        out.println("");

        for (int i = 0; i < chunks.size(); i++) {
            btChunk chunk = chunks.get(i);
            out.println("Chunk " + i + ":");
            out.println("  Code: " + chunk.getChunkCodeName() +
                       " (0x" + Integer.toHexString(chunk.m_chunkCode) + ")");
            out.println("  Length: " + chunk.m_length + " bytes");
            out.println("  Struct Type: " + chunk.m_structType);
            out.println("  Position: 0x" + Long.toHexString(chunk.m_oldPtr));
            out.println("  Name: " + chunk.m_name);
            out.println("");
        }
    }

    /**
     * Dump DNA structure information.
     */
    public static void dumpDNA(btDNA dna) {
        dumpDNA(dna, DEFAULT_OUTPUT);
    }

    /**
     * Dump DNA structure information with custom output.
     */
    public static void dumpDNA(btDNA dna, Output out) {
        out.println("=== DNA Structure ===");
        out.println("Struct Types: " + dna.getNumStructs());
        out.println("Type Names: " + dna.getNumTypes());
        out.println("Member Types: " + dna.getNumMembers());
        out.println("Array Types: " + dna.getNumArrays());
        out.println("");

        // Struct types
        out.println("Struct Types:");
        for (btDNA.StructType st : dna.getStructTypes()) {
            out.println("  [" + st.structIndex + "] " + st.name +
                       " (size=" + st.dataSize + ")");
        }
        out.println("");

        // Type names
        out.println("Type Names:");
        for (int i = 0; i < dna.getTypeNames().size(); i++) {
            String name = dna.getTypeNames().get(i);
            if (name != null && !name.isEmpty()) {
                out.println("  [" + i + "] " + name);
            }
        }
        out.println("");

        // Member types
        out.println("Member Types:");
        for (int i = 0; i < dna.getMemberTypes().size(); i++) {
            btDNA.MemberType mt = dna.getMemberType(i);
            String typeName = dna.getTypeName(mt.type);
            out.println("  [" + i + "] " + mt.name + " : " + typeName +
                       " @ " + mt.offset +
                       (mt.arrayCount > 0 ? "[" + mt.arrayCount + "]" : ""));
        }
    }

    /**
     * Analyze a Bullet file and return statistics.
     */
    public static Analysis analyzeFile(String fileName) {
        Analysis analysis = new Analysis();
        analysis.fileName = fileName;
        long startTime = System.currentTimeMillis();

        try {
            byte[] data = java.nio.file.Files.readAllBytes(
                java.nio.file.Paths.get(fileName));
            analysis.fileSize = data.length;

            ByteBuffer buffer = ByteBuffer.wrap(data);
            buffer.order(ByteOrder.LITTLE_ENDIAN);

            // Read header
            int magic = buffer.getInt();
            if (magic != btSerializer.BULLET_FILE_MAGIC) {
                analysis.valid = false;
                analysis.errorMessage = "Invalid magic number";
                return analysis;
            }

            analysis.version = buffer.getInt();
            buffer.getInt();  // DNA pointer
            analysis.dnaLength = buffer.getInt();
            buffer.getInt();  // Total length

            // Read DNA
            btDNA dna = new btDNA();
            byte[] dnaData = new byte[analysis.dnaLength];
            buffer.get(dnaData);
            dna.read(ByteBuffer.wrap(dnaData), analysis.dnaLength);

            analysis.numStructs = dna.getNumStructs();
            analysis.numTypes = dna.getNumTypes();
            analysis.numMembers = dna.getNumMembers();

            // Read chunks
            int dataPos = 24;  // After header
            while (dataPos < data.length - 10) {
                buffer.position(dataPos);

                int chunkCode = buffer.getInt();
                int chunkLength = buffer.getInt();
                short structType = buffer.getShort();

                Integer count = analysis.chunkTypeCounts.get(chunkCode);
                if (count == null) count = 0;
                analysis.chunkTypeCounts.put(chunkCode, count + 1);

                analysis.numChunks++;
                analysis.totalChunkDataSize += chunkLength;

                // Calculate padding
                int headerSize = 10;
                int padding = btDefaultSerializer.getAlignmentPadding(
                    headerSize + chunkLength, 16);
                analysis.paddingSize += padding;

                dataPos += headerSize + chunkLength + padding;

                if (chunkCode == 0 || chunkLength < 0 || dataPos > data.length) {
                    break;  // Invalid chunk
                }
            }

            analysis.valid = true;

        } catch (IOException e) {
            analysis.valid = false;
            analysis.errorMessage = e.getMessage();
        } catch (Exception e) {
            analysis.valid = false;
            analysis.errorMessage = "Parse error: " + e.getMessage();
        }

        analysis.analysisTimeMs = System.currentTimeMillis() - startTime;
        return analysis;
    }

    /**
     * Validate a Bullet file.
     */
    public static boolean validateFile(String fileName) {
        Analysis analysis = analyzeFile(fileName);
        return analysis.valid;
    }

    /**
     * Validate a Bullet file and return error message if invalid.
     */
    public static String validateFileWithMessage(String fileName) {
        Analysis analysis = analyzeFile(fileName);
        if (analysis.valid) {
            return "File is valid";
        }
        return analysis.errorMessage;
    }

    /**
     * Dump file header information.
     */
    public static void dumpHeader(byte[] data) {
        dumpHeader(data, DEFAULT_OUTPUT);
    }

    /**
     * Dump file header information with custom output.
     */
    public static void dumpHeader(byte[] data, Output out) {
        if (data.length < 24) {
            out.println("File too small for header");
            return;
        }

        ByteBuffer buffer = ByteBuffer.wrap(data, 0, 24);
        buffer.order(ByteOrder.LITTLE_ENDIAN);

        out.println("=== File Header ===");
        out.println("Magic: 0x" + Long.toHexString(buffer.getInt()));
        out.println("Version: " + buffer.getInt());
        out.println("DNA Pointer: 0x" + Long.toHexString(buffer.getInt()));
        out.println("DNA Length: " + buffer.getInt() + " bytes");
        out.println("File Length: " + buffer.getInt() + " bytes");
    }

    /**
     * Find chunks of a specific type and return their data ranges.
     */
    public static void findChunkRanges(byte[] data, int chunkCode,
                                       java.util.List<int[]> ranges) {
        ByteBuffer buffer = ByteBuffer.wrap(data);
        buffer.order(ByteOrder.LITTLE_ENDIAN);

        int dataPos = 24;  // After header

        while (dataPos < data.length - 10) {
            buffer.position(dataPos);

            int code = buffer.getInt();
            int length = buffer.getInt();

            if (code == chunkCode) {
                int dataStart = dataPos + 10;  // After chunk header
                ranges.add(new int[]{dataStart, dataStart + length});
            }

            // Skip to next chunk
            int padding = btDefaultSerializer.getAlignmentPadding(
                10 + length, 16);
            dataPos += 10 + length + padding;

            if (code == 0 || length < 0) {
                break;
            }
        }
    }

    /**
     * Extract and display string at a position in the buffer.
     */
    public static String extractString(byte[] data, int offset) {
        StringBuilder sb = new StringBuilder();
        for (int i = offset; i < data.length && data[i] != 0; i++) {
            sb.append((char) data[i]);
        }
        return sb.toString();
    }

    /**
     * Calculate file checksum (simple XOR of all bytes).
     */
    public static int calculateChecksum(byte[] data) {
        int checksum = 0;
        for (byte b : data) {
            checksum ^= (b & 0xFF);
        }
        return checksum;
    }

    /**
     * Print file statistics.
     */
    public static void printStatistics(String fileName) {
        Analysis analysis = analyzeFile(fileName);
        analysis.printSummary();
    }

    /**
     * Compare two Bullet files.
     */
    public static boolean compareFiles(String file1, String file2) {
        try {
            byte[] data1 = java.nio.file.Files.readAllBytes(
                java.nio.file.Paths.get(file1));
            byte[] data2 = java.nio.file.Files.readAllBytes(
                java.nio.file.Paths.get(file2));

            if (data1.length != data2.length) {
                System.out.println("Files have different sizes: " +
                                 data1.length + " vs " + data2.length);
                return false;
            }

            for (int i = 0; i < data1.length; i++) {
                if (data1[i] != data2[i]) {
                    System.out.println("Files differ at offset 0x" +
                                      Integer.toHexString(i));
                    return false;
                }
            }

            System.out.println("Files are identical");
            return true;

        } catch (IOException e) {
            System.out.println("Error comparing files: " + e.getMessage());
            return false;
        }
    }
}
