/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, writing, software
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
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * DNA (Dynamic Network Architecture) structure for Bullet serialization.
 *
 * <p>The DNA section contains type definitions that describe the binary
 * structure of data chunks. This enables version-safe serialization by
 * allowing the reader to understand the data format even when it changes
 * between versions.</p>
 *
 * <p>DNA contains:</p>
 * <ul>
 *   <li>Type definitions (structs/classes)</li>
 *   <li>Member field definitions</li>
 *   <li>Name table for type and field names</li>
 *   <li>Array element type definitions</li>
 * </ul>
 *
 * <p>Format structure:</p>
 * <pre>
 * +---------------------------+
 * | numStructs (int16)         |
 * +---------------------------+
 * | numTypes (int16)           |
 * +---------------------------+
 * | numMembers (int16)         |
 * +---------------------------+
 * | numArrays (int16)          |
 * +---------------------------+
 * | type definitions...        |
 * +---------------------------+
 * | member definitions...      |
 * +---------------------------+
 * | name table...              |
 * +---------------------------+
 * | array definitions...       |
 * +---------------------------+
 * </pre>
 *
 * @see btSerializer
 * @see btChunk
 */
public class btDNA {
    
    /** DNA chunk code constant */
    public static final int BT_SERIALIZER_DNA = 666;
    
    /** Type code for void. */
    public static final short DT_VOID = 0;
    /** Type code for char. */
    public static final short DT_CHAR = 1;
    /** Type code for short. */
    public static final short DT_SHORT = 2;
    /** Type code for int. */
    public static final short DT_INT = 3;
    /** Type code for long. */
    public static final short DT_LONG = 4;
    /** Type code for float. */
    public static final short DT_FLOAT = 5;
    /** Type code for double. */
    public static final short DT_DOUBLE = 6;
    /** Type code for unsigned char. */
    public static final short DT_UCHAR = 7;
    /** Type code for boolean. */
    public static final short DT_BOOL = 8;
    /** Type code for struct (user-defined). */
    public static final short DT_STRUCT = 15;

    /** Size of basic types in bytes. */
    public static final int[] TYPE_SIZES = {
        0,    // DT_VOID
        1,    // DT_CHAR
        2,    // DT_SHORT
        4,    // DT_INT
        8,    // DT_LONG
        4,    // DT_FLOAT
        8,    // DT_DOUBLE
        1,    // DT_UCHAR
        1,    // DT_BOOL
        0, 0, 0, 0, 0, 0,  // Reserved
        0,    // DT_STRUCT (variable)
    };

    /** Structure type definition. */
    public static class StructType {
        public String name;
        public int dataSize;
        public short structIndex;  // Index into this class's type list

        public StructType() {}

        public StructType(String name, int dataSize) {
            this.name = name;
            this.dataSize = dataSize;
        }
    }

    /** Member field definition. */
    public static class MemberType {
        public String name;
        public short type;       // Index into type array
        public short arrayCount; // Number of elements (0 if not array)
        public int offset;       // Offset in bytes from struct start

        public MemberType() {}

        public MemberType(String name, short type, short arrayCount, int offset) {
            this.name = name;
            this.type = type;
            this.arrayCount = arrayCount;
            this.offset = offset;
        }
    }

    /** Array type definition. */
    public static class ArrayType {
        public short type;       // Element type index
        public int arrayLen;     // Number of elements

        public ArrayType() {}

        public ArrayType(short type, int arrayLen) {
            this.type = type;
            this.arrayLen = arrayLen;
        }
    }

    // DNA data structures
    protected List<StructType> structTypes = new ArrayList<>();
    protected List<String> typeNames = new ArrayList<>();
    protected List<MemberType> memberTypes = new ArrayList<>();
    protected List<String> memberNames = new ArrayList<>();
    protected List<ArrayType> arrayTypes = new ArrayList<>();
    protected List<String> arrayNames = new ArrayList<>();

    // Lookup maps for fast access
    protected Map<String, Integer> nameToStructIndex = new HashMap<>();
    protected Map<String, Integer> nameToTypeIndex = new HashMap<>();
    protected Map<String, Integer> nameToMemberIndex = new HashMap<>();

    // Chunks indexed by structure type
    protected Map<Short, btChunk> chunksByStructType = new HashMap<>();

    // Header positions for writing
    protected int dnaDataPtrPos;
    protected int dnaLengthPos;
    protected int dnaStartPos;

    /** Position tracking for DNA data. */
    protected int currentPos;

    /**
     * Construct a new DNA structure with pre-defined types.
     */
    public btDNA() {
        initBasicTypes();
    }

    /**
     * Initialize the basic built-in types.
     */
    protected void initBasicTypes() {
        // Register basic types (these are always present)
        registerType("void", DT_VOID);
        registerType("char", DT_CHAR);
        registerType("short", DT_SHORT);
        registerType("int", DT_INT);
        registerType("long", DT_LONG);
        registerType("float", DT_FLOAT);
        registerType("double", DT_DOUBLE);
        registerType("unsigned char", DT_UCHAR);
        registerType("bool", DT_BOOL);
    }

    /**
     * Register a primitive type by name.
     *
     * @param name the type name
     * @param typeCode the type code (DT_* constant)
     */
    public void registerType(String name, short typeCode) {
        if (typeCode >= typeNames.size()) {
            // Extend type list for basic types
            while (typeNames.size() <= typeCode) {
                typeNames.add(null);
            }
        }
        typeNames.set(typeCode, name);
        nameToTypeIndex.put(name, (int) typeCode);
    }

    /**
     * Register a struct type.
     *
     * @param name the struct name
     * @param dataSize the size in bytes
     * @return the struct type index
     */
    public short registerStruct(String name, int dataSize) {
        Integer idx = nameToStructIndex.get(name);
        if (idx != null) {
            return idx.shortValue();
        }
        
        StructType st = new StructType(name, dataSize);
        st.structIndex = (short) structTypes.size();
        structTypes.add(st);
        
        // Also register as a type
        short typeIndex = (short) typeNames.size();
        typeNames.add(name);
        nameToTypeIndex.put(name, (int) typeIndex);
        nameToStructIndex.put(name, (int) st.structIndex);

        return st.structIndex;
    }

    /**
     * Register a member field.
     *
     * @param structIndex the parent struct index
     * @param name the member name
     * @param typeName the member type name
     * @param arrayCount array element count (0 if not array)
     * @param offset byte offset in struct
     * @return the member type index
     */
    public short registerMember(short structIndex, String name, String typeName,
                                short arrayCount, int offset) {
        Integer typeIndex = nameToTypeIndex.get(typeName);
        short typeIndexShort = (typeIndex != null) ? typeIndex.shortValue() : DT_VOID;

        MemberType mt = new MemberType(name, typeIndexShort, arrayCount, offset);
        short memberIndex = (short) memberTypes.size();
        memberTypes.add(mt);
        memberNames.add(name);

        // Also register as an array type if needed
        if (arrayCount > 0) {
            ArrayType at = new ArrayType(typeIndexShort, arrayCount);
            arrayTypes.add(at);
            arrayNames.add(name);
        }

        return memberIndex;
    }

    /**
     * Resolve a chunk to its structure type.
     *
     * @param chunk the chunk to resolve
     */
    public void resolveChunk(btChunk chunk) {
        chunksByStructType.put(chunk.m_structType, chunk);
    }

    /**
     * Get the struct type for an index.
     *
     * @param index the struct index
     * @return the struct type, or null if not found
     */
    public StructType getStructType(short index) {
        if (index >= 0 && index < structTypes.size()) {
            return structTypes.get(index);
        }
        return null;
    }

    /**
     * Get the struct type by name.
     *
     * @param name the struct name
     * @return the struct type, or null if not found
     */
    public StructType getStructType(String name) {
        Integer index = nameToStructIndex.get(name);
        if (index != null) {
            return getStructType(index.shortValue());
        }
        return null;
    }

    /**
     * Get the member type for an index.
     *
     * @param index the member index
     * @return the member type, or null if not found
     */
    public MemberType getMemberType(int index) {
        if (index >= 0 && index < memberTypes.size()) {
            return memberTypes.get(index);
        }
        return null;
    }

    /**
     * Get the type name for a type index.
     *
     * @param index the type index
     * @return the type name, or "unknown" if not found
     */
    public String getTypeName(short index) {
        if (index >= 0 && index < typeNames.size()) {
            String name = typeNames.get(index);
            return name != null ? name : "unknown";
        }
        return "unknown";
    }

    /**
     * Get the basic type size.
     *
     * @param typeIndex the type index
     * @return the size in bytes, or 0 for unknown
     */
    public int getTypeSize(short typeIndex) {
        if (typeIndex < TYPE_SIZES.length) {
            return TYPE_SIZES[typeIndex];
        }
        return 0;
    }

    /**
     * Find a struct by name.
     *
     * @param name the struct name
     * @return the struct index, or -1 if not found
     */
    public short findStruct(String name) {
        Integer index = nameToStructIndex.get(name);
        return index != null ? index.shortValue() : -1;
    }

    /**
     * Set the header positions for later update.
     *
     * @param dnaPtrPos position of DNA pointer in header
     * @param lengthPos position of total length in header
     */
    public void setHeaderPositions(int dnaPtrPos, int lengthPos) {
        this.dnaDataPtrPos = dnaPtrPos;
        this.dnaLengthPos = lengthPos;
    }

    /**
     * Write the DNA to a serializer.
     *
     * @param serializer the serializer to write to
     * @throws IOException if an I/O error occurs
     */
    public void write(btSerializer serializer) throws IOException {
        dnaStartPos = serializer.getCurrentBufferSize();

        // Write chunk header
        btChunk chunk = new btChunk();
        chunk.m_chunkCode = BT_SERIALIZER_DNA;
        chunk.m_structType = -1;

        // Calculate DNA data size
        int dataSize = calculateDNASize();
        serializer.writeInt(BT_SERIALIZER_DNA);
        serializer.writeInt(dataSize);
        serializer.writeInt16((short) 0);  // Struct type placeholder

        currentPos = serializer.getCurrentBufferSize();

        // Write DNA content
        writeDNAInternal(serializer);

        // Pad to alignment
        int padding = btDefaultSerializer.getAlignmentPadding(
            serializer.getCurrentBufferSize(), 16);
        for (int i = 0; i < padding; i++) {
            serializer.writeChar((byte) 0);
        }
    }

    /**
     * Calculate the total size of DNA data.
     */
    protected int calculateDNASize() {
        // Simplified: actual implementation would calculate
        // from all the registered types
        return 256;  // Placeholder
    }

    /**
     * Write the internal DNA structures.
     */
    protected void writeDNAInternal(btSerializer serializer) throws IOException {
        short numStructs = (short) structTypes.size();
        short numTypes = (short) typeNames.size();
        short numMembers = (short) memberTypes.size();
        short numArrays = (short) arrayTypes.size();

        serializer.writeInt16(numStructs);
        serializer.writeInt16(numTypes);
        serializer.writeInt16(numMembers);
        serializer.writeInt16(numArrays);

        // Write struct sizes
        for (StructType st : structTypes) {
            serializer.writeInt(st.dataSize);
        }

        // Write type name table (as strings)
        for (String name : typeNames) {
            if (name != null) {
                serializer.writeString(name);
            } else {
                serializer.writeString("");
            }
        }

        // Write member definitions
        for (MemberType mt : memberTypes) {
            serializer.writeInt16(mt.type);
            serializer.writeInt16(mt.arrayCount);
            serializer.writeInt(mt.offset);
        }

        // Write member name table
        for (String name : memberNames) {
            serializer.writeString(name);
        }

        // Write array definitions
        for (ArrayType at : arrayTypes) {
            serializer.writeInt16(at.type);
            serializer.writeInt(at.arrayLen);
        }

        // Write array name table
        for (String name : arrayNames) {
            serializer.writeString(name);
        }
    }

    /**
     * Read DNA from a buffer.
     *
     * @param buffer the input buffer
     * @param length the number of bytes to read
     */
    public void read(ByteBuffer buffer, int length) {
        currentPos = 0;

        short numStructs = buffer.getShort();
        short numTypes = buffer.getShort();
        short numMembers = buffer.getShort();
        short numArrays = buffer.getShort();

        // Read struct sizes
        for (int i = 0; i < numStructs; i++) {
            int dataSize = buffer.getInt();
            // Store for later
        }

        // Read type names
        for (int i = 0; i < numTypes; i++) {
            String name = readString(buffer);
            if (!name.isEmpty()) {
                typeNames.add(name);
                nameToTypeIndex.put(name, i);
            }
        }

        // Read member definitions
        for (int i = 0; i < numMembers; i++) {
            short type = buffer.getShort();
            short arrayCount = buffer.getShort();
            int offset = buffer.getInt();
            memberTypes.add(new MemberType("", type, arrayCount, offset));
        }

        // Read member names
        for (int i = 0; i < numMembers; i++) {
            String name = readString(buffer);
            if (i < memberTypes.size()) {
                memberTypes.get(i).name = name;
                memberNames.add(name);
            }
        }

        // Read array definitions
        for (int i = 0; i < numArrays; i++) {
            short type = buffer.getShort();
            int arrayLen = buffer.getInt();
            arrayTypes.add(new ArrayType(type, arrayLen));
        }

        // Read array names
        for (int i = 0; i < numArrays; i++) {
            String name = readString(buffer);
            arrayNames.add(name);
        }
    }

    /**
     * Read a null-terminated string from buffer.
     */
    protected String readString(ByteBuffer buffer) {
        StringBuilder sb = new StringBuilder();
        byte b;
        while (buffer.hasRemaining() && (b = buffer.get()) != 0) {
            sb.append((char) b);
        }
        return sb.toString();
    }

    /**
     * Get the number of struct types.
     */
    public int getNumStructs() {
        return structTypes.size();
    }

    /**
     * Get the number of type definitions.
     */
    public int getNumTypes() {
        return typeNames.size();
    }

    /**
     * Get the number of member definitions.
     */
    public int getNumMembers() {
        return memberTypes.size();
    }

    /**
     * Get the number of array types.
     */
    public int getNumArrays() {
        return arrayTypes.size();
    }

    /**
     * Get the list of struct types.
     */
    public List<StructType> getStructTypes() {
        return structTypes;
    }

    /**
     * Get the list of type names.
     */
    public List<String> getTypeNames() {
        return typeNames;
    }

    /**
     * Get the list of member types.
     */
    public List<MemberType> getMemberTypes() {
        return memberTypes;
    }

    /**
     * Get the list of member names.
     */
    public List<String> getMemberNames() {
        return memberNames;
    }

    /**
     * Debug: print DNA structure information.
     */
    public void debugPrint() {
        System.out.println("DNA Structure:");
        System.out.println("  Structs: " + structTypes.size());
        System.out.println("  Types: " + typeNames.size());
        System.out.println("  Members: " + memberTypes.size());
        System.out.println("  Arrays: " + arrayTypes.size());

        System.out.println("\nStruct Types:");
        for (StructType st : structTypes) {
            System.out.println("  [" + st.structIndex + "] " + st.name +
                             " (size=" + st.dataSize + ")");
        }

        System.out.println("\nMember Types:");
        for (int i = 0; i < memberTypes.size(); i++) {
            MemberType mt = memberTypes.get(i);
            String memberName = i < memberNames.size() ? memberNames.get(i) : "?";
            String typeName = getTypeName(mt.type);
            System.out.println("  [" + i + "] " + memberName + " : " +
                             typeName + " (offset=" + mt.offset +
                             ", array=" + mt.arrayCount + ")");
        }
    }
}
