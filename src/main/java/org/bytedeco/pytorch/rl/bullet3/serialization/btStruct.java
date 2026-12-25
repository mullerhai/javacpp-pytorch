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

import java.util.HashMap;
import java.util.Map;

/**
 * Structure definitions for Bullet serialization.
 *
 * <p>This class manages the registry of structure types used in Bullet's
 * binary format. It provides a mapping between human-readable structure names
 * and their binary representations.</p>
 *
 * <p>Structure definitions include:</p>
 * <ul>
 *   <li>Field names and types</li>
 *   <li>Field offsets within the structure</li>
 *   <li>Array dimension information</li>
 *   <li>Size calculations</li>
 * </ul>
 *
 * <p>Common structures serialized by Bullet:</p>
 * <ul>
 *   <li>{@code btVector3} - 3D vector (x, y, z)</li>
 *   <li>{@code btTransform} - Rigid body transform</li>
 *   <li>{@code btCollisionShape} - Collision geometry</li>
 *   <li>{@code btRigidBodyData} - Rigid body state</li>
 *   <li>{@code btTypedConstraintData} - Joint constraints</li>
 * </ul>
 *
 * @see btDNA
 * @see btSerializer
 */
public class btStruct {

    /**
     * Field definition within a structure.
     */
    public static class Field {
        public String name;
        public String typeName;
        public short typeCode;
        public int offset;
        public int arraySize;
        public boolean isPointer;
        public boolean isVirtual;

        public Field() {}

        public Field(String name, String typeName, short typeCode,
                     int offset, int arraySize) {
            this.name = name;
            this.typeName = typeName;
            this.typeCode = typeCode;
            this.offset = offset;
            this.arraySize = arraySize;
            this.isPointer = false;
            this.isVirtual = false;
        }

        public Field(String name, String typeName, short typeCode,
                     int offset, int arraySize, boolean isPointer) {
            this(name, typeName, typeCode, offset, arraySize);
            this.isPointer = isPointer;
        }

        /**
         * Get the total size of this field in bytes.
         */
        public int getSize(btDNA dna) {
            int baseSize = dna.getTypeSize(typeCode);
            if (baseSize == 0) {
                // Struct type - look up size
                btDNA.StructType st = dna.getStructType(typeName);
                if (st != null) {
                    baseSize = st.dataSize;
                } else {
                    baseSize = 8;  // Default pointer size
                }
            }
            return baseSize * Math.max(1, arraySize);
        }

        @Override
        public String toString() {
            String arrayStr = arraySize > 0 ? "[" + arraySize + "]" : "";
            String ptrStr = isPointer ? "*" : "";
            return typeName + ptrStr + arrayStr + " " + name + " @ " + offset;
        }
    }

    /**
     * Structure definition.
     */
    public static class Definition {
        public String name;
        public int size;
        public int version;
        public int id;
        public Map<String, Field> fields;
        public int fieldCount;

        public Definition() {
            this.fields = new HashMap<>();
        }

        public Definition(String name, int size) {
            this.name = name;
            this.size = size;
            this.version = 0;
            this.id = 0;
            this.fields = new HashMap<>();
        }

        /**
         * Add a field to this structure.
         */
        public void addField(String name, String typeName, short typeCode,
                           int offset, int arraySize) {
            Field field = new Field(name, typeName, typeCode, offset, arraySize);
            fields.put(name, field);
        }

        /**
         * Get a field by name.
         */
        public Field getField(String name) {
            return fields.get(name);
        }

        /**
         * Get the total field count.
         */
        public int getFieldCount() {
            return fields.size();
        }

        @Override
        public String toString() {
            StringBuilder sb = new StringBuilder();
            sb.append("struct ").append(name).append(" {\n");
            for (Field f : fields.values()) {
                sb.append("  ").append(f.toString()).append("\n");
            }
            sb.append("} (size=").append(size).append(")");
            return sb.toString();
        }
    }

    // Registry of structure definitions
    private Map<String, Definition> structsByName;
    private Map<Integer, Definition> structsById;
    private int nextStructId;

    /**
     * Construct a new structure registry.
     */
    public btStruct() {
        structsByName = new HashMap<>();
        structsById = new HashMap<>();
        nextStructId = 0;
    }

    /**
     * Register a new structure definition.
     *
     * @param name the structure name
     * @param size the structure size in bytes
     * @return the created definition
     */
    public Definition registerStruct(String name, int size) {
        if (structsByName.containsKey(name)) {
            return structsByName.get(name);
        }

        Definition def = new Definition(name, size);
        def.id = nextStructId++;
        structsByName.put(name, def);
        structsById.put(def.id, def);
        return def;
    }

    /**
     * Get a structure definition by name.
     */
    public Definition getStruct(String name) {
        return structsByName.get(name);
    }

    /**
     * Get a structure definition by ID.
     */
    public Definition getStruct(int id) {
        return structsById.get(id);
    }

    /**
     * Get the structure ID for a name.
     */
    public int getStructId(String name) {
        Definition def = structsByName.get(name);
        return def != null ? def.id : -1;
    }

    /**
     * Check if a structure is registered.
     */
    public boolean hasStruct(String name) {
        return structsByName.containsKey(name);
    }

    /**
     * Get all registered structure names.
     */
    public String[] getStructNames() {
        return structsByName.keySet().toArray(new String[0]);
    }

    /**
     * Get the number of registered structures.
     */
    public int getStructCount() {
        return structsByName.size();
    }

    /**
     * Register common Bullet structures.
     */
    public void registerCommonStructs() {
        // btVector3 - 4 floats (x, y, z, w)
        Definition vec3 = registerStruct("btVector3", 16);
        vec3.addField("m_floats", "float", btDNA.DT_FLOAT, 0, 4);

        // btQuaternion - 4 floats (x, y, z, w)
        Definition quat = registerStruct("btQuaternion", 16);
        quat.addField("m_floats", "float", btDNA.DT_FLOAT, 0, 4);

        // btMatrix3x3 - 9 floats (column-major 3x3)
        Definition mat3 = registerStruct("btMatrix3x3", 36);
        mat3.addField("m_el", "btVector3", btDNA.DT_STRUCT, 0, 3);

        // btTransform - basis (3x3) + origin (vector3)
        Definition transform = registerStruct("btTransform", 48);
        transform.addField("m_basis", "btMatrix3x3", btDNA.DT_STRUCT, 0, 1);
        transform.addField("m_origin", "btVector3", btDNA.DT_STRUCT, 36, 1);

        // btRigidBodyConstructionInfo
        Definition rbci = registerStruct("btRigidBodyConstructionInfo", 64);
        rbci.addField("m_mass", "float", btDNA.DT_FLOAT, 0, 1);
        rbci.addField("m_linearDamping", "float", btDNA.DT_FLOAT, 4, 1);
        rbci.addField("m_angularDamping", "float", btDNA.DT_FLOAT, 8, 1);

        // btCollisionShapeData
        Definition shape = registerStruct("btCollisionShapeData", 32);
        shape.addField("m_shapeType", "char", btDNA.DT_CHAR, 0, 1);
        shape.addField("m_name", "char", btDNA.DT_CHAR, 1, 1);

        // btRigidBodyData
        Definition body = registerStruct("btRigidBodyData", 128);
        body.addField("m_linearVelocity", "btVector3", btDNA.DT_STRUCT, 0, 1);
        body.addField("m_angularVelocity", "btVector3", btDNA.DT_STRUCT, 16, 1);
        body.addField("m_quaternion", "btQuaternion", btDNA.DT_STRUCT, 32, 1);
        body.addField("m_position", "btVector3", btDNA.DT_STRUCT, 48, 1);

        // btTypedConstraintData
        Definition constraint = registerStruct("btTypedConstraintData", 32);
        constraint.addField("m_type", "int", btDNA.DT_INT, 0, 1);
        constraint.addField("m_rbA", "int", btDNA.DT_INT, 4, 1);
        constraint.addField("m_rbB", "int", btDNA.DT_INT, 8, 1);
    }

    /**
     * Calculate the total size of a structure from its fields.
     */
    public int calculateStructSize(Definition def, btDNA dna) {
        int maxOffset = 0;
        for (Field f : def.fields.values()) {
            int fieldEnd = f.offset + f.getSize(dna);
            if (fieldEnd > maxOffset) {
                maxOffset = fieldEnd;
            }
        }
        return maxOffset;
    }

    /**
     * Validate a structure's field layout.
     */
    public void validateStruct(Definition def, btDNA dna) {
        for (Field f : def.fields.values()) {
            if (f.offset < 0) {
                System.err.println("Warning: Negative offset in " +
                                  def.name + "." + f.name);
            }
            if (f.offset + f.getSize(dna) > def.size) {
                System.err.println("Warning: Field extends beyond " +
                                  def.name + " size: " + def.name + "." + f.name);
            }
        }
    }

    /**
     * Debug: print all registered structures.
     */
    public void debugPrint() {
        System.out.println("Registered Structures (" + structsByName.size() + "):");
        for (Definition def : structsByName.values()) {
            System.out.println("  [" + def.id + "] " + def.name +
                             " (size=" + def.size + ", fields=" +
                             def.getFieldCount() + ")");
        }
    }
}
