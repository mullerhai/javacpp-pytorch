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
 * Arguments for Bullet physics world serialization.
 *
 * <p>This class encapsulates the parameters used when serializing and
 * deserializing a Bullet physics world. It controls what data is included
 * in the serialization and how it is processed.</p>
 *
 * <p>World arguments control:</p>
 * <ul>
 *   <li>Serialization mode (save/load/full world)</li>
 *   <li>Which object types to include</li>
 *   <li>Serialization flags (shapes, constraints, vehicles, etc.)</li>
 *   <li>Collision detection settings</li>
 *   <li>Simulation parameters</li>
 * </ul>
 *
 * <p>Example usage:</p>
 * <pre>{@code
 * BulletWorldArgs args = new BulletWorldArgs();
 * args.setSerializeRigidBodies(true);
 * args.setSerializeShapes(true);
 * args.setSerializeConstraints(true);
 * args.setSerializeContactManifolds(false);
 *
 * btDefaultSerializer serializer = new btDefaultSerializer();
 * serializeWorld(world, serializer, args);
 * }</pre>
 *
 * @see btSerializer
 * @see btBulletFile
 */
public class BulletWorldArgs {

    /** Serialization modes. */
    public enum SerializationMode {
        /** Save/load simulation state. */
        SAVE_WORLD,
        /** Full world serialization including static geometry. */
        FULL_WORLD,
        /** Quick save without contact data. */
        QUICK_WORLD
    }

    /** Internal flags for serialization options. */
    public static final int BT_SERIALIZER_NO_VIRTUAL_functions = 1;
    public static final int BT_SERIALIZER_NO_TEMP_ARRAYS = 2;
    public static final int BT_SERIALIZER_NO_USER_INFO = 4;
    public static final int BT_SERIALIZER_USE_WRITEBUFFER = 8;
    public static final int BT_SERIALIZER_PRE_SIMULATION = 16;
    public static final int BT_SERIALIZER_POST_SIMULATION = 32;
    public static final int BT_SERIALIZER_SKIP_RIGIDBODY_LINES = 64;
    public static final int BT_SERIALIZER_SKIP_COLLISION_SHAPE_LINES = 128;
    public static final int BT_SERIALIZER_SERIALIZE_IMPLICIT_WIDTH = 256;

    // Serialization flags
    protected int m_flags;

    // Object type flags
    protected boolean m_serializeRigidBodies = true;
    protected boolean m_serializeShapes = true;
    protected boolean m_serializeConstraints = true;
    protected boolean m_serializeVehicles = true;
    protected boolean m_serializeLights = true;
    protected boolean m_serializeContactManifolds = true;
    protected boolean m_serializeActions = true;
    protected boolean m_serializeCollisionObjects = true;

    // World parameters
    protected double m_gravityX = 0.0;
    protected double m_gravityY = -9.81;
    protected double m_gravityZ = 0.0;

    // Simulation parameters
    protected double m_fixedTimeStep = 1.0 / 60.0;
    protected int m_maxSubSteps = 10;
    protected double m_worldScalingFactor = 1.0;

    // Serialization mode
    protected SerializationMode m_mode = SerializationMode.SAVE_WORLD;

    // File information
    protected String m_fileName = "";
    protected int m_upAxis = 1;  // Y-axis up (1 = Y, 2 = Z)

    // Performance tracking
    protected boolean m_enableProfiling = false;
    protected long m_startTime = 0;

    /**
     * Construct default world arguments.
     */
    public BulletWorldArgs() {
        m_flags = 0;
    }

    /**
     * Construct with specific flags.
     *
     * @param flags serialization flags
     */
    public BulletWorldArgs(int flags) {
        this.m_flags = flags;
    }

    // ---- Flag accessors ----

    /**
     * Check if a flag is set.
     */
    public boolean hasFlag(int flag) {
        return (m_flags & flag) != 0;
    }

    /**
     * Set a flag.
     */
    public void setFlag(int flag) {
        m_flags |= flag;
    }

    /**
     * Clear a flag.
     */
    public void clearFlag(int flag) {
        m_flags &= ~flag;
    }

    /**
     * Get all flags.
     */
    public int getFlags() {
        return m_flags;
    }

    /**
     * Set all flags.
     */
    public void setFlags(int flags) {
        this.m_flags = flags;
    }

    // ---- Object type accessors ----

    /**
     * Check if rigid bodies should be serialized.
     */
    public boolean getSerializeRigidBodies() {
        return m_serializeRigidBodies;
    }

    /**
     * Set whether to serialize rigid bodies.
     */
    public void setSerializeRigidBodies(boolean value) {
        this.m_serializeRigidBodies = value;
    }

    /**
     * Check if collision shapes should be serialized.
     */
    public boolean getSerializeShapes() {
        return m_serializeShapes;
    }

    /**
     * Set whether to serialize collision shapes.
     */
    public void setSerializeShapes(boolean value) {
        this.m_serializeShapes = value;
    }

    /**
     * Check if constraints should be serialized.
     */
    public boolean getSerializeConstraints() {
        return m_serializeConstraints;
    }

    /**
     * Set whether to serialize constraints.
     */
    public void setSerializeConstraints(boolean value) {
        this.m_serializeConstraints = value;
    }

    /**
     * Check if vehicles should be serialized.
     */
    public boolean getSerializeVehicles() {
        return m_serializeVehicles;
    }

    /**
     * Set whether to serialize vehicles.
     */
    public void setSerializeVehicles(boolean value) {
        this.m_serializeVehicles = value;
    }

    /**
     * Check if contact manifolds should be serialized.
     */
    public boolean getSerializeContactManifolds() {
        return m_serializeContactManifolds;
    }

    /**
     * Set whether to serialize contact manifolds.
     */
    public void setSerializeContactManifolds(boolean value) {
        this.m_serializeContactManifolds = value;
    }

    /**
     * Check if actions should be serialized.
     */
    public boolean getSerializeActions() {
        return m_serializeActions;
    }

    /**
     * Set whether to serialize actions.
     */
    public void setSerializeActions(boolean value) {
        this.m_serializeActions = value;
    }

    /**
     * Check if all collision objects should be serialized.
     */
    public boolean getSerializeCollisionObjects() {
        return m_serializeCollisionObjects;
    }

    /**
     * Set whether to serialize all collision objects.
     */
    public void setSerializeCollisionObjects(boolean value) {
        this.m_serializeCollisionObjects = value;
    }

    // ---- World parameter accessors ----

    /**
     * Get the gravity vector components.
     *
     * @param out array to store (x, y, z)
     */
    public void getGravity(double[] out) {
        out[0] = m_gravityX;
        out[1] = m_gravityY;
        out[2] = m_gravityZ;
    }

    /**
     * Set the gravity vector.
     */
    public void setGravity(double x, double y, double z) {
        this.m_gravityX = x;
        this.m_gravityY = y;
        this.m_gravityZ = z;
    }

    /**
     * Get the fixed time step.
     */
    public double getFixedTimeStep() {
        return m_fixedTimeStep;
    }

    /**
     * Set the fixed time step.
     */
    public void setFixedTimeStep(double dt) {
        this.m_fixedTimeStep = dt;
    }

    /**
     * Get the maximum number of sub-steps.
     */
    public int getMaxSubSteps() {
        return m_maxSubSteps;
    }

    /**
     * Set the maximum number of sub-steps.
     */
    public void setMaxSubSteps(int maxSteps) {
        this.m_maxSubSteps = maxSteps;
    }

    /**
     * Get the world scaling factor.
     */
    public double getWorldScalingFactor() {
        return m_worldScalingFactor;
    }

    /**
     * Set the world scaling factor.
     */
    public void setWorldScalingFactor(double scale) {
        this.m_worldScalingFactor = scale;
    }

    // ---- Mode accessors ----

    /**
     * Get the serialization mode.
     */
    public SerializationMode getMode() {
        return m_mode;
    }

    /**
     * Set the serialization mode.
     */
    public void setMode(SerializationMode mode) {
        this.m_mode = mode;
    }

    /**
     * Configure for quick serialization (no contact data).
     */
    public void setQuickSerialization() {
        m_mode = SerializationMode.QUICK_WORLD;
        m_serializeContactManifolds = false;
        m_serializeActions = false;
    }

    /**
     * Configure for full world serialization.
     */
    public void setFullSerialization() {
        m_mode = SerializationMode.FULL_WORLD;
        m_serializeRigidBodies = true;
        m_serializeShapes = true;
        m_serializeConstraints = true;
        m_serializeVehicles = true;
        m_serializeLights = true;
        m_serializeContactManifolds = true;
        m_serializeActions = true;
        m_serializeCollisionObjects = true;
    }

    // ---- File information ----

    /**
     * Get the file name.
     */
    public String getFileName() {
        return m_fileName;
    }

    /**
     * Set the file name.
     */
    public void setFileName(String name) {
        this.m_fileName = name;
    }

    /**
     * Get the up axis (1 = Y, 2 = Z).
     */
    public int getUpAxis() {
        return m_upAxis;
    }

    /**
     * Set the up axis (1 = Y, 2 = Z).
     */
    public void setUpAxis(int axis) {
        this.m_upAxis = axis;
    }

    // ---- Profiling ----

    /**
     * Check if profiling is enabled.
     */
    public boolean isProfilingEnabled() {
        return m_enableProfiling;
    }

    /**
     * Enable or disable profiling.
     */
    public void setProfilingEnabled(boolean enabled) {
        this.m_enableProfiling = enabled;
    }

    /**
     * Start timing.
     */
    public void startTimer() {
        if (m_enableProfiling) {
            m_startTime = System.nanoTime();
        }
    }

    /**
     * Get elapsed time in milliseconds.
     */
    public double getElapsedMs() {
        if (m_enableProfiling && m_startTime != 0) {
            return (System.nanoTime() - m_startTime) / 1_000_000.0;
        }
        return 0.0;
    }

    // ---- Convenience factory methods ----

    /**
     * Create arguments for quick save.
     */
    public static BulletWorldArgs createQuickSave() {
        BulletWorldArgs args = new BulletWorldArgs();
        args.setQuickSerialization();
        return args;
    }

    /**
     * Create arguments for full save.
     */
    public static BulletWorldArgs createFullSave() {
        BulletWorldArgs args = new BulletWorldArgs();
        args.setFullSerialization();
        return args;
    }

    /**
     * Create arguments for state-only save.
     */
    public static BulletWorldArgs createStateSave() {
        BulletWorldArgs args = new BulletWorldArgs();
        args.m_mode = SerializationMode.SAVE_WORLD;
        args.m_serializeRigidBodies = true;
        args.m_serializeShapes = false;
        args.m_serializeConstraints = false;
        args.m_serializeContactManifolds = false;
        return args;
    }

    @Override
    public String toString() {
        return "BulletWorldArgs[" +
               "mode=" + m_mode +
               ", flags=0x" + Integer.toHexString(m_flags) +
               ", gravity=(" + m_gravityX + ", " + m_gravityY + ", " + m_gravityZ + ")" +
               ", dt=" + m_fixedTimeStep +
               "]";
    }
}
