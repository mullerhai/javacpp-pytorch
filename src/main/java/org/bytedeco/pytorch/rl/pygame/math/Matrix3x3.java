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
 */
package org.bytedeco.pytorch.rl.pygame.math;

import java.io.Serializable;

/**
 * 3x3 Matrix class for pygame.math.
 * 
 * Provides a 3x3 matrix for 2D transformations and rotations.
 * Based on pygame's math module implementation.
 */
public class Matrix3x3 implements Serializable {
    private static final long serialVersionUID = 1L;
    
    // Matrix elements stored row-major
    // | m00 m01 m02 |
    // | m10 m11 m12 |
    // | m20 m21 m22 |
    
    public double m00, m01, m02;
    public double m10, m11, m12;
    public double m20, m21, m22;
    
    public static final Matrix3x3 IDENTITY = new Matrix3x3(
        1, 0, 0,
        0, 1, 0,
        0, 0, 1
    );
    
    public Matrix3x3() {
        setIdentity();
    }
    
    public Matrix3x3(double m00, double m01, double m02,
                     double m10, double m11, double m12,
                     double m20, double m21, double m22) {
        this.m00 = m00; this.m01 = m01; this.m02 = m02;
        this.m10 = m10; this.m11 = m11; this.m12 = m12;
        this.m20 = m20; this.m21 = m21; this.m22 = m22;
    }
    
    public Matrix3x3(Matrix3x3 other) {
        this.m00 = other.m00; this.m01 = other.m01; this.m02 = other.m02;
        this.m10 = other.m10; this.m11 = other.m11; this.m12 = other.m12;
        this.m20 = other.m20; this.m21 = other.m21; this.m22 = other.m22;
    }
    
    public double[] toArray() {
        return new double[]{m00, m01, m02, m10, m11, m12, m20, m21, m22};
    }
    
    public void setIdentity() {
        m00 = 1; m01 = 0; m02 = 0;
        m10 = 0; m11 = 1; m12 = 0;
        m20 = 0; m21 = 0; m22 = 1;
    }
    
    public Matrix3x3 identity() {
        setIdentity();
        return this;
    }
    
    public void set(Matrix3x3 other) {
        m00 = other.m00; m01 = other.m01; m02 = other.m02;
        m10 = other.m10; m11 = other.m11; m12 = other.m12;
        m20 = other.m20; m21 = other.m21; m22 = other.m22;
    }
    
    // ==================== Matrix Operations ====================
    
    public Matrix3x3 add(Matrix3x3 other) {
        return new Matrix3x3(
            m00 + other.m00, m01 + other.m01, m02 + other.m02,
            m10 + other.m10, m11 + other.m11, m12 + other.m12,
            m20 + other.m20, m21 + other.m21, m22 + other.m22
        );
    }
    
    public Matrix3x3 sub(Matrix3x3 other) {
        return new Matrix3x3(
            m00 - other.m00, m01 - other.m01, m02 - other.m02,
            m10 - other.m10, m11 - other.m11, m12 - other.m12,
            m20 - other.m20, m21 - other.m21, m22 - other.m22
        );
    }
    
    public Matrix3x3 mul(double scalar) {
        return new Matrix3x3(
            m00 * scalar, m01 * scalar, m02 * scalar,
            m10 * scalar, m11 * scalar, m12 * scalar,
            m20 * scalar, m21 * scalar, m22 * scalar
        );
    }
    
    public Matrix3x3 mul(Matrix3x3 other) {
        return new Matrix3x3(
            m00 * other.m00 + m01 * other.m10 + m02 * other.m20,
            m00 * other.m01 + m01 * other.m11 + m02 * other.m21,
            m00 * other.m02 + m01 * other.m12 + m02 * other.m22,
            
            m10 * other.m00 + m11 * other.m10 + m12 * other.m20,
            m10 * other.m01 + m11 * other.m11 + m12 * other.m21,
            m10 * other.m02 + m11 * other.m12 + m12 * other.m22,
            
            m20 * other.m00 + m21 * other.m10 + m22 * other.m20,
            m20 * other.m01 + m21 * other.m11 + m22 * other.m21,
            m20 * other.m02 + m21 * other.m12 + m22 * other.m22
        );
    }
    
    public Vector3 mul(Vector3 v) {
        return new Vector3(
            m00 * v.x + m01 * v.y + m02 * v.z,
            m10 * v.x + m11 * v.y + m12 * v.z,
            m20 * v.x + m21 * v.y + m22 * v.z
        );
    }
    
    public double determinant() {
        return m00 * (m11 * m22 - m12 * m21)
             - m01 * (m10 * m22 - m12 * m20)
             + m02 * (m10 * m21 - m11 * m20);
    }
    
    public Matrix3x3 transpose() {
        return new Matrix3x3(
            m00, m10, m20,
            m01, m11, m21,
            m02, m12, m22
        );
    }
    
    public Matrix3x3 invert() {
        double det = determinant();
        if (Math.abs(det) < 1e-10) {
            throw new ArithmeticException("Matrix is singular and cannot be inverted");
        }
        
        double invDet = 1.0 / det;
        return new Matrix3x3(
            (m11 * m22 - m12 * m21) * invDet,
            (m02 * m21 - m01 * m22) * invDet,
            (m01 * m12 - m02 * m11) * invDet,
            
            (m12 * m20 - m10 * m22) * invDet,
            (m00 * m22 - m02 * m20) * invDet,
            (m02 * m10 - m00 * m12) * invDet,
            
            (m10 * m21 - m11 * m20) * invDet,
            (m01 * m20 - m00 * m21) * invDet,
            (m00 * m11 - m01 * m10) * invDet
        );
    }
    
    public Matrix3x3 invert_ip() {
        Matrix3x3 inv = invert();
        set(inv);
        return this;
    }
    
    // ==================== 2D Transformation ====================
    
    /**
     * Create a 2D translation matrix.
     */
    public static Matrix3x3 translation(Vector2 offset) {
        return new Matrix3x3(
            1, 0, offset.x,
            0, 1, offset.y,
            0, 0, 1
        );
    }
    
    /**
     * Create a 2D scaling matrix.
     */
    public static Matrix3x3 scaling(Vector2 scale) {
        return new Matrix3x3(
            scale.x, 0, 0,
            0, scale.y, 0,
            0, 0, 1
        );
    }
    
    /**
     * Create a 2D scaling matrix (uniform).
     */
    public static Matrix3x3 scaling(double scale) {
        return new Matrix3x3(
            scale, 0, 0,
            0, scale, 0,
            0, 0, 1
        );
    }
    
    /**
     * Create a 2D rotation matrix (angle in degrees).
     */
    public static Matrix3x3 rotation(double angle) {
        return rotationRad(Math.toRadians(angle));
    }
    
    /**
     * Create a 2D rotation matrix (angle in radians).
     */
    public static Matrix3x3 rotationRad(double radians) {
        double c = Math.cos(radians);
        double s = Math.sin(radians);
        return new Matrix3x3(
            c, -s, 0,
            s, c, 0,
            0, 0, 1
        );
    }
    
    // ==================== 3D Rotation (as orientation matrix) ====================
    
    /**
     * Create a rotation matrix around the X axis.
     */
    public static Matrix3x3 rotationX(double angle) {
        return rotationXRad(Math.toRadians(angle));
    }
    
    public static Matrix3x3 rotationXRad(double radians) {
        double c = Math.cos(radians);
        double s = Math.sin(radians);
        return new Matrix3x3(
            1, 0, 0,
            0, c, -s,
            0, s, c
        );
    }
    
    public static Matrix3x3 rotationY(double angle) {
        return rotationYRad(Math.toRadians(angle));
    }
    
    public static Matrix3x3 rotationYRad(double radians) {
        double c = Math.cos(radians);
        double s = Math.sin(radians);
        return new Matrix3x3(
            c, 0, s,
            0, 1, 0,
            -s, 0, c
        );
    }
    
    public static Matrix3x3 rotationZ(double angle) {
        return rotationZRad(Math.toRadians(angle));
    }
    
    public static Matrix3x3 rotationZRad(double radians) {
        double c = Math.cos(radians);
        double s = Math.sin(radians);
        return new Matrix3x3(
            c, -s, 0,
            s, c, 0,
            0, 0, 1
        );
    }
    
    // ==================== Euler Angles ====================
    
    /**
     * Create rotation from Euler angles (XYZ order).
     */
    public static Matrix3x3 fromEuler(double angleX, double angleY, double angleZ) {
        return rotationX(angleX).mul(rotationY(angleY)).mul(rotationZ(angleZ));
    }
    
    /**
     * Create rotation from Euler angles in radians.
     */
    public static Matrix3x3 fromEulerRad(double radX, double radY, double radZ) {
        return rotationXRad(radX).mul(rotationYRad(radY)).mul(rotationZRad(radZ));
    }
    
    /**
     * Extract Euler angles from the rotation matrix.
     * Returns angles in degrees.
     */
    public double[] toEuler() {
        double[] angles = new double[3];
        
        // Roll (X rotation)
        angles[0] = Math.toDegrees(Math.atan2(m21, m22));
        
        // Pitch (Y rotation)
        angles[1] = Math.toDegrees(Math.atan2(-m20, Math.sqrt(m21 * m21 + m22 * m22)));
        
        // Yaw (Z rotation)
        angles[2] = Math.toDegrees(Math.atan2(m10, m00));
        
        return angles;
    }
    
    // ==================== Axis-Angle ====================
    
    /**
     * Create rotation from axis and angle.
     */
    public static Matrix3x3 fromAxisAngle(Vector3 axis, double angle) {
        return fromAxisAngleRad(axis, Math.toRadians(angle));
    }
    
    public static Matrix3x3 fromAxisAngleRad(Vector3 axis, double radians) {
        Vector3 n = axis.normalize();
        double c = Math.cos(radians);
        double s = Math.sin(radians);
        double t = 1 - c;
        
        double x = n.x, y = n.y, z = n.z;
        
        return new Matrix3x3(
            t * x * x + c,     t * x * y - s * z, t * x * z + s * y,
            t * x * y + s * z, t * y * y + c,     t * y * z - s * x,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c
        );
    }
    
    /**
     * Convert to axis-angle representation.
     */
    public double[] toAxisAngle() {
        double[] result = new double[4]; // [angle, axis.x, axis.y, axis.z]
        
        double angle = Math.acos((m00 + m11 + m22 - 1) / 2);
        
        if (Math.abs(angle) < 1e-6) {
            result[0] = 0;
            result[1] = 0; result[2] = 1; result[3] = 0;
            return result;
        }
        
        double scale = Math.sqrt((m22 - m11 + 1) * (m00 - m11 + 1) + (m00 - m22 + 1) * (m11 - m22 + 1));
        
        result[0] = Math.toDegrees(angle);
        result[1] = (m21 - m12) / scale;
        result[2] = (m02 - m20) / scale;
        result[3] = (m10 - m01) / scale;
        
        return result;
    }
    
    // ==================== Utility Methods ====================
    
    /**
     * Get element at (row, col).
     */
    public double getElement(int row, int col) {
        switch (row) {
            case 0:
                switch (col) {
                    case 0: return m00;
                    case 1: return m01;
                    case 2: return m02;
                }
            case 1:
                switch (col) {
                    case 0: return m10;
                    case 1: return m11;
                    case 2: return m12;
                }
            case 2:
                switch (col) {
                    case 0: return m20;
                    case 1: return m21;
                    case 2: return m22;
                }
        }
        throw new IndexOutOfBoundsException("Matrix indices must be 0, 1, or 2");
    }
    
    /**
     * Set element at (row, col).
     */
    public void setElement(int row, int col, double value) {
        switch (row) {
            case 0:
                switch (col) {
                    case 0: m00 = value; return;
                    case 1: m01 = value; return;
                    case 2: m02 = value; return;
                }
            case 1:
                switch (col) {
                    case 0: m10 = value; return;
                    case 1: m11 = value; return;
                    case 2: m12 = value; return;
                }
            case 2:
                switch (col) {
                    case 0: m20 = value; return;
                    case 1: m21 = value; return;
                    case 2: m22 = value; return;
                }
        }
        throw new IndexOutOfBoundsException("Matrix indices must be 0, 1, or 2");
    }
    
    /**
     * Create a scale-translation matrix for 2D transformations.
     */
    public static Matrix3x3 createScaleTranslate(double scaleX, double scaleY, 
                                                  double translateX, double translateY) {
        return new Matrix3x3(
            scaleX, 0, translateX,
            0, scaleY, translateY,
            0, 0, 1
        );
    }
    
    // ==================== Comparison ====================
    
    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Matrix3x3)) return false;
        Matrix3x3 other = (Matrix3x3) obj;
        return Math.abs(m00 - other.m00) < 1e-10 &&
               Math.abs(m01 - other.m01) < 1e-10 &&
               Math.abs(m02 - other.m02) < 1e-10 &&
               Math.abs(m10 - other.m10) < 1e-10 &&
               Math.abs(m11 - other.m11) < 1e-10 &&
               Math.abs(m12 - other.m12) < 1e-10 &&
               Math.abs(m20 - other.m20) < 1e-10 &&
               Math.abs(m21 - other.m21) < 1e-10 &&
               Math.abs(m22 - other.m22) < 1e-10;
    }
    
    @Override
    public int hashCode() {
        long l00 = Double.doubleToLongBits(m00);
        long l01 = Double.doubleToLongBits(m01);
        long l02 = Double.doubleToLongBits(m02);
        long l10 = Double.doubleToLongBits(m10);
        long l11 = Double.doubleToLongBits(m11);
        long l12 = Double.doubleToLongBits(m12);
        long l20 = Double.doubleToLongBits(m20);
        long l21 = Double.doubleToLongBits(m21);
        long l22 = Double.doubleToLongBits(m22);
        return (int)(l00 ^ (l00 >>> 32)) ^ (int)(l01 ^ (l01 >>> 32)) ^
               (int)(l02 ^ (l02 >>> 32)) ^ (int)(l10 ^ (l10 >>> 32)) ^
               (int)(l11 ^ (l11 >>> 32)) ^ (int)(l12 ^ (l12 >>> 32)) ^
               (int)(l20 ^ (l20 >>> 32)) ^ (int)(l21 ^ (l21 >>> 32)) ^
               (int)(l22 ^ (l22 >>> 32));
    }
    
    @Override
    public String toString() {
        return String.format(
            "| %9.4f %9.4f %9.4f |\n| %9.4f %9.4f %9.4f |\n| %9.4f %9.4f %9.4f |",
            m00, m01, m02, m10, m11, m12, m20, m21, m22
        );
    }
    
    public String toStringCompact() {
        return String.format("%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f",
            m00, m01, m02, m10, m11, m12, m20, m21, m22);
    }
}
