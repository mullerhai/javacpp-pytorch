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
 * 3D Vector class for pygame.math.
 * 
 * Provides a 3D vector with common operations used in 3D game development.
 */
public class Vector3 implements Serializable {
    private static final long serialVersionUID = 1L;
    
    public double x;
    public double y;
    public double z;
    
    public static final Vector3 ZERO = new Vector3(0, 0, 0);
    public static final Vector3 UNIT_X = new Vector3(1, 0, 0);
    public static final Vector3 UNIT_Y = new Vector3(0, 1, 0);
    public static final Vector3 UNIT_Z = new Vector3(0, 0, 1);
    
    public Vector3() {
        this.x = 0;
        this.y = 0;
        this.z = 0;
    }
    
    public Vector3(double x, double y, double z) {
        this.x = x;
        this.y = y;
        this.z = z;
    }
    
    public Vector3(Vector3 other) {
        this.x = other.x;
        this.y = other.y;
        this.z = other.z;
    }
    
    public Vector3(Vector2 v2, double z) {
        this.x = v2.x;
        this.y = v2.y;
        this.z = z;
    }
    
    public Vector3(double[] arr) {
        if (arr.length < 3) {
            throw new IllegalArgumentException("Array must have at least 3 elements");
        }
        this.x = arr[0];
        this.y = arr[1];
        this.z = arr[2];
    }
    
    public double[] toArray() {
        return new double[]{x, y, z};
    }
    
    public Vector2 toVector2() {
        return new Vector2(x, y);
    }
    
    public Vector3 clone() {
        return new Vector3(x, y, z);
    }
    
    public Vector3 copy() {
        return new Vector3(x, y, z);
    }
    
    public double getX() { return x; }
    public double getY() { return y; }
    public double getZ() { return z; }
    public void setX(double x) { this.x = x; }
    public void setY(double y) { this.y = y; }
    public void setZ(double z) { this.z = z; }
    
    public double getElement(int index) {
        switch (index) {
            case 0: return x;
            case 1: return y;
            case 2: return z;
            default: throw new IndexOutOfBoundsException("Index must be 0, 1, or 2");
        }
    }
    
    public void setElement(int index, double value) {
        switch (index) {
            case 0: x = value; break;
            case 1: y = value; break;
            case 2: z = value; break;
            default: throw new IndexOutOfBoundsException("Index must be 0, 1, or 2");
        }
    }
    
    // ==================== Arithmetic Operations ====================
    
    public Vector3 add(Vector3 other) {
        return new Vector3(x + other.x, y + other.y, z + other.z);
    }
    
    public Vector3 add(double other) {
        return new Vector3(x + other, y + other, z + other);
    }
    
    public Vector3 sub(Vector3 other) {
        return new Vector3(x - other.x, y - other.y, z - other.z);
    }
    
    public Vector3 sub(double other) {
        return new Vector3(x - other, y - other, z - other);
    }
    
    public Vector3 mul(double scalar) {
        return new Vector3(x * scalar, y * scalar, z * scalar);
    }
    
    public Vector3 div(double scalar) {
        if (Math.abs(scalar) < 1e-10) {
            throw new ArithmeticException("Division by zero or near-zero");
        }
        return new Vector3(x / scalar, y / scalar, z / scalar);
    }
    
    public Vector3 neg() {
        return new Vector3(-x, -y, -z);
    }
    
    // ==================== In-place Operations ====================
    
    public Vector3 add_ip(Vector3 other) {
        x += other.x;
        y += other.y;
        z += other.z;
        return this;
    }
    
    public Vector3 sub_ip(Vector3 other) {
        x -= other.x;
        y -= other.y;
        z -= other.z;
        return this;
    }
    
    public Vector3 mul_ip(double scalar) {
        x *= scalar;
        y *= scalar;
        z *= scalar;
        return this;
    }
    
    public Vector3 div_ip(double scalar) {
        if (Math.abs(scalar) < 1e-10) {
            throw new ArithmeticException("Division by zero or near-zero");
        }
        x /= scalar;
        y /= scalar;
        z /= scalar;
        return this;
    }
    
    // ==================== Vector Operations ====================
    
    public double dot(Vector3 other) {
        return x * other.x + y * other.y + z * other.z;
    }
    
    public double dot(double otherX, double otherY, double otherZ) {
        return x * otherX + y * otherY + z * otherZ;
    }
    
    /**
     * Cross product: a × b
     * Returns a vector perpendicular to both input vectors.
     */
    public Vector3 cross(Vector3 other) {
        return new Vector3(
            y * other.z - z * other.y,
            z * other.x - x * other.z,
            x * other.y - y * other.x
        );
    }
    
    public Vector3 cross(double otherX, double otherY, double otherZ) {
        return new Vector3(
            y * otherZ - z * otherY,
            z * otherX - x * otherZ,
            x * otherY - y * otherX
        );
    }
    
    public double length() {
        return Math.sqrt(x * x + y * y + z * z);
    }
    
    public double lengthSquared() {
        return x * x + y * y + z * z;
    }
    
    public double magnitude() {
        return length();
    }
    
    public double magnitudeSquared() {
        return lengthSquared();
    }
    
    public Vector3 normalize() {
        double len = length();
        if (len < 1e-10) {
            return new Vector3(0, 0, 0);
        }
        return new Vector3(x / len, y / len, z / len);
    }
    
    public Vector3 normalize_ip() {
        double len = length();
        if (len < 1e-10) {
            x = 0;
            y = 0;
            z = 0;
        } else {
            x /= len;
            y /= len;
            z /= len;
        }
        return this;
    }
    
    public boolean isNormalized() {
        return Math.abs(lengthSquared() - 1.0) < 1e-10;
    }
    
    // ==================== Rotation ====================
    
    /**
     * Rotate around an arbitrary axis by angle (in degrees).
     */
    public Vector3 rotate(double angle, Vector3 axis) {
        return rotate_rad(Math.toRadians(angle), axis);
    }
    
    /**
     * Rotate around an arbitrary axis by angle (in radians).
     * Uses Rodrigues' rotation formula.
     */
    public Vector3 rotate_rad(double radians, Vector3 axis) {
        Vector3 k = axis.normalize();
        double cos = Math.cos(radians);
        double sin = Math.sin(radians);
        
        // Rodrigues' rotation formula: v' = v*cos + (k×v)*sin + k*(k·v)*(1-cos)
        Vector3 kCrossV = k.cross(this);
        double kDotV = k.dot(this);
        
        return new Vector3(
            x * cos + kCrossV.x * sin + k.x * kDotV * (1 - cos),
            y * cos + kCrossV.y * sin + k.y * kDotV * (1 - cos),
            z * cos + kCrossV.z * sin + k.z * kDotV * (1 - cos)
        );
    }
    
    public Vector3 rotate_ip(double angle, Vector3 axis) {
        Vector3 result = rotate(angle, axis);
        x = result.x;
        y = result.y;
        z = result.z;
        return this;
    }
    
    public Vector3 rotate_ip_rad(double radians, Vector3 axis) {
        Vector3 result = rotate_rad(radians, axis);
        x = result.x;
        y = result.y;
        z = result.z;
        return this;
    }
    
    public double angleTo(Vector3 other) {
        Vector3 n1 = normalize();
        Vector3 n2 = other.normalize();
        double cos = Math.max(-1, Math.min(1, n1.dot(n2)));
        return Math.toDegrees(Math.acos(cos));
    }
    
    public double angleToRad(Vector3 other) {
        Vector3 n1 = normalize();
        Vector3 n2 = other.normalize();
        double cos = Math.max(-1, Math.min(1, n1.dot(n2)));
        return Math.acos(cos);
    }
    
    // ==================== Projection ====================
    
    public Vector3 project(Vector3 onto) {
        double dot = this.dot(onto);
        double lenSq = onto.lengthSquared();
        if (lenSq < 1e-10) {
            return new Vector3(0, 0, 0);
        }
        double scalar = dot / lenSq;
        return onto.mul(scalar);
    }
    
    public Vector3 reflect(Vector3 normal) {
        double d = 2.0 * this.dot(normal);
        return this.sub(normal.mul(d));
    }
    
    public Vector3 reflect_ip(Vector3 normal) {
        double d = 2.0 * this.dot(normal);
        Vector3 result = this.sub(normal.mul(d));
        this.x = result.x;
        this.y = result.y;
        this.z = result.z;
        return this;
    }
    
    public double distanceTo(Vector3 other) {
        double dx = x - other.x;
        double dy = y - other.y;
        double dz = z - other.z;
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    
    public double distanceSquaredTo(Vector3 other) {
        double dx = x - other.x;
        double dy = y - other.y;
        double dz = z - other.z;
        return dx * dx + dy * dy + dz * dz;
    }
    
    public Vector3 lerp(Vector3 other, double t) {
        t = Math.max(0, Math.min(1, t));
        return new Vector3(
            x + (other.x - x) * t,
            y + (other.y - y) * t,
            z + (other.z - z) * t
        );
    }
    
    public Vector3 lerp_ip(Vector3 other, double t) {
        t = Math.max(0, Math.min(1, t));
        x = x + (other.x - x) * t;
        y = y + (other.y - y) * t;
        z = z + (other.z - z) * t;
        return this;
    }
    
    // ==================== Static Operations ====================
    
    public static Vector3 lerp(Vector3 v1, Vector3 v2, double t) {
        return v1.lerp(v2, t);
    }
    
    public static Vector3 slerp(Vector3 v1, Vector3 v2, double t) {
        double dot = v1.dot(v2);
        double theta = Math.acos(Math.max(-1, Math.min(1, dot)));
        if (theta < 1e-6) {
            return v1.lerp(v2, t);
        }
        double sinTheta = Math.sin(theta);
        double a = Math.sin((1 - t) * theta) / sinTheta;
        double b = Math.sin(t * theta) / sinTheta;
        return new Vector3(
            a * v1.x + b * v2.x,
            a * v1.y + b * v2.y,
            a * v1.z + b * v2.z
        );
    }
    
    // ==================== Comparison ====================
    
    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Vector3)) return false;
        Vector3 other = (Vector3) obj;
        return Math.abs(x - other.x) < 1e-10 && 
               Math.abs(y - other.y) < 1e-10 && 
               Math.abs(z - other.z) < 1e-10;
    }
    
    @Override
    public int hashCode() {
        long lx = Double.doubleToLongBits(x);
        long ly = Double.doubleToLongBits(y);
        long lz = Double.doubleToLongBits(z);
        return (int)(lx ^ (lx >>> 32)) ^ (int)(ly ^ (ly >>> 32)) ^ (int)(lz ^ (lz >>> 32));
    }
    
    @Override
    public String toString() {
        return "(" + x + ", " + y + ", " + z + ")";
    }
}
