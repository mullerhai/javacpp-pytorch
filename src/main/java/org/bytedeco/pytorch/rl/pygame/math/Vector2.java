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
 * 2D Vector class mirroring pygame.math.Vector2.
 * 
 * Provides a 2D vector with common operations used in game development.
 * Based on pygame's math module implementation.
 */
public class Vector2 implements Serializable {
    private static final long serialVersionUID = 1L;
    
    public double x;
    public double y;
    
    public static final Vector2 ZERO = new Vector2(0, 0);
    public static final Vector2 UNIT_X = new Vector2(1, 0);
    public static final Vector2 UNIT_Y = new Vector2(0, 1);
    
    public Vector2() {
        this.x = 0;
        this.y = 0;
    }
    
    public Vector2(double x, double y) {
        this.x = x;
        this.y = y;
    }
    
    public Vector2(Vector2 other) {
        this.x = other.x;
        this.y = other.y;
    }
    
    public Vector2(double[] arr) {
        if (arr.length < 2) {
            throw new IllegalArgumentException("Array must have at least 2 elements");
        }
        this.x = arr[0];
        this.y = arr[1];
    }
    
    public double[] toArray() {
        return new double[]{x, y};
    }
    
    public Vector2 clone() {
        return new Vector2(x, y);
    }
    
    public Vector2 copy() {
        return new Vector2(x, y);
    }
    
    public double getX() { return x; }
    public double getY() { return y; }
    public void setX(double x) { this.x = x; }
    public void setY(double y) { this.y = y; }
    
    public double getElement(int index) {
        switch (index) {
            case 0: return x;
            case 1: return y;
            default: throw new IndexOutOfBoundsException("Index must be 0 or 1");
        }
    }
    
    public void setElement(int index, double value) {
        switch (index) {
            case 0: x = value; break;
            case 1: y = value; break;
            default: throw new IndexOutOfBoundsException("Index must be 0 or 1");
        }
    }
    
    // ==================== Arithmetic Operations ====================
    
    public Vector2 add(Vector2 other) {
        return new Vector2(x + other.x, y + other.y);
    }
    
    public Vector2 add(double other) {
        return new Vector2(x + other, y + other);
    }
    
    public Vector2 sub(Vector2 other) {
        return new Vector2(x - other.x, y - other.y);
    }
    
    public Vector2 sub(double other) {
        return new Vector2(x - other, y - other);
    }
    
    public Vector2 mul(double scalar) {
        return new Vector2(x * scalar, y * scalar);
    }
    
    public Vector2 div(double scalar) {
        if (Math.abs(scalar) < 1e-10) {
            throw new ArithmeticException("Division by zero or near-zero");
        }
        return new Vector2(x / scalar, y / scalar);
    }
    
    public Vector2 neg() {
        return new Vector2(-x, -y);
    }
    
    // ==================== In-place Operations ====================
    
    public Vector2 add_ip(Vector2 other) {
        x += other.x;
        y += other.y;
        return this;
    }
    
    public Vector2 add_ip(double other) {
        x += other;
        y += other;
        return this;
    }
    
    public Vector2 sub_ip(Vector2 other) {
        x -= other.x;
        y -= other.y;
        return this;
    }
    
    public Vector2 sub_ip(double other) {
        x -= other;
        y -= other;
        return this;
    }
    
    public Vector2 mul_ip(double scalar) {
        x *= scalar;
        y *= scalar;
        return this;
    }
    
    public Vector2 div_ip(double scalar) {
        if (Math.abs(scalar) < 1e-10) {
            throw new ArithmeticException("Division by zero or near-zero");
        }
        x /= scalar;
        y /= scalar;
        return this;
    }
    
    // ==================== Vector Operations ====================
    
    public double dot(Vector2 other) {
        return x * other.x + y * other.y;
    }
    
    public double dot(double otherX, double otherY) {
        return x * otherX + y * otherY;
    }
    
    public double cross(Vector2 other) {
        return x * other.y - y * other.x;
    }
    
    public double cross(double otherX, double otherY) {
        return x * otherY - y * otherX;
    }
    
    public double length() {
        return Math.sqrt(x * x + y * y);
    }
    
    public double lengthSquared() {
        return x * x + y * y;
    }
    
    public double magnitude() {
        return length();
    }
    
    public double magnitudeSquared() {
        return lengthSquared();
    }
    
    public Vector2 normalize() {
        double len = length();
        if (len < 1e-10) {
            return new Vector2(0, 0);
        }
        return new Vector2(x / len, y / len);
    }
    
    public Vector2 normalize_ip() {
        double len = length();
        if (len < 1e-10) {
            x = 0;
            y = 0;
        } else {
            x /= len;
            y /= len;
        }
        return this;
    }
    
    public boolean isNormalized() {
        return Math.abs(lengthSquared() - 1.0) < 1e-10;
    }
    
    // ==================== Rotation ====================
    
    public Vector2 rotate(double angle) {
        double rad = Math.toRadians(angle);
        double cos = Math.cos(rad);
        double sin = Math.sin(rad);
        return new Vector2(x * cos - y * sin, x * sin + y * cos);
    }
    
    public Vector2 rotate_rad(double radians) {
        double cos = Math.cos(radians);
        double sin = Math.sin(radians);
        return new Vector2(x * cos - y * sin, x * sin + y * cos);
    }
    
    public Vector2 rotate_ip(double angle) {
        double rad = Math.toRadians(angle);
        double cos = Math.cos(rad);
        double sin = Math.sin(rad);
        double newX = x * cos - y * sin;
        double newY = x * sin + y * cos;
        x = newX;
        y = newY;
        return this;
    }
    
    public Vector2 rotate_ip_rad(double radians) {
        double cos = Math.cos(radians);
        double sin = Math.sin(radians);
        double newX = x * cos - y * sin;
        double newY = x * sin + y * cos;
        x = newX;
        y = newY;
        return this;
    }
    
    public double angleTo(Vector2 other) {
        Vector2 n1 = normalize();
        Vector2 n2 = other.normalize();
        double cos = n1.dot(n2);
        double sin = n1.cross(n2);
        double angle = Math.toDegrees(Math.atan2(sin, cos));
        return angle;
    }
    
    public double angleToRad(Vector2 other) {
        Vector2 n1 = normalize();
        Vector2 n2 = other.normalize();
        double cos = n1.dot(n2);
        double sin = n1.cross(n2);
        return Math.atan2(sin, cos);
    }
    
    // ==================== Projection ====================
    
    public Vector2 project(Vector2 onto) {
        double dot = this.dot(onto);
        double lenSq = onto.lengthSquared();
        if (lenSq < 1e-10) {
            return new Vector2(0, 0);
        }
        double scalar = dot / lenSq;
        return onto.mul(scalar);
    }
    
    public Vector2 reflect(Vector2 normal) {
        double d = 2.0 * this.dot(normal);
        return this.sub(normal.mul(d));
    }
    
    public Vector2 reflect_ip(Vector2 normal) {
        double d = 2.0 * this.dot(normal);
        Vector2 result = this.sub(normal.mul(d));
        this.x = result.x;
        this.y = result.y;
        return this;
    }
    
    public double distanceTo(Vector2 other) {
        double dx = x - other.x;
        double dy = y - other.y;
        return Math.sqrt(dx * dx + dy * dy);
    }
    
    public double distanceSquaredTo(Vector2 other) {
        double dx = x - other.x;
        double dy = y - other.y;
        return dx * dx + dy * dy;
    }
    
    public Vector2 lerp(Vector2 other, double t) {
        t = Math.max(0, Math.min(1, t));
        return new Vector2(
            x + (other.x - x) * t,
            y + (other.y - y) * t
        );
    }
    
    public Vector2 lerp_ip(Vector2 other, double t) {
        t = Math.max(0, Math.min(1, t));
        x = x + (other.x - x) * t;
        y = y + (other.y - y) * t;
        return this;
    }
    
    public Vector2 clamp(Vector2 min, Vector2 max) {
        double newX = Math.max(min.x, Math.min(max.x, x));
        double newY = Math.max(min.y, Math.min(max.y, y));
        return new Vector2(newX, newY);
    }
    
    public Vector2 clamp_ip(Vector2 min, Vector2 max) {
        x = Math.max(min.x, Math.min(max.x, x));
        y = Math.max(min.y, Math.min(max.y, y));
        return this;
    }
    
    // ==================== Static Operations ====================
    
    public static Vector2 lerp(Vector2 v1, Vector2 v2, double t) {
        return v1.lerp(v2, t);
    }
    
    public static Vector2 slerp(Vector2 v1, Vector2 v2, double t) {
        // Spherical linear interpolation
        double dot = v1.dot(v2);
        double theta = Math.acos(Math.max(-1, Math.min(1, dot)));
        if (theta < 1e-6) {
            return v1.lerp(v2, t);
        }
        double sinTheta = Math.sin(theta);
        double a = Math.sin((1 - t) * theta) / sinTheta;
        double b = Math.sin(t * theta) / sinTheta;
        return new Vector2(
            a * v1.x + b * v2.x,
            a * v1.y + b * v2.y
        );
    }
    
    // ==================== Comparison ====================
    
    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Vector2)) return false;
        Vector2 other = (Vector2) obj;
        return Math.abs(x - other.x) < 1e-10 && Math.abs(y - other.y) < 1e-10;
    }
    
    @Override
    public int hashCode() {
        long lx = Double.doubleToLongBits(x);
        long ly = Double.doubleToLongBits(y);
        return (int)(lx ^ (lx >>> 32)) ^ (int)(ly ^ (ly >>> 32));
    }
    
    @Override
    public String toString() {
        return "(" + x + ", " + y + ")";
    }
    
    // ==================== Operators ====================
    
    public static Vector2 operatorAdd(Vector2 a, Vector2 b) { return a.add(b); }
    public static Vector2 operatorSub(Vector2 a, Vector2 b) { return a.sub(b); }
    public static Vector2 operatorMul(Vector2 a, double s) { return a.mul(s); }
    public static Vector2 operatorMul(double s, Vector2 a) { return a.mul(s); }
    public static Vector2 operatorDiv(Vector2 a, double s) { return a.div(s); }
    public static Vector2 operatorNeg(Vector2 a) { return a.neg(); }
    public static double operatorDot(Vector2 a, Vector2 b) { return a.dot(b); }
}
