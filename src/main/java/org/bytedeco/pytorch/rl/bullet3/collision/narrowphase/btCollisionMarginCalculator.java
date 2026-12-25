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

package org.bytedeco.pytorch.rl.bullet3.collision.narrowphase;

import org.bytedeco.pytorch.rl.bullet3.collision.btCollisionShape;
import org.bytedeco.pytorch.rl.bullet3.collision.ShapeType;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btScalar;
import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * Utility class for calculating collision margins in the narrowphase
 * collision pipeline.
 *
 * <p>Collision margins (also known as contact margins or collision
 * padding) are used to create a small gap between collision shapes,
 * which improves numerical stability and prevents tunneling in
 * physics simulations.</p>
 *
 * <p>This class provides utilities for:</p>
 *
 * <ul>
 *   <li>Calculating effective collision margins for shape pairs</li>
 *   <li>Computing margin adjustments for different shape type combinations</li>
 *   <li>Determining proper margin scaling factors</li>
 *   <li>Handling margin inheritance in compound shapes</li>
 * </ul>
 *
 * <p>Reference: Bullet3's margin calculation logic in collision
 * detection and contact generation.</p>
 *
 * @see btCollisionShape
 * @see btConvexShape
 */
public final class btCollisionMarginCalculator {

    /** Default collision margin used when no specific margin is set */
    public static final double DEFAULT_MARGIN = 0.04;

    /** Minimum margin threshold to prevent numerical issues */
    public static final double MIN_MARGIN = 1e-6;

    /** Maximum margin to prevent excessive padding */
    public static final double MAX_MARGIN = 1.0;

    /** Margin used for static/kinematic objects */
    public static final double STATIC_MARGIN = 0.0;

    /** Margin used for character controllers */
    public static final double CHARACTER_MARGIN = 0.1;

    /** Margin used for convex hull shapes */
    public static final double CONVEX_MARGIN = 0.04;

    /** Margin used for triangular meshes */
    public static final double TRIANGLE_MARGIN = 0.08;

    /** Scale factor for compound shape margins */
    public static final double COMPOUND_MARGIN_SCALE = 1.0;

    /** Private constructor to prevent instantiation */
    private btCollisionMarginCalculator() {
    }

    /**
     * Calculate the combined collision margin for a pair of shapes.
     *
     * <p>The combined margin is typically the sum of individual shape
     * margins, possibly with adjustments for shape type combinations.</p>
     *
     * @param shapeA First collision shape
     * @param shapeB Second collision shape
     * @return Combined collision margin
     */
    public static double getCombinedMargin(btCollisionShape shapeA,
                                            btCollisionShape shapeB) {
        double marginA = getEffectiveMargin(shapeA);
        double marginB = getEffectiveMargin(shapeB);
        return marginA + marginB;
    }

    /**
     * Get the effective collision margin for a shape.
     *
     * <p>The effective margin considers the shape's declared margin
     * as well as type-specific adjustments.</p>
     *
     * @param shape The collision shape
     * @return Effective collision margin
     */
    public static double getEffectiveMargin(btCollisionShape shape) {
        if (shape == null) {
            return DEFAULT_MARGIN;
        }

        double baseMargin = shape.getMargin();
        ShapeType type = shape.getShapeType();

        // Apply type-specific adjustments
        double typeAdjustment = getTypeMarginAdjustment(type);
        return clampMargin(baseMargin + typeAdjustment);
    }

    /**
     * Get margin adjustment based on shape type.
     *
     * @param type Shape type
     * @return Margin adjustment to add to base margin
     */
    public static double getTypeMarginAdjustment(ShapeType type) {
        if (type == null) {
            return 0.0;
        }

        // Check shape type integer values
        int typeInt = type.ordinal();

        if (typeInt == ShapeType.TRIANGLE_MESH.ordinal()) {
            return TRIANGLE_MARGIN - DEFAULT_MARGIN;
        } else if (typeInt == ShapeType.CONVEX_HULL.ordinal()) {
            return CONVEX_MARGIN - DEFAULT_MARGIN;
        }
        // Compound inherits child margins - no adjustment
        return 0.0;
    }

    /**
     * Get margin adjustment based on shape type integer.
     *
     * @param shapeTypeInt Shape type integer value
     * @return Margin adjustment to add to base margin
     */
    public static double getTypeMarginAdjustment(int shapeTypeInt) {
        if (shapeTypeInt == ShapeType.TRIANGLE_MESH_SHAPE_PROXYTYPE) {
            return TRIANGLE_MARGIN - DEFAULT_MARGIN;
        } else if (shapeTypeInt == ShapeType.CONVEX_HULL_SHAPE_PROXYTYPE) {
            return CONVEX_MARGIN - DEFAULT_MARGIN;
        }
        return 0.0;
    }

    /**
     * Calculate the contact processing threshold.
     *
     * <p>The contact processing threshold is the maximum distance
     * at which contacts are still considered for processing.</p>
     *
     * @param margin       Collision margin
     * @param thresholdFactor Multiplier for threshold calculation
     * @return Contact processing threshold
     */
    public static double getContactProcessingThreshold(double margin,
                                                        double thresholdFactor) {
        return margin * thresholdFactor;
    }

    /**
     * Calculate the contact breaking threshold.
     *
     * <p>The contact breaking threshold determines when contacts
     * should be removed from the manifold.</p>
     *
     * @param margin Collision margin
     * @param velocity Relative velocity magnitude
     * @return Contact breaking threshold
     */
    public static double getContactBreakingThreshold(double margin,
                                                     double velocity) {
        // Threshold increases with margin and decreases with velocity
        double baseThreshold = margin * 4.0;
        double velocityFactor = 1.0 / (1.0 + velocity * 0.1);
        return clampMargin(baseThreshold * velocityFactor);
    }

    /**
     * Calculate the allowed penetration depth.
     *
     * <p>The allowed penetration is the maximum penetration depth
     * before contacts are considered invalid.</p>
     *
     * @param margin Collision margin
     * @param errorReductionParameter Reduction parameter for solver
     * @return Allowed penetration depth
     */
    public static double getAllowedPenetration(double margin,
                                                double errorReductionParameter) {
        return margin * 2.0 * errorReductionParameter;
    }

    /**
     * Calculate margin for sweep tests.
     *
     * <p>Sweep tests may require adjusted margins to prevent
     * missed collisions during continuous detection.</p>
     *
     * @param margin Base collision margin
     * @param timeStep Simulation time step
     * @param maxVelocity Maximum expected velocity
     * @return Adjusted margin for sweep tests
     */
    public static double getSweepMargin(double margin,
                                         double timeStep,
                                         double maxVelocity) {
        double motionMargin = maxVelocity * timeStep;
        double sweepMargin = margin + motionMargin;
        return clampMargin(sweepMargin);
    }

    /**
     * Calculate margin for compound shapes.
     *
     * <p>Compound shapes may need adjusted margins to account for
     * multiple child shapes.</p>
     *
     * @param numChildren Number of child shapes in compound
     * @param baseMargin Base margin
     * @return Adjusted margin for compound shape
     */
    public static double getCompoundMargin(int numChildren,
                                            double baseMargin) {
        // Compound shapes may need slightly larger margins
        double scaleFactor = COMPOUND_MARGIN_SCALE;
        if (numChildren > 10) {
            scaleFactor *= 1.2; // Increase for complex compounds
        }
        return clampMargin(baseMargin * scaleFactor);
    }

    /**
     * Calculate margin for convex hull approximations.
     *
     * <p>Simplified convex hull representations may need margin
     * adjustments to compensate for approximation error.</p>
     *
     * @param approximationError Estimated approximation error
     * @param baseMargin Base margin
     * @return Adjusted margin for convex approximation
     */
    public static double getConvexApproximationMargin(double approximationError,
                                                       double baseMargin) {
        // Add margin to compensate for convex approximation error
        double adjustedMargin = baseMargin + approximationError * 2.0;
        return clampMargin(adjustedMargin);
    }

    /**
     * Calculate margin for mesh shapes.
     *
     * <p>Triangle meshes often need larger margins to ensure
     * reliable contact detection.</p>
     *
     * @param triangleArea Average triangle area
     * @param baseMargin Base margin
     * @return Adjusted margin for mesh shapes
     */
    public static double getMeshMargin(double triangleArea,
                                        double baseMargin) {
        // Larger triangles may need more margin
        double areaFactor = Math.sqrt(triangleArea) * 0.1;
        double meshMargin = baseMargin + areaFactor;
        return clampMargin(meshMargin);
    }

    /**
     * Interpolate between two margins based on object state.
     *
     * @param margin0 Margin at state 0
     * @param margin1 Margin at state 1
     * @param t Interpolation parameter [0, 1]
     * @return Interpolated margin
     */
    public static double interpolateMargin(double margin0,
                                            double margin1,
                                            double t) {
        return btScalar.btLerp(margin0, margin1, t);
    }

    /**
     * Scale margin based on object scale.
     *
     * @param margin Base margin
     * @param scale Uniform scale factor
     * @return Scaled margin
     */
    public static double scaleMargin(double margin, double scale) {
        return clampMargin(margin * scale);
    }

    /**
     * Scale margin based on non-uniform object scale.
     *
     * @param margin Base margin
     * @param scaleX Scale in X direction
     * @param scaleY Scale in Y direction
     * @param scaleZ Scale in Z direction
     * @return Scaled margin (uses minimum scale factor)
     */
    public static double scaleMargin(double margin,
                                     double scaleX,
                                     double scaleY,
                                     double scaleZ) {
        double minScale = Math.min(scaleX, Math.min(scaleY, scaleZ));
        return clampMargin(margin * minScale);
    }

    /**
     * Get margin for character controller shapes.
     *
     * @param height Character height
     * @param radius Character radius
     * @return Recommended margin for character
     */
    public static double getCharacterMargin(double height, double radius) {
        // Character controllers typically need larger margins
        double minDimension = Math.min(height, radius * 2.0);
        return clampMargin(minDimension * 0.1);
    }

    /**
     * Check if a margin value is within acceptable bounds.
     *
     * @param margin Margin value to check
     * @return true if margin is valid
     */
    public static boolean isValidMargin(double margin) {
        return !Double.isNaN(margin) &&
               !Double.isInfinite(margin) &&
               margin >= MIN_MARGIN &&
               margin <= MAX_MARGIN;
    }

    /**
     * Clamp margin to valid range.
     *
     * @param margin Raw margin value
     * @return Clamped margin value
     */
    private static double clampMargin(double margin) {
        if (Double.isNaN(margin) || Double.isInfinite(margin)) {
            return DEFAULT_MARGIN;
        }
        return Math.max(MIN_MARGIN, Math.min(MAX_MARGIN, margin));
    }

    /**
     * Calculate margin based on bounding sphere radius.
     *
     * <p>This provides a relative margin as a fraction of the
     * object's bounding sphere.</p>
     *
     * @param boundingSphereRadius Bounding sphere radius
     * @param marginFraction Fraction of radius to use as margin
     * @return Calculated margin
     */
    public static double getMarginFromBoundingSphere(double boundingSphereRadius,
                                                      double marginFraction) {
        return clampMargin(boundingSphereRadius * marginFraction);
    }

    /**
     * Get the margin bias for a shape pair.
     *
     * <p>Margin bias is used to prioritize contact generation
     * in a particular direction.</p>
     *
     * @param shapeA First shape
     * @param shapeB Second shape
     * @param direction Bias direction
     * @return Margin bias value
     */
    public static double getMarginBias(btCollisionShape shapeA,
                                        btCollisionShape shapeB,
                                        btVector3 direction) {
        double marginA = getEffectiveMargin(shapeA);
        double marginB = getEffectiveMargin(shapeB);

        // Project margins onto direction
        double biasA = marginA * Math.abs(direction.dot(new btVector3(1, 0, 0)));
        double biasB = marginB * Math.abs(direction.dot(new btVector3(1, 0, 0)));

        return biasA + biasB;
    }
}
