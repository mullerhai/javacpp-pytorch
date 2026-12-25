/*
 * Copyright (C) 2024-2025 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.mujoco;

import java.util.ArrayList;
import java.util.List;

/**
 * ★★ The track geometry ★★ — a closed racing circuit.
 *
 * <p>The track is a closed loop built from <em>segments</em>.  Each segment is
 * either a straight or a circular arc, and the whole loop is described by a
 * list of segments plus a starting pose.  This is the standard way to
 * describe a racing circuit (the same representation the
 * {@code racing_env} and {@code metadrive} projects use), and it has two
 * properties that matter a lot here:</p>
 *
 * <ul>
 *   <li><b>It is analytic.</b>  The distance from any point to the track's
 *       centre line can be computed exactly, which is what the reward
 *       function and the "am I on the track?" termination need.  Sampling
 *       a texture instead would only give an approximation.</li>
 *   <li><b>It is smooth.</b>  Because consecutive arcs share their tangent,
 *       the car can follow the centre line continuously.</li>
 * </ul>
 *
 * <h2>Geometry</h2>
 *
 * <p>The track lies in the {@code x-y} plane.  The car starts at the
 * beginning of the first segment, facing along it.  The centre line is
 * described parametrically by an arc-length parameter {@code s}; the
 * {@link #pose(double)} method returns the position and heading at any
 * {@code s}.</p>
 *
 * <p>Widths: the {@code halfWidth} is the distance from the centre line to
 * the edge of the asphalt; the {@code margin} is how far beyond the asphalt
 * the grass begins.  A car that leaves the asphalt is "off track".</p>
 *
 * @see CarRacingEnv
 */
public class Track {

    /** One straight or circular piece of the circuit. */
    public static class Segment {

        /** The segment's length: for an arc, its arc length. */
        public final double length;

        /** The turn radius; {@code Double.POSITIVE_INFINITY} for a straight. */
        public final double radius;

        /** The turn direction: +1 = left (counter-clockwise), -1 = right. */
        public final int direction;

        /** The x position where this segment starts. */
        public double x;

        /** The y position where this segment starts. */
        public double y;

        /** The heading where this segment starts (radians). */
        public double heading;

        /**
         * Create a segment.
         *
         * @param length    the length of the segment
         * @param radius    the turn radius ({@code Double.POSITIVE_INFINITY}
         *                  for a straight)
         * @param direction +1 for a left turn, -1 for a right turn
         */
        public Segment(double length, double radius, int direction) {
            this.length = length;
            this.radius = radius;
            this.direction = direction;
        }

        /** @return true if this segment is a straight */
        public boolean isStraight() {
            return Double.isInfinite(radius);
        }
    }

    /** The half-width of the asphalt. */
    public final double halfWidth;

    /** How far beyond the asphalt the grass starts. */
    public final double margin;

    /** The segments, in order. */
    private final List<Segment> segments = new ArrayList<>();

    /** The total length of the track. */
    private double totalLength;

    /** The starting pose of the track. */
    private double startX;
    private double startY;
    private double startHeading;

    /**
     * Create an empty track.
     *
     * @param halfWidth the half-width of the asphalt (m)
     * @param margin    the grass margin beyond the asphalt (m)
     */
    public Track(double halfWidth, double margin) {
        this.halfWidth = halfWidth;
        this.margin = margin;
    }

    /**
     * Append a straight segment.
     *
     * @param length the length of the straight (m)
     * @return this track, for chaining
     */
    public Track straight(double length) {
        segments.add(new Segment(length, Double.POSITIVE_INFINITY, 0));
        return this;
    }

    /**
     * Append a circular arc.
     *
     * @param radius the turn radius (m)
     * @param angle  the swept angle in radians; positive turns left
     * @return this track, for chaining
     */
    public Track arc(double radius, double angle) {
        // The arc length is radius * |angle|, and the direction follows the
        // sign of the angle.
        double length = radius * Math.abs(angle);
        int dir = angle >= 0 ? 1 : -1;
        segments.add(new Segment(length, radius, dir));
        return this;
    }

    /**
     * Lay the segments out and compute the total length.
     *
     * <p>This must be called after all the segments have been added.  It
     * walks the circuit, tracking the position and heading, and stores the
     * start pose of every segment.</p>
     */
    public void build() {
        if (segments.isEmpty()) {
            throw new IllegalStateException("The track has no segments");
        }

        totalLength = 0;
        // Start at the origin, heading along +x.
        double x = 0;
        double y = 0;
        double heading = 0;

        for (Segment s : segments) {
            s.x = x;
            s.y = y;
            s.heading = heading;

            if (s.isStraight()) {
                x += s.length * Math.cos(heading);
                y += s.length * Math.sin(heading);
            } else {
                // The centre of the arc lies to the left of the heading for
                // a left turn, and to the right for a right turn.
                double sign = s.direction;
                double cx = x - sign * s.radius * Math.sin(heading);
                double cy = y + sign * s.radius * Math.cos(heading);

                // The swept angle.
                double delta = s.direction * s.length / s.radius;
                double newHeading = heading + delta;

                x = cx + sign * s.radius * Math.sin(newHeading);
                y = cy - sign * s.radius * Math.cos(newHeading);

                heading = newHeading;
            }

            totalLength += s.length;
        }

        this.startX = segments.get(0).x;
        this.startY = segments.get(0).y;
        this.startHeading = segments.get(0).heading;
    }

    /**
     * How far the track is from closing.
     *
     * <p>A racing circuit has to be a closed loop: after the last segment
     * the car must be back where it started, facing the same way.  A
     * layout that does not close is not a circuit — the car would drive
     * off the end of the world.</p>
     *
     * @return the distance between the end of the track and its start (m)
     */
    public double closureError() {
        Segment last = segments.get(segments.size() - 1);
        double endX, endY, endHeading;
        if (last.isStraight()) {
            endX = last.x + last.length * Math.cos(last.heading);
            endY = last.y + last.length * Math.sin(last.heading);
            endHeading = last.heading;
        } else {
            double sweep = last.direction * last.length / last.radius;
            double[] p = arcPoint(last, sweep);
            endX = p[0];
            endY = p[1];
            endHeading = p[2];
        }
        return Math.hypot(endX - startX, endY - startY);
    }

    /**
     * The heading error at the end of the track.
     *
     * @return the difference between the end heading and the start heading
     *         (radians, wrapped into (-pi, pi])
     */
    public double headingClosureError() {
        Segment last = segments.get(segments.size() - 1);
        double endHeading;
        if (last.isStraight()) {
            endHeading = last.heading;
        } else {
            double sweep = last.direction * last.length / last.radius;
            endHeading = last.heading + sweep;
        }
        double diff = endHeading - startHeading;
        while (diff > Math.PI) {
            diff -= 2 * Math.PI;
        }
        while (diff < -Math.PI) {
            diff += 2 * Math.PI;
        }
        return diff;
    }

    /** @return the total length of the track (m) */
    public double length() {
        return totalLength;
    }

    /** @return the starting x position */
    public double startX() {
        return startX;
    }

    /** @return the starting y position */
    public double startY() {
        return startY;
    }

    /** @return the starting heading (rad) */
    public double startHeading() {
        return startHeading;
    }

    /** @return the segments of this track */
    public List<Segment> segments() {
        return segments;
    }

    /**
     * The pose of the centre line at the given arc length.
     *
     * @param s the arc length along the track (wrapped into the track)
     * @return {@code {x, y, heading}}
     */
    public double[] pose(double s) {
        // Wrap the arc length into [0, totalLength).
        s = s % totalLength;
        if (s < 0) {
            s += totalLength;
        }

        for (Segment seg : segments) {
            if (s <= seg.length) {
                if (seg.isStraight()) {
                    return new double[]{
                            seg.x + s * Math.cos(seg.heading),
                            seg.y + s * Math.sin(seg.heading),
                            seg.heading};
                }
                double delta = seg.direction * s / seg.radius;
                return arcPoint(seg, delta);
            }
            s -= seg.length;
        }

        // Should not happen, but return the start pose.
        return new double[]{startX, startY, startHeading};
    }

    /**
     * The angle of a point on an arc, measured from the arc's centre.
     *
     * <p>For an arc of radius {@code r} whose centre is {@code C}, a point
     * reached after turning through {@code delta} has its position
     * relative to {@code C} at the angle
     * {@code heading - direction * pi/2 + delta}.</p>
     *
     * <p>★ The {@code - direction * pi/2} sign matters: for a left turn
     * ({@code direction = +1}) the centre lies to the <em>left</em> of the
     * travel direction, so the vector from the centre to the point points
     * to the <em>right</em> of the heading; for a right turn it is the
     * other way round.  Getting this sign wrong makes the arc's
     * "distance to the centre line" report the distance to the
     * <em>complementary</em> arc.</p>
     *
     * @param seg the arc
     * @param x   the point's x coordinate
     * @param y   the point's y coordinate
     * @return the signed angle from the arc's start, in the arc's direction
     */
    /**
     * The centre of an arc.
     *
     * <p>★ This is the single source of truth for where an arc's centre is.
     * Every method that needs it — {@link #arcAngle}, {@link #arcPoint},
     * {@link #distanceToCenter} and {@link #closestPoint} — must call this,
     * otherwise they disagree and the track's geometry becomes
     * inconsistent.</p>
     *
     * <p>For a left turn ({@code direction = +1}) the centre lies to the
     * left of the travel direction, so it is offset by the left normal
     * {@code (-sin h, cos h)}.  For a right turn the offset is
     * reversed.</p>
     *
     * @param seg the arc
     * @return {@code {cx, cy}} of the arc's centre
     */
    private double[] arcCentre(Segment seg) {
        return new double[]{
                seg.x - seg.direction * seg.radius * Math.sin(seg.heading),
                seg.y + seg.direction * seg.radius * Math.cos(seg.heading)};
    }

    private double arcAngle(Segment seg, double x, double y) {
        double[] c = arcCentre(seg);

        double angle = Math.atan2(y - c[1], x - c[0]);
        double phi0 = seg.heading - seg.direction * Math.PI / 2;

        double rel = angle - phi0;
        while (rel > Math.PI) {
            rel -= 2 * Math.PI;
        }
        while (rel < -Math.PI) {
            rel += 2 * Math.PI;
        }
        return rel;
    }

    /**
     * The position of a point on an arc.
     *
     * @param seg   the arc
     * @param delta the signed angle from the arc's start
     * @return {@code {x, y, heading}}
     */
    private double[] arcPoint(Segment seg, double delta) {
        double heading = seg.heading + delta;
        double[] c = arcCentre(seg);

        double x = c[0] + seg.direction * seg.radius * Math.sin(heading);
        double y = c[1] - seg.direction * seg.radius * Math.cos(heading);
        return new double[]{x, y, heading};
    }

    /**
     * The <em>signed</em> distance from a point to the track's centre line.
     *
     * <p>Positive means the point is to the <em>left</em> of the centre
     * line, negative to the right.</p>
     *
     * <p>★ A driving policy needs the sign: without it the car cannot tell
     * whether it has drifted left or right, and so cannot steer back.  The
     * unsigned {@link #distanceToCenter} is only useful for deciding
     * whether the car is still on the track.</p>
     *
     * <p>The sign is taken with respect to the local tangent of the
     * centre line, so on a left-hand curve a positive value means the car
     * is on the inside of the corner.</p>
     *
     * @param x the point's x coordinate
     * @param y the point's y coordinate
     * @return the signed distance to the centre line (m)
     */
    public double signedDistanceToCenter(double x, double y) {
        double[] cp = closestPoint(x, y);

        // The left normal of the centre line's tangent.
        double nx = -Math.sin(cp[2]);
        double ny = Math.cos(cp[2]);

        // The offset from the closest point to the query point.
        double ox = x - cp[0];
        double oy = y - cp[1];

        return ox * nx + oy * ny;
    }

    /**
     * The distance from a point to the track's centre line.
     *
     * <p>The point is projected onto every segment and the closest
     * projection wins.  The returned distance is signed: negative means the
     * point is on the inside of a curve, positive on the outside — but the
     * sign is not meaningful for a straight, so the environment only uses
     * the magnitude.</p>
     *
     * @param x the point's x coordinate
     * @param y the point's y coordinate
     * @return the distance to the centre line (m)
     */
    public double distanceToCenter(double x, double y) {
        double best = Double.MAX_VALUE;

        for (Segment seg : segments) {
            double d;
            if (seg.isStraight()) {
                // The perpendicular distance to the infinite line.
                double dx = x - seg.x;
                double dy = y - seg.y;
                double proj = dx * Math.cos(seg.heading) + dy * Math.sin(seg.heading);
                double perp = -dx * Math.sin(seg.heading) + dy * Math.cos(seg.heading);
                // Only consider the projection if it lies within the segment.
                if (proj >= 0 && proj <= seg.length) {
                    d = Math.abs(perp);
                } else {
                    // Beyond the end — use the distance to the endpoint.
                    double ex = seg.x + seg.length * Math.cos(seg.heading);
                    double ey = seg.y + seg.length * Math.sin(seg.heading);
                    d = Math.hypot(x - ex, y - ey);
                }
            } else {
                // The distance to the arc's centre, compared to the radius.
                // ★ Use the SAME centre formula as `arcAngle` and
                //   `arcPoint` — `arcCentre` — otherwise the two disagree
                //   and the arc reports the distance to the complementary
                //   arc instead.
                double[] c = arcCentre(seg);
                double dist = Math.hypot(x - c[0], y - c[1]);

                // The signed sweep of the arc, in the arc's direction.
                double sweep = seg.direction * seg.length / seg.radius;
                double rel = arcAngle(seg, x, y);

                // Is the point's angle within the arc's sweep?
                boolean within = seg.direction > 0
                        ? (rel >= 0 && rel <= sweep)
                        : (rel <= 0 && rel >= sweep);

                if (within) {
                    d = Math.abs(dist - seg.radius);
                } else {
                    // The point is beyond the arc — use the distance to the
                    // nearer end point of the arc.
                    double[] p0 = arcPoint(seg, 0);
                    double[] p1 = arcPoint(seg, sweep);
                    d = Math.min(Math.hypot(x - p0[0], y - p0[1]),
                            Math.hypot(x - p1[0], y - p1[1]));
                }
            }

            if (d < best) {
                best = d;
            }
        }

        return best;
    }

    /**
     * The closest point on the centre line to the given point.
     *
     * @param x the point's x coordinate
     * @param y the point's y coordinate
     * @return {@code {x, y, heading, s}} of the closest centre-line point
     */
    public double[] closestPoint(double x, double y) {
        double best = Double.MAX_VALUE;
        double[] bestPose = new double[]{startX, startY, startHeading, 0};

        double consumed = 0;
        for (Segment seg : segments) {
            double candidateX, candidateY, candidateHeading, candidateS;

            if (seg.isStraight()) {
                double dx = x - seg.x;
                double dy = y - seg.y;
                double proj = dx * Math.cos(seg.heading) + dy * Math.sin(seg.heading);
                double clamped = Math.max(0, Math.min(seg.length, proj));
                candidateX = seg.x + clamped * Math.cos(seg.heading);
                candidateY = seg.y + clamped * Math.sin(seg.heading);
                candidateHeading = seg.heading;
                candidateS = consumed + clamped;
            } else {
                double sweep = seg.direction * seg.length / seg.radius;
                double rel = arcAngle(seg, x, y);

                // Clamp the relative angle to the arc's sweep.
                double clampedRel;
                if (seg.direction > 0) {
                    clampedRel = Math.max(0, Math.min(sweep, rel));
                } else {
                    clampedRel = Math.min(0, Math.max(sweep, rel));
                }
                double[] p = arcPoint(seg, clampedRel);
                candidateX = p[0];
                candidateY = p[1];
                candidateHeading = p[2];
                candidateS = consumed + Math.abs(clampedRel) * seg.radius;
            }

            double d = Math.hypot(x - candidateX, y - candidateY);
            if (d < best) {
                best = d;
                bestPose = new double[]{candidateX, candidateY, candidateHeading, candidateS};
            }

            consumed += seg.length;
        }

        return bestPose;
    }

    /**
     * Whether the given point is on the asphalt.
     *
     * @param x the point's x coordinate
     * @param y the point's y coordinate
     * @return true if the point is within the track's half-width
     */
    public boolean isOnTrack(double x, double y) {
        return distanceToCenter(x, y) <= halfWidth;
    }
}
