/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Bullet3's GJK (Gilbert-Johnson-Keerthi) convex-
 * collision algorithm and EPA (Expanding Polytope Algorithm) penetration
 * depth computation.
 */
package org.bytedeco.pytorch.rl.bullet3.narrowphase;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/**
 * GJK + EPA implementation. Given two convex support functions and their
 * shape radii, decides whether they intersect and, if so, the minimum
 * penetration vector.
 *
 * <p>The Java port mirrors the structure of Bullet3's {@code btGjkEpa2}:
 * a generic 3-simplex search for GJK, followed by EPA to refine the
 * penetration depth and direction.</p>
 */
public final class btGjkEpa2 {

    /** Input parameters. */
    public static final class Input {
        public btSupportFunc m_shapeA;
        public btSupportFunc m_shapeB;
        public btVector3 m_transformA_origin = new btVector3();
        public btVector3 m_transformB_origin = new btVector3();
        public double m_radiusA;
        public double m_radiusB;
    }

    /** Output of {@link #run}. */
    public static final class Output {
        public enum Status { SEPARATED, CONTACT, PENETRATING, FAILED }
        public Status status = Status.FAILED;
        public btVector3 normal = new btVector3();      // points from B to A
        public btVector3 pointOnA = new btVector3();   // closest point on A
        public btVector3 pointOnB = new btVector3();   // closest point on B
        public double depth;
    }

    /** Functional interface for a shape's support function in local space. */
    @FunctionalInterface
    public interface btSupportFunc {
        btVector3 localSupport(btVector3 direction, btVector3 out);
    }

    private final Simplex m_simplex = new Simplex();

    public Output run(Input in) {
        Output out = new Output();
        // Minkowski difference support = supportA(d) - supportB(-d).
        MinkowskiDiffShape md = new MinkowskiDiffShape(in);
        GjkResult gjk = gjk(md, in.m_radiusA + in.m_radiusB);
        if (gjk.status == GjkStatus.SEPARATED) {
            out.status = Output.Status.SEPARATED;
            return out;
        }
        if (gjk.status == GjkStatus.FAILED) {
            out.status = Output.Status.FAILED;
            return out;
        }
        // EPA only refines penetrating contacts.
        EpaResult epa = epa(md, gjk);
        if (epa.status == EpaStatus.FAILED) {
            out.status = Output.Status.CONTACT;
            out.normal.setValue(gjk.direction);
            out.normal.normalize();
            out.depth = 0.0;
        } else {
            out.status = Output.Status.PENETRATING;
            out.normal.setValue(epa.normal);
            out.pointOnA.setValue(epa.pointA);
            out.pointOnB.setValue(epa.pointB);
            out.depth = epa.depth;
        }
        return out;
    }

    // ---- GJK ----

    private enum GjkStatus { SEPARATED, CONTACT, PENETRATING, FAILED }

    private static final class GjkResult {
        GjkStatus status;
        final btVector3 direction = new btVector3();
        final Simplex simplex = new Simplex();
    }

    private GjkResult gjk(MinkowskiDiffShape md, double margin) {
        GjkResult r = new GjkResult();
        r.status = GjkStatus.FAILED;

        // Initial direction: arbitrary (use 1,0,0).
        btVector3 d = new btVector3(1, 0, 0);
        btVector3 p = support(md, d, new btVector3());
        if (p.length2() < 1e-20) {
            r.direction.setValue(1, 0, 0);
            return r;
        }
        m_simplex.reset();
        m_simplex.add(p);
        r.direction.setValue(p).negate();

        final int maxIter = 50;
        for (int iter = 0; iter < maxIter; iter++) {
            if (r.direction.length2() < 1e-20) {
                r.status = GjkStatus.PENETRATING;
                break;
            }
            btVector3 a = support(md, r.direction, new btVector3());
            if (a.dot(r.direction) < 0) {
                r.status = GjkStatus.SEPARATED;
                return r;
            }
            m_simplex.add(a);
            if (doSimplex(r, md)) {
                if (r.direction.length2() < margin * margin) {
                    r.status = GjkStatus.CONTACT;
                } else {
                    r.status = GjkStatus.PENETRATING;
                }
                return r;
            }
        }
        return r;
    }

    /** Performs the closest-point case analysis and updates r.direction. */
    private boolean doSimplex(GjkResult r, MinkowskiDiffShape md) {
        switch (m_simplex.size()) {
            case 2: return doSimplexLine(r);
            case 3: return doSimplexTriangle(r);
            case 4: return doSimplexTetrahedron(r);
            default: return false;
        }
    }

    private boolean doSimplexLine(GjkResult r) {
        btVector3 a = m_simplex.get(0);
        btVector3 b = m_simplex.get(1);
        btVector3 ab = b.copy().sub(a);
        btVector3 ao = a.copy().negate();
        if (sameDirection(ab, ao)) {
            r.direction.setValue(ab).cross(ao).cross(ab);
        } else {
            m_simplex.remove(1);
            r.direction.setValue(ao);
        }
        return false;
    }

    private boolean doSimplexTriangle(GjkResult r) {
        btVector3 a = m_simplex.get(0);
        btVector3 b = m_simplex.get(1);
        btVector3 c = m_simplex.get(2);
        btVector3 ab = b.copy().sub(a);
        btVector3 ac = c.copy().sub(a);
        btVector3 ao = a.copy().negate();
        btVector3 abc = ab.copy().cross(ac);
        if (sameDirection(abc.cross(ac), ao)) {
            m_simplex.remove(1); // remove B
            if (sameDirection(ac, ao)) {
                r.direction.setValue(ac).cross(ao).cross(ac);
            } else {
                m_simplex.remove(1); // remove C
                r.direction.setValue(ab).cross(ao).cross(ab);
            }
        } else {
            if (sameDirection(ab.cross(abc), ao)) {
                m_simplex.remove(1); // remove C, keep A,B
                r.direction.setValue(ab).cross(ao).cross(ab);
            } else {
                m_simplex.remove(2); // remove B
                if (sameDirection(abc, ao)) {
                    r.direction.setValue(abc);
                } else {
                    m_simplex.remove(0); // remove A, keep B,C
                    r.direction.setValue(ac.copy().cross(ab)).cross(ac.copy().cross(ab)).negate();
                    // simpler: just point towards a (which is now removed)
                    btVector3 na = m_simplex.get(0).copy().negate();
                    r.direction.setValue(na);
                }
            }
        }
        return false;
    }

    private boolean doSimplexTetrahedron(GjkResult r) {
        btVector3 a = m_simplex.get(0);
        btVector3 b = m_simplex.get(1);
        btVector3 c = m_simplex.get(2);
        btVector3 d = m_simplex.get(3);
        btVector3 ab = b.copy().sub(a);
        btVector3 ac = c.copy().sub(a);
        btVector3 ad = d.copy().sub(a);
        btVector3 ao = a.copy().negate();
        btVector3 abc = ab.copy().cross(ac);
        btVector3 acd = ac.copy().cross(ad);
        btVector3 adb = ad.copy().cross(ab);

        if (sameDirection(abc, ao)) {
            // Origin is in the abc face.
            m_simplex.remove(3); // drop d
            return doSimplexTriangle(r);
        }
        if (sameDirection(acd, ao)) {
            m_simplex.remove(1); // drop b
            return doSimplexTriangle(r);
        }
        if (sameDirection(adb, ao)) {
            m_simplex.remove(2); // drop c
            return doSimplexTriangle(r);
        }
        // Origin is inside tetrahedron.
        return true;
    }

    private static boolean sameDirection(btVector3 a, btVector3 b) {
        return a.dot(b) > 0;
    }

    // ---- EPA ----

    private enum EpaStatus { FAILED, PENETRATING }

    private static final class EpaResult {
        EpaStatus status;
        final btVector3 normal = new btVector3();
        final btVector3 pointA = new btVector3();
        final btVector3 pointB = new btVector3();
        double depth;
    }

    /**
     * The Expanding Polytope Algorithm.
     *
     * <p>★ V2: this used to be a placeholder that reused the GJK witness
     * direction and a single support-point projection.  For deeply
     * overlapping shapes that produced a completely wrong contact normal
     * (e.g. {@code (0,1,0)} for two spheres that touch along the x axis) and
     * an absurd penetration depth, which made the sequential-impulse solver
     * launch the bodies across the world.</p>
     *
     * <p>The implementation is the standard Bullet3 EPA:</p>
     * <ol>
     *   <li>build a tetrahedron around the origin from the GJK simplex
     *       (expanded with support points if it is degenerate),</li>
     *   <li>repeatedly find the face closest to the origin, query the
     *       support point along that face's normal and expand the polytope
     *       when the support point lies outside the face,</li>
     *   <li>the closest face's distance is the penetration depth and its
     *       normal is the minimum translation vector.</li>
     * </ol>
     */
    private EpaResult epa(MinkowskiDiffShape md, GjkResult gjk) {
        EpaResult r = new EpaResult();
        r.status = EpaStatus.FAILED;

        // ---- 1. Build the initial polytope -------------------------------
        List<btVector3> verts = new ArrayList<>();
        for (int i = 0; i < gjk.simplex.size(); i++) {
            verts.add(gjk.simplex.get(i).copy());
        }
        if (verts.size() < 4) {
            // The GJK simplex is degenerate — expand it with support points
            // along independent directions until a tetrahedron forms.
            double[][] seeds = {
                {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}
            };
            for (double[] sd : seeds) {
                if (verts.size() >= 4) break;
                btVector3 dir = new btVector3(sd[0], sd[1], sd[2]);
                btVector3 p = support(md, dir, new btVector3());
                boolean duplicate = false;
                for (btVector3 v : verts) {
                    if (v.copy().sub(p).length2() < 1e-18) { duplicate = true; break; }
                }
                if (!duplicate) verts.add(p);
            }
        }
        if (verts.size() < 4) {
            // Still degenerate: fall back to the witness direction.
            r.normal.setValue(gjk.direction);
            if (r.normal.length2() < 1e-20) r.normal.setValue(0, 1, 0);
            else r.normal.normalize();
            btVector3 sup = support(md, r.normal, new btVector3());
            r.depth = -sup.dot(r.normal);
            r.pointA.setValue(md.lastSupportA(new btVector3())).add(md.input.m_transformA_origin);
            r.pointB.setValue(md.lastSupportB(new btVector3())).add(md.input.m_transformB_origin);
            r.status = EpaStatus.PENETRATING;
            return r;
        }

        // Orient the tetrahedron so that the origin is inside it.
        if (signedVolume(verts.get(0), verts.get(1), verts.get(2), verts.get(3)) < 0) {
            btVector3 tmp = verts.get(0);
            verts.set(0, verts.get(1));
            verts.set(1, tmp);
        }

        // The four faces of the initial tetrahedron, wound so that their
        // normals point away from the origin.
        List<int[]> faces = new ArrayList<>();
        faces.add(new int[]{0, 1, 2});
        faces.add(new int[]{0, 2, 3});
        faces.add(new int[]{0, 3, 1});
        faces.add(new int[]{1, 3, 2});

        // ---- 2. Expand the polytope ---------------------------------------
        final int maxIter = 64;
        final int maxVerts = 64;
        btVector3 bestNormal = new btVector3(0, 1, 0);
        double bestDistance = Double.MAX_VALUE;

        for (int iter = 0; iter < maxIter; iter++) {
            // Find the face closest to the origin.
            int bestFace = -1;
            btVector3 faceNormal = new btVector3();
            double faceDistance = Double.MAX_VALUE;
            for (int f = 0; f < faces.size(); f++) {
                int[] face = faces.get(f);
                btVector3 a = verts.get(face[0]);
                btVector3 b = verts.get(face[1]);
                btVector3 c = verts.get(face[2]);
                btVector3 n = b.copy().sub(a).cross(c.copy().sub(a));
                double len = n.length();
                if (len < 1e-14) continue;
                n.mul(1.0 / len);
                double d = n.dot(a);
                if (d < 0) {
                    // The face must point away from the origin.
                    n.negate();
                    d = -d;
                }
                if (d < faceDistance) {
                    faceDistance = d;
                    faceNormal.setValue(n);
                    bestFace = f;
                }
            }
            if (bestFace < 0) break;

            bestNormal.setValue(faceNormal);
            bestDistance = faceDistance;

            // Query the support point along the face normal.
            btVector3 sup = support(md, faceNormal, new btVector3());
            double supDist = sup.dot(faceNormal);

            // Convergence: the support point does not lie outside the face.
            if (supDist - faceDistance < 1e-6 || verts.size() >= maxVerts) {
                break;
            }

            // Remove the faces that are visible from the new vertex and
            // replace them with the three faces that connect the new vertex
            // to the horizon edges.
            int[] best = faces.get(bestFace);
            List<int[]> newFaces = new ArrayList<>();
            for (int[] face : faces) {
                if (sharesVertex(face, best)) continue;
                newFaces.add(face);
            }
            // The horizon consists of the edges of `best` that are shared by
            // exactly one surviving face.
            int[] horizon = findHorizon(faces, best, newFaces);
            if (horizon == null) break;   // non-convex polytope — give up
            int vi = verts.size();
            verts.add(sup);
            for (int e = 0; e < horizon.length; e += 2) {
                newFaces.add(new int[]{horizon[e], horizon[e + 1], vi});
            }
            faces = newFaces;
        }

        // ---- 3. Report the closest face ------------------------------------
        r.normal.setValue(bestNormal);
        if (r.normal.length2() < 1e-20) {
            r.normal.setValue(gjk.direction);
            if (r.normal.length2() < 1e-20) r.normal.setValue(0, 1, 0);
            else r.normal.normalize();
        } else {
            r.normal.normalize();
        }
        r.depth = bestDistance;

        // The witness points on A and B are the support points along the
        // contact normal.
        support(md, r.normal, new btVector3());
        r.pointA.setValue(md.lastSupportA(new btVector3())).add(md.input.m_transformA_origin);
        r.pointB.setValue(md.lastSupportB(new btVector3())).add(md.input.m_transformB_origin);

        r.status = EpaStatus.PENETRATING;
        return r;
    }

    /** True when two faces share at least one vertex index. */
    private static boolean sharesVertex(int[] a, int[] b) {
        for (int x : a) {
            for (int y : b) {
                if (x == y) return true;
            }
        }
        return false;
    }

    /**
     * Find the horizon edges of the face {@code best}: the edges that are
     * shared with a surviving (non-visible) face.
     *
     * @return the horizon as a flat list of vertex indices
     *         {@code [e0, e1, e2, e3, ...]}, or {@code null} when the
     *         polytope is not convex
     */
    private static int[] findHorizon(List<int[]> allFaces, int[] best, List<int[]> survivors) {
        int[] edges = {
            best[0], best[1],
            best[1], best[2],
            best[2], best[0]
        };
        List<Integer> horizon = new ArrayList<>();
        for (int e = 0; e < edges.length; e += 2) {
            int u = edges[e], v = edges[e + 1];
            boolean hasSurvivor = false;
            for (int[] f : survivors) {
                boolean hasU = false, hasV = false;
                for (int x : f) {
                    if (x == u) hasU = true;
                    if (x == v) hasV = true;
                }
                if (hasU && hasV) { hasSurvivor = true; break; }
            }
            if (hasSurvivor) {
                horizon.add(u);
                horizon.add(v);
            }
        }
        if (horizon.size() < 6 || horizon.size() % 2 != 0) return null;
        int[] out = new int[horizon.size()];
        for (int i = 0; i < out.length; i++) out[i] = horizon.get(i);
        return out;
    }

    /** Signed volume of the tetrahedron {@code (a, b, c, d)} (six times the volume). */
    private static double signedVolume(btVector3 a, btVector3 b, btVector3 c, btVector3 d) {
        btVector3 ab = b.copy().sub(a);
        btVector3 ac = c.copy().sub(a);
        btVector3 ad = d.copy().sub(a);
        return ab.cross(ac).dot(ad);
    }

    // ---- Helpers ----

    private static btVector3 support(MinkowskiDiffShape md, btVector3 d, btVector3 out) {
        return md.support(d, out);
    }

    /**
     * Maintains the Minkowski difference A - B in two stages:
     * supportA(direction) - supportB(-direction).
     */
    private static final class MinkowskiDiffShape {
        final Input input;
        private btVector3 m_lastA = new btVector3();
        private btVector3 m_lastB = new btVector3();

        MinkowskiDiffShape(Input in) { input = in; }

        btVector3 support(btVector3 d, btVector3 out) {
            btVector3 negD = d.copy().negate();
            btVector3 localA = input.m_shapeA.localSupport(d, new btVector3());
            btVector3 localB = input.m_shapeB.localSupport(negD, new btVector3());
            m_lastA.setValue(localA);
            m_lastB.setValue(localB);
            // minkowski difference A - B
            out.set(
                localA.x() + input.m_transformA_origin.x()
                    - (localB.x() + input.m_transformB_origin.x()),
                localA.y() + input.m_transformA_origin.y()
                    - (localB.y() + input.m_transformB_origin.y()),
                localA.z() + input.m_transformA_origin.z()
                    - (localB.z() + input.m_transformB_origin.z()));
            return out;
        }

        btVector3 lastSupportA(btVector3 out) { out.setValue(m_lastA); return out; }
        btVector3 lastSupportB(btVector3 out) { out.setValue(m_lastB); return out; }
    }

    /** A bounded-size dynamic 3D point set used by GJK. */
    private static final class Simplex {
        private final btVector3[] pts = new btVector3[] {
            new btVector3(), new btVector3(), new btVector3(), new btVector3()
        };
        private int n = 0;

        void reset() { n = 0; }
        int size() { return n; }
        void add(btVector3 p) { pts[n++].setValue(p); }
        void remove(int i) {
            for (int k = i; k < n - 1; k++) pts[k].setValue(pts[k + 1]);
            n--;
        }
        btVector3 get(int i) { return pts[i]; }
    }
}