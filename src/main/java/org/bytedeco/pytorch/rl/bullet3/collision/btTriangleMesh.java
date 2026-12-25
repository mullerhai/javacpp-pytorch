/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Simple triangle-indexed mesh data. Mirrors Bullet3's
 * {@code btTriangleMesh} just enough to drive {@link btTriangleMeshShape}.
 */
package org.bytedeco.pytorch.rl.bullet3.collision;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.bullet3.linearmath.btVector3;

/** Triangle-indexed mesh data store. */
public final class btTriangleMesh {

    private final List<btVector3> m_vertices = new ArrayList<>();
    private final List<int[]> m_indices = new ArrayList<>(); // each entry holds 3 vertex indices

    public void addTriangle(btVector3 v0, btVector3 v1, btVector3 v2) {
        int i0 = m_vertices.size();
        m_vertices.add(v0.copy());
        m_vertices.add(v1.copy());
        m_vertices.add(v2.copy());
        m_indices.add(new int[] { i0, i0 + 1, i0 + 2 });
    }

    public int getNumTriangles() { return m_indices.size(); }
    public int getNumVertices()  { return m_vertices.size(); }
    public List<btVector3> getVertices() { return m_vertices; }
    public List<int[]> getIndices() { return m_indices; }

    public void getTriangle(int i, btVector3 out0, btVector3 out1, btVector3 out2) {
        int[] idx = m_indices.get(i);
        out0.setValue(m_vertices.get(idx[0]));
        out1.setValue(m_vertices.get(idx[1]));
        out2.setValue(m_vertices.get(idx[2]));
    }

    public btVector3 getVertex(int i) { return m_vertices.get(i); }

    public btVector3 getLocalAabbMin() {
        if (m_vertices.isEmpty()) return new btVector3();
        btVector3 v = m_vertices.get(0);
        btVector3 r = new btVector3(v.x(), v.y(), v.z());
        for (int i = 1; i < m_vertices.size(); i++) {
            v = m_vertices.get(i);
            if (v.x() < r.x()) r.setX(v.x());
            if (v.y() < r.y()) r.setY(v.y());
            if (v.z() < r.z()) r.setZ(v.z());
        }
        return r;
    }

    public btVector3 getLocalAabbMax() {
        if (m_vertices.isEmpty()) return new btVector3();
        btVector3 v = m_vertices.get(0);
        btVector3 r = new btVector3(v.x(), v.y(), v.z());
        for (int i = 1; i < m_vertices.size(); i++) {
            v = m_vertices.get(i);
            if (v.x() > r.x()) r.setX(v.x());
            if (v.y() > r.y()) r.setY(v.y());
            if (v.z() > r.z()) r.setZ(v.z());
        }
        return r;
    }
}