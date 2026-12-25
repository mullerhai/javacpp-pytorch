package org.bytedeco.pytorch.data.multimodal;

import org.bytedeco.pytorch.data.multimodal.MeshData;
import java.io.*;
import java.nio.file.*;
import java.util.*;

/**
 * Enterprise-grade self-test suite for {@link MeshData}.
 *
 * <p>Run with:</p>
 * <pre>
 *   mvn -q exec:java -Dexec.mainClass=org.bytedeco.pytorch.data.multimodal.MeshDataTest
 * </pre>
 *
 * <p>Covers the OBJ/PLY/STL/OFF readers and writers, the vertex welding, the
 * quadric-error-metric decimation and the DataFrame integration.</p>
 */
public final class MeshDataTest {
    static int fails = 0;
    static void check(String name, boolean ok, String detail) {
        System.out.println((ok ? "PASS " : "FAIL ") + name + (detail.isEmpty() ? "" : " :: " + detail));
        if (!ok) fails++;
    }
    static String tmp(String n) { return "/tmp/mesh_" + n; }

    public static void main(String[] args) throws Exception {
        // A unit cube: 8 vertices, 12 triangles.
        float[][] verts = {
            {0,0,0},{1,0,0},{1,1,0},{0,1,0},
            {0,0,1},{1,0,1},{1,1,1},{0,1,1}
        };
        int[][] faces = {
            {0,3,2},{0,2,1},   // bottom
            {4,5,6},{4,6,7},   // top
            {0,1,5},{0,5,4},   // front
            {1,2,6},{1,6,5},   // right
            {2,3,7},{2,7,6},   // back
            {3,0,4},{3,4,7}    // left
        };
        MeshData cube = new MeshData(verts, faces);
        check("cube vertex count", cube.numVertices() == 8, "" + cube.numVertices());
        check("cube face count", cube.numFaces() == 12, "" + cube.numFaces());
        check("cube surface area = 6", Math.abs(cube.surfaceArea() - 6f) < 1e-4, "" + cube.surfaceArea());
        check("cube volume = 1", Math.abs(cube.volume() - 1f) < 1e-4, "" + cube.volume());
        float[] bb = cube.getBoundingBox();
        check("cube bbox", bb[0]==0&&bb[1]==0&&bb[2]==0&&bb[3]==1&&bb[4]==1&&bb[5]==1, Arrays.toString(bb));
        float[] c = cube.centroid();
        check("cube centroid = 0.5", Math.abs(c[0]-0.5f)<1e-6 && Math.abs(c[1]-0.5f)<1e-6 && Math.abs(c[2]-0.5f)<1e-6, Arrays.toString(c));

        // Vertex normals: every cube vertex should have a normalised normal.
        cube.computeVertexNormals();
        for (int v = 0; v < cube.numVertices(); v++) {
            float[] n = cube.vertexNormal(v);
            float len = (float) Math.sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
            if (Math.abs(len - 1f) > 1e-4) { check("normal " + v + " normalised", false, "" + len); break; }
        }
        check("all cube normals normalised", true, "");

        // ---- OBJ round trip ----
        String objPath = tmp("cube.obj");
        cube.toObj(objPath);
        MeshData objRead = MeshData.fromObj(objPath);
        check("OBJ vertex count", objRead.numVertices() == 8, "" + objRead.numVertices());
        check("OBJ face count", objRead.numFaces() == 12, "" + objRead.numFaces());
        check("OBJ volume preserved", Math.abs(objRead.volume() - 1f) < 1e-4, "" + objRead.volume());
        double vErr = 0;
        for (int v = 0; v < 8; v++)
            for (int k = 0; k < 3; k++)
                vErr = Math.max(vErr, Math.abs(objRead.vertex(v)[k] - verts[v][k]));
        check("OBJ vertices preserved", vErr < 1e-5, "err=" + vErr);

        // OBJ with a quad (polygon) -> fan triangulation
        String quadPath = tmp("quad.obj");
        try (PrintWriter w = new PrintWriter(quadPath)) {
            w.println("v 0 0 0");
            w.println("v 1 0 0");
            w.println("v 1 1 0");
            w.println("v 0 1 0");
            w.println("f 1 2 3 4");
        }
        MeshData quad = MeshData.fromObj(quadPath);
        check("OBJ quad -> 2 triangles", quad.numFaces() == 2, "" + quad.numFaces());
        check("OBJ quad area = 1", Math.abs(quad.surfaceArea() - 1f) < 1e-5, "" + quad.surfaceArea());

        // OBJ with negative (relative) indices
        String negPath = tmp("neg.obj");
        try (PrintWriter w = new PrintWriter(negPath)) {
            w.println("v 0 0 0");
            w.println("v 1 0 0");
            w.println("v 0 1 0");
            w.println("f -3 -2 -1");
        }
        MeshData neg = MeshData.fromObj(negPath);
        check("OBJ negative indices resolved", neg.numFaces() == 1
              && neg.face(0)[0] == 0 && neg.face(0)[1] == 1 && neg.face(0)[2] == 2,
              neg.numFaces() > 0 ? Arrays.toString(neg.face(0)) : "no faces");

        // ---- PLY ASCII round trip ----
        String plyPath = tmp("cube.ply");
        cube.toPly(plyPath, false);
        MeshData plyRead = MeshData.fromPly(plyPath);
        check("PLY(ascii) vertex count", plyRead.numVertices() == 8, "" + plyRead.numVertices());
        check("PLY(ascii) face count", plyRead.numFaces() == 12, "" + plyRead.numFaces());
        check("PLY(ascii) volume preserved", Math.abs(plyRead.volume() - 1f) < 1e-3, "" + plyRead.volume());
        check("PLY(ascii) normals read back", Math.abs(plyRead.vertexNormal(0)[0]) > 0
              || Math.abs(plyRead.vertexNormal(0)[1]) > 0 || Math.abs(plyRead.vertexNormal(0)[2]) > 0,
              Arrays.toString(plyRead.vertexNormal(0)));

        // ---- PLY binary round trip ----
        String plyBin = tmp("cube_bin.ply");
        cube.toPly(plyBin, true);
        MeshData plyBinRead = MeshData.fromPly(plyBin);
        check("PLY(binary) vertex count", plyBinRead.numVertices() == 8, "" + plyBinRead.numVertices());
        check("PLY(binary) face count", plyBinRead.numFaces() == 12, "" + plyBinRead.numFaces());
        check("PLY(binary) volume preserved", Math.abs(plyBinRead.volume() - 1f) < 1e-3, "" + plyBinRead.volume());

        // PLY with an EXTRA property (a property the naive reader ignores) --
        // this is the bug the original implementation had.
        String extraPly = tmp("extra.ply");
        try (PrintWriter w = new PrintWriter(extraPly)) {
            w.println("ply");
            w.println("format ascii 1.0");
            w.println("element vertex 2");
            w.println("property float x");
            w.println("property float y");
            w.println("property float z");
            w.println("property float quality");
            w.println("element face 1");
            w.println("property list uchar int vertex_indices");
            w.println("end_header");
            w.println("0 0 0 0.5");
            w.println("1 1 1 0.25");
            w.println("3 0 1 0");
        }
        MeshData extra = MeshData.fromPly(extraPly);
        check("PLY extra property: vertex count", extra.numVertices() == 2, "" + extra.numVertices());
        check("PLY extra property: positions correct",
              Math.abs(extra.vertex(1)[0]-1f)<1e-6 && Math.abs(extra.vertex(1)[1]-1f)<1e-6
              && Math.abs(extra.vertex(1)[2]-1f)<1e-6,
              Arrays.toString(extra.vertex(1)));
        check("PLY extra property: face count", extra.numFaces() == 1, "" + extra.numFaces());
        check("PLY extra property: face indices", Arrays.equals(extra.face(0), new int[]{0,1,0}),
              Arrays.toString(extra.face(0)));

        // ---- STL round trip ----
        String stlPath = tmp("cube.stl");
        cube.toStl(stlPath, false);
        MeshData stlRead = MeshData.fromStl(stlPath);
        check("STL(ascii) face count", stlRead.numFaces() == 12, "" + stlRead.numFaces());
        check("STL(ascii) volume preserved", Math.abs(stlRead.volume() - 1f) < 1e-3, "" + stlRead.volume());

        String stlBin = tmp("cube_bin.stl");
        cube.toStl(stlBin, true);
        MeshData stlBinRead = MeshData.fromStl(stlBin);
        check("STL(binary) face count", stlBinRead.numFaces() == 12, "" + stlBinRead.numFaces());
        check("STL(binary) volume preserved", Math.abs(stlBinRead.volume() - 1f) < 1e-3, "" + stlBinRead.volume());

        // A binary STL that happens to start with "solid" must still be read as binary.
        byte[] raw = Files.readAllBytes(Path.of(stlBin));
        raw[0] = 's'; raw[1] = 'o'; raw[2] = 'l'; raw[3] = 'i'; raw[4] = 'd';
        String tricky = tmp("tricky.stl");
        Files.write(Path.of(tricky), raw);
        check("STL binary detection survives a 'solid' prefix",
              MeshData.fromStl(tricky).numFaces() == 12, "" + MeshData.fromStl(tricky).numFaces());

        // ---- vertex welding ----
        // A cube with duplicated vertices (3 per face) should weld down to 8.
        List<float[]> dv = new ArrayList<>();
        List<int[]> df = new ArrayList<>();
        for (int[] f : faces) {
            int base = dv.size();
            for (int vi : f) dv.add(verts[vi]);
            df.add(new int[]{base, base+1, base+2});
        }
        MeshData dup = new MeshData(dv.toArray(new float[0][]), df.toArray(new int[0][]));
        check("duplicated mesh has 36 vertices", dup.numVertices() == 36, "" + dup.numVertices());
        int removed = dup.weldVertices(1e-5);
        check("welding removes 28 vertices", removed == 28, "removed=" + removed);
        check("welded mesh has 8 vertices", dup.numVertices() == 8, "" + dup.numVertices());
        check("welded mesh keeps 12 faces", dup.numFaces() == 12, "" + dup.numFaces());
        check("welded mesh volume preserved", Math.abs(dup.volume() - 1f) < 1e-3, "" + dup.volume());
        // Welding must be idempotent.
        check("welding is idempotent", dup.weldVertices(1e-5) == 0, "" + dup.weldVertices(1e-5));

        // ---- remove unused vertices ----
        MeshData sparse = new MeshData(
            new float[][]{{0,0,0},{1,0,0},{0,1,0},{9,9,9}},
            new int[][]{{0,1,2}});
        check("removeUnusedVertices removes 1", sparse.removeUnusedVertices() == 1, "");
        check("sparse now has 3 vertices", sparse.numVertices() == 3, "" + sparse.numVertices());
        check("sparse face reindexed", Arrays.equals(sparse.face(0), new int[]{0,1,2}), Arrays.toString(sparse.face(0)));

        // ---- remove invalid faces ----
        MeshData bad = new MeshData(new float[][]{{0,0,0},{1,0,0},{0,1,0}},
                                    new int[][]{{0,1,2},{0,1,99}});
        check("removeInvalidFaces removes 1", bad.removeInvalidFaces() == 1, "");
        check("bad now has 1 face", bad.numFaces() == 1, "" + bad.numFaces());

        // ---- OFF round trip ----
        String offPath = tmp("cube.off");
        cube.toOff(offPath);
        MeshData offRead = MeshData.fromOff(offPath);
        check("OFF vertex count", offRead.numVertices() == 8, "" + offRead.numVertices());
        check("OFF face count", offRead.numFaces() == 12, "" + offRead.numFaces());
        check("OFF volume preserved", Math.abs(offRead.volume() - 1f) < 1e-3, "" + offRead.volume());

        // ---- DataFrame integration ----
        org.bytedeco.pytorch.dataframe.DataFrame vdf = cube.toDataFrame();
        check("vertex DataFrame row count", vdf.rowCount() == 8, "" + vdf.rowCount());
        check("vertex DataFrame has x column", vdf.hasColumn("x"), "");
        MeshData back = MeshData.fromDataFrame(vdf);
        check("DataFrame round trip vertex count", back.numVertices() == 8, "" + back.numVertices());
        check("DataFrame round trip positions",
              Math.abs(back.vertex(3)[0]) < 1e-6 && Math.abs(back.vertex(3)[1]-1f) < 1e-6,
              Arrays.toString(back.vertex(3)));

        // ---- transform ----
        MeshData t = new MeshData(verts, faces);
        t.translate(1, 2, 3);
        check("translate moves the centroid",
              Math.abs(t.centroid()[0]-1.5f)<1e-6 && Math.abs(t.centroid()[1]-2.5f)<1e-6,
              Arrays.toString(t.centroid()));
        t.rotateZ(90);
        // Rotating (1.5, 2.5) by 90 deg CCW gives (-2.5, 1.5).
        check("rotateZ rotates the centroid by 90 deg",
              Math.abs(t.centroid()[0]+2.5f)<1e-4 && Math.abs(t.centroid()[1]-1.5f)<1e-4,
              Arrays.toString(t.centroid()));
        // The rotation must preserve the volume.
        check("rotateZ preserves the volume", Math.abs(t.volume()-1f)<1e-3, "" + t.volume());

        // ---- simplify ----
        MeshData simp = dup.simplify(0.5f);
        check("simplify reduces the vertex count", simp.numVertices() < 8, "" + simp.numVertices());
        check("simplify keeps a valid mesh", simp.numFaces() > 0, "" + simp.numFaces());
        // Decimating to an exact target must hit it.
        MeshData dec = cube.decimate(5);
        check("decimate hits the exact vertex target", dec.numVertices() == 5, "" + dec.numVertices());
        check("decimate keeps the mesh valid", dec.numFaces() > 0, "" + dec.numFaces());

        System.out.println(fails == 0 ? "\nALL PASS" : "\n" + fails + " FAILURES");
        if (fails > 0) System.exit(1);
    }
}
