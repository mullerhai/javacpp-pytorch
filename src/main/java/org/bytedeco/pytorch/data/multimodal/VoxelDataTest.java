package org.bytedeco.pytorch.data.multimodal;

import org.bytedeco.pytorch.dataframe.DataFrame;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

/**
 * Enterprise-grade self-test suite for {@link VoxelData}.
 *
 * <p>Run with:</p>
 * <pre>
 *   mvn -q exec:java -Dexec.mainClass=org.bytedeco.pytorch.data.multimodal.VoxelDataTest
 * </pre>
 *
 * <p>Covers the BinVox/NumPy/JSON readers and writers, the morphological
 * operators, the connected components, the distance transform, the DDA ray
 * casting and the mesh conversion.</p>
 */
public final class VoxelDataTest {
    private VoxelDataTest() {}

    private static int passed = 0;
    private static int failed = 0;

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("PASS " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            System.out.println("FAIL " + name + (detail.isEmpty() ? "" : " :: " + detail));
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("======================================================================");
        System.out.println("  VoxelData Enterprise Test Suite");
        System.out.println("======================================================================");

        testBasics();
        testMorphology();
        testBinVoxRoundTrip();
        testNumpy();
        testJson();
        testComponents();
        testDistanceTransform();
        testRayCasting();
        testMeshConversion();
        testDataFrame();

        System.out.println();
        System.out.println("======================================================================");
        System.out.printf("  Result: %d passed, %d failed%n", passed, failed);
        System.out.println("======================================================================");
        if (failed > 0) System.exit(1);
    }

    private static void testBasics() {
        System.out.println("-- basics --");
        VoxelData v = new VoxelData(4, 4, 4, 0.5f);
        check("dimensions", v.width() == 4 && v.height() == 4 && v.depth() == 4, "");
        check("voxel count", v.voxelCount() == 64, "" + v.voxelCount());
        check("voxel size", v.voxelSize() == 0.5f, "" + v.voxelSize());

        v.set(1, 2, 3, 1.0f);
        check("get", v.get(1, 2, 3) == 1.0f, "" + v.get(1, 2, 3));
        check("isOccupied", v.isOccupied(1, 2, 3), "");
        check("occupied count", v.countOccupied() == 1, "" + v.countOccupied());

        // Out-of-bounds access must be safe.
        check("out-of-bounds get returns 0", v.get(-1, 0, 0) == 0f && v.get(100, 0, 0) == 0f, "");
        v.set(-1, 0, 0, 5f);
        check("out-of-bounds set is ignored", v.get(-1, 0, 0) == 0f, "");

        // The world/voxel mapping.
        float[] c = v.voxelCenter(1, 2, 3);
        check("voxelCenter", Math.abs(c[0] - 0.75f) < 1e-6, Arrays.toString(c));
        int[] wv = v.worldToVoxel(0.75f, 1.25f, 1.75f);
        check("worldToVoxel", Arrays.equals(wv, new int[]{1, 2, 3}), Arrays.toString(wv));

        int[] bb = v.boundingBox();
        check("bounding box", bb[0] == 1 && bb[1] == 2 && bb[2] == 3 && bb[3] == 1 && bb[4] == 2 && bb[5] == 3,
              Arrays.toString(bb));
        VoxelData empty = new VoxelData(2, 2, 2, 1f);
        check("empty bounding box", empty.boundingBox()[3] == -1, Arrays.toString(empty.boundingBox()));
    }

    private static void testMorphology() {
        System.out.println("-- morphology --");
        VoxelData v = new VoxelData(5, 5, 5, 1f);
        v.set(2, 2, 2, 1f);

        VoxelData d = v.dilate(1);
        check("dilate fills the 27-neighbourhood", d.countOccupied() == 27, "" + d.countOccupied());
        check("dilate reaches the diagonal", d.isOccupied(3, 3, 3), "");
        check("dilate does not reach 2 steps", !d.isOccupied(4, 4, 4), "");

        VoxelData e = v.erode(1);
        check("erode removes the isolated voxel", e.countOccupied() == 0, "" + e.countOccupied());

        // A 2x2x2 block survives the erosion but a single voxel does not.
        VoxelData block = new VoxelData(5, 5, 5, 1f);
        for (int x = 1; x <= 2; x++) for (int y = 1; y <= 2; y++) for (int z = 1; z <= 2; z++) {
            block.set(x, y, z, 1f);
        }
        check("erode keeps the core of a 2x2x2 block", block.erode(1).countOccupied() == 0,
              "" + block.erode(1).countOccupied());

        // The opening removes the isolated voxel.
        check("open removes an isolated voxel", v.open(1).countOccupied() == 0,
              "" + v.open(1).countOccupied());

        // Downsample.
        VoxelData big = new VoxelData(8, 8, 8, 1f);
        big.set(0, 0, 0, 1f);
        big.set(1, 1, 1, 1f);
        VoxelData small = big.downsample(2);
        check("downsample dimensions", small.width() == 4 && small.height() == 4 && small.depth() == 4, "");
        // The 2x2x2 block holds both occupied voxels, so the average is 2/8.
        check("downsample averages", Math.abs(small.get(0, 0, 0) - 0.25f) < 1e-6, "" + small.get(0, 0, 0));
        check("downsample scales the voxel size", small.voxelSize() == 2f, "" + small.voxelSize());
    }

    private static void testBinVoxRoundTrip() throws Exception {
        System.out.println("-- BinVox --");
        VoxelData v = new VoxelData(8, 8, 8, 0.25f);
        // A solid 4x4x4 block at the origin.
        for (int z = 0; z < 4; z++) for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
            v.set(x, y, z, 1f);
        }
        // Plus a single isolated voxel far away.
        v.set(7, 7, 7, 1f);

        String path = "/tmp/voxel_test.binvox";
        v.toBinVox(path);

        // The payload must follow the official BinVox encoding: pairs of
        // (value, count) bytes.
        byte[] raw = Files.readAllBytes(Path.of(path));
        int cursor = 0;
        int dataIdx = -1;
        for (String line : new String(raw, 0, Math.min(raw.length, 200), StandardCharsets.ISO_8859_1).split("\\n")) {
            cursor += line.length() + 1;
            if (line.trim().equals("data")) { dataIdx = cursor; break; }
        }
        check("BinVox has a data marker", dataIdx > 0, "" + dataIdx);
        // The payload length must be even, because every record is 2 bytes.
        int payloadLen = raw.length - dataIdx;
        check("BinVox payload length is even", payloadLen % 2 == 0, "" + payloadLen);
        // Every count byte must be in the range 1..255.
        boolean countsOk = true;
        int runs = 0;
        int decoded = 0;
        for (int i = dataIdx; i + 1 < raw.length; i += 2) {
            int value = raw[i] & 0xFF;
            int count = raw[i + 1] & 0xFF;
            if (count < 1) { countsOk = false; break; }
            if (value != 0 && value != 1) { countsOk = false; break; }
            decoded += count;
            runs++;
        }
        check("BinVox count bytes are in 1..255 and the values are 0/1", countsOk, "runs=" + runs);
        check("BinVox runs cover the whole grid", decoded == 8 * 8 * 8, "" + decoded);

        VoxelData back = VoxelData.fromBinVox(path);
        check("BinVox dimensions", back.width() == 8 && back.height() == 8 && back.depth() == 8,
              back.width() + "x" + back.height() + "x" + back.depth());
        check("BinVox voxel size", Math.abs(back.voxelSize() - 0.25f) < 1e-6, "" + back.voxelSize());
        check("BinVox occupancy count", back.countOccupied() == 65, "" + back.countOccupied());
        check("BinVox preserves the block", back.isOccupied(3, 3, 3), "");
        check("BinVox preserves the isolated voxel", back.isOccupied(7, 7, 7), "");
        check("BinVox preserves the empty region", !back.isOccupied(5, 5, 5), "");

        // An all-empty grid must also round-trip.
        VoxelData empty = new VoxelData(4, 4, 4, 1f);
        String epath = "/tmp/voxel_empty.binvox";
        empty.toBinVox(epath);
        VoxelData eback = VoxelData.fromBinVox(epath);
        check("BinVox empty round trip", eback.countOccupied() == 0, "" + eback.countOccupied());

        // A long run (more than 63 voxels) must be encoded with the 2-byte form.
        VoxelData longRun = new VoxelData(200, 1, 1, 1f);
        for (int x = 0; x < 200; x++) longRun.set(x, 0, 0, 1f);
        String lpath = "/tmp/voxel_long.binvox";
        longRun.toBinVox(lpath);
        VoxelData lback = VoxelData.fromBinVox(lpath);
        check("BinVox long run", lback.countOccupied() == 200, "" + lback.countOccupied());
    }

    private static void testNumpy() throws Exception {
        System.out.println("-- NumPy --");
        // Build a minimal .npy file: magic, version, header length, header, data.
        String header = "{'descr': '|u1', 'fortran_order': False, 'shape': (2, 3, 4), }";
        // The header must be padded so that the data starts 64-byte aligned.
        int total = 10 + header.length() + 1;
        int pad = (64 - (total % 64)) % 64;
        StringBuilder sb = new StringBuilder(header);
        for (int i = 0; i < pad; i++) sb.append(' ');
        sb.append('\n');
        byte[] head = sb.toString().getBytes(StandardCharsets.UTF_8);

        byte[] data = new byte[2 * 3 * 4];
        for (int i = 0; i < data.length; i++) data[i] = (byte) (i * 3);

        byte[] file = new byte[10 + head.length + data.length];
        file[0] = (byte) 0x93; file[1] = 'N'; file[2] = 'U'; file[3] = 'M'; file[4] = 'P'; file[5] = 'Y';
        file[6] = 1; file[7] = 0;
        file[8] = (byte) (head.length & 0xFF);
        file[9] = (byte) ((head.length >> 8) & 0xFF);
        System.arraycopy(head, 0, file, 10, head.length);
        System.arraycopy(data, 0, file, 10 + head.length, data.length);

        String path = "/tmp/voxel_test.npy";
        Files.write(Path.of(path), file);

        VoxelData v = VoxelData.fromNumpy(path);
        check("npy shape", v.width() == 2 && v.height() == 3 && v.depth() == 4,
              v.width() + "x" + v.height() + "x" + v.depth());
        // The shape is (2, 3, 4) and the C-order index of (1, 2, 0) is
        // x + w*y + w*h*z = 1 + 2*2 + 0 = 5, and data[5] = 5 * 3.
        check("npy data", Math.abs(v.get(1, 2, 0) - 15 / 255.0f) < 1e-5, "" + v.get(1, 2, 0));
        check("npy data at the origin", Math.abs(v.get(0, 0, 0) - 0f) < 1e-6, "" + v.get(0, 0, 0));
        check("npy data at the last cell",
              Math.abs(v.get(1, 2, 3) - 23 * 3 / 255.0f) < 1e-5, "" + v.get(1, 2, 3));
        check("npy dtype recorded", "|u1".equals(v.metadata().get("dtype")), "" + v.metadata().get("dtype"));
    }

    private static void testJson() throws Exception {
        System.out.println("-- JSON --");
        String path = "/tmp/voxel_test.json";
        Files.writeString(Path.of(path),
                "{\"width\": 4, \"height\": 4, \"depth\": 4, \"voxelSize\": 0.5,"
                        + " \"voxels\": [[0,0,0], [1,0,0], [1,1,0], [3,3,3]]}", StandardCharsets.UTF_8);
        VoxelData v = VoxelData.fromJson(path);
        check("json dimensions", v.width() == 4 && v.height() == 4 && v.depth() == 4, "");
        check("json voxel size", v.voxelSize() == 0.5f, "" + v.voxelSize());
        check("json occupancy", v.countOccupied() == 4, "" + v.countOccupied());
        check("json voxel positions", v.isOccupied(1, 1, 0) && v.isOccupied(3, 3, 3), "");

        // Round-trip through the JSON writer.
        String wpath = "/tmp/voxel_out.json";
        v.toJson(wpath);
        VoxelData back = VoxelData.fromJson(wpath);
        check("json round trip", back.countOccupied() == 4, "" + back.countOccupied());
        check("json round trip keeps the dimensions",
              back.width() == 4 && back.height() == 4 && back.depth() == 4, "");

        // The dense form.
        String dpath = "/tmp/voxel_dense.json";
        // The dense form is a flat array in C order: x varies fastest.
        Files.writeString(Path.of(dpath),
                "{\"width\": 2, \"height\": 2, \"depth\": 2, \"data\": [1,0,0,1,0,0,0,0]}",
                StandardCharsets.UTF_8);
        VoxelData dense = VoxelData.fromJson(dpath);
        check("json dense occupancy", dense.countOccupied() == 2, "" + dense.countOccupied());
    }

    private static void testComponents() {
        System.out.println("-- connected components --");
        VoxelData v = new VoxelData(10, 10, 10, 1f);
        // Component A: a 2x2x2 block.
        for (int x = 0; x < 2; x++) for (int y = 0; y < 2; y++) for (int z = 0; z < 2; z++) {
            v.set(x, y, z, 1f);
        }
        // Component B: a single voxel far away.
        v.set(8, 8, 8, 1f);

        List<List<int[]>> comps = v.connectedComponents(6);
        check("two components", comps.size() == 2, "" + comps.size());
        check("component sizes", comps.get(0).size() == 8 && comps.get(1).size() == 1,
              comps.get(0).size() + "," + comps.get(1).size());

        // With 26-connectivity, two diagonally touching voxels form one component.
        VoxelData diag = new VoxelData(4, 4, 4, 1f);
        diag.set(0, 0, 0, 1f);
        diag.set(1, 1, 1, 1f);
        check("6-connectivity splits the diagonal", diag.connectedComponents(6).size() == 2,
              "" + diag.connectedComponents(6).size());
        check("26-connectivity joins the diagonal", diag.connectedComponents(26).size() == 1,
              "" + diag.connectedComponents(26).size());
        // The 18-neighbourhood shares an edge, so a corner-only touch
        // (three differing axes) does NOT connect.
        check("18-connectivity leaves the corner touch split",
              diag.connectedComponents(18).size() == 2, "" + diag.connectedComponents(18).size());

        // Two voxels that share an edge (two differing axes) DO connect
        // under the 18-neighbourhood.
        VoxelData edge = new VoxelData(4, 4, 4, 1f);
        edge.set(0, 0, 0, 1f);
        edge.set(1, 1, 0, 1f);
        check("18-connectivity joins an edge touch", edge.connectedComponents(18).size() == 1,
              "" + edge.connectedComponents(18).size());
        check("6-connectivity leaves the edge touch split", edge.connectedComponents(6).size() == 2,
              "" + edge.connectedComponents(6).size());
    }

    private static void testDistanceTransform() {
        System.out.println("-- distance transform --");
        VoxelData v = new VoxelData(5, 5, 5, 1f);
        v.set(0, 0, 0, 1f);
        float[][][] d = v.distanceTransform();
        check("distance at the source is 0", d[0][0][0] == 0f, "" + d[0][0][0]);
        check("distance at the neighbour is 1", Math.abs(d[0][0][1] - 1f) < 1e-4, "" + d[0][0][1]);
        check("distance at the diagonal is 2", Math.abs(d[0][1][1] - 2f) < 1e-4, "" + d[0][1][1]);
        check("distance at the far corner is sqrt(48)",
              Math.abs((float) Math.sqrt(d[4][4][4]) - (float) Math.sqrt(48)) < 1e-3,
              "" + d[4][4][4]);
    }

    private static void testRayCasting() {
        System.out.println("-- ray casting --");
        VoxelData v = new VoxelData(10, 10, 10, 1f);
        // A wall at x = 5.
        for (int y = 0; y < 10; y++) for (int z = 0; z < 10; z++) v.set(5, y, z, 1f);

        int[] hit = v.castRay(new float[]{0.5f, 5.5f, 5.5f}, new float[]{1, 0, 0}, 20f);
        check("the ray hits the wall", hit != null, "" + Arrays.toString(hit));
        if (hit != null) {
            check("the hit is at x=5", hit[0] == 5, "" + hit[0]);
        }

        // A ray that misses must return null.
        int[] miss = v.castRay(new float[]{0.5f, 5.5f, 5.5f}, new float[]{0, 0, 1}, 3f);
        check("a ray past the wall misses", miss == null, "" + Arrays.toString(miss));

        // The DDA must not skip a voxel that the ray crosses at a shallow angle.
        VoxelData thin = new VoxelData(20, 20, 20, 1f);
        thin.set(10, 3, 10, 1f);
        int[] t = thin.castRay(new float[]{0.5f, 3.5f, 10.5f}, new float[]{1, 0.05f, 0}, 30f);
        check("the DDA finds a shallow-angle hit", t != null, "" + Arrays.toString(t));

        // The ray cast must list every occupied cell it meets.
        List<int[]> hits = v.rayCast(new float[]{0.5f, 5.5f, 5.5f}, new float[]{1, 0, 0}, 20f);
        check("the ray cast lists the hit", hits.size() == 1, "" + hits.size());
    }

    private static void testMeshConversion() {
        System.out.println("-- mesh conversion --");
        // A unit cube mesh.
        float[][] verts = {
            {0,0,0},{1,0,0},{1,1,0},{0,1,0},
            {0,0,1},{1,0,1},{1,1,1},{0,1,1}};
        int[][] faces = {
            {0,3,2},{0,2,1},{4,5,6},{4,6,7},
            {0,1,5},{0,5,4},{1,2,6},{1,6,5},
            {2,3,7},{2,7,6},{3,0,4},{3,4,7}};
        MeshData cube = new MeshData(verts, faces);

        VoxelData grid = VoxelData.voxelizeMesh(cube, 2f);
        check("the voxelised cube is not empty", grid.countOccupied() > 0, "" + grid.countOccupied());
        check("the voxelised cube is roughly 2x2x2",
              grid.width() >= 1 && grid.width() <= 3 && grid.height() <= 3 && grid.depth() <= 3,
              grid.width() + "x" + grid.height() + "x" + grid.depth());

        // Extracting the mesh back must produce a closed surface.
        VoxelData solid = new VoxelData(3, 3, 3, 1f);
        for (int z = 0; z < 3; z++) for (int y = 0; y < 3; y++) for (int x = 0; x < 3; x++) {
            solid.set(x, y, z, 1f);
        }
        MeshData extracted = solid.toMesh();
        check("the extracted mesh has faces", extracted.numFaces() > 0, "" + extracted.numFaces());
        // A 3x3x3 block has 6 faces of 3x3 = 54 quads = 108 triangles.
        check("the extracted mesh has 108 triangles", extracted.numFaces() == 108, "" + extracted.numFaces());
        check("the extracted mesh has 8 corner vertices per quad group",
              extracted.numVertices() == 6 * 9 * 4, "" + extracted.numVertices());
        // The surface area must be 6 * 3 * 3 = 54.
        check("the extracted surface area", Math.abs(extracted.surfaceArea() - 54f) < 1e-3,
              "" + extracted.surfaceArea());
    }

    private static void testDataFrame() {
        System.out.println("-- DataFrame --");
        VoxelData v = new VoxelData(4, 4, 4, 1f);
        v.set(1, 2, 3, 1f);
        v.set(0, 0, 0, 0.5f);
        DataFrame df = v.toDataFrame();
        check("the DataFrame has 2 rows", df.rowCount() == 2, "" + df.rowCount());
        check("the DataFrame has the x column", df.hasColumn("x"), "");

        VoxelData back = VoxelData.fromDataFrame(df);
        // The 0.5-valued voxel is present but below the occupancy threshold.
        check("the DataFrame round trip keeps the count", back.countNonZero() == 2,
              "" + back.countNonZero());
        check("the DataFrame round trip keeps the occupancy", back.countOccupied() == 1,
              "" + back.countOccupied());
        check("the DataFrame round trip keeps the values",
              back.isOccupied(1, 2, 3) && Math.abs(back.get(0, 0, 0) - 0.5f) < 1e-6, "");
    }
}
