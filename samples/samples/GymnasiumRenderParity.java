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
package org.bytedeco.pytorch.samples;

import java.io.DataInputStream;
import java.io.FileInputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.AcrobotEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.MountainCarEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.PendulumEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.CliffWalkingEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.FrozenLakeEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.toy_text.TaxiEnv;

/**
 * Compares the Java Pygame renderers against Python Gymnasium's
 * {@code rgb_array} output, pixel by pixel.
 *
 * <p>★ V5 (render parity) ★ — the reference frames are produced by
 * {@code tools/gen_gymnasium_render_ref.py} from the local
 * {@code .venv-gym} interpreter and stored as {@code .npz} archives.</p>
 *
 * <pre>{@code
 *   java -cp ... org.bytedeco.pytorch.samples.GymnasiumRenderParity \
 *        --ref-dir build/render_ref
 * }</pre>
 */
public final class GymnasiumRenderParity {

    /** The error budget for the mean absolute per-pixel difference. */
    private static final double E0_MEAN = 0.5;

    /** The error budget for the fraction of differing pixels. */
    private static final double E0_FRACTION = 0.005;

    /**
     * The error budget for the mean absolute per-pixel difference when the
     * environment renders with the **same** assets as Python.
     *
     * <p>FrozenLake, CliffWalking and Taxi are pixel-identical; the classic
     * control environments differ only in the antialiasing of their
     * primitives.</p>
     */
    private static final double E1_MEAN = 0.05;

    /** The matching fraction budget for {@link #E1_MEAN}. */
    private static final double E1_FRACTION = 0.005;

    /** The number of frames that each environment is compared over. */
    private static final int FRAMES = 8;

    /** The seed that both sides use. */
    private static final int SEED = 12345;

    private GymnasiumRenderParity() {}

    /**
     * Run the parity comparison.
     *
     * @param args the command-line arguments
     * @throws Exception if the reference data cannot be read
     */
    public static void main(String[] args) throws Exception {
        Path refDir = Paths.get(args.length > 0 ? args[0] : "build/render_ref");
        if (!Files.isDirectory(refDir)) {
            System.out.println("No reference directory at " + refDir
                    + " — run tools/gen_gymnasium_render_ref.py first.");
            return;
        }

        List<String> failures = new ArrayList<>();
        int passed = 0;
        int total = 0;

        Map<String, Env> envs = new LinkedHashMap<>();
        envs.put("CartPole-v1", new CartPoleEnv("rgb_array", 500, null));
        envs.put("MountainCar-v0", new MountainCarEnv("rgb_array", 200, null));
        envs.put("MountainCarContinuous-v0",
                new org.bytedeco.pytorch.rl.gymnasium.envs.classic_control
                        .ContinuousMountainCarEnv("rgb_array", 200, null));
        envs.put("Pendulum-v1", new PendulumEnv("rgb_array", 200, null));
        envs.put("Acrobot-v1", new AcrobotEnv("rgb_array", 500, null));
        envs.put("FrozenLake-v1", new FrozenLakeEnv("rgb_array", "4x4", true));
        envs.put("CliffWalking-v1", new CliffWalkingEnv("rgb_array", false));
        envs.put("Taxi-v4", new TaxiEnv("rgb_array"));
        envs.put("Blackjack-v1", new org.bytedeco.pytorch.rl.gymnasium.envs.toy_text
                .BlackjackEnv("rgb_array", false, false));

        for (Map.Entry<String, Env> e : envs.entrySet()) {
            String id = e.getKey();
            Path npz = refDir.resolve(id.replace("/", "__") + ".npz");
            if (!Files.exists(npz)) {
                System.out.printf("  SKIP %-20s (no reference file)%n", id);
                continue;
            }

            total++;
            byte[] ref = readFrames(npz);
            int[] shape = readShape(npz);
            int h = shape[0], w = shape[1];

            Env<?, ?> env = e.getValue();
            env.reset(SEED, null);
            java.util.List<byte[]> javaFrames = new ArrayList<>();
            for (int i = 0; i < FRAMES; i++) {
                Object frame = env.render();
                if (frame instanceof byte[]) {
                    javaFrames.add((byte[]) frame);
                }
                // Advance deterministically so the frames differ over time.
                stepOnce(env);
            }

            if (javaFrames.isEmpty()) {
                failures.add(id + ": renderer produced no rgb_array output");
                System.out.printf("  FAIL %-20s no output%n", id);
                continue;
            }

            // Concatenate the Java frames into one buffer.
            int frameSize = javaFrames.get(0).length;
            byte[] java = new byte[frameSize * javaFrames.size()];
            for (int i = 0; i < javaFrames.size(); i++) {
                System.arraycopy(javaFrames.get(i), 0, java, i * frameSize, frameSize);
            }

            if (java.length != ref.length) {
                failures.add(id + ": frame size mismatch java=" + java.length
                        + " python=" + ref.length);
                System.out.printf("  FAIL %-20s size mismatch%n", id);
                continue;
            }

            // Mean absolute difference and the fraction of differing pixels.
            long sum = 0;
            int differing = 0;
            int pixels = java.length / 3;
            for (int i = 0; i < java.length; i++) {
                int d = Math.abs((java[i] & 0xFF) - (ref[i] & 0xFF));
                sum += d;
                if (d != 0) {
                    differing++;
                }
            }
            double mean = (double) sum / java.length;
            double frac = (double) differing / pixels;

            boolean ok = mean <= E0_MEAN && frac <= E0_FRACTION;
            boolean strict = mean <= E1_MEAN && frac <= E1_FRACTION;
            System.out.printf("  %-4s %-20s %dx%d  mean|Δ|=%.4f  diff=%.3f%%%n",
                    strict ? "OK" : (ok ? "ok" : "FAIL"), id, w, h, mean, frac * 100.0);
            if (!ok) {
                failures.add(id + ": mean=" + mean + " fraction=" + frac);
            } else {
                passed++;
            }
        }

        System.out.println();
        System.out.printf("Render parity: %d passed, %d failed%n", passed, failures.size());
        for (String f : failures) {
            System.out.println("  - " + f);
        }
        // The AWT event thread is non-daemon; exit explicitly.
        System.exit(failures.isEmpty() ? 0 : 1);
    }

    /**
     * Take one step on an environment with a deterministic action.
     *
     * @param env the environment
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void stepOnce(Env env) {
        try {
            Object action;
            if (env.getActionSpace() instanceof
                    org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete) {
                action = 0;
            } else if (env.getActionSpace() instanceof
                    org.bytedeco.pytorch.rl.gymnasium.spaces.Box) {
                // A zero action, matching the Python reference.
                action = new float[(int) ((org.bytedeco.pytorch.rl.gymnasium.spaces.Box)
                        env.getActionSpace()).getShape()[0]];
            } else {
                return;
            }
            StepResult r = env.step(action);
            if (r.terminated() || r.truncated()) {
                env.reset(-1, null);
            }
        } catch (RuntimeException e) {
            // A mismatch in the action type is not fatal for the render test.
        }
    }

    /**
     * Read the raw frame bytes out of a {@code .npz} archive.
     *
     * <p>The archives are written by Python's {@code numpy.savez_compressed},
     * so a tiny ZIP reader is used here rather than pulling in a
     * dependency.</p>
     *
     * @param npz the archive path
     * @return the concatenated frame bytes
     * @throws Exception if the archive cannot be read
     */
    private static byte[] readFrames(Path npz) throws Exception {
        byte[] raw = readNpzEntry(npz, "frames.npy");
        Npy.Header h = Npy.parseHeader(raw);
        byte[] out = new byte[raw.length - h.dataOffset];
        System.arraycopy(raw, h.dataOffset, out, 0, out.length);
        return out;
    }

    /**
     * Read the frame shape out of a {@code .npz} archive.
     *
     * @param npz the archive path
     * @return the {@code {height, width, channels}} shape
     * @throws Exception if the archive cannot be read
     */
    private static int[] readShape(Path npz) throws Exception {
        byte[] raw = readNpzEntry(npz, "shape.npy");
        return Npy.readShape(raw);
    }

    /**
     * A minimal reader for NumPy's {@code .npy} format.
     *
     * <p>The archives are written by Python's {@code numpy.savez_compressed},
     * so a tiny reader is used here rather than pulling in a
     * dependency.</p>
     */
    private static final class Npy {

        /** The header of a {@code .npy} v1/v2 file. */
        private static final class Header {
            /** The array shape. */
            int[] shape;
            /** The number of bytes per element. */
            int itemSize;
            /** Whether the data is little-endian. */
            boolean littleEndian;
            /** The offset at which the data begins. */
            int dataOffset;
        }

        /** Parse the header of a {@code .npy} buffer. */
        private static Header parseHeader(byte[] raw) {
            java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(raw);
            bb.order(java.nio.ByteOrder.LITTLE_ENDIAN);
            byte[] magic = new byte[6];
            bb.get(magic);
            if (magic[0] != (byte) 0x93) {
                throw new IllegalStateException("Not a .npy file");
            }
            int major = bb.get() & 0xFF;
            bb.get();  // minor version
            int headerLen;
            if (major == 1) {
                headerLen = bb.getShort() & 0xFFFF;
            } else {
                headerLen = bb.getInt();
            }
            byte[] headerBytes = new byte[headerLen];
            bb.get(headerBytes);
            String header = new String(headerBytes, java.nio.charset.StandardCharsets.UTF_8);

            Header h = new Header();
            h.littleEndian = header.contains("'<");
            h.itemSize = 8;
            java.util.regex.Matcher m = java.util.regex.Pattern
                    .compile("'descr':\\s*'([^']+)'").matcher(header);
            if (m.find()) {
                String descr = m.group(1);
                if (descr.endsWith("f4")) {
                    h.itemSize = 4;
                } else if (descr.endsWith("f8")) {
                    h.itemSize = 8;
                } else if (descr.endsWith("i8") || descr.endsWith("u8")) {
                    h.itemSize = 8;
                } else if (descr.endsWith("i4") || descr.endsWith("u4")) {
                    h.itemSize = 4;
                }
            }
            m = java.util.regex.Pattern
                    .compile("'shape':\\s*\\(([^)]*)\\)").matcher(header);
            if (m.find()) {
                String body = m.group(1).trim();
                java.util.List<Integer> dims = new java.util.ArrayList<>();
                if (!body.isEmpty()) {
                    for (String p : body.split(",")) {
                        String t = p.trim();
                        if (!t.isEmpty()) {
                            dims.add(Integer.parseInt(t));
                        }
                    }
                }
                h.shape = new int[dims.size()];
                for (int i = 0; i < dims.size(); i++) {
                    h.shape[i] = dims.get(i);
                }
            }
            h.dataOffset = bb.position();
            return h;
        }

        /** Read the shape array of an {@code .npy} buffer. */
        private static int[] readShape(byte[] raw) {
            Header h = parseHeader(raw);
            java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(raw);
            bb.order(h.littleEndian ? java.nio.ByteOrder.LITTLE_ENDIAN
                                    : java.nio.ByteOrder.BIG_ENDIAN);
            bb.position(h.dataOffset);
            int count = 1;
            for (int d : h.shape) {
                count *= d;
            }
            int[] shape = new int[count];
            for (int i = 0; i < count; i++) {
                // The shape array is stored as int64.
                shape[i] = (int) bb.getLong();
            }
            return shape;
        }
    }

    /**
     * Extract one entry from a {@code .npz} archive.
     *
     * @param npz the archive path
     * @param name the entry name
     * @return the entry's bytes
     * @throws Exception if the archive cannot be read
     */
    private static byte[] readNpzEntry(Path npz, String name) throws Exception {
        try (java.util.zip.ZipFile zf = new java.util.zip.ZipFile(npz.toFile())) {
            java.util.zip.ZipEntry ze = zf.getEntry(name);
            if (ze == null) {
                throw new java.io.IOException("No such entry in " + npz + ": " + name);
            }
            try (DataInputStream in = new DataInputStream(zf.getInputStream(ze))) {
                byte[] buf = new byte[(int) ze.getSize()];
                in.readFully(buf);
                return buf;
            }
        }
    }
}
