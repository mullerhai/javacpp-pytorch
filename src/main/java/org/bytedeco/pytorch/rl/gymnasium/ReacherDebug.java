package org.bytedeco.pytorch.rl.gymnasium;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.mujoco.MuJoCo;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.ReacherEnv;

/**
 * Prints the Reacher's internal MuJoCo state after a single step so that it
 * can be compared with the Python reference.
 *
 * <p>Usage: {@code ReacherDebug build/mujoco_ref Reacher-v5}</p>
 */
public final class ReacherDebug {

    private ReacherDebug() {
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "build/mujoco_ref");
        String id = args.length > 1 ? args[1] : "Reacher-v5";

        String json = Files.readString(dir.resolve(id + ".json"));
        int recStart = json.indexOf("\"records\"");
        String body = json.substring(recStart);
        int aIdx = body.indexOf("\"action\"");
        double[] action = extractArray(body, aIdx);

        ReacherEnv env = new ReacherEnv(null, null, id.endsWith("-v5"));
        env.reset(12345, null);

        MuJoCo.Simulation sim = env.getSimulation();
        MuJoCo.Model model = env.getModel();

        System.out.println("model nq=" + model.nq() + " nv=" + model.nv()
                + " nbody=" + model.nbody());
        System.out.println("bodyId(fingertip)=" + model.bodyId("fingertip")
                + " bodyId(target)=" + model.bodyId("target"));

        System.out.println("qpos before = " + java.util.Arrays.toString(sim.qpos()));
        System.out.println("xpos before = " + java.util.Arrays.toString(sim.bodyXpos()));

        env.step(action);

        System.out.println("qpos after  = " + java.util.Arrays.toString(sim.qpos()));
        System.out.println("qvel after  = " + java.util.Arrays.toString(sim.qvel()));
        System.out.println("xpos after  = " + java.util.Arrays.toString(sim.bodyXpos()));

        double[] xp = sim.bodyXpos();
        int ft = model.bodyId("fingertip");
        int tg = model.bodyId("target");
        System.out.printf("fingertip = %.17g %.17g %.17g%n",
                xp[ft * 3], xp[ft * 3 + 1], xp[ft * 3 + 2]);
        System.out.printf("target    = %.17g %.17g %.17g%n",
                xp[tg * 3], xp[tg * 3 + 1], xp[tg * 3 + 2]);
        env.close();
    }

    private static double[] extractArray(String json, int keyIdx) {
        int lb = json.indexOf('[', keyIdx);
        int rb = json.indexOf(']', lb);
        String inner = json.substring(lb + 1, rb).trim();
        if (inner.isEmpty()) {
            return new double[0];
        }
        String[] parts = inner.split(",");
        double[] out = new double[parts.length];
        for (int k = 0; k < parts.length; k++) {
            out[k] = Double.parseDouble(parts[k].trim());
        }
        return out;
    }
}
