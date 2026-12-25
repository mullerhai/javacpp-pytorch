package org.bytedeco.pytorch.rl.gymnasium;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.HumanoidEnv;
import org.bytedeco.pytorch.rl.gymnasium.envs.mujoco.MuJoCoMath;

/**
 * Prints the individual Humanoid reward components for one step.
 */
public final class HumanoidDebug {

    private HumanoidDebug() {
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "build/mujoco_ref");
        String id = args.length > 1 ? args[1] : "Humanoid-v4";
        int step = args.length > 2 ? Integer.parseInt(args[2]) : 7;

        String json = Files.readString(dir.resolve(id + ".json"));
        int recStart = json.indexOf("\"records\"");
        String body = json.substring(recStart);
        List<double[]> actions = new ArrayList<>();
        int i = 0;
        while (true) {
            int aIdx = body.indexOf("\"action\"", i);
            if (aIdx < 0) {
                break;
            }
            actions.add(extractArray(body, aIdx));
            int oIdx = body.indexOf("\"obs\"", aIdx);
            i = oIdx + 1;
        }

        HumanoidEnv env = new HumanoidEnv(null, null,
                1.25, 0.1, 5.0, true, 1.0, 2.0, 1e-2, true,
                5e-7, Double.NEGATIVE_INFINITY, 10.0, id.endsWith("-v5"));
        env.reset(12345, null);

        for (int k = 0; k < step; k++) {
            env.step(actions.get(k));
        }

        double[] before = massCenter(env);
        env.step(actions.get(step));
        double[] after = massCenter(env);

        System.out.println("mass before = " + java.util.Arrays.toString(before));
        System.out.println("mass after  = " + java.util.Arrays.toString(after));
        double xv = (after[0] - before[0]) / env.dt();
        System.out.printf("x_velocity  = %.17g%n", xv);
        System.out.printf("forward_rw  = %.17g%n", 1.25 * xv);
        double cc = 0.1 * MuJoCoMath.sumSquares(env.getSimulation().ctrl());
        System.out.printf("ctrl_cost   = %.17g%n", cc);
        System.out.printf("reward      = %.17g%n", (1.25 * xv + 5.0) - cc);
    }

    private static double[] massCenter(HumanoidEnv env) {
        double[] mass = env.getModel().bodyMass();
        double[] xipos = env.getSimulation().xipos();
        int nbody = mass.length;
        double denom = 0.0;
        for (double m : mass) {
            denom += m;
        }
        double nx = 0.0;
        double ny = 0.0;
        for (int b = 0; b < nbody; b++) {
            nx += mass[b] * xipos[b * 3];
            ny += mass[b] * xipos[b * 3 + 1];
        }
        return new double[]{nx / denom, ny / denom};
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
