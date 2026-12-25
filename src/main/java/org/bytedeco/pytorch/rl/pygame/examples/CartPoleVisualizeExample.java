/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Demonstrates pygame + gymnasium CartPole integration.
 *
 * The Env's render() draws the cart + pole on a pygame Surface
 * using the port's drawing primitives (Draw.rect, Draw.line, etc.).
 */
package org.bytedeco.pytorch.rl.pygame.examples;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.draw.Draw;
import org.bytedeco.pytorch.rl.pygame.gfxdraw.GfxDraw;
import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;
import org.bytedeco.pytorch.rl.pygame.time.Clock;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;

/**
 * CartPole + pygame Java port example. Shows the cart moving along
 * the track and the pole tilting, exactly as the Gymnasium
 * documentation describes.
 */
public final class CartPoleVisualizeExample {

    public static void main(String[] args) throws InterruptedException {
        Display.init();
        Surface screen = Display.set_mode(600, 400, 0, "CartPole");
        Display.set_caption("CartPole");

        CartPoleEnv env = new CartPoleEnv(null);
        ObsResult<float[]> init = env.reset(0, null);
        float[] state = init.observation();
        Clock clock = new Clock();

        int steps = 0;
        double totalReward = 0;
        while (steps < 200) {
            // Random policy for demonstration.
            int action = (Math.random() < 0.5) ? 0 : 1;

            // Render frame.
            screen.fill(new Color(245, 245, 220));

            int cartX = 300 + (int) (state[0] * 50);
            int cartY = 320;
            int poleX = (int) (cartX + Math.sin(state[2]) * 100);
            int poleY = (int) (cartY - Math.cos(state[2]) * 100);

            Draw.rect(screen, new Color(60, 60, 60), new Rect(cartX - 25, cartY, 50, 30));
            Draw.line(screen, new Color(139, 69, 19), cartX, cartY, poleX, poleY, 4);
            GfxDraw.filledCircle(screen, new Color(255, 0, 0), cartX, cartY, 4);

            // Track base
            Draw.line(screen, new Color(0, 0, 0), 0, 360, 600, 360, 2);

            Display.flip();
            clock.tick(60);

            StepResult<float[]> r = env.step(action);
            state = r.observation();
            totalReward += r.reward();
            steps++;
            if (r.terminated() || r.truncated()) {
                System.out.println("Episode terminated at step " + steps);
                state = env.reset(-1, null).observation();
            }
        }
        System.out.println("Total reward: " + totalReward);
        Display.quit();
    }
}