/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pygame-based renderer for RobotArmEnv.
 * Draws the arm links, joints, target, and workspace grid.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.manipulator;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.draw.Draw;
import org.bytedeco.pytorch.rl.pygame.font.Font;
import org.bytedeco.pytorch.rl.pygame.gfxdraw.GfxDraw;
import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Renders a RobotArmEnv using the pygame Java port.
 * Converts world coordinates (meters) to screen pixels and draws
 * the arm, target, and info overlay.
 */
public final class RobotArmRenderer {

    private final int screenWidth;
    private final int screenHeight;
    private final double metersToPixels;
    private final double originX;  // screen X of world (0,0)
    private final double originY;  // screen Y of world (0,0)
    private final Surface surface;
    private final Font font;
    private final Color bgColor;
    private final Color linkColor;
    private final Color jointColor;
    private final Color eeColor;
    private final Color targetColor;
    private final Color gridColor;
    private final Color textColor;
    private final Color successColor;

    public RobotArmRenderer(int screenWidth, int screenHeight) {
        this.screenWidth = screenWidth;
        this.screenHeight = screenHeight;
        // Workspace: -1 to 1 in both axes (2m x 2m)
        this.metersToPixels = Math.min(screenWidth, screenHeight) * 0.45;
        this.originX = screenWidth / 2.0;
        this.originY = screenHeight / 2.0;

        this.bgColor      = new Color(15, 18, 30);
        this.linkColor    = new Color(60, 130, 220);
        this.jointColor   = new Color(255, 190, 50);
        this.eeColor     = new Color(0, 220, 100);
        this.targetColor  = new Color(255, 60, 60);
        this.gridColor   = new Color(30, 40, 60);
        this.textColor   = new Color(220, 220, 220);
        this.successColor= new Color(0, 255, 130);

        this.font = new Font(new java.awt.Font("Monospace", java.awt.Font.PLAIN, 14));
        this.surface = new Surface(screenWidth, screenHeight);
    }

    public void render(RobotArmEnv env) {
        Surface s = surface;
        s.fill(bgColor);

        // Draw grid
        drawGrid(s);

        // Get arm state
        double q1 = env.getQ1();
        double q2 = env.getQ2();
        double L1 = env.getL1();
        double L2 = env.getL2();
        double tx = env.getTx();
        double ty = env.getTy();

        // Compute joint positions
        double j1x = originX + 0 * metersToPixels;
        double j1y = originY - 0 * metersToPixels;
        double j2x = j1x + L1 * Math.cos(q1) * metersToPixels;
        double j2y = j1y - L1 * Math.sin(q1) * metersToPixels;
        double eex = j2x + L2 * Math.cos(q1 + q2) * metersToPixels;
        double eey = j2y - L2 * Math.sin(q1 + q2) * metersToPixels;

        // Draw target (pulsing circle)
        int targetSX = (int) Math.round(originX + tx * metersToPixels);
        int targetSY = (int) Math.round(originY - ty * metersToPixels);
        GfxDraw.filledCircle(s, new Color(255, 60, 60, 100), targetSX, targetSY, 16);
        GfxDraw.aacircle(s, targetColor, targetSX, targetSY, 12);

        // Draw arm links
        Draw.line(s, linkColor, (int) j1x, (int) j1y, (int) j2x, (int) j2y, 6);
        Draw.line(s, linkColor, (int) j2x, (int) j2y, (int) eex, (int) eey, 6);

        // Draw joint circles
        GfxDraw.filledCircle(s, jointColor, (int) j1x, (int) j1y, 10);
        GfxDraw.aacircle(s, jointColor, (int) j1x, (int) j1y, 8);
        GfxDraw.filledCircle(s, jointColor, (int) j2x, (int) j2y, 8);
        GfxDraw.aacircle(s, jointColor, (int) j2x, (int) j2y, 6);

        // Draw end-effector
        GfxDraw.filledCircle(s, eeColor, (int) eex, (int) eey, 10);
        GfxDraw.aacircle(s, eeColor, (int) eex, (int) eey, 8);

        // Draw base mount
        Draw.rect(s, new Color(80, 80, 100), new Rect((int) j1x - 15, (int) j1y, 30, 20));

        // Draw info overlay
        drawInfo(s, env, j1x, j1y);

        // Push to display
        if (Display.get_surface() != null) {
            Display.get_surface().blit(s, 0, 0);
            Display.flip();
        }
    }

    private void drawGrid(Surface s) {
        int step = 20;
        // Draw grid lines every 0.1m
        for (int x = (int) originX % step; x < screenWidth; x += step) {
            Draw.line(s, gridColor, x, 0, x, screenHeight);
        }
        for (int y = (int) originY % step; y < screenHeight; y += step) {
            Draw.line(s, gridColor, 0, y, screenWidth, y);
        }
        // Axes
        Draw.line(s, new Color(60, 80, 120), (int) originX, 0, (int) originX, screenHeight);
        Draw.line(s, new Color(60, 80, 120), 0, (int) originY, screenWidth, (int) originY);
    }

    private void drawInfo(Surface s, RobotArmEnv env, double j1x, double j1y) {
        int infoX = 10;
        int infoY = 10;
        int lineH = 18;

        String[] lines = {
            "=== RobotArm RL Training ===",
            String.format("Steps:    %d / %d", env.getSteps(), env.getMaxSteps()),
            String.format("Reward:   %.3f", env.getLastReward()),
            String.format("q1:      %.3f rad", env.getQ1()),
            String.format("q2:      %.3f rad", env.getQ2()),
            String.format("dq1:     %.3f rad/s", env.getJointVelocities()[0]),
            String.format("dq2:     %.3f rad/s", env.getJointVelocities()[1]),
            String.format("Torque:   [%.2f, %.2f]",
                          env.getTorques()[0], env.getTorques()[1]),
        };

        // Background panel
        int panelH = lines.length * lineH + 10;
        Draw.rect(s, new Color(0, 0, 0, 180), new Rect(infoX - 5, infoY - 5, 200, panelH));

        for (int i = 0; i < lines.length; i++) {
            Surface txtSurf = font.render(lines[i], true, textColor);
            s.blit(txtSurf, infoX, infoY + i * lineH);
        }

        // Target info on the right
        int rightX = screenWidth - 160;
        String[] tlines = {
            "Target:",
            String.format("  (%.2f, %.2f)", env.getTx(), env.getTy()),
            "",
            "Action:",
            String.format("  [%.2f, %.2f]",
                          env.getTorques()[0], env.getTorques()[1]),
        };
        int panelH2 = tlines.length * lineH + 10;
        Draw.rect(s, new Color(0, 0, 0, 180), new Rect(rightX - 5, infoY - 5, 150, panelH2));
        for (int i = 0; i < tlines.length; i++) {
            Surface txtSurf = font.render(tlines[i], true, targetColor);
            s.blit(txtSurf, rightX, infoY + i * lineH);
        }
    }

    public Surface getSurface() { return surface; }

    // Pixel conversion helpers
    public int worldToScreenX(double wx) { return (int) Math.round(originX + wx * metersToPixels); }
    public int worldToScreenY(double wy) { return (int) Math.round(originY - wy * metersToPixels); }
    public double screenToWorldX(int sx) { return (sx - originX) / metersToPixels; }
    public double screenToWorldY(int sy) { return (originY - sy) / metersToPixels; }
}
