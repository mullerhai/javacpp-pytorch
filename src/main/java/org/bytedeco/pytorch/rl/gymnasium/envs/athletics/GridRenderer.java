/*
 * Copyright (C) 2024 torchMuller Project
 *
 * 3x3 grid renderer showing 3 simultaneous RL training scenes:
 *   Row 1: 3 different stages of HopperRunEnv (running progress)
 *   Row 2: 3 different stages of BoxingEnv
 *   Row 3: 3 different stages of MartialArtsEnv
 *
 * Each cell is a mini-viewport with its own HUD showing
 * reward, episode steps, current state.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.athletics;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.draw.Draw;
import org.bytedeco.pytorch.rl.pygame.font.Font;
import org.bytedeco.pytorch.rl.pygame.gfxdraw.GfxDraw;
import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * 3x3 grid renderer for multi-environment RL training visualization.
 *
 * Layout:
 *   [Hopper | Hopper | Hopper ]
 *   [Boxing | Boxing | Boxing ]
 *   [Martial| Martial| Martial]
 */
public final class GridRenderer {

    private static final int CELL_W = 400;
    private static final int CELL_H = 280;
    private static final int MARGIN = 10;
    private static final int TITLE_H = 30;
    private static final int COLS = 3;
    private static final int ROWS = 3;

    private final int totalW;
    private final int totalH;
    private final Surface canvas;
    private final Font titleFont;
    private final Font smallFont;

    private final Color bgColor;
    private final Color cellBgColor;
    private final Color gridLineColor;
    private final Color titleColor;

    public GridRenderer() {
        this.totalW = COLS * CELL_W + (COLS + 1) * MARGIN;
        this.totalH = ROWS * CELL_H + (ROWS + 1) * MARGIN + TITLE_H;
        this.canvas = new Surface(totalW, totalH);
        this.titleFont = new Font(new java.awt.Font("SansSerif", java.awt.Font.BOLD, 22));
        this.smallFont = new Font(new java.awt.Font("Monospace", java.awt.Font.PLAIN, 12));

        this.bgColor = new Color(15, 18, 30);
        this.cellBgColor = new Color(25, 28, 45);
        this.gridLineColor = new Color(60, 60, 80);
        this.titleColor = new Color(220, 220, 220);
    }

    public Surface renderFrame(GridSnapshot snap) {
        Surface c = canvas;
        c.fill(bgColor);

        // Title bar
        Surface titleSurf = titleFont.render("3-Scene RL Training  |  Row 1: Hopper Run  |  Row 2: Boxing  |  Row 3: Martial Arts", true, titleColor);
        c.blit(titleSurf, MARGIN, 5);

        int yStart = MARGIN + TITLE_H;
        for (int row = 0; row < ROWS; row++) {
            for (int col = 0; col < COLS; col++) {
                int cx = MARGIN + col * (CELL_W + MARGIN);
                int cy = yStart + row * (CELL_H + MARGIN);
                renderCell(c, cx, cy, row, col, snap);
            }
        }

        // Push to display
        if (Display.get_surface() != null) {
            Display.get_surface().blit(c, 0, 0);
            Display.flip();
        }
        return c;
    }

    private void renderCell(Surface c, int x, int y, int row, int col, GridSnapshot snap) {
        // Cell background
        Draw.rect(c, cellBgColor, new Rect(x, y, CELL_W, CELL_H));

        // Cell label
        String label;
        switch (row) {
            case 0: label = String.format("Hopper #%d  ep=%d  vel=%.2f", col + 1, snap.hopperEp[col], snap.hopperVel[col]); break;
            case 1: label = String.format("Boxing #%d  A=%d  B=%d", col + 1, snap.boxingA[col], snap.boxingB[col]); break;
            case 2: label = String.format("Martial #%d  A=%d  B=%d", col + 1, snap.martialA[col], snap.martialB[col]); break;
            default: label = "?";
        }
        Surface labelSurf = smallFont.render(label, true, new Color(200, 200, 220));
        c.blit(labelSurf, x + 8, y + 8);

        // Mini-viewport area
        int vx = x + 10, vy = y + 30;
        int vw = CELL_W - 20, vh = CELL_H - 40;
        Draw.rect(c, new Color(10, 12, 22), new Rect(vx, vy, vw, vh));

        switch (row) {
            case 0: drawHopper(c, vx, vy, vw, vh, snap.hopper[col]); break;
            case 1: drawBoxing(c, vx, vy, vw, vh, snap.boxing[col]); break;
            case 2: drawMartial(c, vx, vy, vw, vh, snap.martial[col]); break;
        }

        // Reward bar at bottom
        int barY = y + CELL_H - 8;
        int barMaxW = CELL_W - 20;
        double reward = snap.rewards[row * COLS + col];
        double maxReward = Math.max(100, Math.abs(reward));
        int rewardW = (int) Math.max(0, Math.min(barMaxW, Math.abs(reward) / maxReward * barMaxW));
        Color barColor = reward >= 0 ? new Color(80, 220, 100) : new Color(255, 100, 80);
        Draw.rect(c, new Color(40, 40, 50), new Rect(x + 10, barY, barMaxW, 4));
        Draw.rect(c, barColor, new Rect(x + 10, barY, rewardW, 4));

        // Reward text
        Surface rt = smallFont.render(String.format("R: %.1f", reward), true, new Color(220, 220, 240));
        c.blit(rt, x + CELL_W - 70, y + 8);

        // Cell border (outline only — width=1)
        Draw.rect(c, gridLineColor, new Rect(x, y, CELL_W, CELL_H), 1);
    }

    private void drawHopper(Surface c, int x, int y, int w, int h, HopperRunEnv env) {
        if (env == null) return;
        // Draw ground line
        int groundY = y + h * 3 / 4;
        Draw.line(c, new Color(60, 80, 60), x, groundY, x + w, groundY);

        // Map world X (relative to torso) to viewport
        double torsoX = env.getTorsoX();
        double torsoY = env.getTorsoY();
        double theta = env.getTorsoTheta();
        double L = HopperRunEnv.getTorsoLen();
        double thigh = HopperRunEnv.getThighLen();
        double shin = HopperRunEnv.getShinLen();

        // Center on torso
        double scale = (h / 3.0);
        double originX = x + w / 2.0;
        double originY = groundY;

        // Compute feet positions
        double[] lFoot = env.computeFootPosition(true);
        double[] rFoot = env.computeFootPosition(false);

        // Draw legs (left)
        // Hip at left side of torso
        double hipLx = originX - (L / 2) * Math.cos(theta) * scale;
        double hipLy = originY - (L / 2) * Math.sin(theta) * scale;
        // Thigh
        double thighAngle = theta + Math.PI/2 + env.getLHipTheta();
        double kneeLx = hipLx - thigh * Math.cos(thighAngle) * scale;
        double kneeLy = hipLy + thigh * Math.sin(thighAngle) * scale;
        // Shin
        double shinAngleL = thighAngle - env.getLKneeTheta();
        double footLx = kneeLx - shin * Math.cos(shinAngleL) * scale;
        double footLy = kneeLy + shin * Math.sin(shinAngleL) * scale;

        double hipRx = originX + (L / 2) * Math.cos(theta) * scale;
        double hipRy = originY - (L / 2) * Math.sin(theta) * scale;
        double thighAngleR = theta - Math.PI/2 - env.getRHipTheta();
        double kneeRx = hipRx + thigh * Math.cos(thighAngleR) * scale;
        double kneeRy = hipRy + thigh * Math.sin(thighAngleR) * scale;
        double shinAngleR = thighAngleR + env.getRKneeTheta();
        double footRx = kneeRx + shin * Math.cos(shinAngleR) * scale;
        double footRy = kneeRy + shin * Math.sin(shinAngleR) * scale;

        // Clamp to viewport
        hipLx = clamp(hipLx, x, x + w); hipLy = clamp(hipLy, y, y + h);
        hipRx = clamp(hipRx, x, x + w); hipRy = clamp(hipRy, y, y + h);
        kneeLx = clamp(kneeLx, x, x + w); kneeLy = clamp(kneeLy, y, y + h);
        kneeRx = clamp(kneeRx, x, x + w); kneeRy = clamp(kneeRy, y, y + h);
        footLx = clamp(footLx, x, x + w); footLy = clamp(footLy, y, y + h);
        footRx = clamp(footRx, x, x + w); footRy = clamp(footRy, y, y + h);

        // Draw legs
        Draw.line(c, new Color(255, 200, 100), (int) hipLx, (int) hipLy, (int) kneeLx, (int) kneeLy, 4);
        Draw.line(c, new Color(255, 200, 100), (int) kneeLx, (int) kneeLy, (int) footLx, (int) footLy, 4);
        Draw.line(c, new Color(100, 200, 255), (int) hipRx, (int) hipRy, (int) kneeRx, (int) kneeRy, 4);
        Draw.line(c, new Color(100, 200, 255), (int) kneeRx, (int) kneeRy, (int) footRx, (int) footRy, 4);

        // Draw torso
        double cosT = Math.cos(theta);
        double sinT = Math.sin(theta);
        double torsoX1 = originX - (L / 2) * cosT * scale;
        double torsoY1 = originY - (L / 2) * sinT * scale;
        double torsoX2 = originX + (L / 2) * cosT * scale;
        double torsoY2 = originY + (L / 2) * sinT * scale;
        Draw.line(c, new Color(255, 220, 100), (int) torsoX1, (int) torsoY1, (int) torsoX2, (int) torsoY2, 8);

        // Head marker
        GfxDraw.filledCircle(c, new Color(255, 220, 100), (int) torsoX2, (int) torsoY2, 5);
    }

    private void drawBoxing(Surface c, int x, int y, int w, int h, BoxingEnv env) {
        if (env == null) return;
        double ax = env.getAx();
        double ay = env.getAy();
        double bx = env.getBx();
        double by = env.getBy();
        double scaleX = w / 8.0;
        double scaleY = h / 4.0;
        double originX = x + w / 2.0;
        double originY = y + h / 2.0;

        // Ring boundary (outline)
        Draw.rect(c, new Color(80, 30, 30), new Rect(x + 4, y + 4, w - 8, h - 8));
        Draw.rect(c, new Color(220, 220, 220), new Rect(x + 4, y + 4, w - 8, h - 8), 1);

        // Center line
        Draw.line(c, new Color(150, 150, 150), (int) originX, y + 8, (int) originX, y + h - 8);

        // Draw fighters
        int axPx = (int) (originX + ax * scaleX);
        int ayPx = (int) (originY - ay * scaleY);
        int bxPx = (int) (originX + bx * scaleX);
        int byPx = (int) (originY - by * scaleY);

        // Fighter A (red)
        GfxDraw.filledCircle(c, new Color(255, 80, 80), axPx, ayPx, 14);
        // Fighter A's arms
        if (env.isAPunchingL()) {
            double[] armEnd = env.computeArmEnd(true, true);
            int ex = (int) (originX + armEnd[0] * scaleX);
            int ey = (int) (originY - armEnd[1] * scaleY);
            Draw.line(c, new Color(255, 60, 60), axPx, ayPx, ex, ey, 4);
        }
        if (env.isAPunchingR()) {
            double[] armEnd = env.computeArmEnd(true, false);
            int ex = (int) (originX + armEnd[0] * scaleX);
            int ey = (int) (originY - armEnd[1] * scaleY);
            Draw.line(c, new Color(255, 60, 60), axPx, ayPx, ex, ey, 4);
        }
        // HP bar
        drawHpBar(c, axPx - 18, ayPx + 16, 36, 5, env.getAHP() / 100.0, new Color(255, 80, 80));

        // Fighter B (blue)
        GfxDraw.filledCircle(c, new Color(80, 80, 255), bxPx, byPx, 14);
        if (env.isBPunchingL()) {
            double[] armEnd = env.computeArmEnd(false, true);
            int ex = (int) (originX + armEnd[0] * scaleX);
            int ey = (int) (originY - armEnd[1] * scaleY);
            Draw.line(c, new Color(60, 60, 255), bxPx, byPx, ex, ey, 4);
        }
        if (env.isBPunchingR()) {
            double[] armEnd = env.computeArmEnd(false, false);
            int ex = (int) (originX + armEnd[0] * scaleX);
            int ey = (int) (originY - armEnd[1] * scaleY);
            Draw.line(c, new Color(60, 60, 255), bxPx, byPx, ex, ey, 4);
        }
        drawHpBar(c, bxPx - 18, byPx + 16, 36, 5, env.getBHP() / 100.0, new Color(80, 80, 255));

        // Names
        Surface aTxt = smallFont.render("A", true, new Color(255, 200, 200));
        Surface bTxt = smallFont.render("B", true, new Color(200, 200, 255));
        c.blit(aTxt, axPx - 5, ayPx - 7);
        c.blit(bTxt, bxPx - 5, byPx - 7);
    }

    private void drawMartial(Surface c, int x, int y, int w, int h, MartialArtsEnv env) {
        if (env == null) return;
        double scaleX = w / 8.0;
        double scaleY = h / 4.0;
        double originX = x + w / 2.0;
        double originY = y + h / 2.0;

        // Dojo floor (outline)
        Draw.rect(c, new Color(80, 60, 40), new Rect(x + 4, y + 4, w - 8, h - 8));
        Draw.rect(c, new Color(220, 180, 100), new Rect(x + 4, y + 4, w - 8, h - 8), 1);

        int axPx = (int) (originX + env.getAx() * scaleX);
        int ayPx = (int) (originY - env.getAy() * scaleY);
        int bxPx = (int) (originX + env.getBx() * scaleX);
        int byPx = (int) (originY - env.getBy() * scaleY);

        // Fighter A (gold)
        GfxDraw.filledCircle(c, new Color(255, 180, 50), axPx, ayPx, 16);
        // Technique indicator for A
        drawTechnique(c, env.getATechnique(), axPx, ayPx - 20, env.getATechniqueTimer());
        if (env.isABlocking()) GfxDraw.aacircle(c, new Color(150, 150, 255), axPx, ayPx, 22);
        if (env.isADodging()) {
            Draw.line(c, new Color(200, 200, 255), axPx - 12, ayPx, axPx + 12, ayPx, 3);
            Draw.line(c, new Color(200, 200, 255), axPx, ayPx - 12, axPx, ayPx + 12, 3);
        }
        drawHpBar(c, axPx - 18, ayPx + 18, 36, 5, env.getAHP() / 100.0, new Color(255, 180, 50));

        // Fighter B (silver)
        GfxDraw.filledCircle(c, new Color(180, 180, 200), bxPx, byPx, 16);
        drawTechnique(c, env.getBTechnique(), bxPx, byPx - 20, env.getBTechniqueTimer());
        if (env.isBBlocking()) GfxDraw.aacircle(c, new Color(150, 150, 255), bxPx, byPx, 22);
        if (env.isBDodging()) {
            Draw.line(c, new Color(200, 200, 255), bxPx - 12, byPx, bxPx + 12, byPx, 3);
            Draw.line(c, new Color(200, 200, 255), bxPx, byPx - 12, bxPx, byPx + 12, 3);
        }
        drawHpBar(c, bxPx - 18, byPx + 18, 36, 5, env.getBHP() / 100.0, new Color(180, 180, 200));

        // Names
        Surface aTxt = smallFont.render("A", true, new Color(60, 40, 0));
        Surface bTxt = smallFont.render("B", true, new Color(0, 0, 60));
        c.blit(aTxt, axPx - 5, ayPx - 7);
        c.blit(bTxt, bxPx - 5, byPx - 7);
    }

    private void drawHpBar(Surface c, int x, int y, int w, int h, double pct, Color color) {
        Draw.rect(c, new Color(40, 40, 40), new Rect(x, y, w, h));
        int fill = (int) (w * Math.max(0, Math.min(1, pct)));
        Draw.rect(c, color, new Rect(x, y, fill, h));
    }

    private void drawTechnique(Surface c, int technique, int x, int y, int timer) {
        if (technique == 0 || timer <= 0) return;
        String label;
        Color color;
        switch (technique) {
            case 1: label = "P"; color = new Color(255, 100, 100); break;
            case 2: label = "K"; color = new Color(100, 255, 100); break;
            case 3: label = "T"; color = new Color(255, 255, 100); break;
            default: label = "?"; color = new Color(200, 200, 200);
        }
        Surface txt = smallFont.render(label, true, color);
        c.blit(txt, x - 4, y - 6);
    }

    private static double clamp(double v, double lo, double hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    public Surface getCanvas() { return canvas; }
    public int getWidth() { return totalW; }
    public int getHeight() { return totalH; }
}