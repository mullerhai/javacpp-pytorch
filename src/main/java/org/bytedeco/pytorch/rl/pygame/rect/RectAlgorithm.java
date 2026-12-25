/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of Cohen-Sutherland line clipping, used by
 * {@code pygame.Rect.clipline}.
 */
package org.bytedeco.pytorch.rl.pygame.rect;

/**
 * Pure-Java port of the Cohen-Sutherland outcode-based line clipping
 * algorithm used by pygame's {@code Rect.clipline}.
 */
public final class RectAlgorithm {

    private static final int INSIDE = 0;
    private static final int LEFT   = 1;
    private static final int RIGHT  = 2;
    private static final int BOTTOM = 4;
    private static final int TOP    = 8;

    private static int computeCode(int x, int y, int xmin, int ymin, int xmax, int ymax) {
        int code = INSIDE;
        if (x < xmin)      code |= LEFT;
        else if (x > xmax) code |= RIGHT;
        if (y < ymin)      code |= BOTTOM;
        else if (y > ymax) code |= TOP;
        return code;
    }

    /**
     * Clip the line (x1,y1)-(x2,y2) to the rect (xmin,ymin,xmax,ymax).
     * Returns the clipped endpoints or {@code null} if the line lies
     * entirely outside the rect.
     */
    public static int[] clipLine(int xmin, int ymin, int xmax, int ymax,
                                 int x1, int y1, int x2, int y2) {
        int code1 = computeCode(x1, y1, xmin, ymin, xmax, ymax);
        int code2 = computeCode(x2, y2, xmin, ymin, xmax, ymax);
        boolean accept = false;

        while (true) {
            if ((code1 | code2) == 0)      { accept = true; break; }
            if ((code1 & code2)  != 0)      { break; }
            int codeOut = code1 != 0 ? code1 : code2;
            int x = 0, y = 0;
            double slope = (x2 - x1) == 0 ? 0 : (double) (y2 - y1) / (x2 - x1);
            if ((codeOut & TOP) != 0) {
                x = x1 + (int) Math.round((xmax - x1) / slope);
                y = ymax;
            } else if ((codeOut & BOTTOM) != 0) {
                x = x1 + (int) Math.round((xmin - x1) / slope);
                y = ymin;
            } else if ((codeOut & RIGHT) != 0) {
                y = y1 + (int) Math.round((ymax - y1) * slope);
                x = xmax;
            } else if ((codeOut & LEFT) != 0) {
                y = y1 + (int) Math.round((ymin - y1) * slope);
                x = xmin;
            }
            if (codeOut == code1) {
                x1 = x; y1 = y;
                code1 = computeCode(x1, y1, xmin, ymin, xmax, ymax);
            } else {
                x2 = x; y2 = y;
                code2 = computeCode(x2, y2, xmin, ymin, xmax, ymax);
            }
        }
        if (!accept) return null;
        return new int[] { x1, y1, x2, y2 };
    }

    private RectAlgorithm() {}
}