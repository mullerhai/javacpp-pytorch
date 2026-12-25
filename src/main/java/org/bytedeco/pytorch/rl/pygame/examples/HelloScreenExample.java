/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Demonstrates basic draw + event primitives in the pygame Java port.
 */
package org.bytedeco.pytorch.rl.pygame.examples;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.draw.Draw;
import org.bytedeco.pytorch.rl.pygame.event.Event;
import org.bytedeco.pytorch.rl.pygame.event.EventQueue;
import org.bytedeco.pytorch.rl.pygame.event.EventType;
import org.bytedeco.pytorch.rl.pygame.gfxdraw.GfxDraw;
import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;
import org.bytedeco.pytorch.rl.pygame.time.Clock;
import org.bytedeco.pytorch.rl.pygame.transform.Transform;

import java.util.List;

/**
 * Hello screen example: clear, draw a polygon + circle, blit a
 * transformed sprite, and quit on ESC or QUIT.
 */
public final class HelloScreenExample {
    public static void main(String[] args) throws InterruptedException {
        Display.init();
        Surface screen = Display.set_mode(640, 480, 0, "Hello pygame-java");
        Clock clock = new Clock();

        Surface ball = new Surface(40, 40);
        ball.fill(new Color(255, 0, 0));
        GfxDraw.filledCircle(ball, new Color(255, 255, 0), 20, 20, 20);
        ball = Transform.rotate(ball, 30);

        int bx = 100, by = 100, dx = 3, dy = 2;
        for (int i = 0; i < 300; i++) {
            screen.fill(new Color(20, 30, 50));
            Draw.rect(screen, new Color(0, 255, 0), new Rect(50, 50, 540, 380), 4);
            int[] xs = {320, 460, 460, 320, 180};
            int[] ys = {250, 350, 450, 350, 250};
            Draw.polygon(screen, new Color(180, 120, 240), xs, ys);
            GfxDraw.filledCircle(screen, new Color(255, 200, 0), 320, 200, 60);
            screen.blit(ball, bx, by);

            bx += dx; by += dy;
            if (bx < 0 || bx + ball.width > 640)  dx = -dx;
            if (by < 0 || by + ball.height > 480) dy = -dy;

            Display.flip();
            clock.tick(60);
            List<?> events = EventQueue.get();
            for (Object o : events) {
                if (o instanceof Event) {
                    Event ev =
                        (Event) o;
                    if (ev.type == EventType.QUIT
                        || (ev.type == EventType.KEYDOWN
                            && ((Integer) ev.attr("key")) == 27)) {
                        Display.quit();
                        System.out.println("Total frames: " + (i + 1));
                        return;
                    }
                }
            }
        }
        System.out.println("Total frames: 300");
        Display.quit();
    }
}