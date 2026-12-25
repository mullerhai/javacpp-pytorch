/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Demonstrates sprite collision detection via the sprite.Group API.
 */
package org.bytedeco.pytorch.rl.pygame.examples;

import org.bytedeco.pytorch.rl.pygame.color.Color;
import org.bytedeco.pytorch.rl.pygame.display.Display;
import org.bytedeco.pytorch.rl.pygame.draw.Draw;
import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.sprite.Group;
import org.bytedeco.pytorch.rl.pygame.sprite.Sprite;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;
import org.bytedeco.pytorch.rl.pygame.time.Clock;

import java.util.Random;

/**
 * Spawns N randomly-moving sprites; reports collisions per frame.
 * Demonstrates Group.update() / Group.draw() / Rect.colliderect().
 */
public final class SpriteCollisionExample {

    public static void main(String[] args) throws InterruptedException {
        Display.init();
        Surface screen = Display.set_mode(800, 600, 0, "Sprite Collision");
        Clock clock = new Clock();

        Group group = new Group();
        Random rnd = new Random(42);
        for (int i = 0; i < 50; i++) {
            Sprite s = new Sprite();
            Surface img = new Surface(20, 20);
            img.fill(new Color(50 + rnd.nextInt(150), 50 + rnd.nextInt(150), 50 + rnd.nextInt(150)));
            s.image = img;
            s.rect = new Rect(rnd.nextInt(780), rnd.nextInt(580), 20, 20);
            group.add(s);
        }

        for (int frame = 0; frame < 200; frame++) {
            screen.fill(new Color(15, 20, 30));
            // Move every sprite.
            for (Sprite s : group) {
                s.rect.move((int) (Math.random() * 6 - 3), (int) (Math.random() * 6 - 3));
                if (s.rect.x < 0) s.rect.x = 0;
                if (s.rect.y < 0) s.rect.y = 0;
                if (s.rect.right()  > 800) s.rect.x = 780;
                if (s.rect.bottom() > 600) s.rect.y = 580;
            }
            // Naive O(n^2) collision count.
            int collisions = 0;
            Sprite[] arr = group.sprites().toArray(new Sprite[0]);
            for (int i = 0; i < arr.length; i++)
                for (int j = i + 1; j < arr.length; j++)
                    if (arr[i].rect.colliderect(arr[j].rect)) collisions++;
            Draw.line(screen, new Color(255, 255, 0), 0, 0, 100, 100);

            group.draw(screen);
            Display.flip();
            clock.tick(60);
            if (frame % 20 == 0) {
                System.out.println("Frame " + frame + " collisions=" + collisions);
            }
        }
        Display.quit();
        System.out.println("Done.");
    }
}