/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.sprite.Group.
 */
package org.bytedeco.pytorch.rl.pygame.sprite;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;

import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Pure-Java port of pygame.sprite.Group.
 */
public class Group implements Iterable<Sprite> {

    protected final List<Sprite> sprites = new ArrayList<>();
    protected final List<Sprite> dead = new ArrayList<>();

    public Group() {}
    public Group(Sprite s) { add(s); }

    public void add(Sprite s) { sprites.add(s); s.add(this); }
    public void add(Sprite... ss) { for (Sprite s : ss) add(s); }
    public void add(Group g) { for (Sprite s : g.sprites) add(s); }
    public void remove(Sprite s) { s.remove(this); dead.add(s); }
    public void remove(Sprite... ss) { for (Sprite s : ss) remove(s); }

    public boolean has(Sprite s) { return sprites.contains(s); }
    public int size() { return sprites.size(); }

    @Override public Iterator<Sprite> iterator() {
        return new ArrayList<>(sprites).iterator();
    }

    public void update() {
        for (Sprite s : new ArrayList<>(sprites)) s.update();
        if (!dead.isEmpty()) {
            sprites.removeAll(dead);
            dead.clear();
        }
    }

    public void draw(Surface surface) {
        for (Sprite s : sprites) {
            if (s.image != null) {
                surface.blit(s.image, s.rect.x, s.rect.y);
            }
        }
    }

    public void clear(Surface surface, Surface background) {
        for (Sprite s : sprites) {
            surface.blit(background, s.rect.x, s.rect.y);
        }
    }

    public void empty() {
        for (Sprite s : sprites) s.remove(this);
        sprites.clear();
    }

    public List<Sprite> sprites() { return new ArrayList<>(sprites); }
}