/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.sprite.Sprite.
 */
package org.bytedeco.pytorch.rl.pygame.sprite;

import java.util.ArrayList;
import java.util.List;

import org.bytedeco.pytorch.rl.pygame.rect.Rect;
import org.bytedeco.pytorch.rl.pygame.surface.Surface;

/**
 * Pure-Java port of pygame.sprite.Sprite. Carries an image, a position
 * rectangle, and a list of groups it belongs to.
 */
public class Sprite {

    public Surface image;
    public Rect rect;
    protected final List<Group> groups = new ArrayList<>();

    public Sprite() {
        this(null, new Rect(0, 0, 0, 0));
    }
    public Sprite(Surface image, Rect rect) {
        this.image = image;
        this.rect = rect;
    }

    public void add(Group g) {
        if (!groups.contains(g)) groups.add(g);
    }
    public void remove(Group g) {
        groups.remove(g);
    }
    public void remove(List<Group> gs) {
        groups.removeAll(gs);
    }
    public List<Group> groups() {
        return new ArrayList<>(groups);
    }
    public boolean alive() {
        return !groups.isEmpty();
    }
    public void kill() {
        for (Group g : new ArrayList<>(groups)) g.remove(this);
        groups.clear();
    }

    public void update() { /* override */ }

    public Surface getImage() { return image; }
    public void setImage(Surface image) { this.image = image; }
}