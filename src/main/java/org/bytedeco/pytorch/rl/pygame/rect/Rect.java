/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of pygame.Rect.
 * Provides the same 12 collide* helpers plus basic geometry.
 */
package org.bytedeco.pytorch.rl.pygame.rect;

/**
 * Pure-Java port of pygame.Rect. Stores (x, y, w, h) integers and
 * provides the 12 official collide* helpers + move/clip/inflate/etc.
 */
public final class Rect {
    public int x, y, width, height;

    public Rect(int x, int y, int width, int height) {
        this.x = x; this.y = y;
        this.width = width; this.height = height;
    }

    public Rect(Rect r) { this(r.x, r.y, r.width, r.height); }

    // ---- Tuple-like helpers (mirrors pygame.Rect API) ----

    public int[] toTuple()    { return new int[] { x, y, width, height }; }
    public int left()          { return x; }
    public int right()         { return x + width; }
    public int top()           { return y; }
    public int bottom()        { return y + height; }
    public int centerx()       { return x + width / 2; }
    public int centery()       { return y + height / 2; }
    public int[] center()      { return new int[] { centerx(), centery() }; }
    public int[] topleft()     { return new int[] { x, y }; }
    public int[] topright()    { return new int[] { right(), y }; }
    public int[] bottomleft()  { return new int[] { x, bottom() }; }
    public int[] bottomright() { return new int[] { right(), bottom() }; }
    public int[] midtop()      { return new int[] { centerx(), y }; }
    public int[] midbottom()   { return new int[] { centerx(), bottom() }; }
    public int[] midleft()     { return new int[] { x, centery() }; }
    public int[] midright()    { return new int[] { right(), centery() }; }
    public int size()          { return width * height; }

    public boolean contains(int px, int py) {
        return px >= left() && px < right() && py >= top() && py < bottom();
    }
    public boolean contains(Rect r) {
        return left()   <= r.left()  && right()  >= r.right()
            && top()    <= r.top()   && bottom() >= r.bottom();
    }
    public boolean colliderect(Rect r) {
        return left() < r.right()  && right()  > r.left()
            && top()  < r.bottom() && bottom() > r.top();
    }
    public boolean collidelist(Rect[] rects) {
        for (int i = 0; i < rects.length; i++)
            if (colliderect(rects[i])) return true;
        return false;
    }
    public int[] collidelistall(Rect[] rects) {
        java.util.List<Integer> hits = new java.util.ArrayList<>();
        for (int i = 0; i < rects.length; i++)
            if (colliderect(rects[i])) hits.add(i);
        int[] out = new int[hits.size()];
        for (int i = 0; i < hits.size(); i++) out[i] = hits.get(i);
        return out;
    }
    public Rect collidelistallRect(Rect[] rects) {
        Rect r = new Rect(0, 0, 0, 0);
        boolean any = false;
        for (Rect other : rects) {
            if (colliderect(other)) {
                if (!any) { r = new Rect(other); any = true; }
                else      { r = union(r, other); }
            }
        }
        return any ? r : new Rect(0, 0, 0, 0);
    }
    public Rect clip(Rect other) {
        int nx = Math.max(x, other.x);
        int ny = Math.max(y, other.y);
        int nr = Math.min(right(),  other.right());
        int nb = Math.min(bottom(), other.bottom());
        int w = nr - nx;
        int h = nb - ny;
        if (w <= 0 || h <= 0) return new Rect(0, 0, 0, 0);
        return new Rect(nx, ny, w, h);
    }
    public Rect clipline(int x1, int y1, int x2, int y2) {
        // Cohen-Sutherland
        int[] out = RectAlgorithm.clipLine(x, y, x + width, y + height,
                                           x1, y1, x2, y2);
        if (out == null) return new Rect(0, 0, 0, 0);
        // Encode endpoints in a Rect for parity with pygame.
        return new Rect(out[0], out[1], out[2] - out[0], out[3] - out[1]);
    }
    public Rect union(Rect other) { return union(this, other); }
    public Rect unionall(Rect[] rects) {
        Rect r = new Rect(this);
        for (Rect other : rects) r = union(r, other);
        return r;
    }
    public Rect inflate(int dx, int dy) {
        return new Rect(x - dx / 2, y - dy / 2, width + dx, height + dy);
    }
    public Rect update(int x, int y, int w, int h) {
        this.x = x; this.y = y; this.width = w; this.height = h;
        return this;
    }
    public Rect move(int dx, int dy) {
        return new Rect(x + dx, y + dy, width, height);
    }

    private static Rect union(Rect a, Rect b) {
        int nx = Math.min(a.left(),  b.left());
        int ny = Math.min(a.top(),   b.top());
        int nr = Math.max(a.right(), b.right());
        int nb = Math.max(a.bottom(),b.bottom());
        return new Rect(nx, ny, nr - nx, nb - ny);
    }

    // ---- Static collide helpers (pygame-style) ----

    public static boolean colliderect(Rect a, Rect b) { return a.colliderect(b); }

    /** Test collision with a single-point circle. */
    public boolean collidecircle(int cx, int cy, int r) {
        // closest point in rect to (cx,cy)
        int closestX = Math.max(left(), Math.min(cx, right()));
        int closestY = Math.max(top(),  Math.min(cy, bottom()));
        int dx = cx - closestX, dy = cy - closestY;
        return dx * dx + dy * dy <= r * r;
    }

    public static Rect copy(Rect r) { return new Rect(r); }

    @Override public boolean equals(Object o) {
        if (!(o instanceof Rect)) return false;
        Rect r = (Rect) o;
        return x == r.x && y == r.y && width == r.width && height == r.height;
    }
    @Override public int hashCode() {
        return x * 73856093 ^ y * 19349663 ^ width * 83492791 ^ height;
    }
    @Override public String toString() {
        return "<rect(" + x + ", " + y + ", " + width + ", " + height + ")>";
    }
}