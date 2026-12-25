/*
 * Copyright (C) 2024 torchMuller Project
 *
 * AWT-driven event queue mirroring pygame.event.
 *
 * We register an AWT KeyListener / MouseListener / MouseMotionListener
 * (attached to the active PygameWindow canvas) and forward their
 * events as pygame-style Event objects.
 */
package org.bytedeco.pytorch.rl.pygame.event;

import java.awt.event.KeyAdapter;
import java.awt.event.KeyEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.event.MouseWheelEvent;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import org.bytedeco.pytorch.rl.pygame.display.DisplayEnvironment;
import org.bytedeco.pytorch.rl.pygame.display.PygameWindow;

/**
 * Pure-Java port of pygame's event queue. The queue is fed by AWT
 * listeners installed on the active {@link PygameWindow} canvas and
 * drained via {@link #get()} / {@link #poll()} / {@link #wait()}.
 */
public final class EventQueue {

    private static final Deque<Event> QUEUE = new ArrayDeque<>();
    private static final Set<Integer> BLOCKED = new HashSet<>();
    private static boolean installed;
    private static final Object LOCK = new Object();

    private EventQueue() {}

    public static void installAwtListeners() {
        if (installed) return;
        PygameWindow w = DisplayEnvironment.getWindow();
        if (w == null) return;
        java.awt.Canvas c = w.getCanvas();
        c.addKeyListener(new KeyAdapter() {
            @Override public void keyPressed(KeyEvent e) {
                post(new Event(EventType.KEYDOWN)
                    .attr("key",  e.getKeyCode())
                    .attr("mod",  e.getModifiersEx())
                    .attr("unicode", e.getKeyChar()));
            }
            @Override public void keyReleased(KeyEvent e) {
                post(new Event(EventType.KEYUP)
                    .attr("key",  e.getKeyCode())
                    .attr("mod",  e.getModifiersEx())
                    .attr("unicode", e.getKeyChar()));
            }
        });
        c.addMouseListener(new MouseAdapter() {
            @Override public void mousePressed(MouseEvent e) {
                post(new Event(EventType.MOUSEBUTTONDOWN)
                    .attr("button", e.getButton())
                    .attr("pos",    new int[] { e.getX(), e.getY() }));
            }
            @Override public void mouseReleased(MouseEvent e) {
                post(new Event(EventType.MOUSEBUTTONUP)
                    .attr("button", e.getButton())
                    .attr("pos",    new int[] { e.getX(), e.getY() }));
            }
        });
        c.addMouseMotionListener(new MouseAdapter() {
            @Override public void mouseMoved(MouseEvent e) {
                post(new Event(EventType.MOUSEMOTION)
                    .attr("pos",  new int[] { e.getX(), e.getY() })
                    .attr("rel",  new int[] { 0, 0 })
                    .attr("buttons", 0));
            }
        });
        c.addMouseWheelListener((MouseWheelEvent e) -> {
            post(new Event(EventType.MOUSEWHEEL)
                .attr("which", e.getButton())
                .attr("pos",   new int[] { e.getX(), e.getY() }));
        });
        installed = true;
    }

    /** Post an event onto the queue (honors blocked types). */
    public static void post(Event e) {
        synchronized (LOCK) {
            if (!BLOCKED.contains(e.type)) QUEUE.addLast(e);
        }
    }

    public static void post(int type) { post(new Event(type)); }

    public static List<Event> get() {
        synchronized (LOCK) {
            installAwtListeners();
            List<Event> out = new ArrayList<>(QUEUE);
            QUEUE.clear();
            return out;
        }
    }

    public static Event poll() {
        synchronized (LOCK) {
            installAwtListeners();
            return QUEUE.pollFirst();
        }
    }

    public static Event blockingWait() {
        synchronized (LOCK) {
            while (true) {
                installAwtListeners();
                Event e = QUEUE.pollFirst();
                if (e != null) return e;
                try { LOCK.wait(10); }
                catch (InterruptedException ignored) { Thread.currentThread().interrupt(); }
            }
        }
    }

    public static Event peek(int types) {
        synchronized (LOCK) {
            for (Event e : QUEUE) if (e.type == types) return e;
            return null;
        }
    }

    public static void clear() {
        synchronized (LOCK) { QUEUE.clear(); }
    }

    public static void setBlocked(int type, boolean blocked) {
        synchronized (LOCK) {
            if (blocked) BLOCKED.add(type); else BLOCKED.remove(type);
        }
    }

    public static boolean isBlocked(int type) {
        synchronized (LOCK) { return BLOCKED.contains(type); }
    }

    public static void pump() { /* AWT delivers events via listeners. */ }
}