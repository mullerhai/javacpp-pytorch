/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Event object modeled after pygame.event.Event.
 */
package org.bytedeco.pytorch.rl.pygame.event;

import java.util.HashMap;
import java.util.Map;

/**
 * Pure-Java port of pygame.event.Event. Holds a {@code type} plus an
 * attribute map (analog of {@code event.dict}).
 */
public final class Event {
    public int type;
    public final Map<String, Object> dict = new HashMap<>();

    public Event(int type) {
        this.type = type;
    }
    public Event(int type, Map<String, Object> dict) {
        this.type = type;
        this.dict.putAll(dict);
    }
    public Event attr(String key, Object value) {
        dict.put(key, value);
        return this;
    }
    public Object attr(String key) { return dict.get(key); }

    @Override public String toString() {
        return "Event(type=" + type + ", dict=" + dict + ")";
    }
}