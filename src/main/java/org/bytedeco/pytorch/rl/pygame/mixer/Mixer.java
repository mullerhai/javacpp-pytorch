/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.pygame.mixer;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import javax.sound.sampled.*;

/**
 * Sound and music playback module for pygame Java port.
 *
 * <p>
 * This module provides functionality for loading and playing sounds,
 * as well as streaming music playback. It wraps Java's javax.sound.sampled
 * API to provide pygame-compatible audio functionality.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Initialize mixer
 * Mixer.init(22050, -16, 2, 1024);
 *
 * // Load and play a sound
 * Sound sound = new Sound("explosion.wav");
 * sound.play();
 *
 * // Load and play music
 * Music.load("background.ogg");
 * Music.play();
 *
 * // Clean up
 * Mixer.quit();
 * }</pre>
 *
 * @see Music
 * @see Sound
 */
public final class Mixer {

    /** Default mixer settings */
    public static final int DEFAULT_FREQUENCY = 22050;
    public static final int DEFAULT_SIZE = -16;  // Signed 16-bit
    public static final int DEFAULT_CHANNELS = 2;  // Stereo
    public static final int DEFAULT_BUFFER = 1024;

    /** Mixer state */
    private static boolean initialized = false;
    private static int frequency;
    private static int size;
    private static int channels;
    private static int bufferSize;
    private static AudioFormat audioFormat;
    private static Mixer.Info[] mixerInfo;
    
    /** Active sounds by ID */
    private static final Map<Integer, Sound> activeSounds = new ConcurrentHashMap<>();
    private static int nextSoundId = 0;

    /** Volume settings */
    private static float masterVolume = 1.0f;
    private static float musicVolume = 1.0f;

    private Mixer() {}  // Utility class

    /**
     * Initialize the mixer module.
     *
     * @param frequency Sample rate (e.g., 22050, 44100)
     * @param size Bits per sample (-16, -8, 8, or 16)
     * @param channels Number of channels (1=mono, 2=stereo)
     * @param buffer Buffer size
     */
    public static void init(int frequency, int size, int channels, int bufferSize) {
        if (initialized) {
            return;
        }

        Mixer.frequency = frequency > 0 ? frequency : DEFAULT_FREQUENCY;
        Mixer.size = size;
        Mixer.channels = channels > 0 ? channels : DEFAULT_CHANNELS;
        Mixer.bufferSize = bufferSize > 0 ? bufferSize : DEFAULT_BUFFER;

        // Create audio format
        boolean signed = size < 0;
        boolean bigEndian = false;
        int bits = Math.abs(size);

        audioFormat = new AudioFormat(frequency, bits, channels, signed, bigEndian);

        // Get available mixers
        Mixer.Info[] mixerInfo = new Mixer.Info[1];
        mixerInfo[0] = new Mixer.Info(
            "Java Sound Mixer",
            "torchMuller",
            "Java Sound API Mixer",
            System.getProperty("java.version")
        );

        initialized = true;
    }

    /**
     * Initialize with default settings.
     */
    public static void init() {
        init(DEFAULT_FREQUENCY, DEFAULT_SIZE, DEFAULT_CHANNELS, DEFAULT_BUFFER);
    }

    /**
     * Quit the mixer and stop all sounds.
     */
    public static void quit() {
        if (!initialized) {
            return;
        }

        // Stop all active sounds
        for (Sound sound : activeSounds.values()) {
            sound.stop();
        }
        activeSounds.clear();

        // Stop music
        Music.stop();
        Music.unload();

        initialized = false;
    }

    /**
     * Check if mixer is initialized.
     */
    public static boolean getInit() {
        return initialized;
    }

    /**
     * Get the current audio frequency.
     */
    public static int getFrequency() {
        return frequency;
    }

    /**
     * Get the current sample size.
     */
    public static int getSize() {
        return size;
    }

    /**
     * Get the current number of channels.
     */
    public static int getChannels() {
        return channels;
    }

    /**
     * Get the buffer size.
     */
    public static int getBuffer() {
        return bufferSize;
    }

    /**
     * Get the audio format.
     */
    public static AudioFormat getAudioFormat() {
        return audioFormat;
    }

    /**
     * Set the master volume.
     *
     * @param volume Volume from 0.0 to 1.0
     */
    public static void setMasterVolume(float volume) {
        masterVolume = Math.max(0.0f, Math.min(1.0f, volume));
        
        // Update all active sounds
        for (Sound sound : activeSounds.values()) {
            sound.updateVolume();
        }
        
        Music.setVolume(musicVolume);
    }

    /**
     * Get the master volume.
     */
    public static float getMasterVolume() {
        return masterVolume;
    }

    /**
     * Set the music volume.
     *
     * @param volume Volume from 0.0 to 1.0
     */
    public static void setMusicVolume(float volume) {
        musicVolume = Math.max(0.0f, Math.min(1.0f, volume));
        Music.setVolume(musicVolume);
    }

    /**
     * Get the music volume.
     */
    public static float getMusicVolume() {
        return musicVolume;
    }

    /**
     * Allocate a specific number of channels.
     *
     * @param numChannels Number of channels to allocate
     */
    public static void setNumChannels(int numChannels) {
        // In Java implementation, we don't need explicit channel allocation
        // This is a no-op for compatibility
    }

    /**
     * Get the number of available channels.
     */
    public static int getNumChannels() {
        return 8;  // Default channel count
    }

    /**
     * Stop all sounds on all channels.
     */
    public static void stop() {
        for (Sound sound : activeSounds.values()) {
            sound.stop();
        }
        activeSounds.clear();
    }

    /**
     * Pause all sounds.
     */
    public static void pause() {
        for (Sound sound : activeSounds.values()) {
            sound.pause();
        }
        Music.pause();
    }

    /**
     * Unpause all sounds.
     */
    public static void unpause() {
        for (Sound sound : activeSounds.values()) {
            sound.unpause();
        }
        Music.unpause();
    }

    /**
     * Get mixer info.
     */
    public static Mixer.Info[] getMixerInfo() {
        return mixerInfo;
    }

    /**
     * Register an active sound.
     */
    static int registerSound(Sound sound) {
        int id = nextSoundId++;
        activeSounds.put(id, sound);
        return id;
    }

    /**
     * Unregister a sound.
     */
    static void unregisterSound(int id) {
        activeSounds.remove(id);
    }

    /**
     * Get a sound by ID.
     */
    static Sound getSound(int id) {
        return activeSounds.get(id);
    }

    /**
     * Mixer information holder.
     */
    public static class Info {
        private final String name;
        private final String vendor;
        private final String description;
        private final String version;

        public Info(String name, String vendor, String description, String version) {
            this.name = name;
            this.vendor = vendor;
            this.description = description;
            this.version = version;
        }

        public String getName() { return name; }
        public String getVendor() { return vendor; }
        public String getDescription() { return description; }
        public String getVersion() { return version; }
    }
}
