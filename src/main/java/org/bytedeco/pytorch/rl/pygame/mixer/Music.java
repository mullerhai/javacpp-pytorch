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

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.URL;
import javax.sound.sampled.*;

/**
 * Music playback controller for pygame Java port.
 *
 * <p>
 * This class provides functionality for streaming music playback.
 * Unlike Sound objects, Music streams audio data which is more memory-efficient
 * for long audio files like background music.
 *
 * <p>
 * Only one music track can be played at a time.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Load music file
 * Music.load("background.ogg");
 *
 * // Play music (loops 3 times by default, -1 = forever)
 * Music.play(3);
 *
 * // Pause and resume
 * Music.pause();
 * Music.unpause();
 *
 * // Stop playback
 * Music.stop();
 *
 * // Fade out over 3 seconds
 * Music.fadeout(3000);
 *
 * // Set volume (0.0 to 1.0)
 * Music.setVolume(0.7f);
 *
 * // Get info about current track
 * Music.Info info = Music.getMusic();
 * System.out.println("Playing: " + info.title);
 *
 * // Clean up
 * Music.unload();
 * }</pre>
 */
public final class Music {

    /** Currently loaded music file */
    private static String currentFile = null;
    
    /** Audio format of loaded music */
    private static AudioFormat audioFormat = null;
    
    /** Music data (for short files, we load entirely) */
    private static byte[] musicData = null;
    
    /** Active clip for music playback */
    private static Clip musicClip = null;
    
    /** Playback thread */
    private static Thread musicThread = null;
    
    /** Whether music is playing */
    private static volatile boolean isPlaying = false;
    
    /** Whether music is paused */
    private static volatile boolean isPaused = false;
    
    /** Current volume */
    private static float volume = 1.0f;
    
    /** Current position for resume */
    private static long pausePosition = 0;

    private Music() {}  // Utility class

    /**
     * Load a music file for playback.
     *
     * @param filename Path to the music file
     * @throws MixerException if loading fails
     */
    public static void load(String filename) throws MixerException {
        unload();  // Unload any existing music

        try {
            File file = new File(filename);
            AudioInputStream audioStream = AudioSystem.getAudioInputStream(file);
            
            // Convert to standard format
            audioFormat = new AudioFormat(
                AudioFormat.Encoding.PCM_SIGNED,
                audioStream.getFormat().getSampleRate(),
                16,
                2,  // Stereo
                4,  // Frame size
                audioStream.getFormat().getSampleRate(),
                false
            );

            AudioInputStream convertedStream = AudioSystem.getAudioInputStream(audioFormat, audioStream);
            
            // Read all data
            byte[] buffer = new byte[8192];
            java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream();
            int bytesRead;
            while ((bytesRead = convertedStream.read(buffer)) != -1) {
                baos.write(buffer, 0, bytesRead);
            }
            
            musicData = baos.toByteArray();
            currentFile = filename;
            
            audioStream.close();
            convertedStream.close();
            
        } catch (UnsupportedAudioFileException | IOException e) {
            throw new MixerException("Failed to load music from " + filename, e);
        }
    }

    /**
     * Load music from a URL.
     *
     * @param url URL to the music file
     * @throws MixerException if loading fails
     */
    public static void load(URL url) throws MixerException {
        unload();

        try {
            AudioInputStream audioStream = AudioSystem.getAudioInputStream(url);
            
            audioFormat = new AudioFormat(
                AudioFormat.Encoding.PCM_SIGNED,
                audioStream.getFormat().getSampleRate(),
                16,
                2,
                4,
                audioStream.getFormat().getSampleRate(),
                false
            );

            AudioInputStream convertedStream = AudioSystem.getAudioInputStream(audioFormat, audioStream);
            
            byte[] buffer = new byte[8192];
            java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream();
            int bytesRead;
            while ((bytesRead = convertedStream.read(buffer)) != -1) {
                baos.write(buffer, 0, bytesRead);
            }
            
            musicData = baos.toByteArray();
            audioStream.close();
            convertedStream.close();
            
        } catch (UnsupportedAudioFileException | IOException e) {
            throw new MixerException("Failed to load music from " + url, e);
        }
    }

    /**
     * Load music from an InputStream.
     *
     * @param stream InputStream to read music data
     * @throws MixerException if loading fails
     */
    public static void load(InputStream stream) throws MixerException {
        unload();

        try {
            AudioInputStream audioStream = AudioSystem.getAudioInputStream(stream);
            
            audioFormat = new AudioFormat(
                AudioFormat.Encoding.PCM_SIGNED,
                audioStream.getFormat().getSampleRate(),
                16,
                2,
                4,
                audioStream.getFormat().getSampleRate(),
                false
            );

            AudioInputStream convertedStream = AudioSystem.getAudioInputStream(audioFormat, audioStream);
            
            byte[] buffer = new byte[8192];
            java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream();
            int bytesRead;
            while ((bytesRead = convertedStream.read(buffer)) != -1) {
                baos.write(buffer, 0, bytesRead);
            }
            
            musicData = baos.toByteArray();
            audioStream.close();
            convertedStream.close();
            
        } catch (UnsupportedAudioFileException | IOException e) {
            throw new MixerException("Failed to load music from stream", e);
        }
    }

    /**
     * Unload the current music.
     */
    public static void unload() {
        stop();
        musicData = null;
        audioFormat = null;
        currentFile = null;
    }

    /**
     * Play the loaded music.
     *
     * @param loops Number of times to loop (-1 = forever, 0 = play once)
     */
    public static void play(int loops) {
        play(loops, 0.0f);
    }

    /**
     * Play the loaded music with specified start position.
     *
     * @param loops Number of times to loop (-1 = forever)
     * @param start Position in seconds to start from
     */
    public static void play(int loops, float start) {
        if (musicData == null || audioFormat == null) {
            throw new MixerException("No music loaded");
        }

        stop();

        try {
            musicClip = AudioSystem.getClip();
            musicClip.open(audioFormat, musicData, 0, musicData.length);
            
            // Set start position
            if (start > 0) {
                musicClip.setMicrosecondPosition((long) (start * 1_000_000));
            }

            // Set volume
            updateVolume();

            // Start playback
            isPlaying = true;
            isPaused = false;
            
            if (loops < 0) {
                musicClip.loop(Clip.LOOP_CONTINUOUSLY);
            } else if (loops > 0) {
                musicClip.loop(loops - 1);
            }
            
            musicClip.start();

            // Monitor for end
            musicThread = new Thread(() -> {
                while (musicClip.isActive() && !Thread.currentThread().isInterrupted()) {
                    try {
                        Thread.sleep(100);
                    } catch (InterruptedException e) {
                        break;
                    }
                }
                if (!isPaused) {
                    isPlaying = false;
                }
            });
            musicThread.start();

        } catch (LineUnavailableException e) {
            throw new MixerException("No audio line available for music", e);
        }
    }

    /**
     * Start playing music from the beginning.
     */
    public static void rewind() {
        if (musicClip != null) {
            musicClip.setFramePosition(0);
        }
    }

    /**
     * Stop music playback.
     */
    public static void stop() {
        isPlaying = false;
        isPaused = false;
        pausePosition = 0;

        if (musicClip != null) {
            musicClip.stop();
            musicClip.close();
            musicClip = null;
        }

        if (musicThread != null) {
            musicThread.interrupt();
            musicThread = null;
        }
    }

    /**
     * Pause music playback.
     */
    public static void pause() {
        if (musicClip != null && isPlaying && !isPaused) {
            pausePosition = musicClip.getMicrosecondPosition();
            musicClip.stop();
            isPaused = true;
        }
    }

    /**
     * Resume paused music.
     */
    public static void unpause() {
        if (musicClip != null && isPaused) {
            musicClip.setMicrosecondPosition(pausePosition);
            musicClip.start();
            isPaused = false;
        }
    }

    /**
     * Fade out music over the specified time.
     *
     * @param time Fade time in milliseconds
     */
    public static void fadeout(int time) {
        new Thread(() -> {
            float startVolume = volume;
            int steps = 30;
            int stepTime = time / steps;
            
            for (int i = steps; i >= 0; i--) {
                setVolume(startVolume * i / steps);
                try {
                    Thread.sleep(stepTime);
                } catch (InterruptedException e) {
                    break;
                }
            }
            stop();
            volume = startVolume;  // Restore volume
        }).start();
    }

    /**
     * Set the music volume.
     *
     * @param volume Volume from 0.0 to 1.0
     */
    public static void setVolume(float volume) {
        Music.volume = Math.max(0.0f, Math.min(1.0f, volume));
        updateVolume();
    }

    /**
     * Get the music volume.
     */
    public static float getVolume() {
        return volume;
    }

    /**
     * Update volume on the clip.
     */
    private static void updateVolume() {
        if (musicClip != null) {
            try {
                FloatControl gainControl = (FloatControl) musicClip.getControl(FloatControl.Type.MASTER_GAIN);
                float effectiveVolume = Mixer.getMasterVolume() * Mixer.getMusicVolume() * volume;
                float dB = (float) (20 * Math.log10(effectiveVolume + 0.0001));
                dB = Math.max(gainControl.getMinimum(), Math.min(gainControl.getMaximum(), dB));
                gainControl.setValue(dB);
            } catch (IllegalArgumentException e) {
                // Control not available
            }
        }
    }

    /**
     * Check if music is currently playing.
     */
    public static boolean getPlaying() {
        return isPlaying && !isPaused;
    }

    /**
     * Check if music is paused.
     */
    public static boolean isPaused() {
        return isPaused;
    }

    /**
     * Get the current playback position in seconds.
     */
    public static double getPos() {
        if (musicClip != null) {
            return musicClip.getMicrosecondPosition() / 1_000_000.0;
        }
        return 0.0;
    }

    /**
     * Set the playback position in seconds.
     *
     * @param pos Position in seconds
     */
    public static void setPos(double pos) {
        if (musicClip != null) {
            musicClip.setMicrosecondPosition((long) (pos * 1_000_000));
        }
    }

    /**
     * Get the duration of the loaded music in seconds.
     */
    public static double getLength() {
        if (musicData != null && audioFormat != null) {
            long bytes = musicData.length;
            long frames = bytes / (audioFormat.getFrameSize());
            return (double) frames / audioFormat.getFrameRate();
        }
        return 0.0;
    }

    /**
     * Get information about the currently loaded music.
     */
    public static Info getMusic() {
        if (currentFile == null) {
            return null;
        }
        return new Info(
            currentFile,            // title (filename)
            null,                   // artist
            null,                   // album
            null,                   // copyright
            getLength(),            // length in seconds
            (int) audioFormat.getSampleRate()  // sample rate
        );
    }

    /**
     * Check if music is currently loaded.
     */
    public static boolean getBusy() {
        return isPlaying;
    }

    /**
     * End the music stream immediately.
     */
    public static void end() {
        stop();
    }

    /**
     * Music information holder.
     */
    public static class Info {
        /** Title (usually filename) */
        public final String title;
        
        /** Artist name */
        public final String artist;
        
        /** Album name */
        public final String album;
        
        /** Copyright notice */
        public final String copyright;
        
        /** Length in seconds */
        public final double length;
        
        /** Sample rate */
        public final int sampleRate;

        public Info(String title, String artist, String album, 
                    String copyright, double length, int sampleRate) {
            this.title = title;
            this.artist = artist;
            this.album = album;
            this.copyright = copyright;
            this.length = length;
            this.sampleRate = sampleRate;
        }
    }
}
