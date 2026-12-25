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

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.URL;
import javax.sound.sampled.*;

/**
 * Represents a sound that can be played.
 *
 * <p>
 * A Sound object loads audio data and can be played multiple times.
 * Sounds are loaded and cached in memory for low-latency playback.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * // Load a sound
 * Sound sound = new Sound("explosion.wav");
 *
 * // Play the sound
 * sound.play();
 *
 * // Play with volume and loops
 * sound.play(-1, 0, 0, 0.5f);  // Loop forever, volume 0.5
 *
 * // Stop the sound
 * sound.stop();
 *
 * // Fade out over 2 seconds
 * sound.fadeout(2000);
 * }</pre>
 */
public class Sound {

    /** Audio data */
    private final byte[] audioData;
    
    /** Audio format */
    private final AudioFormat format;
    
    /** Sound length in milliseconds */
    private final int length;
    
    /** Sound ID in mixer */
    private final int soundId;
    
    /** Current volume (0.0 to 1.0) */
    private float volume = 1.0f;
    
    /** Pan (-1.0 left, 0.0 center, 1.0 right) */
    private float pan = 0.0f;
    
    /** Playback state */
    private volatile boolean playing = false;
    private volatile boolean paused = false;
    
    /** Active clip being played */
    private Clip activeClip;
    
    /** Playback thread */
    private Thread playbackThread;

    /**
     * Load a sound from a file.
     *
     * @param filename Path to the audio file
     * @throws MixerException if loading fails
     */
    public Sound(String filename) throws MixerException {
        this(loadFromFile(filename));
    }

    /**
     * Load a sound from a URL.
     *
     * @param url URL to the audio file
     * @throws MixerException if loading fails
     */
    public Sound(URL url) throws MixerException {
        this(loadFromUrl(url));
    }

    /**
     * Load a sound from an InputStream.
     *
     * @param stream InputStream to read audio data
     * @throws MixerException if loading fails
     */
    public Sound(InputStream stream) throws MixerException {
        this(loadFromStream(stream));
    }

    /**
     * Internal constructor with loaded audio data.
     */
    private Sound(AudioData audioData) {
        this.audioData = audioData.data;
        this.format = audioData.format;
        this.length = (int) (audioData.data.length * 1000L / 
            (format.getSampleRate() * format.getChannels() * 
            (format.getSampleSizeInBits() / 8)));
        this.soundId = Mixer.registerSound(this);
    }

    /**
     * Load audio from a file.
     */
    private static AudioData loadFromFile(String filename) throws MixerException {
        try {
            File file = new File(filename);
            AudioInputStream audioStream = AudioSystem.getAudioInputStream(file);
            return readAudioStream(audioStream);
        } catch (UnsupportedAudioFileException | IOException e) {
            throw new MixerException("Failed to load sound from " + filename, e);
        }
    }

    /**
     * Load audio from a URL.
     */
    private static AudioData loadFromUrl(URL url) throws MixerException {
        try {
            AudioInputStream audioStream = AudioSystem.getAudioInputStream(url);
            return readAudioStream(audioStream);
        } catch (UnsupportedAudioFileException | IOException e) {
            throw new MixerException("Failed to load sound from " + url, e);
        }
    }

    /**
     * Load audio from a stream.
     */
    private static AudioData loadFromStream(InputStream stream) throws MixerException {
        try {
            AudioInputStream audioStream = AudioSystem.getAudioInputStream(stream);
            return readAudioStream(audioStream);
        } catch (UnsupportedAudioFileException | IOException e) {
            throw new MixerException("Failed to load sound from stream", e);
        }
    }

    /**
     * Read audio data from an AudioInputStream.
     */
    private static AudioData readAudioStream(AudioInputStream audioStream) throws IOException {
        AudioFormat targetFormat = new AudioFormat(
            AudioFormat.Encoding.PCM_SIGNED,
            audioStream.getFormat().getSampleRate(),
            16,
            audioStream.getFormat().getChannels(),
            4,  // Frame size
            audioStream.getFormat().getSampleRate(),
            false
        );

        AudioInputStream convertedStream = AudioSystem.getAudioInputStream(targetFormat, audioStream);
        
        // Read all data into byte array
        byte[] buffer = new byte[8192];
        java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream();
        int bytesRead;
        while ((bytesRead = convertedStream.read(buffer)) != -1) {
            baos.write(buffer, 0, bytesRead);
        }
        
        try {
            audioStream.close();
            convertedStream.close();
        } catch (IOException e) {
            // Ignore close errors
        }
        
        return new AudioData(baos.toByteArray(), targetFormat);
    }

    /**
     * Play the sound.
     *
     * @param loops Number of times to loop (-1 = forever, 0 = no loop)
     * @param maxtime Maximum time to play in milliseconds (0 = no limit)
     * @param fadeTime Fade in time in milliseconds (0 = no fade)
     * @param volume Volume (0.0 to 1.0), -1 uses default
     */
    public void play(int loops, int maxtime, int fadeTime, float volume) {
        stop();  // Stop any existing playback

        try {
            // Create clip
            Clip clip = AudioSystem.getClip();
            activeClip = clip;

            // Load audio data
            ByteArrayInputStream bais = new ByteArrayInputStream(audioData);
            clip.open(format, audioData, 0, audioData.length);

            // Set volume if specified
            if (volume >= 0) {
                this.volume = volume;
            }
            updateVolume();

            // Set loop points
            if (loops != 0) {
                clip.loop(loops - 1);  // loops=-1 means loop forever
            }

            // Handle fade in
            if (fadeTime > 0) {
                FloatControl gainControl = (FloatControl) clip.getControl(FloatControl.Type.MASTER_GAIN);
                float startVolume = Mixer.getMasterVolume() * this.volume;
                gainControl.setValue(gainControl.getMinimum());
                // Note: True fade would require a custom implementation
            }

            // Start playback
            playing = true;
            paused = false;
            clip.start();

            // Handle max time
            if (maxtime > 0) {
                new Thread(() -> {
                    try {
                        Thread.sleep(maxtime);
                        stop();
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                }).start();
            }

            // Monitor for end of playback
            playbackThread = new Thread(() -> {
                while (clip.isActive() && !Thread.currentThread().isInterrupted()) {
                    try {
                        Thread.sleep(50);
                    } catch (InterruptedException e) {
                        break;
                    }
                }
                if (!paused) {
                    playing = false;
                }
            });
            playbackThread.start();

        } catch (LineUnavailableException e) {
            throw new MixerException("No audio line available", e);
        }
    }

    /**
     * Play the sound with default settings.
     */
    public void play() {
        play(0, 0, 0, -1);
    }

    /**
     * Stop the sound.
     */
    public void stop() {
        playing = false;
        paused = false;
        
        if (activeClip != null) {
            activeClip.stop();
            activeClip.close();
            activeClip = null;
        }
        
        if (playbackThread != null) {
            playbackThread.interrupt();
            playbackThread = null;
        }
    }

    /**
     * Pause the sound.
     */
    public void pause() {
        if (activeClip != null && playing) {
            activeClip.stop();
            paused = true;
        }
    }

    /**
     * Unpause the sound.
     */
    public void unpause() {
        if (activeClip != null && paused) {
            activeClip.start();
            paused = false;
        }
    }

    /**
     * Check if sound is currently playing.
     */
    public boolean isPlaying() {
        return playing && !paused;
    }

    /**
     * Set the volume.
     *
     * @param volume Volume from 0.0 to 1.0
     */
    public void setVolume(float volume) {
        this.volume = Math.max(0.0f, Math.min(1.0f, volume));
        updateVolume();
    }

    /**
     * Get the volume.
     */
    public float getVolume() {
        return volume;
    }

    /**
     * Set the pan.
     *
     * @param pan Pan from -1.0 (left) to 1.0 (right)
     */
    public void setPan(float pan) {
        this.pan = Math.max(-1.0f, Math.min(1.0f, pan));
        updateVolume();
    }

    /**
     * Get the pan.
     */
    public float getPan() {
        return pan;
    }

    /**
     * Update volume based on master volume, sound volume, and pan.
     */
    void updateVolume() {
        if (activeClip != null) {
            try {
                FloatControl gainControl = (FloatControl) activeClip.getControl(FloatControl.Type.MASTER_GAIN);
                
                // Calculate effective volume considering pan
                float effectiveVolume = Mixer.getMasterVolume() * volume;
                
                // Convert linear volume to dB
                float dB = (float) (20 * Math.log10(effectiveVolume + 0.0001));
                dB = Math.max(gainControl.getMinimum(), Math.min(gainControl.getMaximum(), dB));
                
                gainControl.setValue(dB);
            } catch (IllegalArgumentException e) {
                // Control not available
            }
        }
    }

    /**
     * Fade out the sound over the specified time.
     *
     * @param time Fade time in milliseconds
     */
    public void fadeout(int time) {
        // Simple fade implementation
        new Thread(() -> {
            float startVolume = volume;
            int steps = 20;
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
        }).start();
    }

    /**
     * Get the length of the sound in milliseconds.
     */
    public int getLength() {
        return length;
    }

    /**
     * Get the length in samples.
     */
    public int getRaw() {
        return audioData.length / (format.getSampleSizeInBits() / 8);
    }

    /**
     * Set the playback position.
     *
     * @param position Position in milliseconds
     */
    public void setPosition(int position) {
        if (activeClip != null) {
            int microseconds = position * 1000;
            activeClip.setMicrosecondPosition(microseconds);
        }
    }

    /**
     * Get the current playback position in milliseconds.
     */
    public int getPosition() {
        if (activeClip != null) {
            return (int) (activeClip.getMicrosecondPosition() / 1000);
        }
        return 0;
    }

    /**
     * Clean up resources.
     */
    public void close() {
        stop();
        Mixer.unregisterSound(soundId);
    }

    /**
     * Get the sound ID.
     */
    public int getSoundId() {
        return soundId;
    }

    /**
     * Audio data holder.
     */
    private static class AudioData {
        final byte[] data;
        final AudioFormat format;

        AudioData(byte[] data, AudioFormat format) {
            this.data = data;
            this.format = format;
        }
    }
}
