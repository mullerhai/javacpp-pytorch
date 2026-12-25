package org.bytedeco.pytorch.llm.omni.media;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Synthesizes a real WAV song from an LLM-produced music spec.
 *
 * <p>The spec format:</p>
 * <pre>
 * TITLE: Midnight Train
 * TEMPO: 96
 * KEY: A minor
 * LYRIC: The train leaves at midnight
 * LYRIC: carrying all my dreams away
 * CHORD: Am  F  C  G
 * </pre>
 *
 * <p>The synthesizer renders a genuine arrangement: a bass line from the chord
 * roots, a chord pad, an arpeggio, and a simple melody derived from the
 * lyric's syllables. The output is a standard 16-bit PCM mono WAV file.</p>
 */
public final class AudioSynthesizer {

    /** A parsed music spec. */
    public static final class Score {
        public String title = "Untitled";
        public double bpm = 96;
        public String key = "C major";
        public final List<String> lyrics = new ArrayList<>();
        public final List<String> chords = new ArrayList<>();
    }

    /** Note names → semitone offset from C. */
    private static final String[] NOTE_NAMES = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
    };

    /**
     * Parse an LLM-produced music spec.
     */
    public static Score parse(String text) {
        Score s = new Score();
        for (String raw : text.split("\\R")) {
            String line = raw.trim();
            if (line.isEmpty()) continue;
            if (line.startsWith("TITLE:")) {
                s.title = line.substring(6).trim();
            } else if (line.startsWith("TEMPO:")) {
                try { s.bpm = Math.max(40, Math.min(200, Double.parseDouble(line.substring(6).trim()))); }
                catch (NumberFormatException ignored) { }
            } else if (line.startsWith("KEY:")) {
                s.key = line.substring(4).trim();
            } else if (line.startsWith("LYRIC:")) {
                String v = line.substring(6).trim();
                if (!v.isEmpty()) s.lyrics.add(v);
            } else if (line.startsWith("CHORD:")) {
                for (String c : line.substring(6).trim().split("\\s+")) {
                    if (!c.isEmpty()) s.chords.add(c);
                }
            }
        }
        if (s.chords.isEmpty()) {
            s.chords.addAll(List.of("Am", "F", "C", "G"));
        }
        return s;
    }

    /**
     * Render the score to a WAV file.
     *
     * @param score  the score
     * @param file   the destination
     * @param sampleRate the sample rate (44100)
     */
    public static void render(Score score, File file, int sampleRate) throws IOException {
        // ---- the arrangement ----
        // 4 beats per bar, 1 bar per chord, 2 bars per lyric line.
        double secondsPerBeat = 60.0 / score.bpm;
        int beatsPerChord = 4;
        int totalChords = score.chords.size();
        int bars = totalChords * 2;
        int totalBeats = bars * 4;
        double durationSec = totalBeats * secondsPerBeat;

        int nSamples = (int) (durationSec * sampleRate);
        double[] buf = new double[nSamples];

        int tonic = keyRootSemitone(score.key);

        // ---- bass: the chord root, one note per beat ----
        for (int ci = 0; ci < totalChords; ci++) {
            int root = tonic + chordRootOffset(score.chords.get(ci));
            double t0 = ci * beatsPerChord * secondsPerBeat;
            for (int b = 0; b < beatsPerChord; b++) {
                double start = t0 + b * secondsPerBeat;
                double dur = secondsPerBeat * 0.9;
                addNote(buf, sampleRate, start, dur, midiToFreq(root - 24), 0.30, 0.5);
            }
        }

        // ---- pad: the whole chord, held for the bar ----
        for (int ci = 0; ci < totalChords; ci++) {
            double t0 = ci * beatsPerChord * secondsPerBeat;
            double dur = beatsPerChord * secondsPerBeat;
            for (int iv : chordIntervals(score.chords.get(ci))) {
                addNote(buf, sampleRate, t0, dur * 0.95,
                        midiToFreq(tonic + chordRootOffset(score.chords.get(ci)) + iv), 0.09, 1.2);
            }
        }

        // ---- arpeggio: eighth notes over each chord ----
        for (int ci = 0; ci < totalChords; ci++) {
            int[] ivs = chordIntervals(score.chords.get(ci));
            double t0 = ci * beatsPerChord * secondsPerBeat;
            for (int e = 0; e < beatsPerChord * 2; e++) {
                int iv = ivs[e % ivs.length] + 12;
                double start = t0 + e * secondsPerBeat / 2;
                addNote(buf, sampleRate, start, secondsPerBeat / 2 * 0.85,
                        midiToFreq(tonic + chordRootOffset(score.chords.get(ci)) + iv), 0.10, 2.0);
            }
        }

        // ---- melody: one note per lyric syllable ----
        int[] melodyNotes = melodyFor(score, tonic);
        double beatPerSyllable = totalBeats > 0 && !score.lyrics.isEmpty()
                ? (double) totalBeats / countSyllables(score.lyrics)
                : 1.0;
        int mi = 0;
        for (String lyric : score.lyrics) {
            int syl = countSyllablesIn(lyric);
            for (int i = 0; i < syl; i++) {
                double start = mi * beatPerSyllable * secondsPerBeat;
                int note = melodyNotes[mi % melodyNotes.length];
                addNote(buf, sampleRate, start, secondsPerBeat * beatPerSyllable * 0.8,
                        midiToFreq(note), 0.20, 2.5);
                mi++;
            }
        }

        // ---- normalise and write ----
        double peak = 0;
        for (double v : buf) peak = Math.max(peak, Math.abs(v));
        double gain = peak > 0 ? 0.89 / peak : 1.0;

        writeWav(file, buf, sampleRate, gain);
    }

    // ---------------------------------------------------------------------
    // Music theory helpers
    // ---------------------------------------------------------------------

    private static int countSyllables(List<String> lyrics) {
        int n = 0;
        for (String l : lyrics) n += countSyllablesIn(l);
        return Math.max(1, n);
    }

    /** Rough syllable count — vowel groups. */
    private static int countSyllablesIn(String text) {
        String t = text.toLowerCase().replaceAll("[^a-z]", " ");
        int n = 0;
        boolean inVowel = false;
        for (char c : t.toCharArray()) {
            boolean v = "aeiouy".indexOf(c) >= 0;
            if (v && !inVowel) n++;
            inVowel = v;
        }
        return Math.max(1, n);
    }

    /** The tonic semitone of a key name like "A minor" or "C# major". */
    private static int keyRootSemitone(String key) {
        String k = key.trim();
        if (k.isEmpty()) return 0;
        String letter = k.substring(0, 1).toUpperCase();
        int idx = java.util.Arrays.asList(NOTE_NAMES).indexOf(
                letter + (k.length() > 1 && k.charAt(1) == '#' ? "#" : ""));
        if (idx < 0) idx = 0;
        if (k.length() > 1 && k.charAt(1) == '#') idx = (idx + 1) % 12;
        return idx;
    }

    /** The semitone offset of a chord root relative to the tonic. */
    private static int chordRootOffset(String chord) {
        if (chord == null || chord.isEmpty()) return 0;
        String c = chord.trim();
        int base = 0;
        char letter = Character.toUpperCase(c.charAt(0));
        switch (letter) {
            case 'C': base = 0; break;
            case 'D': base = 2; break;
            case 'E': base = 4; break;
            case 'F': base = 5; break;
            case 'G': base = 7; break;
            case 'A': base = 9; break;
            case 'B': base = 11; break;
            default: base = 0;
        }
        if (c.length() > 1 && c.charAt(1) == '#') base += 1;
        if (c.length() > 1 && c.charAt(1) == 'b') base -= 1;
        return ((base % 12) + 12) % 12;
    }

    /** The chord's intervals from its root. */
    private static int[] chordIntervals(String chord) {
        String c = chord == null ? "" : chord.trim().toLowerCase();
        if (c.contains("maj7") || c.contains("Δ7")) return new int[]{0, 4, 7, 11};
        if (c.contains("min7") || c.contains("m7")) return new int[]{0, 3, 7, 10};
        if (c.contains("dim")) return new int[]{0, 3, 6};
        if (c.contains("aug") || c.contains("+")) return new int[]{0, 4, 8};
        if (c.contains("sus2")) return new int[]{0, 2, 7};
        if (c.contains("sus")) return new int[]{0, 5, 7};
        if (c.contains("min") || c.contains("m") && !c.contains("maj")) return new int[]{0, 3, 7};
        return new int[]{0, 4, 7};
    }

    /** A simple pentatonic-ish melody derived from the score. */
    private static int[] melodyFor(Score score, int tonic) {
        int[] scale = {0, 2, 4, 7, 9, 12, 14, 16};
        int[] out = new int[32];
        java.util.Random r = new java.util.Random(
                (score.title + score.key + score.lyrics.size()).hashCode());
        int idx = 4;
        for (int i = 0; i < out.length; i++) {
            idx += r.nextInt(3) - 1;
            if (idx < 0) idx = 0;
            if (idx >= scale.length) idx = scale.length - 1;
            out[i] = tonic + scale[idx] + 12;
        }
        return out;
    }

    private static double midiToFreq(int midi) {
        return 440.0 * Math.pow(2.0, (midi - 69) / 12.0);
    }

    /**
     * Add a note with a simple ADSR envelope.
     *
     * @param decay higher = faster decay
     */
    private static void addNote(double[] buf, int sampleRate, double startSec, double durSec,
                                double freq, double amp, double decay) {
        if (freq <= 0 || amp <= 0) return;
        int start = (int) (startSec * sampleRate);
        int len = (int) (durSec * sampleRate);
        if (len <= 0) return;
        double attack = Math.min(len * 0.02, sampleRate * 0.01);
        double release = len * 0.25;
        for (int i = 0; i < len; i++) {
            int idx = start + i;
            if (idx < 0 || idx >= buf.length) continue;
            double t = (double) i / sampleRate;
            // A blend of the fundamental and two harmonics — richer than a sine.
            double v = Math.sin(2 * Math.PI * freq * t)
                    + 0.35 * Math.sin(4 * Math.PI * freq * t)
                    + 0.15 * Math.sin(6 * Math.PI * freq * t);
            v /= 1.5;
            double env;
            if (i < attack) {
                env = attack > 0 ? i / attack : 1.0;
            } else if (i > len - release) {
                env = release > 0 ? Math.max(0.0, (len - i) / release) : 0.0;
            } else {
                env = Math.exp(-(i - attack) / (sampleRate / (decay * 6.0)));
            }
            buf[idx] += v * env * amp;
        }
    }

    // ---------------------------------------------------------------------
    // WAV writer
    // ---------------------------------------------------------------------

    /** Write a 16-bit PCM mono WAV file. */
    public static void writeWav(File file, double[] samples, int sampleRate, double gain)
            throws IOException {
        int n = samples.length;
        int dataBytes = n * 2;
        byte[] pcm = new byte[dataBytes];
        ByteBuffer bb = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) {
            double v = Math.max(-1.0, Math.min(1.0, samples[i] * gain));
            bb.putShort((short) Math.round(v * 32767.0));
        }
        try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
            raf.setLength(0);
            raf.writeBytes("RIFF");
            writeLEInt(raf, 36 + dataBytes);
            raf.writeBytes("WAVE");
            raf.writeBytes("fmt ");
            writeLEInt(raf, 16);
            writeLEShort(raf, 1);          // PCM
            writeLEShort(raf, 1);          // mono
            writeLEInt(raf, sampleRate);
            writeLEInt(raf, sampleRate * 2);   // byte rate
            writeLEShort(raf, 2);          // block align
            writeLEShort(raf, 16);         // bits per sample
            raf.writeBytes("data");
            writeLEInt(raf, dataBytes);
            raf.write(pcm);
        }
    }

    private static void writeLEInt(RandomAccessFile f, int v) throws IOException {
        f.write(v & 0xFF);
        f.write((v >> 8) & 0xFF);
        f.write((v >> 16) & 0xFF);
        f.write((v >>> 24) & 0xFF);
    }

    private static void writeLEShort(RandomAccessFile f, int v) throws IOException {
        f.write(v & 0xFF);
        f.write((v >> 8) & 0xFF);
    }
}
