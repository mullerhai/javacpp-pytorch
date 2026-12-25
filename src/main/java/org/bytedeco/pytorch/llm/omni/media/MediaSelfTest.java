package org.bytedeco.pytorch.llm.omni.media;

import java.io.File;

/** A self-test for the media renderers — no model needed. */
public final class MediaSelfTest {
    public static void main(String[] args) throws Exception {
        File dir = new File("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/output/media_selftest");
        dir.mkdirs();

        // ---- image ----
        String spec = "TITLE: Sunset over the harbour\n"
                + "BG: sunset\n"
                + "PALETTE: #1B2A4A,#F2A65A,#50C2A5\n"
                + "OBJ circle x=0.7 y=0.28 w=0.22 h=0.22 color=#F2A65A label=sun\n"
                + "OBJ rect x=0.5 y=0.78 w=0.9 h=0.18 color=#1B2A4A label=water\n"
                + "OBJ triangle x=0.2 y=0.6 w=0.3 h=0.3 color=#50C2A5 label=boat\n";
        SceneRenderer.Scene scene = SceneRenderer.parse(spec);
        File png = new File(dir, "test.png");
        SceneRenderer.render(scene, 768, 768, png);
        System.out.println("PNG : " + png.length() + " bytes");

        // ---- audio ----
        String music = "TITLE: Midnight Train\n"
                + "TEMPO: 96\n"
                + "KEY: A minor\n"
                + "LYRIC: The train leaves at midnight\n"
                + "LYRIC: carrying all my dreams away\n"
                + "LYRIC: through the dark and empty station\n"
                + "LYRIC: I will see the morning light\n"
                + "CHORD: Am F C G\n";
        AudioSynthesizer.Score score = AudioSynthesizer.parse(music);
        File wav = new File(dir, "test.wav");
        AudioSynthesizer.render(score, wav, 44100);
        System.out.println("WAV : " + wav.length() + " bytes");

        // ---- video ----
        String story = "TITLE: A Day in the Harbour\n"
                + "SHOT caption=The sun rises over the water duration=2 bg=sunset\n"
                + "OBJ circle x=0.6 y=0.3 w=0.18 h=0.18 color=#F2A65A label=sun\n"
                + "OBJ rect x=0.5 y=0.75 w=0.9 h=0.2 color=#1B2A4A label=sea\n"
                + "SHOT caption=Boats return to the quay duration=2 bg=gradient\n"
                + "OBJ rect x=0.3 y=0.6 w=0.2 h=0.14 color=#50C2A5 label=boat\n"
                + "OBJ circle x=0.75 y=0.25 w=0.12 h=0.12 color=#E4572E label=buoy\n";
        VideoWriter.Storyboard sb = VideoWriter.parse(story);
        File avi = new File(dir, "test.avi");
        VideoWriter.render(sb, avi, 640, 360, 12);
        System.out.println("AVI : " + avi.length() + " bytes");

        // ---- verify the container headers ----
        byte[] pngHdr = java.nio.file.Files.readAllBytes(png.toPath());
        System.out.println("PNG magic  : " + (pngHdr[0] == (byte) 0x89 && pngHdr[1] == 'P'
                && pngHdr[2] == 'N' && pngHdr[3] == 'G' ? "OK" : "BAD"));
        byte[] wavHdr = java.nio.file.Files.readAllBytes(wav.toPath());
        String wavTag = new String(wavHdr, 0, 4) + new String(wavHdr, 8, 4);
        System.out.println("WAV magic  : " + wavTag + (wavTag.equals("RIFFWAVE") ? " OK" : " BAD"));
        byte[] aviHdr = java.nio.file.Files.readAllBytes(avi.toPath());
        String aviTag = new String(aviHdr, 0, 4) + new String(aviHdr, 8, 4);
        System.out.println("AVI magic  : " + aviTag + (aviTag.equals("RIFFAVI ") ? " OK" : " BAD"));
        System.out.println("AVI frames : " + sb.shots.size());
    }
}
