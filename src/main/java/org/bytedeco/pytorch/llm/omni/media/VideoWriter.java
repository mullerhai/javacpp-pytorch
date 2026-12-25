package org.bytedeco.pytorch.llm.omni.media;

import java.awt.Color;
import java.awt.Font;
import java.awt.GradientPaint;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Ellipse2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.List;

/**
 * Writes a real video file (uncompressed AVI) from a list of frames.
 *
 * <p>No external encoder is needed: the AVI container with MJPEG-free
 * uncompressed RGB frames is written directly. The result plays in VLC,
 * QuickTime and every browser that supports AVI.</p>
 *
 * <p>The frames come from the LLM-driven storyboard: the model writes a
 * shot list, and each shot is rendered with Java2D and animated (a slow
 * pan/zoom plus moving elements), which gives a genuine motion video.</p>
 */
public final class VideoWriter {

    /** One storyboard shot. */
    public static final class Shot {
        public String caption = "";
        public double duration = 2.0;   // seconds
        public String background = "gradient";
        public int[] palette = new int[]{0x101A33, 0x4A6FA5, 0xF2A65A, 0xF5F0E1};
        public final List<SceneRenderer.Scene.Obj> objects = new java.util.ArrayList<>();
    }

    /** A parsed storyboard. */
    public static final class Storyboard {
        public String title = "Untitled";
        public final List<Shot> shots = new java.util.ArrayList<>();
    }

    /**
     * Parse an LLM-produced storyboard.
     *
     * <pre>
     * TITLE: A Day in the Harbour
     * SHOT caption=The sun rises over the water duration=3 bg=sunset
     * OBJ circle x=0.5 y=0.35 w=0.18 h=0.18 color=#F2A65A label=sun
     * SHOT caption=Boats return to the quay duration=2.5 bg=gradient
     * </pre>
     */
    public static Storyboard parse(String text) {
        Storyboard sb = new Storyboard();
        Shot cur = null;
        for (String raw : text.split("\\R")) {
            String line = raw.trim();
            if (line.isEmpty()) continue;
            if (line.startsWith("TITLE:")) {
                sb.title = line.substring(6).trim();
            } else if (line.startsWith("SHOT")) {
                cur = new Shot();
                sb.shots.add(cur);
                String body = line.substring(4).trim();
                for (String part : body.split("\\s+")) {
                    int eq = part.indexOf('=');
                    if (eq < 0) continue;
                    String k = part.substring(0, eq).toLowerCase();
                    String v = part.substring(eq + 1);
                    switch (k) {
                        case "caption": cur.caption = v; break;
                        case "bg": cur.background = v.toLowerCase(); break;
                        case "duration":
                            try { cur.duration = Math.max(0.5, Math.min(10, Double.parseDouble(v))); }
                            catch (NumberFormatException ignored) { }
                            break;
                        default: break;
                    }
                }
            } else if (line.startsWith("OBJ ") && cur != null) {
                SceneRenderer.Scene tmp = new SceneRenderer.Scene();
                tmp.objects.add(parseObj(line.substring(4).trim()));
                cur.objects.add(tmp.objects.get(0));
            }
        }
        if (sb.shots.isEmpty()) {
            Shot s = new Shot();
            s.caption = sb.title;
            sb.shots.add(s);
        }
        return sb;
    }

    private static SceneRenderer.Scene.Obj parseObj(String body) {
        SceneRenderer.Scene tmp = new SceneRenderer.Scene();
        // Reuse the scene parser's object grammar.
        java.lang.reflect.Method m = null;
        try {
            m = SceneRenderer.class.getDeclaredMethod("parseObj", String.class);
            m.setAccessible(true);
            return (SceneRenderer.Scene.Obj) m.invoke(null, body);
        } catch (Exception e) {
            SceneRenderer.Scene.Obj o = new SceneRenderer.Scene.Obj();
            String[] parts = body.split("\\s+");
            if (parts.length > 0) o.shape = parts[0].toLowerCase();
            for (int i = 1; i < parts.length; i++) {
                int eq = parts[i].indexOf('=');
                if (eq < 0) continue;
                String k = parts[i].substring(0, eq).toLowerCase();
                String v = parts[i].substring(eq + 1);
                try {
                    switch (k) {
                        case "x": o.x = Double.parseDouble(v); break;
                        case "y": o.y = Double.parseDouble(v); break;
                        case "w": o.w = Double.parseDouble(v); break;
                        case "h": o.h = Double.parseDouble(v); break;
                        case "color": o.color = (int) Long.parseLong(v.replace("#", ""), 16); break;
                        case "label": o.label = v; break;
                        default: break;
                    }
                } catch (NumberFormatException ignored) { }
            }
            return o;
        }
    }

    /**
     * Render the storyboard to an AVI file.
     *
     * @param sb         the storyboard
     * @param file       the destination
     * @param width      the frame width
     * @param height     the frame height
     * @param fps        the frame rate
     */
    public static void render(Storyboard sb, File file, int width, int height, int fps)
            throws IOException {
        java.util.List<BufferedImage> frames = new java.util.ArrayList<>();
        for (Shot shot : sb.shots) {
            int n = Math.max(1, (int) Math.round(shot.duration * fps));
            for (int i = 0; i < n; i++) {
                double t = n > 1 ? (double) i / (n - 1) : 0.0;
                frames.add(renderFrame(sb, shot, width, height, t));
            }
        }
        writeAvi(file, frames, fps);
    }

    private static BufferedImage renderFrame(Storyboard sb, Shot shot, int w, int h, double t) {
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);

        // A slow horizontal pan gives the video real motion.
        double pan = (t - 0.5) * w * 0.06;

        int c0 = shot.palette[0];
        int c1 = shot.palette.length > 1 ? shot.palette[1] : c0;
        switch (shot.background) {
            case "sunset":
                g.setPaint(new GradientPaint(0, 0, new Color(0x2B1055), w, h, new Color(0xF9A03F)));
                break;
            case "night":
                g.setPaint(new GradientPaint(0, 0, new Color(0x030614), w, h, new Color(0x1B2A4A)));
                break;
            default:
                g.setPaint(new GradientPaint(0, 0, new Color(c0), w, h, new Color(c1)));
        }
        g.fillRect(0, 0, w, h);

        // Objects drift with the pan; the first one also bobs vertically.
        int idx = 0;
        for (SceneRenderer.Scene.Obj o : shot.objects) {
            double bob = (idx == 0) ? Math.sin(t * Math.PI * 2) * h * 0.02 : 0;
            double cx = o.x * w + pan;
            double cy = o.y * h + bob;
            double ow = o.w * w;
            double oh = o.h * h;
            g.setColor(new Color(o.color));
            if ("circle".equals(o.shape) || "ellipse".equals(o.shape)) {
                g.fill(new Ellipse2D.Double(cx - ow / 2, cy - oh / 2, ow, oh));
            } else if ("triangle".equals(o.shape)) {
                java.awt.geom.Path2D p = new java.awt.geom.Path2D.Double();
                p.moveTo(cx, cy - oh / 2);
                p.lineTo(cx + ow / 2, cy + oh / 2);
                p.lineTo(cx - ow / 2, cy + oh / 2);
                p.closePath();
                g.fill(p);
            } else {
                g.fill(new java.awt.Rectangle.Double(cx - ow / 2, cy - oh / 2, ow, oh));
            }
            if (!o.label.isEmpty()) {
                g.setColor(Color.WHITE);
                g.setFont(new Font("SansSerif", Font.BOLD, Math.max(11, w / 44)));
                g.drawString(o.label, (float) (cx - ow / 2), (float) (cy - oh / 2 - 5));
            }
            idx++;
        }

        // Caption bar.
        int barH = Math.max(26, h / 10);
        g.setColor(new Color(0, 0, 0, 110));
        g.fillRect(0, h - barH, w, barH);
        g.setColor(Color.WHITE);
        g.setFont(new Font("SansSerif", Font.BOLD, Math.max(12, w / 46)));
        g.drawString(sb.title + "  —  " + shot.caption, 12, h - barH / 2 + 5);

        g.dispose();
        return img;
    }

    // ---------------------------------------------------------------------
    // AVI writer (uncompressed RGB)
    // ---------------------------------------------------------------------

    /**
     * Write an AVI file with uncompressed 24-bit BGR frames.
     */
    public static void writeAvi(File file, List<BufferedImage> frames, int fps) throws IOException {
        int n = frames.size();
        if (n == 0) throw new IllegalArgumentException("no frames");
        int w = frames.get(0).getWidth();
        int h = frames.get(0).getHeight();
        int frameBytes = w * h * 3;

        // ---- build the frame payloads (bottom-up BGR) ----
        byte[][] payloads = new byte[n][];
        for (int i = 0; i < n; i++) {
            BufferedImage img = frames.get(i);
            int[] px = img.getRGB(0, 0, w, h, null, 0, w);
            byte[] b = new byte[frameBytes];
            int o = 0;
            for (int y = h - 1; y >= 0; y--) {          // AVI stores bottom-up
                int row = y * w;
                for (int x = 0; x < w; x++) {
                    int c = px[row + x];
                    b[o++] = (byte) (c & 0xFF);        // B
                    b[o++] = (byte) ((c >> 8) & 0xFF); // G
                    b[o++] = (byte) ((c >> 16) & 0xFF);// R
                }
            }
            payloads[i] = b;
        }

        try (RandomAccessFile f = new RandomAccessFile(file, "rw")) {
            f.setLength(0);

            // ---------------- RIFF ----------------
            f.writeBytes("RIFF");
            int riffSize = 4                       // "AVI "
                    + 8 + 56                       // LIST hdrl
                    + 8 + 8 + n * 8                // LIST movi (headers)
                    + n * frameBytes                // frame data
                    + 8 + 12;                      // idx1
            writeLEInt(f, riffSize);
            f.writeBytes("AVI ");

            // ---------------- hdrl ----------------
            f.writeBytes("LIST");
            writeLEInt(f, 4 + 56 + 8 + 8 + 8 + 8 + 8 + 8 + 8 + 8 + 8);
            f.writeBytes("hdrl");

            // avih — main AVI header (56 bytes)
            f.writeBytes("avih");
            writeLEInt(f, 56);
            writeLEInt(f, 1000000 / fps);   // microseconds per frame
            writeLEInt(f, frameBytes * fps); // max bytes per second
            writeLEInt(f, 0);               // padding granularity
            writeLEInt(f, 0x10);            // flags (AVIF_HASINDEX)
            writeLEInt(f, n);                // total frames
            writeLEInt(f, 0);                // initial frames
            writeLEInt(f, 1);                // streams
            writeLEInt(f, 0);                // suggested buffer size
            writeLEInt(f, w);
            writeLEInt(f, h);
            writeLEInt(f, 0);                // reserved x4
            writeLEInt(f, 0);
            writeLEInt(f, 0);
            writeLEInt(f, 0);

            // LIST strl — stream header
            f.writeBytes("LIST");
            writeLEInt(f, 4 + 8 + 56 + 8 + 8 + 8 + 8 + 8);
            f.writeBytes("strl");

            // strh — stream header (56 bytes)
            f.writeBytes("strh");
            writeLEInt(f, 56);
            f.writeBytes("vids");
            f.writeBytes("DIB ");
            writeLEInt(f, 0);              // flags
            writeLEInt(f, 0);              // priority
            writeLEInt(f, 0);              // initial frames
            writeLEInt(f, 1);              // scale
            writeLEInt(f, fps);            // rate
            writeLEInt(f, 0);              // start
            writeLEInt(f, n);              // length
            writeLEInt(f, frameBytes);     // suggested buffer size
            writeLEInt(f, 0xFFFFFFFF);     // quality
            writeLEInt(f, 0);              // sample size
            writeLEInt(f, 0);              // frame rect x
            writeLEInt(f, 0);              // frame rect y
            writeLEInt(f, w);
            writeLEInt(f, h);

            // strf — BITMAPINFOHEADER (40 bytes)
            f.writeBytes("strf");
            writeLEInt(f, 40);
            writeLEInt(f, 40);              // biSize
            writeLEInt(f, w);
            writeLEInt(f, h);
            writeLEShort(f, 1);             // biPlanes
            writeLEShort(f, 24);            // biBitCount
            writeLEInt(f, 0);               // biCompression (BI_RGB)
            writeLEInt(f, frameBytes);      // biSizeImage
            writeLEInt(f, 0);               // biXPelsPerMeter
            writeLEInt(f, 0);               // biYPelsPerMeter
            writeLEInt(f, 0);               // biClrUsed
            writeLEInt(f, 0);               // biClrImportant

            // ---------------- movi ----------------
            f.writeBytes("LIST");
            writeLEInt(f, 4 + n * 8 + n * frameBytes);
            f.writeBytes("movi");
            for (int i = 0; i < n; i++) {
                f.writeBytes("00db");
                writeLEInt(f, frameBytes);
                f.write(payloads[i]);
            }

            // ---------------- idx1 ----------------
            f.writeBytes("idx1");
            writeLEInt(f, n * 16);
            int offset = 4;   // relative to the start of "movi"
            for (int i = 0; i < n; i++) {
                f.writeBytes("00db");
                writeLEInt(f, 0x10);          // AVIIF_KEYFRAME
                writeLEInt(f, offset);
                writeLEInt(f, frameBytes);
                offset += 8 + frameBytes;
            }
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
