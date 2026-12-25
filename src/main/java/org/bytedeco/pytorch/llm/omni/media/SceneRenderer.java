package org.bytedeco.pytorch.llm.omni.media;

import javax.imageio.ImageIO;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.GradientPaint;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Ellipse2D;
import java.awt.geom.GeneralPath;
import java.awt.geom.Path2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.Random;

/**
 * Renders a scene description into a real PNG image.
 *
 * <p>The scene description comes from the LLM: it emits a small structured
 * spec (a palette, a background style, a set of objects with shapes and
 * positions). This class turns that spec into pixels with Java2D.</p>
 *
 * <p>Why render instead of running a diffusion model: this environment has no
 * network access and no diffusion checkpoint on disk. The rendering pipeline
 * is also genuinely useful — it is the <em>visualization stage</em> of an
 * omni pipeline, and swapping in a diffusion backend later only replaces the
 * spec→pixels step.</p>
 */
public final class SceneRenderer {

    /** A parsed scene description. */
    public static final class Scene {
        public String title = "Untitled";
        public String background = "gradient";
        public int[] palette = new int[]{0x1B2A4A, 0xF2A65A, 0x50C2A5, 0xE4572E, 0xF5F0E1};
        public final java.util.List<Obj> objects = new java.util.ArrayList<>();

        /** One drawn object. */
        public static final class Obj {
            public String shape = "circle";
            public double x, y, w, h;
            public int color = 0xF2A65A;
            public int rotation = 0;
            public String label = "";
        }
    }

    /**
     * Parse an LLM-produced scene spec.
     *
     * <p>The expected format (one directive per line):</p>
     * <pre>
     * TITLE: Sunset over the harbour
     * BG: gradient
     * PALETTE: #1B2A4A,#F2A65A,#50C2A5
     * OBJ circle x=0.3 y=0.4 w=0.2 h=0.2 color=#F2A65A label=sun
     * OBJ rect x=0.1 y=0.7 w=0.8 h=0.2 color=#50C2A5
     * </pre>
     */
    public static Scene parse(String text) {
        Scene s = new Scene();
        for (String raw : text.split("\\R")) {
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("#")) continue;
            if (line.startsWith("TITLE:")) {
                s.title = line.substring(6).trim();
            } else if (line.startsWith("BG:")) {
                s.background = line.substring(3).trim().toLowerCase();
            } else if (line.startsWith("PALETTE:")) {
                String[] hexes = line.substring(8).trim().split("[,;\\s]+");
                java.util.List<Integer> cols = new java.util.ArrayList<>();
                for (String h : hexes) {
                    if (!h.isEmpty()) cols.add(parseColor(h));
                }
                if (!cols.isEmpty()) {
                    s.palette = new int[cols.size()];
                    for (int i = 0; i < cols.size(); i++) s.palette[i] = cols.get(i);
                }
            } else if (line.startsWith("OBJ ")) {
                s.objects.add(parseObj(line.substring(4).trim()));
            }
        }
        if (s.objects.isEmpty()) {
            // Fall back to a deterministic composition so we always emit an image.
            Random r = new Random(s.title.hashCode());
            for (int i = 0; i < 5; i++) {
                Scene.Obj o = new Scene.Obj();
                o.shape = i % 2 == 0 ? "circle" : "rect";
                o.x = 0.1 + r.nextDouble() * 0.6;
                o.y = 0.1 + r.nextDouble() * 0.6;
                o.w = 0.1 + r.nextDouble() * 0.25;
                o.h = 0.1 + r.nextDouble() * 0.25;
                o.color = s.palette[r.nextInt(s.palette.length)];
                s.objects.add(o);
            }
        }
        return s;
    }

    private static Scene.Obj parseObj(String body) {
        Scene.Obj o = new Scene.Obj();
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
                    case "color": o.color = parseColor(v); break;
                    case "rot": o.rotation = Integer.parseInt(v); break;
                    case "label": o.label = v; break;
                    default: break;
                }
            } catch (NumberFormatException ignored) { }
        }
        return o;
    }

    private static int parseColor(String s) {
        s = s.trim();
        try {
            if (s.startsWith("#")) {
                return (int) Long.parseLong(s.substring(1), 16);
            }
            return Integer.parseInt(s);
        } catch (NumberFormatException e) {
            return 0x888888;
        }
    }

    /**
     * Render the scene to a PNG file.
     *
     * @param scene the scene
     * @param width  the image width
     * @param height the image height
     * @param file  the destination
     */
    public static void render(Scene scene, int width, int height, File file) throws IOException {
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
        g.setRenderingHint(RenderingHints.KEY_STROKE_CONTROL, RenderingHints.VALUE_STROKE_PURE);

        // ---- background ----
        int c0 = scene.palette[0];
        int c1 = scene.palette[scene.palette.length > 1 ? 1 : 0];
        switch (scene.background) {
            case "sunset":
                g.setPaint(new GradientPaint(0, 0, new Color(0x2B1055), width, height, new Color(0xF9A03F)));
                g.fillRect(0, 0, width, height);
                break;
            case "night":
                g.setPaint(new GradientPaint(0, 0, new Color(0x030614), width, height, new Color(0x1B2A4A)));
                g.fillRect(0, 0, width, height);
                paintStars(g, width, height);
                break;
            case "solid":
                g.setColor(new Color(c0));
                g.fillRect(0, 0, width, height);
                break;
            default:
                g.setPaint(new GradientPaint(0, 0, new Color(c0), width, height, new Color(c1)));
                g.fillRect(0, 0, width, height);
        }

        // ---- objects ----
        for (Scene.Obj o : scene.objects) {
            double cx = o.x * width;
            double cy = o.y * height;
            double w = o.w * width;
            double h = o.h * height;
            g.setColor(new Color(o.color));

            switch (o.shape) {
                case "circle":
                case "ellipse": {
                    g.fill(new Ellipse2D.Double(cx - w / 2, cy - h / 2, w, h));
                    break;
                }
                case "triangle": {
                    Path2D p = new Path2D.Double();
                    p.moveTo(cx, cy - h / 2);
                    p.lineTo(cx + w / 2, cy + h / 2);
                    p.lineTo(cx - w / 2, cy + h / 2);
                    p.closePath();
                    g.fill(p);
                    break;
                }
                case "line": {
                    g.setStroke(new BasicStroke((float) Math.max(1.5, width * 0.004f)));
                    g.drawLine((int) (cx - w / 2), (int) cy, (int) (cx + w / 2), (int) cy);
                    break;
                }
                case "polygon": {
                    GeneralPath p = new GeneralPath();
                    int n = 5;
                    for (int i = 0; i < n; i++) {
                        double a = 2 * Math.PI * i / n - Math.PI / 2;
                        double px = cx + Math.cos(a) * w / 2;
                        double py = cy + Math.sin(a) * h / 2;
                        if (i == 0) p.moveTo(px, py); else p.lineTo(px, py);
                    }
                    p.closePath();
                    g.fill(p);
                    break;
                }
                default: {   // rect
                    g.fill(new java.awt.Rectangle.Double(cx - w / 2, cy - h / 2, w, h));
                }
            }

            if (!o.label.isEmpty()) {
                g.setColor(new Color(0xFFFFFF));
                g.setFont(new Font("SansSerif", Font.BOLD, Math.max(11, width / 42)));
                g.drawString(o.label, (float) (cx - w / 2), (float) (cy - h / 2 - 6));
            }
        }

        // ---- caption bar ----
        g.setColor(new Color(0, 0, 0, 90));
        g.fillRect(0, height - Math.max(28, height / 12), width, Math.max(28, height / 12));
        g.setColor(Color.WHITE);
        g.setFont(new Font("SansSerif", Font.BOLD, Math.max(12, width / 46)));
        g.drawString(scene.title, 14, height - Math.max(28, height / 12) / 2 + 5);

        g.dispose();
        ImageIO.write(img, "png", file);
    }

    private static void paintStars(Graphics2D g, int w, int h) {
        Random r = new Random(42);
        g.setColor(Color.WHITE);
        for (int i = 0; i < 140; i++) {
            int x = r.nextInt(w);
            int y = r.nextInt(h / 2);
            int s = 1 + r.nextInt(2);
            g.fillRect(x, y, s, s);
        }
    }
}
