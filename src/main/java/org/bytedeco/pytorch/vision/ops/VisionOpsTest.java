package org.bytedeco.pytorch.vision.ops;

import org.bytedeco.pytorch.vision.ops.VisionOps;
import org.bytedeco.pytorch.vision.ops.VisionOps.*;
import java.util.*;

/**
 * Enterprise-grade self-test suite for {@link VisionOps}.
 *
 * <p>Run with:</p>
 * <pre>
 *   mvn -q exec:java -Dexec.mainClass=org.bytedeco.pytorch.vision.ops.VisionOpsTest
 * </pre>
 *
 * <p>Covers the colour-space conversions, the histogram equalisation, the
 * morphological operators, the geometric warps, the box formats and the
 * detection operators (IoU, NMS, Canny).</p>
 */
public final class VisionOpsTest {
    static int fails = 0;
    static void check(String name, boolean ok, String detail) {
        System.out.println((ok ? "PASS " : "FAIL ") + name + (detail.isEmpty() ? "" : " :: " + detail));
        if (!ok) fails++;
    }
    static Image make(int h, int w, int c) { return new Image(new float[h*w*c], h, w, c); }

    public static void main(String[] args) {
        // ---- 1. HSV round trip ----
        Image rgb = make(4, 4, 3);
        float[] cols = {1,0,0,  0,1,0,  0,0,1,  1,1,0,  0.5f,0.2f,0.7f};
        for (int i = 0; i < 16; i++) System.arraycopy(cols, (i%5)*3, rgb.data, i*3, 3);
        Image hsv = VisionOps.rgbToHsv(rgb);
        Image back = VisionOps.hsvToRgb(hsv);
        double maxErr = 0;
        for (int i = 0; i < rgb.data.length; i++) maxErr = Math.max(maxErr, Math.abs(rgb.data[i]-back.data[i]));
        check("HSV round-trip", maxErr < 1e-5, "maxErr=" + maxErr);

        // ---- 2. YUV round trip ----
        Image yuv = VisionOps.rgbToYuv(rgb, false);
        Image rgb2 = VisionOps.yuvToRgb(yuv, false);
        maxErr = 0;
        for (int i = 0; i < rgb.data.length; i++) maxErr = Math.max(maxErr, Math.abs(rgb.data[i]-rgb2.data[i]));
        check("YUV round-trip", maxErr < 1e-4, "maxErr=" + maxErr);

        // ---- 3. Lab round trip ----
        Image lab = VisionOps.rgbToLab(rgb);
        Image rgb3 = VisionOps.labToRgb(lab);
        maxErr = 0;
        for (int i = 0; i < rgb.data.length; i++) maxErr = Math.max(maxErr, Math.abs(rgb.data[i]-rgb3.data[i]));
        check("Lab round-trip", maxErr < 1e-3, "maxErr=" + maxErr);
        // white -> L ~ 100
        Image white = make(1,1,3);
        white.data[0]=1; white.data[1]=1; white.data[2]=1;
        Image wl = VisionOps.rgbToLab(white);
        check("Lab L(white) ~ 100", Math.abs(wl.data[0]-100f) < 0.5, "L=" + wl.data[0]);

        // ---- 4. Grayscale luma weights ----
        Image g = VisionOps.toGrayscale(rgb);
        check("gray of red = 0.299", Math.abs(g.data[0]-0.299f) < 1e-5, "" + g.data[0]);

        // ---- 5. Histogram equalisation spreads the values ----
        Image dark = make(8, 8, 1);
        for (int i = 0; i < 64; i++) dark.data[i] = 0.1f;
        Image eq = VisionOps.equalizeHistogram(dark);
        check("equalize maps single value to 1", Math.abs(eq.data[0]-1f) < 1e-4, "" + eq.data[0]);
        // a gradient should stay monotonic after equalisation
        Image grad = make(8, 8, 1);
        for (int i = 0; i < 64; i++) grad.data[i] = i / 63f;
        Image eqg = VisionOps.equalizeHistogram(grad);
        boolean mono = true;
        for (int i = 1; i < 64; i++) if (eqg.data[i] < eqg.data[i-1]-1e-6) mono = false;
        check("equalize preserves order", mono, "");

        // ---- 6. CLAHE ----
        Image cl = VisionOps.clahe(grad, 4, 4, 2.0);
        check("clahe shape", cl.height==8 && cl.width==8 && cl.channels==1, "");
        check("clahe in [0,1]", min(cl.data) >= -1e-6 && max(cl.data) <= 1+1e-6, "");

        // ---- 7. Morphology: erode removes a bright dot ----
        Image m = make(5,5,1);
        Arrays.fill(m.data, 0.5f);
        m.data[2*5+2] = 1.0f;
        Image er = VisionOps.erode(m, 3);
        check("erode removes isolated bright pixel", Math.abs(er.data[2*5+2]-0.5f) < 1e-6, "" + er.data[2*5+2]);
        Image di = VisionOps.dilate(m, 3);
        check("dilate spreads bright pixel", di.data[2*5+1] > 0.5f, "" + di.data[2*5+1]);
        // opening of a flat image is flat
        Image op = VisionOps.open(m, 3);
        check("open of flat+dot removes the dot", Math.abs(op.data[2*5+2]-0.5f) < 1e-6, "" + op.data[2*5+2]);

        // ---- 8. Gaussian blur conserves energy & smooths ----
        Image spike = make(9,9,1);
        spike.data[4*9+4] = 1f;
        Image blur = VisionOps.gaussianBlur(spike, 1.5);
        double sum = 0; for (float v : blur.data) sum += v;
        check("gaussian preserves total energy", Math.abs(sum-1.0) < 0.02, "sum=" + sum);
        check("gaussian reduces the peak", blur.data[4*9+4] < 0.6f, "" + blur.data[4*9+4]);

        // ---- 9. Affine warp: identity is identity ----
        Image id = VisionOps.warpAffine(rgb, new double[]{1,0,0, 0,1,0}, 4, 4);
        maxErr = 0;
        for (int i = 0; i < rgb.data.length; i++) maxErr = Math.max(maxErr, Math.abs(rgb.data[i]-id.data[i]));
        check("identity affine is identity", maxErr < 1e-6, "maxErr=" + maxErr);

        // ---- 10. Affine translation ----
        Image t = VisionOps.translate(rgb, 1, 0);
        // output pixel (0,1) samples input (0,0); output (0,0) clamps to input (0,0)
        check("translate shifts pixels right", Math.abs(t.data[3]-rgb.data[0]) < 1e-6,
              "out(0,1)=" + t.data[3] + " in(0,0)=" + rgb.data[0]);
        check("translate clamps the left border", Math.abs(t.data[0]-rgb.data[0]) < 1e-6, "");

        // ---- 11. Homography: identity ----
        double[] H = VisionOps.computeHomography(
            new double[]{0,0, 1,0, 1,1, 0,1},
            new double[]{0,0, 1,0, 1,1, 0,1});
        check("identity homography", Math.abs(H[0]-1)<1e-6 && Math.abs(H[4]-1)<1e-6 && Math.abs(H[8]-1)<1e-6,
              Arrays.toString(H));
        // perspective: map a square to a trapezoid
        double[] H2 = VisionOps.computeHomography(
            new double[]{0,0, 4,0, 4,4, 0,4},
            new double[]{1,1, 5,0, 5,4, 1,5});
        // verify H2 maps the source corners to the destinations
        double[] s = {0,0, 4,0, 4,4, 0,4};
        double[] d = {1,1, 5,0, 5,4, 1,5};
        double mapErr = 0;
        for (int i = 0; i < 4; i++) {
            double dx = H2[0]*s[i*2] + H2[1]*s[i*2+1] + H2[2];
            double dy = H2[3]*s[i*2] + H2[4]*s[i*2+1] + H2[5];
            double dw = H2[6]*s[i*2] + H2[7]*s[i*2+1] + H2[8];
            mapErr = Math.max(mapErr, Math.abs(dx/dw - d[i*2]));
            mapErr = Math.max(mapErr, Math.abs(dy/dw - d[i*2+1]));
        }
        check("homography maps corners", mapErr < 1e-6, "err=" + mapErr);

        // ---- 12. Resize ----
        Image rs = VisionOps.resize(rgb, 8, 8, "bilinear");
        check("resize shape", rs.height==8 && rs.width==8, "");
        Image rn = VisionOps.resize(rgb, 2, 2, "nearest");
        check("nearest resize shape", rn.height==2 && rn.width==2, "");
        Image ra = VisionOps.resize(rgb, 2, 2, "area");
        check("area resize shape", ra.height==2 && ra.width==2, "");

        // ---- 13. Box format conversions ----
        float[] xyxy = {10,20,30,50};
        float[] xywh = VisionOps.convertBoxes(xyxy, BoxFormat.XYXY, BoxFormat.XYWH);
        check("XYXY->XYWH", xywh[0]==10 && xywh[1]==20 && xywh[2]==20 && xywh[3]==30, Arrays.toString(xywh));
        float[] back2 = VisionOps.convertBoxes(xywh, BoxFormat.XYWH, BoxFormat.XYXY);
        check("XYWH->XYXY round trip", Arrays.equals(back2, xyxy), Arrays.toString(back2));
        float[] cxc = VisionOps.convertBoxes(xyxy, BoxFormat.XYXY, BoxFormat.CXCYWH);
        check("XYXY->CXCYWH", cxc[0]==20 && cxc[1]==35 && cxc[2]==20 && cxc[3]==30, Arrays.toString(cxc));

        // ---- 14. IoU ----
        float[] b1 = {0,0,10,10};
        float[] b2 = {0,0,10,10};
        check("IoU identical = 1", Math.abs(VisionOps.iou(b1,b2)-1f) < 1e-6, "");
        float[] b3 = {5,0,15,10};
        check("IoU half overlap = 1/3", Math.abs(VisionOps.iou(b1,b3)-1f/3f) < 1e-5, "" + VisionOps.iou(b1,b3));
        float[] b4 = {20,20,30,30};
        check("IoU disjoint = 0", VisionOps.iou(b1,b4) == 0f, "");
        check("GIoU disjoint < 0", VisionOps.giou(b1,b4) < 0, "" + VisionOps.giou(b1,b4));
        check("GIoU identical = 1", Math.abs(VisionOps.giou(b1,b2)-1f) < 1e-6, "");
        check("DIoU identical = 1", Math.abs(VisionOps.diou(b1,b2)-1f) < 1e-6, "");
        check("CIoU identical = 1", Math.abs(VisionOps.ciou(b1,b2)-1f) < 1e-6, "" + VisionOps.ciou(b1,b2));

        // ---- 15. NMS ----
        float[] boxes = {0,0,10,10,  1,1,11,11,  100,100,110,110};
        float[] scores = {0.9f, 0.8f, 0.7f};
        int[] keep = VisionOps.nms(boxes, scores, 0.5f, 0f);
        check("NMS keeps 2 (first+far)", keep.length==2 && keep[0]==0 && keep[1]==2, Arrays.toString(keep));

        // ---- 16. Soft NMS decays ----
        float[] sn = VisionOps.softNms(boxes, scores, 0.5f, 0.5f, 0f);
        check("softNMS decays the overlapping score", sn[1] < scores[1], Arrays.toString(sn));
        check("softNMS keeps the top score", Math.abs(sn[0]-0.9f) < 1e-6, "" + sn[0]);

        // ---- 17. Canny on a square edge ----
        Image cn = make(32,32,1);
        for (int y=0;y<32;y++) for (int x=0;x<32;x++) {
            boolean edge = (x>=12 && x<20 && y>=12 && y<20);
            cn.data[y*32+x] = edge ? 0f : 1f;
        }
        Image ce = VisionOps.canny(cn, 0.2, 0.4);
        int edgeCount = 0;
        for (float v : ce.data) if (v > 0.5f) edgeCount++;
        check("canny finds the square outline", edgeCount > 20 && edgeCount < 200, "count=" + edgeCount);
        // the corner should be detected
        check("canny detects the corner", ce.data[12*32+12] > 0.5f, "" + ce.data[12*32+12]);

        // ---- 18. Letterbox preserves aspect ratio ----
        Image lb = VisionOps.letterbox(rgb, 8, 8, 0.5f);
        check("letterbox shape", lb.height==8 && lb.width==8, "");
        // a square source fills a square canvas exactly -> no padding
        check("letterbox square->square has no padding", Math.abs(lb.data[0]-rgb.data[0]) < 1e-6, "" + lb.data[0]);
        // a wide source into a square canvas leaves vertical padding
        Image wide = make(2, 8, 3);
        Arrays.fill(wide.data, 0.8f);
        Image lb2 = VisionOps.letterbox(wide, 8, 8, 0.25f);
        check("letterbox wide->square pads vertically", Math.abs(lb2.data[0]-0.25f) < 1e-6, "" + lb2.data[0]);
        check("letterbox wide->square keeps content", Math.abs(lb2.data[4*8*3]-0.8f) < 1e-6, "" + lb2.data[4*8*3]);

        // ---- 19. blend ----
        Image a1 = make(2,2,1); Image b1i = make(2,2,1);
        Arrays.fill(a1.data, 0f); Arrays.fill(b1i.data, 1f);
        Image bl = VisionOps.blend(a1, b1i, 0.25f);
        check("blend 25%", Math.abs(bl.data[0]-0.25f) < 1e-6, "" + bl.data[0]);

        System.out.println(fails == 0 ? "\nALL PASS" : "\n" + fails + " FAILURES");
    }
    static float min(float[] a){float m=a[0];for(float v:a)m=Math.min(m,v);return m;}
    static float max(float[] a){float m=a[0];for(float v:a)m=Math.max(m,v);return m;}
}
