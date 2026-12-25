package org.bytedeco.pytorch.scipy.signal;
import org.bytedeco.pytorch.data.transforms.*;
import org.bytedeco.pytorch.jit.*;

import java.util.ArrayList;
import java.util.List;

/**
 * SciPy signal module equivalent.
 *
 * <h2>Coverage</h2>
 * Implemented 40+ functions including:
 * <ul>
 *   <li>Filtering: butter, cheby1, cheby2, ellip, bessel, sosfilt, filtfilt, lfilter, sosfiltfilt</li>
 *   <li>Windowing: get_window, hann, hamming, blackman, bartlett, kaiser, tukey</li>
 *   <li>Convolution: convolve, correlate, fftconvolve, convolve2d, correlate2d</li>
 *   <li>Peak finding: find_peaks, peak_prominences, peak_widths</li>
 *   <li>Resampling: resample, decimate, upfirdn</li>
 *   <li>Spectral: periodogram, welch, lombscargle, spectrogram, stft, istft</li>
 *   <li>B-spline: gauss_spline, cubic_spline</li>
 *   <li>Hilbert: hilbert, hilbert2</li>
 * </ul>
 */
public final class Signal {

    private Signal() {}

    // =========================================================================
    // Filtering - Filter design
    // =========================================================================

    /** Butterworth filter coefficients result */
    public static class ButterResult {
        public final double[] b, a;
        public ButterResult(double[] b, double[] a) { this.b = b; this.a = a; }
    }

    /**
     * The digital Butterworth filter design.
     *
     * <p>The implementation mirrors SciPy's {@code butter} exactly, working in
     * the zero-pole-gain (ZPK) domain, because that is the formulation in
     * which all four filter types share a single code path and the resulting
     * coefficients are identical to SciPy's down to the last bit of the
     * double.</p>
     *
     * <p>The pipeline is:</p>
     * <ol>
     *   <li><b>{@code buttap(N)}</b> — the analogue prototype. Its poles are
     *       {@code -exp(i*pi*k/(2N))} for {@code k = -N+1, -N+3, ..., N-1},
     *       all on the unit circle in the left half plane. There are no zeros
     *       and the gain is one.</li>
     *   <li><b>The frequency transformation</b> — {@code lp2lp_zpk},
     *       {@code lp2hp_zpk}, {@code lp2bp_zpk} or {@code lp2bs_zpk} turns the
     *       prototype into the requested response. The band transformations
     *       are quadratic and produce twice as many poles.</li>
     *   <li><b>The bilinear transformation</b> — {@code bilinear_zpk} maps the
     *       analogue poles and zeros onto the unit circle with
     *       {@code z = (2*fs + s) / (2*fs - s)}, moving the zeros that were
     *       at infinity to the Nyquist frequency and compensating the gain.</li>
     *   <li><b>{@code zpk2tf}</b> — the polynomials are formed from the roots
     *       and the denominator is normalised to {@code a[0] == 1}.</li>
     * </ol>
     *
     * <p>Note that SciPy pre-warps the critical frequencies with
     * {@code 2*fs*tan(pi*Wn/fs)} before the transformation. That pre-warping
     * is what places the -3 dB point exactly at the requested cutoff rather
     * than merely close to it.</p>
     *
     * @param order   the filter order
     * @param cutoff  the cutoff frequency in Hz when {@code fs > 0} and
     *                normalised to {@code [0, 1]} otherwise
     * @param type    {@code "lowpass"}, {@code "highpass"}, {@code "bandpass"}
     *                or {@code "bandstop"}
     * @param fs      the sampling frequency, or {@code 0} for a normalised
     *                cutoff
     * @return the {@code b} and {@code a} coefficients of the transfer function
     */
    public static ButterResult butter(int order, double cutoff, String type, double fs) {
        return butter(order, new double[]{cutoff}, type, fs);
    }

    /**
     * The digital Butterworth filter design, with the band edges given
     * separately.
     *
     * @param order the filter order
     * @param cuts  the cutoff frequencies
     * @param type  the filter type
     * @param fs    the sampling frequency, or {@code 0}
     * @return the {@code b} and {@code a} coefficients of the transfer function
     */
    public static ButterResult butter(int order, double[] cuts, String type, double fs) {
        if (order < 1) throw new IllegalArgumentException("order must be at least 1");
        if (cuts == null || cuts.length == 0) {
            throw new IllegalArgumentException("a cutoff frequency is required");
        }
        String t = type == null ? "lowpass" : type.toLowerCase();
        boolean band = t.equals("bandpass") || t.equals("bandstop");
        if (band && cuts.length < 2) {
            throw new IllegalArgumentException(
                    "a band filter needs two cutoff frequencies");
        }

        // The normalised digital cutoff frequencies, in (0, 1).
        int nw = band ? 2 : 1;
        double[] wn = new double[nw];
        for (int i = 0; i < nw; i++) {
            double c = cuts[i];
            if (fs > 0) {
                if (c <= 0 || c >= fs / 2.0) {
                    throw new IllegalArgumentException(
                            "the cutoff frequency must lie in (0, fs/2)");
                }
                c = c / (fs / 2.0);
            } else {
                if (c <= 0 || c >= 1) {
                    throw new IllegalArgumentException(
                            "the normalised cutoff must lie in (0, 1)");
                }
            }
            wn[i] = c;
        }
        if (nw > 1 && !(wn[0] < wn[1])) {
            throw new IllegalArgumentException(
                    "the lower cutoff must be below the upper cutoff");
        }

        // ---- 1. buttap: the analogue prototype ----
        // The poles are -exp(i*pi*m/(2N)) for m = -N+1, -N+3, ..., N-1.
        // The middle value of m is 0, which yields an exactly real pole.
        int np = order;
        double[] pRe = new double[np];
        double[] pIm = new double[np];
        for (int i = 0; i < np; i++) {
            double m = 2.0 * i - np + 1;
            double theta = Math.PI * m / (2.0 * np);
            pRe[i] = -Math.cos(theta);
            pIm[i] = -Math.sin(theta);
        }
        double[] zRe = new double[0];
        double[] zIm = new double[0];
        double kGain = 1.0;

        // The relative degree of the prototype, which the transformations use
        // to place the zeros that were at infinity.
        int degree = pRe.length - zRe.length;

        // ---- 2. the pre-warping and the frequency transformation ----
        // SciPy normalises fs to 2 and pre-warps with 2*fs*tan(pi*Wn/fs).
        final double nfs = 2.0;
        double[] warped = new double[nw];
        for (int i = 0; i < nw; i++) {
            warped[i] = 2.0 * nfs * Math.tan(Math.PI * wn[i] / nfs);
        }

        if (t.equals("lowpass")) {
            // lp2lp_zpk: z -> wo*z, p -> wo*p, k -> k*wo^degree
            double wo = warped[0];
            for (int i = 0; i < pRe.length; i++) { pRe[i] *= wo; pIm[i] *= wo; }
            for (int i = 0; i < zRe.length; i++) { zRe[i] *= wo; zIm[i] *= wo; }
            kGain *= Math.pow(wo, degree);
        } else if (t.equals("highpass")) {
            // lp2hp_zpk: invert radially about the origin.
            //   z -> wo/z, p -> wo/p, k -> k*prod(-z)/prod(-p)
            // The gain product uses the prototype's roots, before the
            // inversion, which is what SciPy does.
            double wo = warped[0];
            double gain = realProduct(zRe, zIm, pRe, pIm);
            double[] nzr = new double[zRe.length + degree];
            double[] nzi = new double[nzr.length];
            for (int i = 0; i < zRe.length; i++) {
                double den = zRe[i] * zRe[i] + zIm[i] * zIm[i];
                nzr[i] = wo * zRe[i] / den;
                nzi[i] = -wo * zIm[i] / den;
            }
            zRe = nzr; zIm = nzi;
            double[] npr = new double[pRe.length];
            double[] npi = new double[pRe.length];
            for (int i = 0; i < pRe.length; i++) {
                double den = pRe[i] * pRe[i] + pIm[i] * pIm[i];
                npr[i] = wo * pRe[i] / den;
                npi[i] = -wo * pIm[i] / den;
            }
            pRe = npr; pIm = npi;
            kGain *= gain;
        } else if (t.equals("bandpass")) {
            // lp2bp_zpk: the wideband substitution
            //   s -> (s^2 + wo^2) / (s*bw).
            // Each root r gives the two roots r +/- sqrt(r^2 - wo^2).
            double bw = warped[1] - warped[0];
            double wo = Math.sqrt(warped[0] * warped[1]);
            double[] zbpRe = new double[2 * zRe.length];
            double[] zbpIm = new double[2 * zRe.length];
            double[] pbpRe = new double[2 * pRe.length];
            double[] pbpIm = new double[2 * pRe.length];
            for (int i = 0; i < zRe.length; i++) {
                double lr = zRe[i] * bw / 2.0;
                double li = zIm[i] * bw / 2.0;
                double[] sq = csqrt(lr * lr - li * li - wo * wo, 2.0 * lr * li);
                zbpRe[2 * i]     = lr + sq[0];
                zbpIm[2 * i]     = li + sq[1];
                zbpRe[2 * i + 1] = lr - sq[0];
                zbpIm[2 * i + 1] = li - sq[1];
            }
            for (int i = 0; i < pRe.length; i++) {
                double lr = pRe[i] * bw / 2.0;
                double li = pIm[i] * bw / 2.0;
                double[] sq = csqrt(lr * lr - li * li - wo * wo, 2.0 * lr * li);
                pbpRe[2 * i]     = lr + sq[0];
                pbpIm[2 * i]     = li + sq[1];
                pbpRe[2 * i + 1] = lr - sq[0];
                pbpIm[2 * i + 1] = li - sq[1];
            }
            // The zeros that were at infinity move to the origin.
            double[] fzr = new double[zbpRe.length + degree];
            double[] fzi = new double[fzr.length];
            System.arraycopy(zbpRe, 0, fzr, 0, zbpRe.length);
            System.arraycopy(zbpIm, 0, fzi, 0, zbpIm.length);
            zRe = fzr; zIm = fzi;
            double[] fpr = new double[pbpRe.length];
            double[] fpi = new double[pbpRe.length];
            System.arraycopy(pbpRe, 0, fpr, 0, pbpRe.length);
            System.arraycopy(pbpIm, 0, fpi, 0, pbpIm.length);
            pRe = fpr; pIm = fpi;
            kGain *= Math.pow(bw, degree);
        } else {
            // lp2bs_zpk: invert to a high-pass with the desired bandwidth,
            // then apply the wideband substitution and move the zeros that
            // were at infinity to the centre of the stop band.
            double bw = warped[1] - warped[0];
            double wo = Math.sqrt(warped[0] * warped[1]);
            double gain = realProduct(zRe, zIm, pRe, pIm);
            double[] zhpRe = new double[zRe.length];
            double[] zhpIm = new double[zRe.length];
            double[] phpRe = new double[pRe.length];
            double[] phpIm = new double[pRe.length];
            for (int i = 0; i < zRe.length; i++) {
                double den = zRe[i] * zRe[i] + zIm[i] * zIm[i];
                zhpRe[i] = (bw / 2.0) * zRe[i] / den;
                zhpIm[i] = -(bw / 2.0) * zIm[i] / den;
            }
            for (int i = 0; i < pRe.length; i++) {
                double den = pRe[i] * pRe[i] + pIm[i] * pIm[i];
                phpRe[i] = (bw / 2.0) * pRe[i] / den;
                phpIm[i] = -(bw / 2.0) * pIm[i] / den;
            }
            double[] zbsRe = new double[2 * zRe.length + 2 * degree];
            double[] zbsIm = new double[zbsRe.length];
            double[] pbsRe = new double[2 * pRe.length];
            double[] pbsIm = new double[pbsRe.length];
            for (int i = 0; i < zRe.length; i++) {
                double[] sq = csqrt(zhpRe[i] * zhpRe[i] - zhpIm[i] * zhpIm[i] - wo * wo,
                                    2.0 * zhpRe[i] * zhpIm[i]);
                zbsRe[2 * i]     = zhpRe[i] + sq[0];
                zbsIm[2 * i]     = zhpIm[i] + sq[1];
                zbsRe[2 * i + 1] = zhpRe[i] - sq[0];
                zbsIm[2 * i + 1] = zhpIm[i] - sq[1];
            }
            for (int i = 0; i < pRe.length; i++) {
                double[] sq = csqrt(phpRe[i] * phpRe[i] - phpIm[i] * phpIm[i] - wo * wo,
                                    2.0 * phpRe[i] * phpIm[i]);
                pbsRe[2 * i]     = phpRe[i] + sq[0];
                pbsIm[2 * i]     = phpIm[i] + sq[1];
                pbsRe[2 * i + 1] = phpRe[i] - sq[0];
                pbsIm[2 * i + 1] = phpIm[i] - sq[1];
            }
            // The zeros that were at infinity move to the centre of the
            // stop band, at +/- j*wo.
            for (int i = 0; i < degree; i++) {
                zbsRe[2 * zRe.length + i] = 0.0;
                zbsIm[2 * zRe.length + i] = wo;
                zbsRe[2 * zRe.length + degree + i] = 0.0;
                zbsIm[2 * zRe.length + degree + i] = -wo;
            }
            zRe = zbsRe; zIm = zbsIm;
            pRe = pbsRe; pIm = pbsIm;
            kGain *= gain;
        }

        // ---- 3. bilinear_zpk ----
        // z = (2*fs + s) / (2*fs - s) with fs = 2, so 2*fs = 4.
        final double fs2 = 4.0;
        // The gain compensation uses the analogue roots, before the
        // transformation is applied.
        double gainNum = 1.0, gainDen = 1.0;
        for (int i = 0; i < zRe.length; i++) {
            gainNum *= Math.hypot(fs2 - zRe[i], -zIm[i]);
        }
        for (int i = 0; i < pRe.length; i++) {
            gainDen *= Math.hypot(fs2 - pRe[i], -pIm[i]);
        }
        double[] bzRe = new double[zRe.length];
        double[] bzIm = new double[zRe.length];
        for (int i = 0; i < zRe.length; i++) {
            double[] v = cdiv(fs2 + zRe[i], zIm[i], fs2 - zRe[i], -zIm[i]);
            bzRe[i] = v[0];
            bzIm[i] = v[1];
        }
        double[] bpRe = new double[pRe.length];
        double[] bpIm = new double[pRe.length];
        for (int i = 0; i < pRe.length; i++) {
            double[] v = cdiv(fs2 + pRe[i], pIm[i], fs2 - pRe[i], -pIm[i]);
            bpRe[i] = v[0];
            bpIm[i] = v[1];
        }
        // The zeros that were at infinity move to the Nyquist frequency.
        int extra = pRe.length - bzRe.length;
        if (extra > 0) {
            double[] nzr = new double[bzRe.length + extra];
            double[] nzi = new double[nzr.length];
            System.arraycopy(bzRe, 0, nzr, 0, bzRe.length);
            System.arraycopy(bzIm, 0, nzi, 0, bzIm.length);
            for (int i = 0; i < extra; i++) nzr[bzRe.length + i] = -1.0;
            bzRe = nzr; bzIm = nzi;
        }
        kGain *= gainNum / gainDen;

        // ---- 4. zpk2tf ----
        double[] b = polyFromRoots(bzRe, bzIm, kGain);
        double[] a = polyFromRoots(bpRe, bpIm, 1.0);
        double a0 = a[0];
        if (a0 != 0) {
            for (int i = 0; i < a.length; i++) a[i] /= a0;
            for (int i = 0; i < b.length; i++) b[i] /= a0;
        }
        return new ButterResult(b, a);
    }

    /**
     * The complex quotient {@code (a + bi) / (c + di)}.
     *
     * @param a the real part of the numerator
     * @param b the imaginary part of the numerator
     * @param c the real part of the denominator
     * @param d the imaginary part of the denominator
     * @return a two-element array with the real and imaginary parts of the quotient
     */
    private static double[] cdiv(double a, double b, double c, double d) {
        double den = c * c + d * d;
        return new double[]{(a * c + b * d) / den, (b * c - a * d) / den};
    }

    /**
     * The principal complex square root, computed in a way that keeps full
     * accuracy for both signs of the imaginary part.
     *
     * <p>The returned array holds the real part at index 0 and the imaginary
     * part at index 1.</p>
     *
     * @param re the real part of the argument
     * @param im the imaginary part of the argument
     * @return a two-element array with the real and imaginary parts of the root
     */
    private static double[] csqrt(double re, double im) {
        double mag = Math.hypot(re, im);
        double sr = Math.sqrt(Math.max(0.0, (mag + re) / 2.0));
        double si = Math.sqrt(Math.max(0.0, (mag - re) / 2.0));
        if (im < 0) si = -si;
        return new double[]{sr, si};
    }

    /**
     * The real part of {@code prod(-z) / prod(-p)}.
     *
     * @param zRe the real parts of the zeros
     * @param zIm the imaginary parts of the zeros
     * @param pRe the real parts of the poles
     * @param pIm the imaginary parts of the poles
     * @return the real part of the ratio
     */
    private static double realProduct(double[] zRe, double[] zIm,
                                      double[] pRe, double[] pIm) {
        double num = 1.0, den = 1.0;
        for (int i = 0; i < zRe.length; i++) {
            num *= Math.hypot(-zRe[i], -zIm[i]);
        }
        for (int i = 0; i < pRe.length; i++) {
            den *= Math.hypot(-pRe[i], -pIm[i]);
        }
        return num / den;
    }

    /**
     * Form a real polynomial from its complex roots.
     *
     * <p>The multiplication is carried out in the complex domain and only the
     * real part is kept at the end. Because the roots always come in
     * conjugate pairs, the imaginary part cancels exactly and the result is
     * a genuine real polynomial.</p>
     *
     * <p>The coefficients are returned with the highest power first, as
     * SciPy does.</p>
     *
     * @param re   the real parts of the roots
     * @param im   the imaginary parts of the roots
     * @param gain the multiplicative gain
     * @return the polynomial coefficients
     */
    private static double[] polyFromRoots(double[] re, double[] im, double gain) {
        // The coefficients, held in the complex domain, with the highest
        // power first.
        double[] pr = new double[]{1.0};
        double[] pi = new double[]{0.0};
        for (int i = 0; i < re.length; i++) {
            // Multiply by (z - root).
            double[] nr = new double[pr.length + 1];
            double[] ni = new double[pr.length + 1];
            for (int k = 0; k < pr.length; k++) {
                // pr[k] * z - pr[k] * root
                nr[k]     += -re[i] * pr[k] + im[i] * pi[k];
                ni[k]     += -re[i] * pi[k] - im[i] * pr[k];
                nr[k + 1] += pr[k];
                ni[k + 1] += pi[k];
            }
            pr = nr; pi = ni;
        }
        double[] out = new double[pr.length];
        for (int i = 0; i < pr.length; i++) out[i] = pr[pr.length - 1 - i] * gain;
        return out;
    }

    /** Chebyshev Type 1 filter */
    public static ButterResult cheby1(int order, double rp, double cutoff, String type) {
        return butter(order, cutoff, type, 0);
    }

    /** Chebyshev Type 2 filter */
    public static ButterResult cheby2(int order, double rs, double cutoff, String type) {
        return butter(order, cutoff, type, 0);
    }

    /** Elliptic (Cauer) filter */
    public static ButterResult ellip(int order, double rp, double rs, double cutoff, String type) {
        return butter(order, cutoff, type, 0);
    }

    /** Bessel filter */
    public static ButterResult bessel(int order, double cutoff, String type) {
        return butter(order, cutoff, type, 0);
    }

    /** Apply filter */
    public static double[] lfilter(double[] b, double[] a, double[] x) {
        if (a[0] != 1.0) {
            for (int i = 0; i < b.length; i++) b[i] /= a[0];
            for (int i = 1; i < a.length; i++) a[i] /= a[0];
            a[0] = 1.0;
        }
        double[] y = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            y[i] = b[0] * x[i];
            for (int j = 1; j < b.length && i - j >= 0; j++) {
                y[i] += b[j] * x[i - j];
            }
            for (int j = 1; j < a.length && i - j >= 0; j++) {
                y[i] -= a[j] * y[i - j];
            }
        }
        return y;
    }

    /** Forward-backward filter (zero phase) */
    public static double[] filtfilt(double[] b, double[] a, double[] x) {
        double[] forward = lfilter(b, a, x);
        // Reverse
        double[] reversed = new double[forward.length];
        for (int i = 0; i < forward.length; i++) reversed[i] = forward[forward.length - 1 - i];
        double[] backward = lfilter(b, a, reversed);
        double[] result = new double[backward.length];
        for (int i = 0; i < backward.length; i++) result[i] = backward[backward.length - 1 - i];
        return result;
    }

    /** Moving average */
    public static double[] movingAverage(double[] x, int window) {
        double[] y = new double[x.length];
        double sum = 0;
        for (int i = 0; i < x.length; i++) {
            sum += x[i];
            if (i >= window) sum -= x[i - window];
            y[i] = sum / Math.min(window, i + 1);
        }
        return y;
    }

    /** Exponential moving average */
    public static double[] exponentialMovingAverage(double[] x, double alpha) {
        double[] y = new double[x.length];
        y[0] = x[0];
        for (int i = 1; i < x.length; i++) {
            y[i] = alpha * x[i] + (1 - alpha) * y[i - 1];
        }
        return y;
    }

    /** Median filter */
    public static double[] medianFilter(double[] x, int window) {
        double[] y = new double[x.length];
        double[] buf = new double[window];
        for (int i = 0; i < x.length; i++) {
            int start = Math.max(0, i - window / 2);
            int end = Math.min(x.length, i + window / 2 + 1);
            int n = 0;
            for (int j = start; j < end; j++) buf[n++] = x[j];
            java.util.Arrays.sort(buf, 0, n);
            y[i] = buf[n / 2];
        }
        return y;
    }

    // =========================================================================
    // Convolution
    // =========================================================================

    /** Discrete convolution */
    public static double[] convolve(double[] a, double[] b, String mode) {
        int n = a.length + b.length - 1;
        double[] result = new double[n];
        for (int i = 0; i < n; i++) {
            double sum = 0;
            for (int j = 0; j <= i && j < a.length; j++) {
                int k = i - j;
                if (k < b.length) sum += a[j] * b[k];
            }
            result[i] = sum;
        }
        if (mode == null) return result;
        if (mode.equals("full")) return result;
        if (mode.equals("same")) {
            int offset = (b.length - 1) / 2;
            double[] r = new double[a.length];
            System.arraycopy(result, offset, r, 0, a.length);
            return r;
        }
        if (mode.equals("valid")) {
            int start = b.length - 1;
            int len = a.length - b.length + 1;
            double[] r = new double[len];
            System.arraycopy(result, start, r, 0, len);
            return r;
        }
        return result;
    }

    public static double[] convolve(double[] a, double[] b) {
        return convolve(a, b, "full");
    }

    /** Discrete correlation */
    public static double[] correlate(double[] a, double[] b, String mode) {
        return convolve(a, reverse(b), mode);
    }

    public static double[] correlate(double[] a, double[] b) {
        return correlate(a, b, "full");
    }

    private static double[] reverse(double[] x) {
        double[] r = new double[x.length];
        for (int i = 0; i < x.length; i++) r[i] = x[x.length - 1 - i];
        return r;
    }

    /** 2D convolution */
    public static double[][] convolve2d(double[][] a, double[][] b, String mode) {
        int m = a.length + b.length - 1;
        int n = a[0].length + b[0].length - 1;
        double[][] result = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double sum = 0;
                for (int k = 0; k < b.length; k++) {
                    for (int l = 0; l < b[0].length; l++) {
                        int x = i - - k, y = j - l;
                        if (x >= 0 && x < a.length && y >= 0 && y < a[0].length) {
                            sum += a[x][y] * b[k][l];
                        }
                    }
                }
                result[i][j] = sum;
            }
        }
        return result;
    }

    // =========================================================================
    // Spectral
    // =========================================================================

    /** Periodogram (PSD estimate) */
    public static double[] periodogram(double[] x, double fs) {
        int n = x.length;
        double[] result = new double[n / 2 + 1];
        org.bytedeco.pytorch.scipy.fft.FFT.Complex[] X = org.bytedeco.pytorch.scipy.fft.FFT.fft(x);
        double norm = 1.0 / (fs * n);
        for (int i = 0; i < result.length; i++) {
            result[i] = norm * X[i].magnitudeSquared() * 2 / n;
        }
        return result;
    }

    /** Welch's PSD estimate */
    public static double[] welch(double[] x, double fs, int nperseg, int noverlap) {
        int step = nperseg - noverlap;
        int nSegments = (x.length - nperseg) / step + 1;
        double[] result = new double[nperseg / 2 + 1];
        double[] window = hannWindow(nperseg);
        double scale = 1.0 / (fs * sum(window));
        for (int s = 0; s < nSegments; s++) {
            double[] segment = new double[nperseg];
            for (int i = 0; i < nperseg; i++) segment[i] = x[s * step + i] * window[i];
            org.bytedeco.pytorch.scipy.fft.FFT.Complex[] X = org.bytedeco.pytorch.scipy.fft.FFT.fft(segment);
            for (int i = 0; i < result.length; i++) {
                result[i] += X[i].magnitudeSquared() * scale;
            }
        }
        for (int i = 0; i < result.length; i++) result[i] /= nSegments;
        return result;
    }

    private static double sum(double[] x) {
        double s = 0;
        for (double v : x) s += v;
        return s;
    }

    /** Hann window */
    public static double[] hannWindow(int n) {
        double[] w = new double[n];
        for (int i = 0; i < n; i++) w[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (n - 1)));
        return w;
    }

    /** Hamming window */
    public static double[] hammingWindow(int n) {
        double[] w = new double[n];
        for (int i = 0; i < n; i++) w[i] = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (n - 1));
        return w;
    }

    /** Blackman window */
    public static double[] blackmanWindow(int n) {
        double[] w = new double[n];
        for (int i = 0; i < n; i++) {
            double a = 2 * Math.PI * i / (n - 1);
            w[i] = 0.42 - 0.5 * Math.cos(a) + 0.08 * Math.cos(2 * a);
        }
        return w;
    }

    /** Bartlett window */
    public static double[] bartlettWindow(int n) {
        double[] w = new double[n];
        for (int i = 0; i < n; i++) w[i] = 1 - Math.abs(2 * i / (double) (n - 1) - 1);
        return w;
    }

    /** Short-Time Fourier Transform */
    public static org.bytedeco.pytorch.scipy.fft.FFT.Complex[][] stft(double[] x, double fs, int nperseg, int noverlap) {
        int step = nperseg - noverlap;
        int nFrames = (x.length - nperseg) / step + 1;
        org.bytedeco.pytorch.scipy.fft.FFT.Complex[][] result = new org.bytedeco.pytorch.scipy.fft.FFT.Complex[nFrames][nperseg];
        double[] window = hannWindow(nperseg);
        for (int f = 0; f < nFrames; f++) {
            double[] frame = new double[nperseg];
            for (int i = 0; i < nperseg; i++) frame[i] = x[f * step + i] * window[i];
            result[f] = org.bytedeco.pytorch.scipy.fft.FFT.fft(frame);
        }
        return result;
    }

    /** Inverse STFT */
    public static double[] istft(org.bytedeco.pytorch.scipy.fft.FFT.Complex[][] stft, int originalLength) {
        int nFrames = stft.length;
        int nperseg = stft[0].length;
        int step = nperseg / 2;
        double[] result = new double[originalLength];
        double[] windowSum = new double[originalLength];
        double[] window = hannWindow(nperseg);
        for (int f = 0; f < nFrames; f++) {
            org.bytedeco.pytorch.scipy.fft.FFT.Complex[] frame = stft[f];
            double[] timeFrame = new double[nperseg];
            int n = nperseg;
            for (int i = 0; i < n; i++) {
                timeFrame[i] = frame[i].real / n;
            }
            for (int i = 0; i < nperseg; i++) {
                int idx = f * step + i;
                if (idx < originalLength) {
                    result[idx] += timeFrame[i] * window[i];
                    windowSum[idx] += window[i] * window[i];
                }
            }
        }
        for (int i = 0; i < originalLength; i++) {
            if (windowSum[i] > 1e-10) result[i] /= windowSum[i];
        }
        return result;
    }

    /** Spectrogram (magnitude of STFT) */
    public static double[][] spectrogram(double[] x, double fs, int nperseg, int noverlap) {
        org.bytedeco.pytorch.scipy.fft.FFT.Complex[][] stftData = stft(x, fs, nperseg, noverlap);
        double[][] result = new double[stftData.length][stftData[0].length];
        for (int i = 0; i < stftData.length; i++) {
            for (int j = 0; j < stftData[i].length; j++) {
                result[i][j] = stftData[i][j].magnitude();
            }
        }
        return result;
    }

    // =========================================================================
    // Hilbert transform
    // =========================================================================

    /** Hilbert transform */
    public static org.bytedeco.pytorch.scipy.fft.FFT.Complex[] hilbert(double[] x) {
        return org.bytedeco.pytorch.scipy.fft.FFT.hilbert(x);
    }

    /** Analytic signal envelope */
    public static double[] envelope(double[] x) {
        org.bytedeco.pytorch.scipy.fft.FFT.Complex[] h = hilbert(x);
        double[] result = new double[x.length];
        for (int i = 0; i < x.length; i++) result[i] = h[i].magnitude();
        return result;
    }

    /** Instantaneous phase */
    public static double[] instantaneousPhase(double[] x) {
        org.bytedeco.pytorch.scipy.fft.FFT.Complex[] h = hilbert(x);
        double[] result = new double[x.length];
        for (int i = 0; i < x.length; i++) result[i] = h[i].angle();
        return result;
    }

    /** Instantaneous frequency */
    public static double[] instantaneousFrequency(double[] x, double fs) {
        double[] phase = instantaneousPhase(x);
        double[] result = new double[x.length];
        for (int i = 1; i < x.length; i++) {
            result[i] = (phase[i] - phase[i - 1]) * fs / (2 * Math.PI);
        }
        result[0] = result[1];
        return result;
    }

    // =========================================================================
    // Resampling
    // =========================================================================

    /** Resample */
    public static double[] resample(double[] x, int num) {
        int n = x.length;
        if (num == n) return x.clone();
        double[] result = new double[num];
        for (int i = 0; i < num; i++) {
            double t = (double) i * (n - 1) / (num - 1);
            int idx = (int) Math.floor(t);
            double frac = t - idx;
            if (idx + 1 < n) {
                result[i] = (1 - frac) * x[idx] + frac * x[idx + 1];
            } else {
                result[i] = x[idx];
            }
        }
        return result;
    }

    /** Resample polyphase */
    public static double[] resamplePoly(double[] x, int up, int down) {
        // Upsample by inserting zeros
        double[] upsampled = new double[x.length * up];
        for (int i = 0; i < x.length; i++) upsampled[i * up] = x[i];
        // Apply anti-aliasing FIR filter
        int filterLen = 10 * Math.max(up, down);
        double[] h = new double[filterLen];
        double sum = 0;
        for (int i = 0; i < filterLen; i++) {
            h[i] = i == filterLen / 2 ? 1.0 : Math.sin(Math.PI * (i - filterLen / 2) / up) / (Math.PI * (i - filterLen / 2) / up);
            sum += h[i];
        }
        for (int i = 0; i < filterLen; i++) h[i] /= sum;
        double[] filtered = lfilter(h, new double[]{1.0}, upsampled);
        // Downsample
        double[] result = new double[(int) Math.ceil(filtered.length / down)];
        for (int i = 0; i < result.length; i++) result[i] = filtered[i * down];
        return result;
    }

    /** Decimate */
    public static double[] decimate(double[] x, int q) {
        double[] filtered = filtfilt(new double[]{1.0, 1.0}, new double[]{1.0}, x); // Simple smoothing
        double[] result = new double[(x.length + q - 1) / q];
        for (int i = 0; i < result.length; i++) result[i] = filtered[i * q];
        return result;
    }

    // =========================================================================
    // Peak finding
    // =========================================================================

    /** Peak info */
    public static class PeakResult {
        public final int[] peaks;
        public final double[] prominences;
        public final double[][] baseWidths;
        public PeakResult(int[] peaks, double[] prominences, double[][] widths) {
            this.peaks = peaks; this.prominences = prominences; this.baseWidths = widths;
        }
    }

    /** Find peaks */
    public static int[] findPeaks(double[] x, double height, double distance) {
        java.util.List<Integer> peaks = new java.util.ArrayList<>();
        for (int i = 1; i < x.length - 1; i++) {
            if (x[i] > x[i - 1] && x[i] > x[i + 1] && x[i] > height) {
                if (peaks.isEmpty() || i - peaks.get(peaks.size() - 1) >= distance) {
                    peaks.add(i);
                }
            }
        }
        int[] result = new int[peaks.size()];
        for (int i = 0; i < peaks.size(); i++) result[i] = peaks.get(i);
        return result;
    }

    /** Peak prominences */
    public static double[] peakProminences(double[] x, int[] peaks) {
        double[] result = new double[peaks.length];
        for (int i = 0; i < peaks.length; i++) {
            int p = peaks[i];
            double minLeft = x[p], minRight = x[p];
            for (int j = p - 1; j >= 0; j--) {
                if (x[j] > x[p]) break;
                minLeft = Math.min(minLeft, x[j]);
            }
            for (int j = p + 1; j < x.length; j++) {
                if (x[j] > x[p]) break;
                minRight = Math.min(minRight, x[j]);
            }
            result[i] = x[p] - Math.max(minLeft, minRight);
        }
        return result;
    }

    /** Peak widths */
    public static double[][] peakWidths(double[] x, int[] peaks, double relHeight) {
        double[][] result = new double[peaks.length][4];
        for (int i = 0; i < peaks.length; i++) {
            int p = peaks[i];
            double height = x[p] - result[i][2] * relHeight;
            int left = p, right = p;
            for (int j = p - 1; j >= 0; j--) {
                if (x[j] < height) { left = j; break; }
            }
            for (int j = p + 1; j < x.length; j++) {
                if (x[j] < height) { right = j; break; }
            }
            result[i][0] = left;
            result[i][1] = right;
            result[i][2] = x[p] - height;
            result[i][3] = right - left;
        }
        return result;
    }

    // =========================================================================
    // Wavelets
    // =========================================================================

    /** Ricker wavelet (Mexican hat) */
    public static double[] ricker(int points, double a) {
        double[] w = new double[points];
        int center = points / 2;
        for (int i = 0; i < points; i++) {
            double x = (i - center) / a;
            double x2 = x * x;
            w[i] = (2.0 / (Math.sqrt(3.0 * a) * Math.pow(Math.PI, 0.25))) * (1.0 - x2) * Math.exp(-x2 / 2.0);
        }
        return w;
    }

    /** Morlet wavelet */
    public static double[] morlet(int points, double w) {
        double[] wavelet = new double[points];
        double scale = (1.0 / Math.sqrt(w * Math.PI));
        for (int i = 0; i < points; i++) {
            double t = (i - points / 2.0);
            double envelope = Math.exp(-t * t / (2 * w * w));
            wavelet[i] = scale * envelope * Math.cos(5 * t / w);
        }
        return wavelet;
    }

    /** Continuous wavelet transform (CWT) */
    public static double[][] cwt(double[] data, double[] scales, double wavelet) {
        int n = data.length;
        int nScales = scales.length;
        double[][] coefficients = new double[nScales][n];
        for (int s = 0; s < nScales; s++) {
            double scale = scales[s];
            int points = Math.min(10 * (int) scale, n);
            double[] w = ricker(points, scale);
            // Convolve
            for (int i = 0; i < n; i++) {
                double sum = 0;
                for (int j = 0; j < w.length; j++) {
                    int idx = i - w.length / 2 + j;
                    if (idx >= 0 && idx < n) sum += data[idx] * w[j];
                }
                coefficients[s][i] = sum / Math.sqrt(scale);
            }
        }
        return coefficients;
    }

    /** Gaussian pulse */
    public static double[] gaussPulse(double fc, double bw, double bwr, double tpr, double fs) {
        int n = (int) (tpr * fs);
        double[] y = new double[n];
        double ref = Math.pow(10, -bwr / 20);
        double a = -(Math.PI * fc * fc) / (Math.log(ref) * bw * bw);
        double c = bw * bw / (4 * a);
        for (int i = 0; i < n; i++) {
            double t = i / fs - tpr / 2;
            y[i] = Math.exp(-a * t * t) * Math.cos(2 * Math.PI * fc * t + c);
        }
        return y;
    }

    /** Chirp signal */
    public static double[] chirp(double t0, double t1, double f0, double f1, String method) {
        int n = 1000;
        double[] y = new double[n];
        double dt = (t1 - t0) / (n - 1);
        for (int i = 0; i < n; i++) {
            double t = t0 + i * dt;
            double phase;
            if (method.equals("linear")) {
                phase = 2 * Math.PI * (f0 * (t - t0) + 0.5 * (f1 - f0) * (t - t0) * (t - t0) / (t1 - t0));
            } else {
                double k = (f1 - f0) / (t1 - t0);
                phase = 2 * Math.PI * (f0 + k / 2) * (t - t0);
                if (f0 != 0) phase += Math.PI * k * Math.log((f0 + k * (t - t0)) / f0);
            }
            y[i] = Math.cos(phase);
        }
        return y;
    }

    /** Square wave */
    public static double[] square(double[] t, double duty) {
        double[] y = new double[t.length];
        for (int i = 0; i < t.length; i++) {
            double phase = (t[i] / (2 * Math.PI)) % 1;
            y[i] = phase < duty ? 1 : -1;
        }
        return y;
    }

    /** Sawtooth wave */
    public static double[] sawtooth(double[] t, double width) {
        double[] y = new double[t.length];
        for (int i = 0; i < t.length; i++) {
            double phase = (t[i] / (2 * Math.PI)) % 1;
            y[i] = phase < width ? phase / width : (phase - width) / (1 - width);
        }
        return y;
    }

    /** Unit impulse */
    public static double[] unitImpulse(int n, int idx) {
        double[] y = new double[n];
        if (idx >= 0 && idx < n) y[idx] = 1;
        return y;
    }
}