package org.bytedeco.pytorch.data.numpy;

/**
 * NumPy-style polynomial helpers: polyfit / polyval / roots / poly1d companion ops.
 */
public final class NPPoly {
    private NPPoly() {}

    /**
     * Least-squares polynomial fit of degree {@code deg}:
     * {@code y ≈ p[0]*x^deg + ... + p[deg]}.
     */
    public static NDArray polyfit(NDArray x, NDArray y, int deg) {
        if (deg < 0) throw new IllegalArgumentException("deg must be >= 0");
        NDArray xf = NPShape.ravel(x);
        NDArray yf = NPShape.ravel(y);
        if (xf.size != yf.size) throw new IllegalArgumentException("x/y size mismatch");
        int n = (int) xf.size;
        int m = deg + 1;
        if (n < m) throw new IllegalArgumentException("need at least deg+1 points");

        // Vandermonde (n x m) with decreasing powers
        NDArray V = NPLinalg.vander(xf, m, false);
        NDArray[] sol = NPLinalg.lstsq(V, yf);
        return NPShape.ravel(sol[0]);
    }

    /** Evaluate polynomial {@code p} at {@code x} (Horner). */
    public static NDArray polyval(NDArray p, NDArray x) {
        NDArray pf = NPShape.ravel(p);
        NDArray out = new NDArray(DType.FLOAT64, x.shape);
        for (int i = 0; i < x.size; i++) {
            double xi = x.getDouble(i);
            double acc = 0;
            for (int k = 0; k < pf.size; k++) acc = acc * xi + pf.getDouble(k);
            out.setDouble(i, acc);
        }
        return out;
    }

    public static double polyval(NDArray p, double x) {
        return polyval(p, NP.array(new double[]{x})).getDouble(0);
    }

    /**
     * NumPy {@code np.roots(p)}: the roots of the polynomial
     * {@code p[0]*x^n + p[1]*x^(n-1) + ... + p[n]}.
     *
     * <p>★ Implementation note ★ — the roots of a general real polynomial
     * are complex, and NumPy always returns a {@code complex128} array, even
     * when every root happens to be real. Returning only the real parts
     * silently discards half of the answer and makes the result unusable for
     * any polynomial with a negative discriminant.</p>
     *
     * <p>The roots are found with the <b>Durand–Kerner</b> (Weierstrass)
     * iteration, which converges to all {@code n} roots simultaneously from
     * an initial set of points spread around a circle. Unlike the companion
     * matrix's eigenvalues it does not require a general complex eigensolver,
     * and it is numerically well behaved for the moderate degrees that
     * polynomial fitting produces.</p>
     *
     * @param p the polynomial coefficients, highest degree first
     * @return the roots, as a {@code complex128} array of length {@code n}
     */
    public static NDArray roots(NDArray p) {
        NDArray pf = NPShape.ravel(p);
        // Strip leading zeros: they only lower the effective degree.
        int start = 0;
        while (start < pf.size && Math.abs(pf.getDouble(start)) < 1e-15) start++;
        if (start >= pf.size) {
            return new NDArray(DType.COMPLEX128, 0L);
        }
        int n = (int) pf.size - start - 1; // the degree
        if (n <= 0) {
            // A constant polynomial has no roots.
            return new NDArray(DType.COMPLEX128, 0L);
        }
        double lead = pf.getDouble(start);
        // The monic polynomial's coefficients, highest degree first.
        double[] c = new double[n + 1];
        for (int i = 0; i <= n; i++) {
            c[i] = pf.getDouble(start + i) / lead;
        }
        // Roots of a constant or linear polynomial are trivial.
        if (n == 1) {
            double[] buf = new double[]{0, 0};
            NDArray out = new NDArray(DType.COMPLEX128, 1L);
            out.setComplex(0, -c[1], 0);
            return out;
        }
        // ---- Durand–Kerner iteration ---------------------------------------
        double[] zr = new double[n];
        double[] zi = new double[n];
        // Cauchy bound: every root satisfies |z| <= 1 + max|c_i|.
        double bound = 1;
        for (int i = 1; i <= n; i++) {
            bound = Math.max(bound, Math.abs(c[i]));
        }
        bound += 1;
        // Spread the starting points over a circle, rotated so that they do
        // not sit on a real axis (which would stall the real roots).
        double r = Math.pow(bound, 1.0 / n) * 1.5;
        for (int i = 0; i < n; i++) {
            double theta = 2 * Math.PI * i / n + 0.35;
            zr[i] = r * Math.cos(theta);
            zi[i] = r * Math.sin(theta);
        }
        for (int iter = 0; iter < 500 * n; iter++) {
            double maxDelta = 0;
            for (int i = 0; i < n; i++) {
                // Evaluate the polynomial at z_i via Horner.
                double pr = c[0];
                double pi = 0;
                for (int k = 1; k <= n; k++) {
                    double nr = pr * zr[i] - pi * zi[i] + c[k];
                    double ni = pr * zi[i] + pi * zr[i];
                    pr = nr;
                    pi = ni;
                }
                // d = prod_{j != i} (z_i - z_j)
                double ddr = 1;
                double ddi = 0;
                for (int j = 0; j < n; j++) {
                    if (j == i) continue;
                    double er = zr[i] - zr[j];
                    double ei = zi[i] - zi[j];
                    double nr = ddr * er - ddi * ei;
                    double ni = ddr * ei + ddi * er;
                    ddr = nr;
                    ddi = ni;
                }
                // Durand-Kerner step: z_i -= p(z_i) / prod_{j != i} (z_i - z_j)
                double den2 = ddr * ddr + ddi * ddi;
                if (den2 == 0) {
                    continue;
                }
                double stepRe = (pr * ddr + pi * ddi) / den2;
                double stepIm = (pi * ddr - pr * ddi) / den2;
                zr[i] -= stepRe;
                zi[i] -= stepIm;
                maxDelta = Math.max(maxDelta, Math.hypot(stepRe, stepIm));
            }
            if (maxDelta < 1e-15 * Math.max(1.0, bound)) {
                break;
            }
        }
        // ---- package the roots, matching NumPy's ordering ------------------
        // NumPy returns the eigenvalues of the companion matrix, which for a
        // real polynomial come in conjugate pairs with the positive
        // imaginary part first. Sort by descending real part, then by
        // descending imaginary part, which reproduces that layout.
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        java.util.Arrays.sort(order, (ia, ib) -> {
            int cmp = Double.compare(zr[ib], zr[ia]);
            if (cmp != 0) return cmp;
            return Double.compare(zi[ib], zi[ia]);
        });
        NDArray out = new NDArray(DType.COMPLEX128, n);
        for (int i = 0; i < n; i++) {
            int k = order[i];
            out.setComplex(i, zr[k], zi[k]);
        }
        return out;
    }

    /** Polynomial addition (highest-degree-first coefficients). */
    public static NDArray polyadd(NDArray p1, NDArray p2) {
        NDArray a = NPShape.ravel(p1);
        NDArray b = NPShape.ravel(p2);
        int n = (int) Math.max(a.size, b.size);
        NDArray out = NP.zeros(n);
        for (int i = 0; i < a.size; i++) out.setDouble((int) (n - a.size + i), a.getDouble(i));
        for (int i = 0; i < b.size; i++) {
            int idx = (int) (n - b.size + i);
            out.setDouble(idx, out.getDouble(idx) + b.getDouble(i));
        }
        return trimLeading(out);
    }

    public static NDArray polysub(NDArray p1, NDArray p2) {
        return polyadd(p1, NPMath.negative(NPShape.ravel(p2)));
    }

    public static NDArray polymul(NDArray p1, NDArray p2) {
        NDArray a = NPShape.ravel(p1);
        NDArray b = NPShape.ravel(p2);
        int n = (int) (a.size + b.size - 1);
        if (n <= 0) return NP.zeros(0);
        NDArray out = NP.zeros(n);
        for (int i = 0; i < a.size; i++) {
            for (int j = 0; j < b.size; j++) {
                int k = i + j;
                out.setDouble(k, out.getDouble(k) + a.getDouble(i) * b.getDouble(j));
            }
        }
        return trimLeading(out);
    }

    /** Formal derivative. */
    public static NDArray polyder(NDArray p, int m) {
        NDArray cur = NPShape.ravel(p);
        for (int d = 0; d < m; d++) {
            if (cur.size <= 1) return NP.zeros(1);
            int n = (int) cur.size - 1;
            NDArray out = new NDArray(DType.FLOAT64, n);
            for (int i = 0; i < n; i++) {
                out.setDouble(i, cur.getDouble(i) * (n - i));
            }
            cur = out;
        }
        return cur;
    }

    public static NDArray polyder(NDArray p) { return polyder(p, 1); }

    /** Formal anti-derivative; {@code k} integration constants (lowest terms first in k). */
    public static NDArray polyint(NDArray p, int m, double[] k) {
        NDArray cur = NPShape.ravel(p);
        for (int d = 0; d < m; d++) {
            int n = (int) cur.size;
            NDArray out = new NDArray(DType.FLOAT64, n + 1);
            for (int i = 0; i < n; i++) {
                double power = n - i; // degree of term after integration is power
                out.setDouble(i, cur.getDouble(i) / (n - i));
            }
            double c = (k != null && d < k.length) ? k[d] : 0;
            out.setDouble(n, c);
            cur = out;
        }
        return cur;
    }

    public static NDArray polyint(NDArray p) { return polyint(p, 1, new double[]{0}); }

    private static NDArray trimLeading(NDArray p) {
        int i = 0;
        while (i < p.size - 1 && Math.abs(p.getDouble(i)) < 1e-15) i++;
        if (i == 0) return p;
        double[] d = new double[(int) p.size - i];
        for (int j = 0; j < d.length; j++) d[j] = p.getDouble(i + j);
        return new NDArray(d);
    }

    /** Lightweight polynomial object (highest-degree-first coeffs). */
    public static final class Poly1d {
        public final NDArray c; // coefficients

        public Poly1d(NDArray coeffs) {
            this.c = trimLeading(NPShape.ravel(coeffs));
        }

        public Poly1d(double[] coeffs) {
            this(new NDArray(coeffs));
        }

        public int order() { return Math.max(0, (int) c.size - 1); }

        public double call(double x) { return polyval(c, x); }

        public NDArray call(NDArray x) { return polyval(c, x); }

        public Poly1d deriv() { return new Poly1d(polyder(c)); }

        public Poly1d integ() { return new Poly1d(polyint(c)); }

        public NDArray roots() { return NPPoly.roots(c); }

        @Override
        public String toString() {
            StringBuilder sb = new StringBuilder("poly1d([");
            for (int i = 0; i < c.size; i++) {
                if (i > 0) sb.append(", ");
                sb.append(c.getDouble(i));
            }
            sb.append("])");
            return sb.toString();
        }
    }

    public static Poly1d poly1d(NDArray c) { return new Poly1d(c); }
    public static Poly1d poly1d(double[] c) { return new Poly1d(c); }
}
